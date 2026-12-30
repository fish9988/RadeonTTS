"""Run batched speech synthesis on ROCm with a user-supplied voice."""

import argparse
import os
import time
import wave
from pathlib import Path

os.environ.setdefault("ROCPROFILER_REGISTER_ENABLED", "0")
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel


def concat_wavs(wav_paths: list[Path], out_path: Path, silence_ms: int = 280) -> float:
    with wave.open(str(out_path), "wb") as output:
        for i, path in enumerate(wav_paths):
            with wave.open(str(path), "rb") as reader:
                if i == 0:
                    output.setparams(reader.getparams())
                    frames = int(reader.getframerate() * silence_ms / 1000)
                    silence = bytes(frames * reader.getnchannels() * reader.getsampwidth())
                else:
                    output.writeframesraw(silence)
                output.writeframesraw(reader.readframes(reader.getnframes()))
    with wave.open(str(out_path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True, help="Reference WAV")
    parser.add_argument("--out", required=True, help="Output WAV")
    parser.add_argument("--model-dir", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--ref-text", help="Transcript of the reference WAV")
    parser.add_argument("--attn", type=str, default="sdpa", choices=["sdpa", "eager"])
    parser.add_argument(
        "--disable-cudnn", action="store_true", help="Disable MIOpen Conv fallback on ROCm"
    )
    parser.add_argument(
        "--fast-cp",
        action="store_true",
        help="Enable ROCm fused RMSNorm + 15-step HIP Graph code_predictor",
    )
    parser.add_argument(
        "--torch-compile", action="store_true", help="Enable torch.compile on talker & code_predictor"
    )
    parser.add_argument(
        "--xvec-only", action="store_true", help="Use x-vector only mode (faster, lower similarity)"
    )
    parser.add_argument("--label", type=str, default="ROCm")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--fast-talker", action="store_true")
    parser.add_argument("--text-file", required=True, type=Path, help="UTF-8, one paragraph per line")
    parser.add_argument(
        "--skip-warmup", action="store_true", help="Include first-use compilation in generation time"
    )
    args = parser.parse_args()
    if not args.xvec_only and not args.ref_text:
        parser.error("Provide --ref-text or use --xvec-only")
    segments = [
        ("Auto", line.strip())
        for line in args.text_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not segments or args.batch_size < 1:
        parser.error("Require nonempty text and positive batch size")
    batch = min(args.batch_size, len(segments))

    if args.fast_talker and args.torch_compile:
        parser.error("Choose either --fast-talker or --torch-compile")
    if args.disable_cudnn:
        torch.backends.cudnn.enabled = False

    out_path = Path(args.out)
    seg_dir = out_path.parent / f"{out_path.stem}_segments"
    seg_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Qwen3-TTS 1.7B Base ({args.label}) ===")
    print(
        f"PyTorch: {torch.__version__} | HIP: {getattr(torch.version, 'hip', None)} | attn={args.attn} | cudnn={torch.backends.cudnn.enabled} | compile={args.torch_compile}"
    )
    props = torch.cuda.get_device_properties(0)
    print(f"Device 0: {props.name} ({props.total_memory / 1024**3:.2f} GiB VRAM)")
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    tts = Qwen3TTSModel.from_pretrained(
        args.model_dir,
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation=args.attn,
    )
    load_t = time.perf_counter() - t0
    print(
        f">> Model loaded in {load_t:.2f}s | VRAM allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GiB"
    )

    if args.fast_cp or args.fast_talker:
        from rocm_qwen3_accel import install_qwen3_rocm_accel

        cp = install_qwen3_rocm_accel(tts)
        if args.fast_talker:
            from rocm_qwen3_accel import FastTalker

            talker = tts.model.talker
            talker.generate = FastTalker(talker, cp).generate

    if batch > 4:
        # Bound the decoder convolution workspace independently of talker batch size.
        tokenizer = tts.model.speech_tokenizer
        decode = tokenizer.decode

        def decode_chunks(items):
            waves = []
            for start in range(0, len(items), 4):
                chunk, sample_rate = decode(items[start : start + 4])
                waves.extend(chunk)
            return waves, sample_rate

        tokenizer.decode = decode_chunks

    if args.torch_compile:
        print(">> Compiling talker / code_predictor...")
        if hasattr(tts.model, "talker"):
            tts.model.talker.model = torch.compile(tts.model.talker.model, mode="reduce-overhead")
            if hasattr(tts.model.talker, "code_predictor"):
                tts.model.talker.code_predictor.model = torch.compile(
                    tts.model.talker.code_predictor.model, mode="reduce-overhead"
                )

    # Pre-build & cache voice clone prompt (same fairness as IndexTTS caching spk_cond)
    pt0 = time.perf_counter()
    prompt_items = tts.create_voice_clone_prompt(
        ref_audio=args.ref,
        ref_text=None if args.xvec_only else args.ref_text,
        x_vector_only_mode=args.xvec_only,
    )
    prompt_t = time.perf_counter() - pt0
    print(f">> Voice clone prompt built in {prompt_t:.2f}s (ICL={not args.xvec_only})")

    # Warmup
    if not args.skip_warmup:
        wt0 = time.perf_counter()
        wavs, sr = tts.generate_voice_clone(
            text=["嗯，准备就绪，开始测试。"] * batch,
            language=["Chinese"] * batch,
            voice_clone_prompt=prompt_items * batch,
        )
        torch.cuda.synchronize()
        wt = time.perf_counter() - wt0
        wdur = sum(map(len, wavs)) / float(sr)
        print(f">> Warmup: {wdur:.2f}s audio ({sr}Hz) in {wt:.2f}s | RTF={wt / max(wdur, 1e-6):.3f}")

    # Preserve input order across batches.
    print("\n=== Generating speech ===")
    seg_paths = []
    total_gen_t = 0.0
    total_dur = 0.0

    for start in range(0, len(segments), batch):
        group = segments[start : start + batch]
        st0 = time.perf_counter()
        wavs, sr = tts.generate_voice_clone(
            text=[text for lang, text in group],
            language=[lang for lang, text in group],
            voice_clone_prompt=prompt_items * len(group),
        )
        torch.cuda.synchronize()
        gt = time.perf_counter() - st0
        total_gen_t += gt
        for idx, wav in enumerate(wavs, start + 1):
            if not len(wav) or not np.isfinite(wav).all():
                raise ValueError(f"Invalid audio in segment {idx}")
            total_dur += len(wav) / sr
            sp = seg_dir / f"seg_{idx:02d}.wav"
            sf.write(str(sp), wav, sr, subtype="PCM_16")
            seg_paths.append(sp)
            print(f"Segment {idx}: {len(wav) / sr:.2f}s")
        print(f"Batch time: {gt:.2f}s")

    final_dur = concat_wavs(seg_paths, out_path, silence_ms=280)
    peak_vram = torch.cuda.max_memory_allocated() / 1024**3
    avg_rtf = total_gen_t / max(total_dur, 1e-6)
    h3_min = (10800 * avg_rtf) / 60.0

    print("\n=== Summary ===")
    print(f"Output file:      {out_path}")
    print(f"Total audio dur:  {final_dur:.2f}s (speech {total_dur:.2f}s + pauses)")
    print(f"Total gen time:   {total_gen_t:.2f}s")
    print(f"Average RTF:      {avg_rtf:.3f} ({1.0 / max(avg_rtf, 1e-6):.2f}x realtime)")
    print(f"Peak VRAM:        {peak_vram:.2f} GiB")
    print(f"Est. 3h runtime:  {h3_min:.1f} min")


if __name__ == "__main__":
    main()
