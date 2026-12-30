"""Run batched speech synthesis on ROCm with a user-supplied voice."""

import argparse
import os
import sys
import time
import wave
from pathlib import Path

# Prevent ROCm 7.2 profiler thread spinning at 100% CPU while idle
os.environ.setdefault("ROCPROFILER_REGISTER_ENABLED", "0")
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
# Allow expandable CUDA/HIP memory segments to reduce fragmentation
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO_DIR = Path(__file__).resolve().parent / "index-tts"
sys.path.insert(0, str(REPO_DIR))
CALLER_DIR = Path.cwd()
os.chdir(REPO_DIR)

import torch
from indextts.infer_v2_5 import IndexTTS2


def get_wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def concat_wavs(wav_paths: list[Path], out_path: Path, silence_ms: int = 250) -> float:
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
    return get_wav_duration(out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ref", required=True, help="Reference WAV")
    parser.add_argument("--out", required=True, help="Output WAV")
    parser.add_argument("--torch-compile", action="store_true", help="Enable torch.compile on s2mel")
    parser.add_argument(
        "--accel",
        action="store_true",
        default=True,
        help="Enable ROCm SDPA + HIP Graph GPT2 acceleration",
    )
    parser.add_argument("--no-accel", action="store_false", dest="accel")
    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--no-bf16", action="store_false", dest="bf16")
    parser.add_argument("--duration-factor", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--diffusion-steps", type=int, default=25)
    parser.add_argument("--text-file", required=True, type=Path, help="UTF-8, one paragraph per line")
    parser.add_argument(
        "--skip-warmup", action="store_true", help="Include first-use compilation in generation time"
    )
    args = parser.parse_args()
    texts = [
        line.strip()
        for line in (CALLER_DIR / args.text_file).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not texts or args.batch_size < 1:
        parser.error("Require nonempty text and positive batch size")
    batch = min(len(texts), args.batch_size)

    out_path = CALLER_DIR / args.out
    args.ref = str(CALLER_DIR / args.ref)
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    seg_dir = out_dir / f"{out_path.stem}_segments"
    seg_dir.mkdir(parents=True, exist_ok=True)

    print("=== Environment ===")
    print(f"PyTorch: {torch.__version__}")
    print(f"HIP/ROCm: {getattr(torch.version, 'hip', None)}")
    print(f"CUDA API available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"Device 0: {props.name} ({props.total_memory / (1024**3):.2f} GiB VRAM)")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()

    print(
        f"\n=== Loading IndexTTS 2.5 (bf16={args.bf16}, accel={args.accel}, torch_compile={args.torch_compile}) ==="
    )
    t0 = time.perf_counter()
    tts = IndexTTS2(
        cfg_path="checkpoints/config.yaml",
        model_dir="checkpoints",
        use_bf16=args.bf16,
        use_cuda_kernel=False,
        use_deepspeed=False,
        use_accel=args.accel,
        use_torch_compile=args.torch_compile,
        use_qwen_emo=False,
    )
    if torch.version.hip and args.accel and args.bf16:
        from indextts.accel.rocm_bigvgan import accelerate_vocoder

        accelerate_vocoder(tts.bigvgan)
        from rocm_small_gemm import prepare_gpt

        prepare_gpt(tts.gpt.accel_engine)
    load_time = time.perf_counter() - t0
    print(f">> Model loaded in {load_time:.2f}s")
    if torch.cuda.is_available():
        print(f">> VRAM after load: {torch.cuda.memory_allocated() / (1024**3):.2f} GiB allocated")

    def synthesize(lines, paths):
        if len(lines) == 1:
            tts.infer(
                spk_audio_prompt=args.ref,
                text=lines[0],
                lang="ZH",
                output_path=str(paths[0]),
                duration_factor=args.duration_factor,
                diffusion_steps=args.diffusion_steps,
            )
            return
        tts.infer(
            spk_audio_prompt=args.ref,
            text=lines,
            lang="ZH",
            output_path=[str(p) for p in paths],
            duration_factor=args.duration_factor,
            batch_size=batch,
            diffusion_steps=args.diffusion_steps,
        )

    if not args.skip_warmup:
        print("Warming up...")
        warmup_out = seg_dir / "_warmup.wav"
        wt0 = time.perf_counter()
        warm_paths = [warmup_out] + [seg_dir / f"_warmup{i}.wav" for i in range(1, batch)]
        synthesize(["嗯，准备就绪，开始测试。"] * batch, warm_paths)
        warmup_time = time.perf_counter() - wt0
        warmup_dur = sum(map(get_wav_duration, warm_paths))
        print(
            f">> Warmup: generated {warmup_dur:.2f}s audio in {warmup_time:.2f}s (RTF={warmup_time / max(warmup_dur, 1e-6):.3f})"
        )

    print("\n=== Generating speech ===")
    seg_paths = []
    total_gen_time = 0.0
    total_audio_dur = 0.0

    for start in range(0, len(texts), batch):
        group = texts[start : start + batch]
        paths = [seg_dir / f"seg_{i:02d}.wav" for i in range(start + 1, start + len(group) + 1)]
        st0 = time.perf_counter()
        synthesize(group, paths)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_gen_time += time.perf_counter() - st0
        for path in paths:
            dur = get_wav_duration(path)
            total_audio_dur += dur
            seg_paths.append(path)
            print(f"{path.name}: {dur:.2f}s")

    final_dur = concat_wavs(seg_paths, out_path, silence_ms=280)
    peak_vram = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0

    print("\n=== Summary ===")
    print(f"Output file:      {out_path}")
    print(f"Total audio dur:  {final_dur:.2f}s (speech {total_audio_dur:.2f}s + pauses)")
    print(f"Total gen time:   {total_gen_time:.2f}s")
    print(
        f"Average RTF:      {total_gen_time / max(total_audio_dur, 1e-6):.3f} ({total_audio_dur / max(total_gen_time, 1e-6):.2f}x realtime)"
    )
    print(f"Peak VRAM:        {peak_vram:.2f} GiB")


if __name__ == "__main__":
    main()
