# RadeonTTS

[中文说明](README.zh-CN.md) · [IndexTTS setup](integrations/index/README.md) · [Kernel measurements](gemm-gfx1201.csv)

Experimental speech synthesis on AMD Radeon GPUs using PyTorch ROCm, HIP Graphs and Triton. Tested on one RX 9070 XT (16 GB, gfx1201) under Linux. Independent community project.

## Measurements

| Model | Batch | Output speech | Synthesis time | Speech seconds per second | Peak allocated GPU memory |
|---|---:|---:|---:|---:|---:|
| Qwen3-TTS 12Hz 1.7B Base | 1 | 81.84 s | 20.25 s | 4.04× | 5.46 GiB |
| Qwen3-TTS 12Hz 1.7B Base | 4 | 82.24 s | 6.39 s | 12.86× | 7.16 GiB |
| Qwen3-TTS 12Hz 1.7B Base | 32 | 666.56 s | 13.76 s | 48.46× | 9.50 GiB |
| IndexTTS-2.5, 25 steps | 1 | 71.59 s | 16.17 s | 4.43× | 5.77 GiB |
| IndexTTS-2.5, 25 steps | 4 | 68.67 s | 7.02 s | 9.78× | 5.98 GiB |
| IndexTTS-2.5, 25 steps | 16 | 290.93 s | 20.37 s | 14.28× | 8.92 GiB |

Individual warm runs during development used four mostly Chinese passages with some English and a shared private voice prompt. Larger batches repeated the passages with independent sampling. Throughput counts speech across the batch and excludes inserted pauses, loading, warmup and final concatenation. Index timing includes segment writes, Qwen timing ends before segment writes. Single-request latency and sustained long-book speed require separate measurements. The public example uses fresh text. Speaker similarity and transcription accuracy have yet to be benchmarked.

## Try Qwen3-TTS

Use Python 3.11 on Linux x86-64, a working ROCm driver, SoX, libsndfile and a C compiler. Run from the repository root. Use separate environments for the two models because they depend on different Transformers releases.

```bash
python3.11 -m venv .venv-qwen
source .venv-qwen/bin/activate
python -m pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/rocm7.2
python -m pip install qwen-tts==0.1.1
python -c 'import torch, triton; print(torch.version.hip, triton.__version__, torch.cuda.get_device_name(0))'
python check_kernels.py
```

Record a short WAV you have permission to use. Replace the transcript below with the exact words in that recording. Give each utterance its own line in a UTF-8 file. The default model downloads from [Qwen on Hugging Face](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base). Pass `--model-dir /path/to/checkpoint` to use a local copy.

```bash
python run_qwen.py --fast-talker --batch-size 2 --ref reference.wav --ref-text 'This is my reference recording.' --text-file example.txt --out outputs/qwen.wav
```

Group similar-length utterances and try batches of 4, 8, 16 or 32 as memory permits. Supply at least that many lines. A long item holds up the entire batch. The runner writes a WAV per line alongside the combined file. Use a fresh output name for each run. `--skip-warmup` includes first-use graph capture in generation time. For a serial comparison, replace `--fast-talker --batch-size 2` with `--fast-cp --batch-size 1`.

## How it works

- [Qwen adapter](rocm_qwen3_accel.py) shares packed weights with prefill, then captures the talker and 15 codebook predictions in a frame graph. It changes the loaded model and disables the MIOpen convolution path process-wide. Use one generation at a time per instance.
- [Triton kernels](rocm_small_gemm.py) implement small BF16 projections, fused Q/K normalization with rotary embeddings and KV writes, short attention and split decode attention. The fused QKV path assumes 16 query heads, 8 KV heads and head dimension 128. Use the documented checkpoint.
- [Index integration](integrations/index/README.md) includes batched GPT decoding, growing KV capacity, unpadded diffusion attention and FP16 BigVGAN resampling with SnakeBeta.

## Reproduce the kernel tests

```bash
python check_kernels.py
python bench_gemm.py
```

Both run without model downloads. Numerical checks compare against PyTorch on synthetic tensors with a relative L2 threshold of 0.012. The projection benchmark times the shipped kernel and `F.linear` with HIP events, taking the median of ten graph replays of 40 calls each. [All 20 results](gemm-gfx1201.csv) include regressions. For example, at 32 rows and 1024 outputs by 3072 inputs, PyTorch took 24.93 µs and Triton took 28.25 µs. Repeated weights can benefit from cache reuse.

Reports from other Radeon cards are welcome. Include GPU architecture, driver, PyTorch, Triton, batch, text lengths, warmup policy, timing and numerical errors. Remove private paths and voice data before posting.

## Licensing and credits

The standalone kernels, runners and Qwen adapter are available under [Apache-2.0](LICENSE). The [Index integration](integrations/index/) carries the [bilibili Model Use License Agreement](integrations/index/LICENSE). Review its terms before use or redistribution. See [third-party notices](NOTICE.md). Model weights and voice assets are obtained separately.

Developed by fish9988 with Gemini and Codex assistance. Gemini helped with ROCm deployment, convolution investigation and initial graph acceleration. Codex helped with batched decoding, custom Triton kernels and verification.
