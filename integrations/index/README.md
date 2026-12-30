# IndexTTS-2.5 on ROCm

Read the [bilibili license](LICENSE) and [Chinese terms](LICENSE_ZH.txt) before continuing. Use or redistribution of this integration is subject to that agreement, including downstream obligations, usage restrictions and commercial licensing thresholds. Retain the original notices and agreement when redistributing and require downstream users to comply.

该衍生品对原模型所作的任何改动与原模型原始权利人无关，原始权利人对该衍生品不背书、不担保、不承担责任。

Changes are independent of the original rights holder, who does not endorse, warrant or assume responsibility for this derivative.

From the RadeonTTS root, start with a clean checkout of the tested revision. The patch modifies eight upstream files. The two additional modules implement the graph engine and BigVGAN kernels.

```bash
git clone https://github.com/index-tts/index-tts.git index-tts
git -C index-tts checkout --detach d9e41aac89fd00b3d71497fddb287b7f24613712
git -C index-tts apply --check ../integrations/index/index.patch
git -C index-tts apply ../integrations/index/index.patch
cp integrations/index/rocm_accel.py integrations/index/rocm_bigvgan.py index-tts/indextts/accel/
```

Use a fresh Python 3.11 environment on Linux. Install the ROCm wheel first. Whisper's Linux dependency on the generic Triton package can overwrite the ROCm build. The requirements file includes Whisper's other dependencies so that we can install its tokenizer with `--no-deps`.

```bash
python3.11 -m venv .venv-index
source .venv-index/bin/activate
python -m pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/rocm7.2
python -m pip install -r integrations/index/requirements_rocm.txt
python -m pip install --no-deps openai-whisper==20250625
PYTHONPATH=index-tts python check_kernels.py --index
hf download IndexTeam/IndexTTS-2.5 --local-dir index-tts/checkpoints
python run_index.py --ref reference.wav --text-file example.txt --batch-size 2 --out outputs/index.wav
```

Use a reference recording you have permission to use. Auxiliary models can download on first run. The runner uses the Chinese language setting, BF16, FP16 BigVGAN and 25 diffusion steps. Keep the reference fixed across a batch. Start with short lines. For throughput tests use `--batch-size 8` or `16` with enough input lines. Lowering `--diffusion-steps` changes the quality tradeoff.

[Upstream model card](https://huggingface.co/IndexTeam/IndexTTS-2.5) · [Original code](https://github.com/index-tts/index-tts/tree/d9e41aac89fd00b3d71497fddb287b7f24613712)
