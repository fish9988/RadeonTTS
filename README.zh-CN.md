# RadeonTTS

在 Linux 和 RX 9070 XT（gfx1201，16 GB）上验证的实验性语音合成加速工具。使用 PyTorch 2.11.0、ROCm 7.2、Triton 3.6.0 和 HIP Graph。欢迎其他 Radeon 用户提交复现结果。

## 快速运行

准备 Python 3.11、ROCm 驱动、C 编译器、SoX 和 libsndfile。在仓库根目录执行以下命令。Qwen 和 IndexTTS 依赖不同版本的 Transformers，请各自创建环境。

```bash
python3.11 -m venv .venv-qwen
source .venv-qwen/bin/activate
python -m pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/rocm7.2
python -m pip install qwen-tts==0.1.1
python check_kernels.py
python bench_gemm.py
```

准备一份有使用授权的干声，文件名为 `reference.wav`。将下方参考文本改成这段录音的逐字稿。输入文件使用 UTF-8 编码，每行一段。首次运行从 Hugging Face 下载模型，也可用 `--model-dir` 指定本地目录。

```bash
python run_qwen.py --fast-talker --ref reference.wav --ref-text '这是我的参考录音。' --text-file example.txt --batch-size 2 --out outputs/qwen.wav
```

[查看 IndexTTS-2.5 补丁、安装命令与许可说明](integrations/index/README.md)。建议从 2 条并行开始，按显存逐步调大批次，把长度相近的句子放在同一批。每个模型实例一次处理一个请求，多个段落在请求内部并行。脚本保留分段和合并音频。

## 如何理解成绩

Qwen3-TTS 1.7B 在单条模式下达到 4.04 倍实时。32 条并行时，13.76 秒合成共 666.56 秒语音，合计 48.46 倍实时。IndexTTS-2.5 使用 25 步扩散，16 条并行时达到 14.28 倍实时。

这些是单卡预热后的单轮吞吐记录。大批次使用四段台词重复组合、分别采样。计时排除加载、预热和最终拼接，音频时长排除额外插入的段间停顿。公开示例使用新文稿，原测试录音留在本地。音色相似度、漏读率和长时间稳定性仍需评测。

[完整测试口径](README.md) · [20 组矩阵运算结果](gemm-gfx1201.csv) · [第三方许可说明](NOTICE.md)

通用算子、运行入口和 Qwen 适配器采用 Apache-2.0。IndexTTS 集成目录适用 [bilibili 原许可](integrations/index/LICENSE_ZH.txt)。项目由 fish9988 在 Gemini 和 Codex 协助下完成。
