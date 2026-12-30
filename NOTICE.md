# Third-party notices

- [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) by the Qwen team, Apache License 2.0. The adapter replaces inference paths for the 0.1.1 API, including projection packing, codebook generation and talker decoding. See [LICENSE](LICENSE).
- [IndexTTS](https://github.com/index-tts/index-tts) by the IndexTTS team. Files under `integrations/index` are provided under the [bilibili Model Use License Agreement](integrations/index/LICENSE). The patch changes acceleration selection, batching, attention, diffusion, waveform peak control and audio I/O. The upstream checkout retains its copyright notices. See the [integration notes](integrations/index/README.md) for redistribution requirements.
- The optional audio integration targets [BigVGAN](https://github.com/NVIDIA/BigVGAN) and its alias-free SnakeBeta activation. It uses the upstream module at runtime and provides Triton kernels for the 12-tap, 2× configuration. The upstream model, implementation and dependencies retain their own terms.

This community project is independent of AMD, Qwen and bilibili. Users supply the voice recording and obtain model files from their respective publishers.
