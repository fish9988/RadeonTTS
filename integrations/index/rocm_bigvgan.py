"""Polyphase kernels for BigVGAN's 2x, 12-tap antialiased SnakeBeta."""

import torch
import triton
import triton.language as tl


@triton.jit
def _upsample(x, filt, alpha, beta, output, length, channels, block: tl.constexpr):
    row = tl.program_id(1)
    t = tl.program_id(0) * block + tl.arange(0, block)
    a = tl.load(alpha + row % channels).to(tl.float32)
    b = tl.load(beta + row % channels).to(tl.float32)
    for phase in tl.static_range(2):
        acc = tl.full((block,), 0.0, tl.float32)
        for j in tl.static_range(6):
            idx = tl.minimum(tl.maximum(t + (5 + phase) // 2 - j, 0), length - 1)
            val = tl.load(x + row * length + idx).to(tl.float32)
            acc += val * tl.load(filt + (5 + phase) % 2 + 2 * j).to(tl.float32)
        u = (acc * 2.0).to(tl.float16).to(tl.float32)
        sine = tl.sin((u * a).to(tl.float16).to(tl.float32))
        tl.store(output + 2 * (row * length + t) + phase, u + sine * sine / b, mask=t < length)


@triton.jit
def _downsample(x, filt, output, length, block: tl.constexpr):
    row = tl.program_id(1)
    t = tl.program_id(0) * block + tl.arange(0, block)
    acc = tl.full((block,), 0.0, tl.float32)
    for j in tl.static_range(12):
        idx = tl.minimum(tl.maximum(2 * t - 5 + j, 0), 2 * length - 1)
        acc += tl.load(x + row * 2 * length + idx).to(tl.float32) * tl.load(filt + j).to(tl.float32)
    tl.store(output + row * length + t, acc, mask=t < length)


class FastActivation(torch.nn.Module):
    def __init__(self, source):
        super().__init__()
        self.source = source
        self.register_buffer("alpha", source.act.alpha.detach().exp(), persistent=False)
        self.register_buffer("beta", source.act.beta.detach().exp(), persistent=False)

    def forward(self, x):
        if x.dtype != torch.float16 or not x.is_cuda or torch.is_grad_enabled():
            return self.source(x)
        batch, channels, length = x.shape
        grid = (triton.cdiv(length, 256), batch * channels)
        tmp = x.new_empty(batch, channels, length * 2)
        out = x.new_empty(x.shape)
        _upsample[grid](
            x.contiguous(), self.source.upsample.filter, self.alpha, self.beta, tmp, length, channels, 256
        )
        _downsample[grid](tmp, self.source.downsample.lowpass.filter, out, length, 256)
        return out


def accelerate_vocoder(module):
    from indextts.s2mel.modules.bigvgan.alias_free_activation.torch.act import Activation1d
    from indextts.s2mel.modules.bigvgan.activations import SnakeBeta

    for name, layer in module.named_children():
        if (
            isinstance(layer, Activation1d)
            and isinstance(layer.act, SnakeBeta)
            and layer.act.alpha_logscale
            and layer.up_ratio == layer.down_ratio == 2
            and layer.upsample.kernel_size == layer.downsample.kernel_size == 12
        ):
            setattr(module, name, FastActivation(layer))
        else:
            accelerate_vocoder(layer)
