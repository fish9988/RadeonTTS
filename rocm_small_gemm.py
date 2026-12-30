"""Small-row BF16 projections for RDNA4 speech decoding."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _project(
    x,
    weight,
    output,
    rows: tl.constexpr,
    width: tl.constexpr,
    inner: tl.constexpr,
    tile: tl.constexpr,
    height: tl.constexpr,
):
    row = tl.arange(0, height)
    col = tl.program_id(0) * tile + tl.arange(0, tile)
    k = tl.arange(0, 128)
    acc = tl.full((height, tile), 0.0, tl.float32)
    for i in range(inner // 128):
        a = tl.load(x + (row[:, None] % rows) * inner + i * 128 + k[None, :])
        b = tl.load(weight + col[:, None] * inner + i * 128 + k[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(output + row[:, None] * width + col[None, :], acc, mask=row[:, None] < rows)


def project(x, weight):
    width, inner = weight.shape
    rows = x.numel() // inner
    if (
        not 1 <= rows <= 32
        or width % 16
        or inner % 128
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or x.dtype != torch.bfloat16
        or weight.dtype != x.dtype
    ):
        return F.linear(x, weight)
    out = x.new_empty((*x.shape[:-1], width))
    tile = 32 if width % 32 == 0 and (width >= 4096 or rows > 8) else 16
    _project[(width // tile,)](
        x, weight, out, rows, width, inner, tile, 32 if rows > 16 else 16, num_warps=tile // 16
    )
    return out


@triton.jit
def _norm_rope(x, weight, cos, sin, base, dim: tl.constexpr):
    d = tl.arange(0, dim // 2)
    left = tl.load(x + base + d).to(tl.float32)
    right = tl.load(x + base + d + dim // 2).to(tl.float32)
    inv = tl.rsqrt(tl.sum(left * left + right * right, 0) / dim + 1.0e-6)
    a = (left * inv * tl.load(weight + d)).to(tl.bfloat16)
    b = (right * inv * tl.load(weight + d + dim // 2)).to(tl.bfloat16)
    c = tl.load(cos + d)
    s = tl.load(sin + d)
    return a * c - b * s, b * c + a * s


@triton.jit
def _decode_qkv(x, qw, kw, cos, sin, kc, vc, out, slot, stride, capacity: tl.constexpr):
    # 16 query heads, 8 KV heads, head dim 128. Each program owns one KV pair.
    pair = tl.program_id(0)
    batch = pair // 8
    head = pair % 8
    pos = tl.load(slot)
    d = tl.arange(0, 64)
    base = batch * 4096
    rope = batch * stride
    ka, kb = _norm_rope(x, kw, cos + rope, sin + rope, base + 2048 + head * 128, 128)
    index = (pair * capacity + pos) * 128 + d
    tl.store(kc + index, ka)
    tl.store(kc + index + 64, kb)
    value = base + 3072 + head * 128 + d
    tl.store(vc + index, tl.load(x + value))
    tl.store(vc + index + 64, tl.load(x + value + 64))
    for i in tl.static_range(2):
        qa, qb = _norm_rope(x, qw, cos + rope, sin + rope, base + head * 256 + i * 128, 128)
        dest = pair * 256 + i * 128 + d
        tl.store(out + dest, qa)
        tl.store(out + dest + 64, qb)


def decode_qkv(x, qw, kw, cos, sin, kc, vc, slot):
    batch = x.shape[0]
    q = x.new_empty(batch, 8, 2, 128)
    _decode_qkv[(batch * 8,)](
        x, qw, kw, cos, sin, kc, vc, q, slot, cos.stride(0) if cos.size(0) > 1 else 0, kc.size(2), num_warps=1
    )
    return q


@triton.jit
def _short_attention(q, k, v, out, slot):
    row = tl.program_id(0)
    pos = tl.load(slot)
    t = tl.arange(0, 16)
    d = tl.arange(0, 128)
    offset = (row // 2 * 17 + t[:, None]) * 128 + d[None, :]
    query = tl.load(q + row * 128 + d).to(tl.float32)
    keys = tl.load(k + offset).to(tl.float32)
    values = tl.load(v + offset).to(tl.float32)
    scores = tl.sum(keys * query[None, :], 1) * 0.08838834764831845
    weights = tl.softmax(tl.where(t <= pos, scores, -float("inf")))
    result = tl.sum(weights[:, None] * values, 0)
    tl.store(out + row * 128 + d, result)


def short_attention(q, k, v, slot):
    out = torch.empty_like(q)
    _short_attention[(q.size(0) * 16,)](q, k, v, out, slot, num_warps=2)
    return out.reshape(q.size(0), 1, -1)


def prepare_gpt(engine):
    """Store HF Conv1D weights output-major once for the token loop."""

    def forward(module, x):
        if x.size(1) == 1 and x.dtype == module.weight.dtype:
            return project(x, module.weight.t()) + module.bias
        return F.linear(x, module.weight.t(), module.bias)

    for layer in engine.layers:
        layer.decode_attention = decode_attention
        for mod in (layer.c_attn, layer.c_proj, layer.mlp.c_fc, layer.mlp.c_proj):
            if mod.__class__.__name__ == "Conv1D":
                mod.weight.data = mod.weight.data.t().contiguous().t()
                mod.forward = forward.__get__(mod)


@triton.jit
def _attn_blocks(
    q,
    k,
    v,
    mask,
    partial,
    stats,
    q_stride,
    heads: tl.constexpr,
    groups: tl.constexpr,
    length: tl.constexpr,
    dim: tl.constexpr,
    block: tl.constexpr,
):
    head = tl.program_id(0)
    tile = tl.program_id(1)
    row = head // heads
    d = tl.arange(0, dim)
    t = tile * block + tl.arange(0, block)
    offset = ((head // groups) * length + t[:, None]) * dim + d[None, :]
    query = tl.load(q + row * q_stride + (head % heads) * dim + d).to(tl.float32)
    keys = tl.load(k + offset, mask=t[:, None] < length, other=0.0).to(tl.float32)
    values = tl.load(v + offset, mask=t[:, None] < length, other=0.0).to(tl.float32)
    bias = tl.load(mask + row * length + t, mask=t < length, other=-float("inf"))
    scores = tl.sum(keys * query[None, :], 1) * (dim**-0.5) + bias
    peak = tl.maximum(tl.max(scores, 0), -1.0e30)
    p = tl.exp(scores - peak)
    index = head * tl.cdiv(length, block) + tile
    tl.store(partial + index * dim + d, tl.sum(p[:, None] * values, 0))
    tl.store(stats + index * 2, peak)
    tl.store(stats + index * 2 + 1, tl.sum(p, 0))


@triton.jit
def _attn_merge(partial, stats, out, count: tl.constexpr, padded: tl.constexpr, dim: tl.constexpr):
    head = tl.program_id(0)
    i = tl.arange(0, padded)
    d = tl.arange(0, dim)
    index = head * count + i
    peak = tl.load(stats + index * 2, mask=i < count, other=-float("inf"))
    total = tl.load(stats + index * 2 + 1, mask=i < count, other=0.0)
    factor = tl.exp(peak - tl.max(peak, 0))
    acc = tl.load(partial + index[:, None] * dim + d[None, :], mask=i[:, None] < count, other=0.0)
    result = tl.sum(acc * factor[:, None], 0) / tl.sum(total * factor, 0)
    tl.store(out + head * dim + d, result)


def decode_attention(q, k, v, mask):
    batch, kv_heads, length, dim = k.shape
    heads = q.numel() // (batch * dim)
    block = 64
    count = triton.cdiv(length, block)
    partial = q.new_empty(batch * heads, count, dim, dtype=torch.float32)
    stats = q.new_empty(batch * heads, count, 2, dtype=torch.float32)
    out = q.new_empty(batch, 1, heads * dim)
    _attn_blocks[(batch * heads, count)](
        q, k, v, mask, partial, stats, q.stride(0), heads, heads // kv_heads, length, dim, block, num_warps=4
    )
    _attn_merge[(batch * heads,)](partial, stats, out, count, triton.next_power_of_2(count), dim)
    return out
