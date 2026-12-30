import sys
import torch
import torch.nn.functional as F
from rocm_small_gemm import project, decode_qkv, short_attention, decode_attention

torch.backends.cudnn.enabled = False
torch.manual_seed(5)


def compare(a, b):
    error = (a.float() - b.float()).norm() / b.float().norm()
    print(a.shape, "relative L2", error.item())
    assert error < 0.012


with torch.inference_mode():
    if "--index" in sys.argv:
        from indextts.accel.rocm_bigvgan import FastActivation
        from indextts.s2mel.modules.bigvgan.alias_free_activation.torch.act import Activation1d
        from indextts.s2mel.modules.bigvgan.activations import SnakeBeta

        act = Activation1d(SnakeBeta(32, alpha_logscale=True)).cuda().half()
        act.act.alpha.normal_()
        act.act.beta.normal_()
        fast = FastActivation(act)
        for length in [1, 5, 259, 2048]:
            x = torch.randn(2, 32, length, device="cuda", dtype=torch.float16)
            compare(fast(x), act(x))

    def rand(*dims):
        return torch.randn(*dims, device="cuda", dtype=torch.bfloat16)

    for batch in [1, 3, 4, 16, 32]:
        w = rand(4096, 2048)
        x = rand(batch, 1, 2048)
        compare(project(x, w), F.linear(x, w))
        x = rand(batch, 1, 4096)
        qw = rand(128)
        kw = rand(128)
        theta = rand(batch, 1, 1, 64).repeat(1, 1, 1, 2)
        co = theta.cos()
        si = theta.sin()
        kc = rand(batch, 8, 17, 128)
        vc = rand(batch, 8, 17, 128)
        slot = torch.tensor([8], device="cuda")
        q = decode_qkv(x, qw, kw, co, si, kc, vc, slot)

        def rope(z, w):
            a = F.rms_norm(z.reshape(batch, -1, 1, 128), (128,), w, 1e-6)
            return a * co + torch.cat([-a[..., 64:], a[..., :64]], -1) * si

        compare(q, rope(x[:, :, :2048], qw).reshape_as(q))
        compare(kc[:, :, 8:9], rope(x[:, :, 2048:3072], kw))
        assert torch.equal(vc[:, :, 8], x[:, :, 3072:].reshape(batch, 8, 128))
        sc = q.float() @ kc[:, :, :9].float().transpose(-1, -2) / 128**0.5
        compare(
            short_attention(q, kc, vc, slot),
            (sc.softmax(-1) @ vc[:, :, :9].float()).reshape(batch, 1, -1),
        )
for b, h, g, d, l in [
    (4, 20, 1, 64, 640),
    (1, 20, 1, 64, 1280),
    (4, 8, 2, 128, 768),
    (16, 8, 2, 128, 768),
]:
    q = rand(b, 3 * h * g * d)[:, : h * g * d].reshape(b, h, g, d)
    k = rand(b, h, l, d)
    v = rand(b, h, l, d)
    mask = torch.zeros(b, 1, 1, l, device="cuda", dtype=q.dtype)
    mask[..., 224:] = -torch.inf
    mask[0, ..., :121] = -torch.inf
    expected = ((q.float() @ k.float().transpose(-2, -1)) * d**-0.5 + mask).softmax(-1) @ v.float()
    compare(decode_attention(q, k, v, mask), expected.reshape(b, 1, -1))
