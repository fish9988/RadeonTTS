"""ROCm acceleration for Qwen3-TTS-12Hz-1.7B-Base on gfx1201.

Fuse projections and capture the talker and 15 codebook steps in a HIP graph.
The fast path changes model methods and backend flags in the current process.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
from rocm_small_gemm import project, decode_qkv, short_attention, decode_attention

import torch
import torch.nn.functional as F


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


def _patch_rmsnorm_module(mod):
    """Monkey-patch Qwen3TTSRMSNorm.forward to use fused F.rms_norm."""

    def _fast_rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(
            hidden_states,
            (hidden_states.shape[-1],),
            self.weight,
            self.variance_epsilon,
        )

    patched = 0
    for m in mod.modules():
        if m.__class__.__name__ == "Qwen3TTSRMSNorm" and hasattr(m, "variance_epsilon"):
            m.forward = _fast_rmsnorm_forward.__get__(m, m.__class__)
            patched += 1
    return patched


@dataclass
class _FastCPOutput:
    sequences: torch.Tensor  # [1, 15]


class _FastCPLayer:
    """Fused zero-copy wrapper around a Qwen3TTSDecoderLayer for HIP Graph unroll."""

    def __init__(self, layer, num_heads: int, num_kv_heads: int, head_dim: int):
        self.in_norm_w = layer.input_layernorm.weight
        self.in_norm_eps = layer.input_layernorm.variance_epsilon
        self.post_norm_w = layer.post_attention_layernorm.weight
        self.post_norm_eps = layer.post_attention_layernorm.variance_epsilon
        self.q_norm_w = layer.self_attn.q_norm.weight
        self.q_norm_eps = layer.self_attn.q_norm.variance_epsilon
        self.k_norm_w = layer.self_attn.k_norm.weight
        self.k_norm_eps = layer.self_attn.k_norm.variance_epsilon

        # Fuse Q, K, V weights into a single GEMM
        self.qkv_w = torch.cat(
            [
                layer.self_attn.q_proj.weight.data,
                layer.self_attn.k_proj.weight.data,
                layer.self_attn.v_proj.weight.data,
            ],
            dim=0,
        ).contiguous()
        self.o_w = layer.self_attn.o_proj.weight.data

        # Fuse gate and up MLP projections into a single GEMM
        self.gate_up_w = torch.cat(
            [layer.mlp.gate_proj.weight.data, layer.mlp.up_proj.weight.data], dim=0
        ).contiguous()
        self.down_w = layer.mlp.down_proj.weight.data
        # Prefill uses the original modules. Share their storage with decode.
        attn = layer.self_attn
        projections = [attn.q_proj, attn.k_proj, attn.v_proj]
        sizes = [mod.out_features for mod in projections]
        for mod, weight in zip(projections, self.qkv_w.split(sizes)):
            mod.weight.data = weight
        for mod, weight in zip([layer.mlp.gate_proj, layer.mlp.up_proj], self.gate_up_w.chunk(2)):
            mod.weight.data = weight

        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_groups = num_heads // num_kv_heads
        self.head_dim = head_dim
        self.q_size = num_heads * head_dim
        self.kv_size = num_kv_heads * head_dim
        self.scale = head_dim**-0.5

    def step(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        pos_start: int | torch.Tensor,
        mask=None,
    ) -> torch.Tensor:
        B, T = x.shape[:2]
        h = F.rms_norm(x, (x.shape[-1],), self.in_norm_w, self.in_norm_eps)
        qkv = project(h, self.qkv_w)
        if (
            T == 1
            and (self.num_heads, self.num_kv_heads, self.head_dim) == (16, 8, 128)
            and self.q_norm_eps == self.k_norm_eps == 1e-6
            and qkv.dtype == torch.bfloat16
        ):
            qg = decode_qkv(qkv, self.q_norm_w, self.k_norm_w, cos, sin, k_cache, v_cache, pos_start)
            if mask is None:
                attn_out = short_attention(qg, k_cache, v_cache, pos_start)
            else:
                attn_out = decode_attention(qg, k_cache, v_cache, mask)
        else:
            pos_end = pos_start + T
            q, k, v = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
            q = F.rms_norm(
                q.reshape(B, T, self.num_heads, self.head_dim),
                (self.head_dim,),
                self.q_norm_w,
                self.q_norm_eps,
            ).transpose(1, 2)
            k = F.rms_norm(
                k.reshape(B, T, self.num_kv_heads, self.head_dim),
                (self.head_dim,),
                self.k_norm_w,
                self.k_norm_eps,
            ).transpose(1, 2)
            v = v.reshape(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

            q, k = _apply_rope(q, k, cos, sin)

            if mask is None:
                k_cache[:, :, pos_start:pos_end, :].copy_(k)
                v_cache[:, :, pos_start:pos_end, :].copy_(v)
                k_valid = k_cache[:, :, :pos_end, :]
                v_valid = v_cache[:, :, :pos_end, :]
            else:
                k_cache.index_copy_(2, pos_start, k)
                v_cache.index_copy_(2, pos_start, v)
                k_valid, v_valid = k_cache, v_cache

            if T == 1:
                qg = q.reshape(B, self.num_kv_heads, self.num_groups, self.head_dim)
                scores = torch.matmul(qg, k_valid.transpose(-1, -2)) * self.scale
                if mask is not None:
                    scores = scores + mask
                probs = F.softmax(scores, dim=-1)
                attn_out = torch.matmul(probs, v_valid).reshape(B, 1, self.q_size)
            else:
                # Causal T=2 prefill
                k_rep = k_valid.repeat_interleave(self.num_groups, dim=1)
                v_rep = v_valid.repeat_interleave(self.num_groups, dim=1)
                attn_out = (
                    F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True, scale=self.scale)
                    .transpose(1, 2)
                    .contiguous()
                    .reshape(B, T, self.q_size)
                )

        x = x + project(attn_out, self.o_w)
        h2 = F.rms_norm(x, (x.shape[-1],), self.post_norm_w, self.post_norm_eps)
        gate, up = project(h2, self.gate_up_w).chunk(2, dim=-1)
        x = x + project(F.silu(gate) * up, self.down_w)
        return x


class FastCodePredictor:
    """Single-HIP-Graph fused 15-step autoregressive engine for Qwen3-TTS code_predictor."""

    def __init__(self, cp_model):
        self.cp = cp_model
        cfg = cp_model.config
        self.num_layers = cfg.num_hidden_layers
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.num_steps = cfg.num_code_groups - 1  # 15
        self.max_len = 2 + self.num_steps  # 17

        param = next(cp_model.parameters())
        self.device = param.device
        self.dtype = param.dtype

        self.slots = torch.arange(self.max_len, device=self.device)
        self.fused_attention = (
            (self.num_heads, self.num_kv_heads, self.head_dim) == (16, 8, 128)
            and self.dtype == torch.bfloat16
            and cfg.rms_norm_eps == 1e-6
        )
        self.proj = cp_model.small_to_mtp_projection
        self.norm_w = cp_model.model.norm.weight
        self.norm_eps = cp_model.model.norm.variance_epsilon
        self.lm_head_ws = [h.weight.data for h in cp_model.lm_head]
        self.embeds = cp_model.get_input_embeddings()
        self.layers = [
            _FastCPLayer(cp_model.model.layers[i], self.num_heads, self.num_kv_heads, self.head_dim)
            for i in range(self.num_layers)
        ]

        # Precompute RoPE cos/sin for positions [0:max_len] once
        dummy_x = torch.zeros(1, self.max_len, cfg.hidden_size, device=self.device, dtype=self.dtype)
        pos_ids = torch.arange(self.max_len, device=self.device, dtype=torch.long).unsqueeze(0)
        cos, sin = cp_model.model.rotary_emb(dummy_x, pos_ids)
        self.cos_all = cos.unsqueeze(1).contiguous()
        self.sin_all = sin.unsqueeze(1).contiguous()

        self._g_in_embeds: Optional[torch.Tensor] = None
        self._g_out_tokens: Optional[torch.Tensor] = None
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._graph_cfg: Optional[tuple] = None

    def resize_cache(self, batch):
        # Static KV cache: [2, L, 1, Hk, 17, D]
        self.kv_cache = torch.zeros(
            2,
            self.num_layers,
            batch,
            self.num_kv_heads,
            self.max_len,
            self.head_dim,
            device=self.device,
            dtype=self.dtype,
        )

    @staticmethod
    def _sample(
        logits: torch.Tensor, do_sample: bool, temperature: float, top_k: int, top_p: float
    ) -> torch.Tensor:
        if not do_sample or temperature <= 0.0:
            return torch.argmax(logits, dim=-1, keepdim=True)
        l = logits.float()
        if temperature != 1.0:
            l = l / temperature
        if top_k is not None and 0 < top_k < l.size(-1) and (top_p is None or top_p >= 1.0):
            # Fast top-k + Gumbel-max (HIP-graph friendly, no multinomial scan)
            top_vals, top_idx = torch.topk(l, top_k, dim=-1)
            gumbel = -torch.empty_like(top_vals).exponential_(1).clamp_min_(1e-10).log()
            pick = (top_vals + gumbel).argmax(dim=-1, keepdim=True)
            return torch.gather(top_idx, -1, pick)
        if top_k is not None and 0 < top_k < l.size(-1):
            top_vals, _ = torch.topk(l, top_k, dim=-1)
            l = l.masked_fill(l < top_vals[:, -1:], float("-inf"))
        if top_p is not None and 0.0 < top_p < 1.0:
            sorted_l, sorted_idx = torch.sort(l, descending=True, dim=-1)
            probs = F.softmax(sorted_l, dim=-1)
            cum = torch.cumsum(probs, dim=-1)
            remove = cum > top_p
            remove[:, 1:] = remove[:, :-1].clone()
            remove[:, 0] = False
            sorted_l = sorted_l.masked_fill(remove, float("-inf"))
            gumbel = -torch.empty_like(sorted_l).exponential_(1).clamp_min_(1e-10).log()
            pick = (sorted_l + gumbel).argmax(dim=-1, keepdim=True)
            return torch.gather(sorted_idx, -1, pick)
        gumbel = -torch.empty_like(l).exponential_(1).clamp_min_(1e-10).log()
        return (l + gumbel).argmax(dim=-1, keepdim=True)

    def _run_all_15_steps(
        self,
        in_embeds: torch.Tensor,
        do_sample: bool,
        temperature: float,
        top_k: int,
        top_p: float,
    ) -> torch.Tensor:
        x = self.proj(in_embeds.to(self.dtype))
        cos0 = self.cos_all[:, :, 0:2, :]
        sin0 = self.sin_all[:, :, 0:2, :]
        for li, layer in enumerate(self.layers):
            x = layer.step(x, cos0, sin0, self.kv_cache[0, li], self.kv_cache[1, li], pos_start=0)
        h_last = F.rms_norm(x[:, -1:, :], (x.shape[-1],), self.norm_w, self.norm_eps).squeeze(1)
        tok = self._sample(project(h_last, self.lm_head_ws[0]), do_sample, temperature, top_k, top_p)
        tokens = [tok]

        for step in range(1, self.num_steps):
            emb = self.embeds[step - 1](tok)
            x = self.proj(emb.to(self.dtype))
            pos = step + 1
            cos_i = self.cos_all[:, :, pos : pos + 1, :]
            sin_i = self.sin_all[:, :, pos : pos + 1, :]
            for li, layer in enumerate(self.layers):
                x = layer.step(
                    x,
                    cos_i,
                    sin_i,
                    self.kv_cache[0, li],
                    self.kv_cache[1, li],
                    pos_start=self.slots[pos : pos + 1] if self.fused_attention else pos,
                )
            h_last = F.rms_norm(x, (x.shape[-1],), self.norm_w, self.norm_eps).squeeze(1)
            tok = self._sample(project(h_last, self.lm_head_ws[step]), do_sample, temperature, top_k, top_p)
            tokens.append(tok)

        return torch.cat(tokens, dim=-1)

    @torch.no_grad()
    def generate(
        self,
        inputs_embeds: torch.Tensor,
        max_new_tokens: int = 15,
        do_sample: Optional[bool] = None,
        top_p: Optional[float] = None,
        top_k: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs,
    ) -> _FastCPOutput:
        if inputs_embeds.size(1) != 2 or max_new_tokens != self.num_steps:
            return self._orig_generate(
                inputs_embeds=inputs_embeds,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                top_p=top_p,
                top_k=top_k,
                temperature=temperature,
                **kwargs,
            )

        ds = bool(self.cp.config.do_sample if do_sample is None else do_sample)
        temp = float(self.cp.config.temperature if temperature is None else temperature)
        tk = int(self.cp.config.top_k if top_k is None else top_k)
        tp = float(self.cp.config.top_p if top_p is None else top_p)
        cfg_key = (inputs_embeds.size(0), ds, temp, tk, tp)

        if self._graph is None or self._graph_cfg != cfg_key:
            self.resize_cache(inputs_embeds.size(0))
            self._g_in_embeds = inputs_embeds.clone().to(self.dtype)
            s = torch.cuda.Stream(device=self.device)
            s.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(s):
                for _ in range(3):
                    _ = self._run_all_15_steps(self._g_in_embeds, ds, temp, tk, tp)
            torch.cuda.current_stream(self.device).wait_stream(s)
            torch.cuda.synchronize(self.device)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._g_out_tokens = self._run_all_15_steps(self._g_in_embeds, ds, temp, tk, tp)
            self._graph = g
            self._graph_cfg = cfg_key
            print(f">> Qwen3 fused code_predictor 15-step HIP Graph captured (cfg={cfg_key})")

        self._g_in_embeds.copy_(inputs_embeds.to(self.dtype))
        self._graph.replay()
        return _FastCPOutput(sequences=self._g_out_tokens.clone())


def install_qwen3_rocm_accel(tts_model):
    """Enable full ROCm 7.2 optimizations on a loaded Qwen3TTSModel instance."""
    torch.backends.cudnn.enabled = False
    n_norm = _patch_rmsnorm_module(tts_model.model.talker)
    print(f">> Patched {n_norm} Qwen3TTSRMSNorm modules to fused F.rms_norm")
    cp = tts_model.model.talker.code_predictor
    fast_cp = FastCodePredictor(cp)
    fast_cp._orig_generate = cp.generate
    cp.generate = fast_cp.generate
    return fast_cp


class FastTalker:
    """Frame graph for the voice-clone generation path of Qwen3-TTS 12Hz."""

    def __init__(self, talker, cp):
        self.talker = talker
        self.cp = cp
        cfg = talker.config
        self.layers = [
            _FastCPLayer(layer, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim)
            for layer in talker.model.layers
        ]
        self.key = None

    def _frame(self):
        first = self.talker.get_input_embeddings()(self.token)
        rest = self.cp._run_all_15_steps(torch.cat([self.hidden, first], 1), *self.sub_params)
        codes = torch.cat([self.token, rest], 1)
        parts = [first] + [emb(rest[:, i : i + 1]) for i, emb in enumerate(self.cp.embeds)]
        x = torch.cat(parts, dim=1).sum(1, keepdim=True) + self.text
        # All three M-RoPE axes use the same position in audio-only generation.
        cos, sin = self.talker.model.rotary_emb(x, self.positions.expand(3, -1, -1))
        self.mask.index_fill_(-1, self.slot, 0.0)
        for i, layer in enumerate(self.layers):
            x = layer.step(
                x,
                cos[0].unsqueeze(1),
                sin[0].unsqueeze(1),
                self.kv[0, i],
                self.kv[1, i],
                self.slot,
                self.mask,
            )
        hidden = self.talker.model.norm(x)
        logits = self.talker.codec_head(hidden[:, 0]).float()
        self.seen.scatter_(1, self.token, True)
        adjusted = torch.where(logits < 0, logits * self.penalty, logits / self.penalty)
        logits = torch.where(self.seen, adjusted, logits) + self.suppression
        logits[:, self.eos].masked_fill_(self.step < 1, -torch.inf)
        self.token.copy_(self.cp._sample(logits, *self.params))
        self.hidden.copy_(hidden)
        self.slot.add_(1)
        self.positions.add_(1)
        self.step.add_(1)
        return codes, hidden

    def _capture(self, batch, capacity, options):
        cfg = self.talker.config
        device = self.cp.device
        dtype = self.cp.dtype
        self.cp.resize_cache(batch)
        self.kv = torch.zeros(
            2,
            len(self.layers),
            batch,
            cfg.num_key_value_heads,
            capacity,
            cfg.head_dim,
            device=device,
            dtype=dtype,
        )
        self.mask = torch.full((batch, 1, 1, capacity), -torch.inf, device=device, dtype=dtype)
        self.token = torch.zeros(batch, 1, device=device, dtype=torch.long)
        self.positions = torch.zeros_like(self.token)
        self.slot = torch.zeros(1, device=device, dtype=torch.long)
        self.step = torch.zeros((), device=device, dtype=torch.long)
        self.hidden = torch.zeros(batch, 1, cfg.hidden_size, device=device, dtype=dtype)
        self.text = torch.zeros_like(self.hidden)
        self.seen = torch.zeros(batch, cfg.vocab_size, device=device, dtype=torch.bool)
        self.suppression = torch.zeros(cfg.vocab_size, device=device)
        self.suppression[options["suppress_tokens"]] = -torch.inf
        self.eos = options["eos_token_id"]
        self.penalty = options["repetition_penalty"]
        self.params = tuple(options[k] for k in ("do_sample", "temperature", "top_k", "top_p"))
        self.sub_params = tuple(
            options["subtalker_" + k] for k in ("dosample", "temperature", "top_k", "top_p")
        )
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._frame()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.outputs = self._frame()

    @torch.inference_mode()
    def generate(self, inputs_embeds, attention_mask, trailing_text_hidden, tts_pad_embed, **options):
        from types import SimpleNamespace

        batch, prefix, _ = inputs_embeds.shape
        limit = options["max_new_tokens"] - 1
        if limit < 1:
            raise ValueError("Need at least two generation tokens")
        capacity = max(768, prefix + 256)
        key = (batch, capacity, options)
        if self.key != key:
            self.key = None
            self._capture(batch, capacity, options)
            self.key = key
        pre = self.talker(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=True,
            return_dict=True,
            output_hidden_states=True,
        )
        for i, (k, v) in enumerate(pre.past_key_values):
            self.kv[0, i, :, :, :prefix].copy_(k)
            self.kv[1, i, :, :, :prefix].copy_(v)
        self.slot.fill_(prefix)
        self.positions.copy_(attention_mask.sum(-1, keepdim=True))
        self.mask.fill_(-torch.inf)
        self.mask[..., :prefix].masked_fill_(attention_mask[:, None, None, :].bool(), 0.0)
        self.seen.zero_()
        self.step.zero_()
        self.hidden.copy_(pre.past_hidden)
        logits = pre.logits[:, -1].float() + self.suppression
        logits[:, self.eos] = -torch.inf
        self.token.copy_(self.cp._sample(logits, *self.params))
        history = [((pre.past_hidden,), None)]
        done = torch.zeros_like(self.token, dtype=torch.bool)
        del pre
        for i in range(limit):
            if prefix + i == capacity:
                # Only re-capture when a long utterance exceeds the current bucket.
                old_kv, old_mask = self.kv, self.mask
                state = (self.token, self.positions, self.slot, self.step, self.hidden, self.seen)
                self.key = None
                self._capture(batch, capacity * 2, options)
                self.kv[..., :capacity, :].copy_(old_kv)
                self.mask[..., :capacity].copy_(old_mask)
                for dest, src in zip(
                    (self.token, self.positions, self.slot, self.step, self.hidden, self.seen), state
                ):
                    dest.copy_(src)
                del old_kv, old_mask
                capacity *= 2
            text = trailing_text_hidden[:, i : i + 1] if i < trailing_text_hidden.size(1) else tts_pad_embed
            self.text.copy_(text)
            self.graph.replay()
            codes, hidden = self.outputs
            history.append(((hidden.clone(),), codes.clone()))
            done.logical_or_(self.token == self.eos)
            if i % 4 == 3 and done.all().item():
                break
        return SimpleNamespace(hidden_states=history)
