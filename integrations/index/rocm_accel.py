"""Fast ROCm/SDPA + HIP Graph (CUDAGraph) autoregressive GPT2 engine for IndexTTS 2.5.

Replaces the CUDA-only ``flash_attn`` path in ``indextts.accel`` with native PyTorch
``F.scaled_dot_product_attention`` (AOTriton on RDNA 4 / gfx1201), a contiguous static
KV cache, single-launch HIP Graph decode, and full sampling fidelity
(``repetition_penalty``, ``temperature``, ``top_k``, ``top_p``, ``do_sample``).
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class _FastGPT2Layer(nn.Module):
    """Single GPT-2 decoder layer with static contiguous KV cache and SDPA."""

    def __init__(self, src_block, layer_idx: int, num_heads: int, head_dim: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.hidden_size = num_heads * head_dim
        self.scale = head_dim**-0.5

        # Share weight tensors directly with the source GPT2Block (zero extra VRAM)
        self.ln_1 = src_block.ln_1
        self.ln_2 = src_block.ln_2
        self.c_attn = src_block.attn.c_attn
        self.c_proj = src_block.attn.c_proj
        self.mlp = src_block.mlp
        self.decode_attention = None

        # Attached by engine
        self.k_cache: Optional[torch.Tensor] = None  # [1, H, S, D]
        self.v_cache: Optional[torch.Tensor] = None  # [1, H, S, D]

    def prefill(self, x: torch.Tensor, row: int) -> torch.Tensor:
        """x: [1, T, C] -> [1, T, C], populates cache positions [0:T]."""
        T = x.size(1)
        h = self.ln_1(x)
        qkv = self.c_attn(h)
        q, k, v = qkv.split(self.hidden_size, dim=-1)
        q = q.reshape(-1, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(-1, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(-1, T, self.num_heads, self.head_dim).transpose(1, 2)

        self.k_cache[row : row + 1, :, :T, :].copy_(k)
        self.v_cache[row : row + 1, :, :T, :].copy_(v)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scale)
        attn_out = attn_out.transpose(1, 2).contiguous().reshape(-1, T, self.hidden_size)
        x = x + self.c_proj(attn_out)
        x = x + self.mlp(self.ln_2(x))
        return x

    def decode_step(
        self,
        x: torch.Tensor,
        cache_pos: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Static-shape single-token decode step (HIP Graph capturable).

        The cache slot is shared across rows. Each row's additive mask excludes
        its padding and all slots following the current token.
        """
        h = self.ln_1(x)
        qkv = self.c_attn(h)
        q, k, v = qkv.split(self.hidden_size, dim=-1)
        q = q.reshape(-1, 1, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(-1, 1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(-1, 1, self.num_heads, self.head_dim).transpose(1, 2)

        self.k_cache.index_copy_(2, cache_pos, k)
        self.v_cache.index_copy_(2, cache_pos, v)

        if self.decode_attention is not None:
            attn_out = self.decode_attention(q, self.k_cache, self.v_cache, attn_mask)
        else:
            scores = torch.matmul(q, self.k_cache.transpose(-1, -2)) * self.scale + attn_mask
            probs = F.softmax(scores, dim=-1)
            attn_out = torch.matmul(probs, self.v_cache)
            attn_out = attn_out.transpose(1, 2).contiguous().reshape(-1, 1, self.hidden_size)
        x = x + self.c_proj(attn_out)
        x = x + self.mlp(self.ln_2(x))
        return x


class ROCmSDPAAccelEngine:
    """HIP-Graph accelerated batched GPT-2 decoder for IndexTTS 2.5."""

    def __init__(
        self,
        gpt_model,
        final_norm: nn.Module,
        mel_head: nn.Module,
        mel_embedding: nn.Module,
        mel_pos_embedding: nn.Module,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        max_seq_len: int = 2560,
        use_cuda_graph: bool = True,
    ):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.hidden_size = num_heads * head_dim
        self.max_seq_len = max_seq_len
        self.use_cuda_graph = use_cuda_graph and torch.cuda.is_available()

        self.ln_f = gpt_model.ln_f
        self.final_norm = final_norm
        self.mel_head = mel_head
        self.mel_embedding = mel_embedding
        self.mel_pos_embedding = mel_pos_embedding

        param = next(gpt_model.parameters())
        self.device = param.device
        self.dtype = param.dtype

        self.layers = nn.ModuleList(
            [_FastGPT2Layer(gpt_model.h[i], i, num_heads, head_dim) for i in range(num_layers)]
        )

        self.graph_key = None

    def _decode_body(self):
        self.mask.index_fill_(-1, self.slot, 0.0)
        x = self.mel_embedding(self.token) + self.mel_pos_embedding.emb(self.position)
        x = x.unsqueeze(1).to(self.dtype)
        for layer in self.layers:
            x = layer.decode_step(x, self.slot, self.mask)
        logits = self.mel_head(self.final_norm(self.ln_f(x)))[:, 0]
        self.seen.scatter_(1, self.token[:, None], True)
        self.token.copy_(self._sample_token(logits, *self.params, self.seen).flatten())
        self.slot.add_(1)
        self.position.add_(1)

    def _ensure_graph_captured(self, batch, capacity, params):
        key = (batch, capacity, params)
        if self.graph_key == key:
            return
        self.graph_key = None
        self.graph = None
        self.params = params
        self.kv_cache = torch.zeros(
            2,
            self.num_layers,
            batch,
            self.num_heads,
            capacity,
            self.head_dim,
            dtype=self.dtype,
            device=self.device,
        )
        for i, layer in enumerate(self.layers):
            layer.k_cache, layer.v_cache = self.kv_cache[:, i].unbind()
        self.mask = torch.full((batch, 1, 1, capacity), -torch.inf, device=self.device, dtype=self.dtype)
        self.token = torch.zeros(batch, device=self.device, dtype=torch.long)
        self.position = torch.zeros(1, device=self.device, dtype=torch.long)
        self.slot = torch.zeros_like(self.position)
        self.seen = torch.zeros(batch, self.mel_head.out_features, device=self.device, dtype=torch.bool)
        if self.use_cuda_graph:
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._decode_body()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph):
                    self._decode_body()
                self.graph = graph
            except RuntimeError as exc:
                print(f"HIP graph unavailable, using eager decode: {exc}")
        self.graph_key = key

    @staticmethod
    def _sample_token(
        batch_logits: torch.Tensor,
        do_sample: bool,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
        seen_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        logits = batch_logits.float()

        if repetition_penalty != 1.0 and seen_mask is not None:
            seen_logits = torch.where(seen_mask, logits, torch.zeros_like(logits))
            penalized = torch.where(
                seen_logits < 0,
                seen_logits * repetition_penalty,
                seen_logits / repetition_penalty,
            )
            logits = torch.where(seen_mask, penalized, logits)

        if not do_sample or temperature <= 0.0:
            return torch.argmax(logits, dim=-1, keepdim=True)

        if temperature != 1.0:
            logits = logits / temperature

        if top_k is not None and 0 < top_k < logits.size(-1):
            top_vals, _ = torch.topk(logits, top_k)
            kth = top_vals[:, -1:]
            logits = logits.masked_fill(logits < kth, float("-inf"))

        if top_p is not None and 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            probs = F.softmax(sorted_logits, dim=-1)
            cum_probs = torch.cumsum(probs, dim=-1)
            remove = cum_probs > top_p
            remove[:, 1:] = remove[:, :-1].clone()
            remove[:, 0] = False
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            noise = torch.empty_like(sorted_logits).exponential_().clamp_min_(1e-10).log_()
            choice = (sorted_logits - noise).argmax(-1, keepdim=True)
            return sorted_indices.gather(1, choice)

        noise = torch.empty_like(logits).exponential_().clamp_min_(1e-10).log_()
        return (logits - noise).argmax(-1, keepdim=True)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        do_sample: bool = True,
        stop_tokens: Optional[List[int]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        tts_embeddings: Optional[torch.Tensor] = None,
        tts_mel_embedding: Optional[nn.Module] = None,
        tts_text_pos_embedding: Optional[nn.Module] = None,
    ) -> torch.Tensor:
        if tts_embeddings is None:
            raise ValueError("Missing TTS embeddings")
        batch, prefix = input_ids.shape
        if prefix + max_new_tokens > self.max_seq_len or max_new_tokens < 1:
            raise ValueError("Invalid generation length for GPT cache")
        capacity = min(self.max_seq_len, max(640, prefix + 128))
        params = (do_sample, temperature, top_k, top_p, repetition_penalty)
        self._ensure_graph_captured(batch, capacity, params)
        self.slot.fill_(prefix)
        self.position.fill_(2)
        self.mask.fill_(-torch.inf)
        self.seen.zero_()
        self.seen.scatter_(1, input_ids[:, -1:].long(), True)
        pos0 = torch.zeros_like(self.position)
        start = self.mel_embedding(input_ids[:, -1]) + self.mel_pos_embedding.emb(pos0)
        emb = torch.cat([tts_embeddings, start[:, None]], 1).to(self.dtype)
        # Keep each original item's own prefix (including Index's final text pad).
        # Additional left pads are excluded from both prefill and decode.
        offsets = [0] * batch
        if attention_mask is not None and batch > 1:
            offsets = ((attention_mask == 0).sum(1) - 1).clamp_min(0).tolist()
        last = []
        for row, offset in enumerate(offsets):
            x = emb[row : row + 1, offset:]
            for layer in self.layers:
                x = layer.prefill(x, row)
            self.mask[row, :, :, : x.size(1)] = 0.0
            last.append(x[:, -1])
        logits = self.mel_head(self.final_norm(self.ln_f(torch.cat(last))))
        self.token.copy_(self._sample_token(logits, *params, self.seen).flatten())
        result = torch.empty(batch, max_new_tokens, dtype=torch.long, device=self.device)
        stops = torch.tensor(stop_tokens or [], device=self.device, dtype=torch.long)
        done = torch.zeros(batch, dtype=torch.bool, device=self.device)
        for i in range(max_new_tokens):
            result[:, i].copy_(self.token)
            if stops.numel():
                done.logical_or_((self.token[:, None] == stops).any(1))
                if i % 8 == 7 and done.all().item():
                    break
            if i + 1 == max_new_tokens:
                break
            if prefix + i == capacity:
                old_kv, old_mask = self.kv_cache, self.mask
                state = self.token, self.position, self.slot, self.seen
                new_size = min(self.max_seq_len, capacity * 2)
                self._ensure_graph_captured(batch, new_size, params)
                self.kv_cache[..., :capacity, :].copy_(old_kv)
                self.mask[..., :capacity].copy_(old_mask)
                for dest, src in zip((self.token, self.position, self.slot, self.seen), state):
                    dest.copy_(src)
                del old_kv, old_mask
                capacity = new_size
            if self.graph is None:
                self._decode_body()
            else:
                self.graph.replay()
        result = result[:, : i + 1]
        if stops.numel():
            hits = (result[..., None] == stops).any(-1)
            after = hits.cumsum(1) - hits.long() > 0
            result.masked_fill_(after, stops[0])
            result = result[:, : int((~after).sum(1).max())]
        return torch.cat([input_ids, result], dim=1)
