import torch
from torch import nn
import triton
import triton.language as tl

from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
from nanovllm.utils.context import get_context


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1: return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.layer_id = 0
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        block_table = None
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if context.block_tables is not None:
            block_table = context.block_tables[layer_id]
        if context.is_prefill:
            if block_table is not None:    # prefix cache
                k, v = k_cache, v_cache
            o = flash_attn_varlen_func(q, k, v,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=block_table)
        else:    # decode
            o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                        cache_seqlens=context.context_lens, block_table=block_table, 
                                        softmax_scale=self.scale, causal=True)
        return o


def store_kvcache_torch(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor | None):
    if slot_mapping is None or slot_mapping.numel() == 0:
        return
    slot_mapping = slot_mapping.long()
    valid_mask = slot_mapping >= 0
    if not torch.all(valid_mask):
        key = key[valid_mask]
        value = value[valid_mask]
        slot_mapping = slot_mapping[valid_mask]
        if slot_mapping.numel() == 0:
            return
    assert key.size(0) == slot_mapping.numel()
    flat_k_cache = k_cache.view(-1, k_cache.size(2), k_cache.size(3))
    flat_v_cache = v_cache.view(-1, v_cache.size(2), v_cache.size(3))
    flat_k_cache[slot_mapping] = key
    flat_v_cache[slot_mapping] = value


class TorchAttention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.layer_id = 0
        self.k_cache = self.v_cache = torch.tensor([])

    def _repeat_kv(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.size(1) == self.num_heads:
            return tensor
        assert self.num_heads % tensor.size(1) == 0
        repeat_factor = self.num_heads // tensor.size(1)
        return tensor.repeat_interleave(repeat_factor, dim=1)

    def _gather_from_cache(self, cache: torch.Tensor, block_ids: torch.Tensor, total_length: int) -> torch.Tensor:
        if total_length == 0:
            return cache.view(-1, cache.size(2), cache.size(3))[:0]
        block_size = cache.size(1)
        flat_cache = cache.view(-1, cache.size(2), cache.size(3))
        slices = []
        remaining = total_length
        for block_id in block_ids.tolist():
            if remaining <= 0 or block_id < 0:
                break
            start = block_id * block_size
            length = min(block_size, remaining)
            slices.append(flat_cache[start:start + length])
            remaining -= length
        if not slices:
            return flat_cache[:0]
        return torch.cat(slices, dim=0)

    def _causal_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        if q.numel() == 0 or k.numel() == 0:
            return torch.zeros((q.size(0), self.num_heads, self.head_dim), device=q.device, dtype=q.dtype)
        k = self._repeat_kv(k)
        v = self._repeat_kv(v)
        scores = torch.einsum("qhd,khd->qhk", q, k) * self.scale
        k_len = k.size(0)
        q_len = q.size(0)
        offset = max(k_len - q_len, 0)
        key_pos = torch.arange(k_len, device=q.device)
        query_pos = torch.arange(offset, offset + q_len, device=q.device)
        causal_mask = key_pos.unsqueeze(0) <= query_pos.unsqueeze(1)
        scores = scores.masked_fill(~causal_mask.unsqueeze(1), torch.finfo(scores.dtype).min)
        attn = torch.softmax(scores, dim=-1)
        return torch.einsum("qhk,khd->qhd", attn, v)

    def _prefill(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, context, layer_id: int):
        outputs = []
        cu_q, cu_k = context.cu_seqlens_q, context.cu_seqlens_k
        if context.block_tables is None:
            for i in range(cu_q.numel() - 1):
                qs, qe = int(cu_q[i].item()), int(cu_q[i + 1].item())
                ks, ke = int(cu_k[i].item()), int(cu_k[i + 1].item())
                if qe == qs:
                    continue
                outputs.append(self._causal_attention(q[qs:qe], k[ks:ke], v[ks:ke]))
        else:
            block_tables = context.block_tables[layer_id]
            for i in range(block_tables.size(0)):
                qs, qe = int(cu_q[i].item()), int(cu_q[i + 1].item())
                if qe == qs:
                    continue
                k_len = int((cu_k[i + 1] - cu_k[i]).item())
                gathered_k = self._gather_from_cache(self.k_cache, block_tables[i], k_len)
                gathered_v = self._gather_from_cache(self.v_cache, block_tables[i], k_len)
                outputs.append(self._causal_attention(q[qs:qe], gathered_k, gathered_v))
        if not outputs:
            return q.new_zeros((0, self.num_heads, self.head_dim))
        return torch.cat(outputs, dim=0)

    def _decode(self, q: torch.Tensor, context, layer_id: int):
        outputs = []
        block_tables = context.block_tables[layer_id] if context.block_tables is not None else None
        for i in range(q.size(0)):
            total_len = int(context.context_lens[i].item()) if context.context_lens is not None else 0
            gathered_k = self._gather_from_cache(self.k_cache, block_tables[i], total_len) if block_tables is not None else self.k_cache[:0]
            gathered_v = self._gather_from_cache(self.v_cache, block_tables[i], total_len) if block_tables is not None else self.v_cache[:0]
            outputs.append(self._causal_attention(q[i:i + 1], gathered_k, gathered_v).squeeze(0))
        return torch.stack(outputs, dim=0) if outputs else q.new_zeros((0, self.num_heads, self.head_dim))

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if context.is_prefill:
            return self._prefill(q, k, v, context, layer_id)
        return self._decode(q, context, layer_id)
