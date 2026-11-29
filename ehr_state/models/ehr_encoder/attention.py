import torch
import torch.nn as nn
import torch.nn.functional as F
from flash_attn import flash_attn_func, flash_attn_varlen_func
from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input


def age_rotary_embedding(times: torch.Tensor, head_dim: int, base: float):
    """PORTER-style RoPE phases from event age in days, not token indices."""
    if head_dim % 2:
        raise ValueError("Age RoPE requires an even attention head dimension")
    frequencies = base ** -torch.linspace(
        0, 2, steps=head_dim // 2, device=times.device, dtype=torch.float32
    )
    phases = times.float().unsqueeze(-1) * frequencies
    return (
        torch.repeat_interleave(phases.sin(), 2, dim=-1).unsqueeze(1),
        torch.repeat_interleave(phases.cos(), 2, dim=-1).unsqueeze(1),
    )


def _apply_rotary(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor):
    x32 = x.float()
    rotated = torch.stack((-x32[..., 1::2], x32[..., ::2]), dim=-1).flatten(-2)
    return (x32 * cos + rotated * sin).to(x.dtype)


class SelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 12,
        num_key_value_heads: int | None = None,
        qkv_bias: bool = False,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_key_value_heads = num_heads if num_key_value_heads is None else num_key_value_heads
        if num_heads % self.num_key_value_heads != 0:
            raise ValueError("num_heads must be divisible by num_key_value_heads")
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.head_dim = dim // num_heads

        if self.num_key_value_heads == self.num_heads:
            self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        else:
            self.q_proj = nn.Linear(dim, num_heads * self.head_dim, bias=qkv_bias)
            self.k_proj = nn.Linear(dim, self.num_key_value_heads * self.head_dim, bias=qkv_bias)
            self.v_proj = nn.Linear(dim, self.num_key_value_heads * self.head_dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.attn_drop_prob = attn_drop

    def _flash_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        sequence_mask: torch.Tensor | None,
        cu_seqlens: torch.Tensor | None,
        packed_max_seqlen: int | None,
    ) -> torch.Tensor:
        dropout_p = self.attn_drop_prob if self.training else 0.0
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        if cu_seqlens is not None:
            packed_output = flash_attn_varlen_func(
                query.flatten(0, 1),
                key.flatten(0, 1),
                value.flatten(0, 1),
                cu_seqlens,
                cu_seqlens,
                packed_max_seqlen,
                packed_max_seqlen,
                dropout_p=dropout_p,
                causal=True,
            )
            return packed_output.unsqueeze(0)
        if sequence_mask is None or bool(sequence_mask.all()):
            return flash_attn_func(query, key, value, dropout_p=dropout_p, causal=True)

        batch_size, sequence_length = sequence_mask.shape
        query, indices, cumulative_lengths, max_length, _ = unpad_input(query, sequence_mask)
        key = index_first_axis(key.flatten(0, 1), indices)
        value = index_first_axis(value.flatten(0, 1), indices)
        packed_output = flash_attn_varlen_func(
            query,
            key,
            value,
            cumulative_lengths,
            cumulative_lengths,
            max_length,
            max_length,
            dropout_p=dropout_p,
            causal=True,
        )
        return pad_input(packed_output, indices, batch_size, sequence_length)

    def forward(
        self,
        hidden_states: torch.Tensor,
        sequence_mask: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        packed_max_seqlen: int | None = None,
        rotary_sin: torch.Tensor | None = None,
        rotary_cos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply causal batch-first self-attention.

        ``hidden_states`` has shape ``[batch, sequence, hidden]``. ``sequence_mask``
        has shape ``[batch, sequence]`` with ``True`` for real EHR events. The output
        has the same shape and dtype as ``hidden_states``.
        """
        batch_size, seq_len, hidden_dim = hidden_states.shape

        if self.num_key_value_heads == self.num_heads:
            qkv = (
                self.qkv(hidden_states)
                .contiguous()
                .reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
                .permute(2, 0, 3, 1, 4)
            )
            q, k, v = qkv[0], qkv[1], qkv[2]
        else:
            q = (
                self.q_proj(hidden_states)
                .contiguous()
                .view(batch_size, seq_len, self.num_heads, self.head_dim)
                .transpose(1, 2)
            )
            k = (
                self.k_proj(hidden_states)
                .contiguous()
                .view(batch_size, seq_len, self.num_key_value_heads, self.head_dim)
                .transpose(1, 2)
            )
            v = (
                self.v_proj(hidden_states)
                .contiguous()
                .view(batch_size, seq_len, self.num_key_value_heads, self.head_dim)
                .transpose(1, 2)
            )

        if rotary_sin is not None:
            q = _apply_rotary(q, rotary_sin, rotary_cos)
            k = _apply_rotary(k, rotary_sin, rotary_cos)

        if q.is_cuda:
            if q.dtype != torch.bfloat16:
                raise RuntimeError("CUDA attention requires BF16 autocast; refusing to fall back")
            if sequence_mask is not None and sequence_mask.dim() != 2:
                raise RuntimeError(
                    "CUDA attention requires a 2D sequence mask; refusing to fall back"
                )
            attended = self._flash_attention(
                q,
                k,
                v,
                sequence_mask,
                cu_seqlens,
                packed_max_seqlen,
            )
        else:
            attn_mask = None
            if cu_seqlens is not None:
                lengths = cu_seqlens[1:] - cu_seqlens[:-1]
                sequence_ids = torch.repeat_interleave(
                    torch.arange(len(lengths), device=hidden_states.device), lengths.long()
                )
                attn_mask = sequence_ids[:, None].eq(sequence_ids[None, :]).tril()[None, None]
            elif sequence_mask is not None:
                if sequence_mask.dim() == 2:
                    attn_mask = sequence_mask.contiguous().view(batch_size, 1, 1, seq_len)
                elif sequence_mask.dim() == 3:
                    attn_mask = sequence_mask.contiguous().view(batch_size, 1, seq_len, seq_len)
                else:
                    attn_mask = sequence_mask
                attn_mask = attn_mask.bool()

            is_causal = True
            if attn_mask is not None:
                causal_mask = torch.ones(
                    seq_len, seq_len, dtype=torch.bool, device=hidden_states.device
                ).tril_()
                attn_mask = attn_mask & causal_mask
                is_causal = False

            attended = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                dropout_p=self.attn_drop_prob if self.training else 0.0,
                is_causal=is_causal,
                enable_gqa=self.num_key_value_heads != self.num_heads,
            ).transpose(1, 2)

        attended = attended.reshape(batch_size, seq_len, hidden_dim)
        return self.proj_drop(self.proj(attended))


class FeedForward(nn.Module):
    def __init__(
        self, dim: int, hidden_dim: int, dropout: float = 0.0, ffn_alignment: int = 1
    ) -> None:
        super().__init__()
        if (
            isinstance(ffn_alignment, bool)
            or not isinstance(ffn_alignment, int)
            or ffn_alignment < 1
        ):
            raise ValueError("ffn_alignment must be a positive integer")
        self.ffn_alignment = ffn_alignment
        # SwiGLU needs double the hidden dimension for the chunking
        inner_dim = int(hidden_dim * 2 / 3)
        self.w12 = nn.Linear(dim, inner_dim * 2, bias=False)
        self.dropout1 = nn.Dropout(dropout)
        self.w3 = nn.Linear(inner_dim, dim, bias=False)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        width = self.w3.in_features
        padding = (-width) % self.ffn_alignment
        if padding:
            # Pad values and gates separately so their SwiGLU pairing stays intact.
            # These are transient differentiable tensors, never checkpoint parameters.
            weights = torch.cat(
                [
                    F.pad(self.w12.weight[:width], (0, 0, 0, padding)),
                    F.pad(self.w12.weight[width:], (0, 0, 0, padding)),
                ]
            )
            values, gates = F.linear(hidden_states, weights).chunk(2, dim=-1)
            hidden_states = F.silu(gates) * values
            if self.training and self.dropout1.p:
                # Preserve the original dropout mask shape and RNG consumption.
                hidden_states = F.pad(
                    self.dropout1(hidden_states[..., :width].contiguous()), (0, padding)
                )
            else:
                hidden_states = self.dropout1(hidden_states)
            hidden_states = F.linear(hidden_states, F.pad(self.w3.weight, (0, padding)))
            return self.dropout2(hidden_states)
        values, gates = self.w12(hidden_states).chunk(2, dim=-1)
        hidden_states = F.silu(gates) * values
        hidden_states = self.dropout1(hidden_states)
        hidden_states = self.w3(hidden_states)
        return self.dropout2(hidden_states)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_dim: int,
        dropout: float = 0.0,
        kv_heads: int | None = None,
        ffn_alignment: int = 1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(dim, eps=1e-8)
        self.attn = SelfAttention(
            dim,
            num_heads=heads,
            num_key_value_heads=kv_heads,
            attn_drop=dropout,
            proj_drop=dropout,
        )
        self.norm2 = nn.RMSNorm(dim, eps=1e-8)
        self.ffn = FeedForward(dim, mlp_dim, dropout, ffn_alignment=ffn_alignment)

    def forward(
        self,
        hidden_states: torch.Tensor,
        sequence_mask: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        packed_max_seqlen: int | None = None,
        rotary_sin: torch.Tensor | None = None,
        rotary_cos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states.to(self.norm1.weight.dtype)),
            sequence_mask,
            cu_seqlens,
            packed_max_seqlen,
            rotary_sin,
            rotary_cos,
        )
        return hidden_states + self.ffn(self.norm2(hidden_states.to(self.norm2.weight.dtype)))
