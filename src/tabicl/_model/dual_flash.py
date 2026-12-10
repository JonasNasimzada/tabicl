"""Dual attention expressed using unmodified Dao-AILab FlashAttention calls."""

import torch
from torch.nn import functional as F


def _normalized_deviations(x):
    # Center before forming cross moments. This gives exactly zero covariance
    # for constant features. Scaling bounds the products sent to an FP16 kernel.
    # These are changes of origin and units, so their gradients are unnecessary.
    center = x.detach().mean(dim=1, keepdim=True)
    deviations = x - center
    magnitude = deviations.detach().abs().amax(dim=(1, 3), keepdim=True)
    magnitude = torch.where(magnitude > 0, magnitude, 1.0)
    return deviations / magnitude, center, magnitude


def _dual_moments(q, k, v, scale, flash):
    """Apply one ordinary attention distribution to per-key moment features."""
    q0, q1 = q.transpose(1, 2).chunk(2, dim=-1)
    k0, k1 = k.transpose(1, 2).chunk(2, dim=-1)
    v0, v1 = v.transpose(1, 2).chunk(2, dim=-1)
    batch, queries, heads, dim = q0.shape
    keys = k0.size(1)
    work_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32

    # Pack several value vectors into a single head where possible. Zero padded
    # Q/K and the caller's explicit scale preserve the original attention scores.
    vectors_per_head = min(4, max(1, 64 // dim))
    packed_width = vectors_per_head * dim
    kernel_width = (packed_width + 7) // 8 * 8
    query = F.pad(q0, (0, kernel_width - dim)) if kernel_width != dim else q0
    key = F.pad(k0, (0, kernel_width - dim)) if kernel_width != dim else k0
    score_heads = {1: (query, key)}

    def attend(features):
        # features: [B,K,H,count,D]. Independent copies of each score head
        # share Q/K and carry different per-key features in V.
        count = features.size(-2)
        groups = (count + vectors_per_head - 1) // vectors_per_head
        values = features.to(q.dtype)
        if count != groups * vectors_per_head:
            values = F.pad(values, (0, 0, 0, groups * vectors_per_head - count))
        values = values.reshape(batch, keys, heads * groups, packed_width)
        if kernel_width != packed_width:
            values = F.pad(values, (0, kernel_width - packed_width))
        if groups not in score_heads:
            score_heads[groups] = (query.repeat_interleave(groups, dim=2),
                                   key.repeat_interleave(groups, dim=2))
        result = flash(*score_heads[groups], values.contiguous(), softmax_scale=scale)
        # FA3 returns out. FA4 releases may return (out, lse).
        output = result[0] if isinstance(result, tuple) else result
        output = output[..., :packed_width].reshape(batch, queries, heads, groups * vectors_per_head, dim)
        return output[:, :, :, :count].to(work_dtype)

    key0, _, scale0 = _normalized_deviations(k0.to(work_dtype))
    key1, _, scale1 = _normalized_deviations(k1.to(work_dtype))
    value, origin, value_scale = _normalized_deviations(v0.to(work_dtype))
    mean_v, tangent, mean_k0, mean_k1 = attend(
        torch.stack((value, v1.to(work_dtype), key0, key1), dim=-2)
    ).unbind(-2)
    primal = origin + value_scale * mean_v

    # dO = E[V1] + scale * (Q1 Cov(K0,V0) + Q0 Cov(K1,V0)).
    # Batch eight coordinates at a time to bound each call's workspace.
    for key_features, mean_key, direction, key_scale in (
        (key0, mean_k0, q1, scale0), (key1, mean_k1, q0, scale1),
    ):
        correction = torch.zeros_like(tangent)
        for start in range(0, dim, 8):
            part = slice(start, min(start + 8, dim))
            cross = key_features[..., part, None] * value.unsqueeze(-2)
            covariance = attend(cross) - mean_key[..., part, None] * mean_v.unsqueeze(-2)
            correction = correction + (direction[..., part, None].to(work_dtype) * covariance).sum(-2)
        tangent = tangent + correction * (scale * key_scale * value_scale)
    return torch.cat((primal, tangent), dim=-1).to(q.dtype).transpose(1, 2)


def dual_flash_attention(q, k, v, *, scale, version):
    """Attend to packed [B,H,L,2D] heads with the selected installed package."""
    if version not in (3, 4):
        raise ValueError("Dual FlashAttention requires version 3 or 4")
    if not q.is_cuda or q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"dual_fa{version} requires CUDA FP16/BF16 inputs (enable AMP for training)")
    if any(x.device != q.device or x.dtype != q.dtype for x in (k, v)):
        raise ValueError("Dual FlashAttention requires matching Q/K/V devices and dtypes")
    if (q.ndim != 4 or k.ndim != 4 or k.shape != v.shape or q.shape[:2] != k.shape[:2]
            or q.size(-1) != k.size(-1) or not q.size(-1) or q.size(-1) % 2):
        raise ValueError("Dual FlashAttention expects packed [batch, heads, length, 2 * dim] Q/K/V")
    if not q.numel() or not k.numel():
        return torch.zeros_like(q) + (q[..., :0].sum() + k[..., :0].sum() + v[..., :0].sum())
    try:
        if version == 3:
            try:
                from flash_attn_3.flash_attn_interface import flash_attn_func
            except ModuleNotFoundError as error:
                if error.name != "flash_attn_3":
                    raise
                from flash_attn_interface import flash_attn_func
        else:
            from flash_attn.cute import flash_attn_func
    except ModuleNotFoundError as error:
        if error.name not in {"flash_attn_interface", "flash_attn", "flash_attn.cute"}:
            raise
        raise ImportError(
            f"dual_fa{version} requires the upstream Dao-AILab FlashAttention-{version} package"
        ) from error
    return _dual_moments(q, k, v, scale, flash_attn_func)
