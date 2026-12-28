"""Packed grouped-query attention with a learned bias per lag and a zero-value sink."""

import torch
import torch.nn.functional as F


def _relative_rows(bias, columns):
    # Reverse lags into key order. Each query advances the zero-lag column by one.
    # A row of K+1 read with stride K provides this shift without a TPU gather/scatter.
    # The upper triangle may wrap into the next row and is masked before softmax.
    rows = bias.size(1)
    width = min(bias.size(-1), columns)
    padded = F.pad(bias[..., :width].flip(-1), (columns - width, 1))
    return padded.flatten(1)[:, rows - 1 : rows - 1 + rows * columns].view(-1, rows, columns)


def relative_attention(q, k, v, r, projection, sink, positions, *, window, block_size=128):
    """Compute a strip of queries at a time, skipping out-of-window keys on local layers.

    Inputs are token-major. Relative logits and the per-token sink are additive after
    scaling QK. Only real keys contribute to the value product.
    """
    tokens, heads, dim = q.shape
    kv_heads = k.size(1)
    indices = torch.arange(tokens, device=q.device)
    starts = indices - positions
    outputs = []
    for start in range(0, tokens, block_size):
        end = min(start + block_size, tokens)
        left = max(0, start - window + 1) if window is not None else 0
        queries, keys = slice(start, end), slice(left, end)
        distance = indices[queries, None] - indices[keys]
        keep = (starts[queries, None] == starts[keys]) & (distance >= 0)
        if window is not None:
            keep = keep & (distance < window)

        query = q[queries].reshape(end - start, kv_heads, heads // kv_heads, dim)
        scores = torch.einsum("thgd,shd->hgts", query.float(), k[keys].float()).flatten(0, 1)
        bias = r[queries] @ projection[:, : end - left]
        scores = scores * dim**-0.5 + _relative_rows(bias.transpose(0, 1), end - left).float()
        logits = torch.cat((scores.masked_fill(~keep, -torch.inf), sink[queries].T.float().unsqueeze(-1)), -1)
        probs = logits.softmax(-1)[..., :-1].unflatten(0, (kv_heads, -1))
        outputs.append(torch.einsum("hgts,shd->thgd", probs, v[keys].float()).reshape(end - start, -1))
    return torch.cat(outputs).to(q.dtype)
