"""Small symmetric 8x8 eigensystems for AFKV. Each GPU lane keeps one system in registers."""
from functools import lru_cache
import logging

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(x, y, c, s):
    left = ()
    right = ()
    for j in tl.static_range(8):
        left += (c * x[j] - s * y[j],)
        right += (s * x[j] + c * y[j],)
    return left, right


@triton.jit
def _pair(a, u, p: tl.constexpr, q: tl.constexpr, BS: tl.constexpr):
    off = a[p][q]
    diff = (a[q][q] - a[p][p]) * 0.5
    denom = tl.abs(diff) + tl.sqrt(diff * diff + off * off)
    t = tl.where(denom > 0.0, tl.where(diff < 0.0, -off, off) / denom, 0.0)
    c = tl.rsqrt(1.0 + t * t)
    s = t * c
    up, uq = _rotate(u[p], u[q], c, s)
    ap, aq = _rotate(a[p], a[q], c, s)
    new_a = ()
    new_u = ()
    for i in tl.static_range(8):
        if i == p:
            new_u += (up,)
        elif i == q:
            new_u += (uq,)
        else:
            new_u += (u[i],)
        next_row = ()
        for j in tl.static_range(8):
            if i == p and j == p:
                next_row += (a[p][p] - t * off,)
            elif i == q and j == q:
                next_row += (a[q][q] + t * off,)
            elif (i == p and j == q) or (i == q and j == p):
                next_row += (tl.full((BS,), 0., tl.float32),)
            elif i == p:
                next_row += (ap[j],)
            elif i == q:
                next_row += (aq[j],)
            elif j == p:
                next_row += (ap[i],)
            elif j == q:
                next_row += (aq[i],)
            else:
                next_row += (a[i][j],)
        new_a += (next_row,)
    return new_a, new_u


@triton.jit
def _solve(g, v, size, BS: tl.constexpr, SWEEPS: tl.constexpr):
    n = tl.program_id(0) * BS + tl.arange(0, BS)
    valid = n < size
    a = ()
    u = ()
    for i in tl.static_range(8):
        row = ()
        col = ()
        for j in tl.static_range(8):
            row += (tl.load(g + n * 64 + i * 8 + j, valid, other=0.).to(tl.float32),)
            col += (tl.full((BS,), 1.0 if i == j else 0.0, tl.float32),)
        a += (row,)
        u += (col,)
    for sweep in range(SWEEPS):
        # XOR pairs cover all 28 distinct pairs in seven disjoint rounds.
        for step in tl.static_range(1, 8):
            for p in tl.static_range(8):
                if p < (p ^ step):
                    a, u = _pair(a, u, p, p ^ step, BS)
    # Ascending eigenvalues, break ties by original column.
    for i in tl.static_range(8):
        rank = tl.zeros((BS,), tl.int32)
        for j in tl.static_range(8):
            if j < i:
                rank += (a[j][j] <= a[i][i]).to(tl.int32)
            if j > i:
                rank += (a[j][j] < a[i][i]).to(tl.int32)
        for r in tl.static_range(8):
            tl.store(v + n * 64 + r * 8 + rank, u[i][r], valid)


def _basis(gram):
    out = torch.empty_like(gram)
    n = gram.shape[0]
    _solve[(triton.cdiv(n, 32),)](gram, out, n, 32, 7, num_warps=1)
    return out


@lru_cache(maxsize=None)
def verified(device, aligned):
    # Verify the eigenvector order as well as orthogonality. Cache no tensors.
    rng = torch.Generator(device=device).manual_seed(42)
    # Match the real launch's size alignment to avoid compiling two variants on first use.
    r = torch.randn((32 if aligned else 33, 8, 128), device=device, dtype=torch.float32, generator=rng)
    r[0].zero_()
    r[1, 1:] = r[1, :1].clone()
    gram = r @ r.mT
    u = _basis(gram)
    vals = torch.linalg.eigvalsh(gram)
    err = ((u * vals[:, None, :]) @ u.mT - gram).norm(dim=(1, 2)) / gram.norm(dim=(1, 2)).clamp_min(1e-7)
    orth = (u @ u.mT - torch.eye(8, device=device)).abs().max()
    ok = bool((err.max() < 1e-5) & (orth < 1e-5))
    if not ok:
        logging.getLogger("ComfyUI-AFKV").warning("AFKV 1024: Jacobi validation failed. Using torch.linalg.eigh.")
    return ok


def basis(gram):
    if gram.ndim != 3 or gram.shape[1:] != (8, 8) or gram.dtype != torch.float32 or not gram.is_contiguous():
        raise ValueError("Expected contiguous FP32 Gram matrices [N, 8, 8]")
    return _basis(gram) if verified(gram.device, gram.shape[0] % 16 == 0) else torch.linalg.eigh(gram)[1]
