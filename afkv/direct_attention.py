"""Online attention over the AFKV Pro bitstream. Qwen 64x64 interleaved RoPE."""
import torch
import triton
import triton.language as tl
from .codec_triton import _unpack_w64, _unpack_u8, _fwht64_vec, decode_rank8_into_blhd_triton
from .codec_pytorch import get_device_consts
from .specs import TIER_LAYOUTS


@triton.jit
def _neighbors(C, U, UB, W, WB, S, LUT, PE, h, group,
               NB: tl.constexpr, LAYOUT: tl.constexpr):
    # Each group contains NB complete 3x3 cells. The final group may be partial.
    cell = group * NB + tl.arange(0, NB)
    safe = tl.minimum(cell, 440)
    block = h * 441 + safe
    center = (safe // 21 * 3 + 1) * 64 + safe % 21 * 3 + 1
    r = tl.arange(0, 8)
    d = tl.arange(0, 128)
    acc = tl.full((NB, 8, 128), 0., tl.float32)
    for i in tl.static_range(8):
        u = _unpack_u8(U, UB, S, block[:, None], r[None, :], LAYOUT[0], LAYOUT[1],
                        LAYOUT[2][i], LAYOUT[3][i], LAYOUT[4][i])
        w = _unpack_w64(W, WB, S, LUT, block[:, None], d[None, :], LAYOUT[5], LAYOUT[1],
                         LAYOUT[6][i], LAYOUT[7][i], LAYOUT[8][i])
        acc += u[:, :, None] * w[:, None, :]
    # Rotate each center back, add the residual, and rotate at the neighbor's position.
    k = tl.arange(0, 64)
    c = tl.load(C + block[:, None]*128 + d[None, :]).to(tl.float32)
    c0, c1 = tl.split(tl.reshape(c, (NB, 64, 2)))
    pc = PE + center[:, None]*256 + k[None, :]*4
    a0 = tl.load(pc)*c0 + tl.load(pc+2)*c1
    a1 = tl.load(pc+1)*c0 + tl.load(pc+3)*c1
    y = acc + tl.interleave(a0, a1)[:, None, :]
    y0, y1 = tl.split(tl.reshape(y, (NB*8, 64, 2)))
    dr = tl.where(r <= 2, -1, tl.where((r == 3) | (r == 7), 0, 1))
    dc = tl.where((r == 0) | (r >= 6), -1, tl.where((r == 1) | (r == 5), 0, 1))
    seq = tl.reshape(center[:, None] + (dr*64+dc)[None, :], (NB*8,))
    pos = PE + seq[:, None]*256 + k[None, :]*4
    k0 = tl.load(pos)*y0 + tl.load(pos+1)*y1
    k1 = tl.load(pos+2)*y0 + tl.load(pos+3)*y1
    return tl.interleave(k0, k1), seq


@triton.jit
def _value(V, VS, h, seq, INT4: tl.constexpr):
    token = h*4096 + seq
    if INT4:
        x = tl.load(V + token[:, None]*64 + tl.arange(0,64)[None,:])
        y = tl.interleave((x & 15).to(tl.float32) - 7., (x >> 4).to(tl.float32) - 7.)
    else:
        y = tl.load(V + token[:, None]*128 + tl.arange(0,128)[None,:]).to(tl.int8, bitcast=True).to(tl.float32)
    scale = tl.load(VS + token).to(tl.float32)
    return y * scale[:, None]


@triton.jit
def _step(q, k, v, mask, m, l, acc):
    z = tl.dot(q, tl.trans(k.to(q.dtype))) * 0.12751743082459868
    z = tl.where(mask[None, :], z, -float("inf"))
    new = tl.maximum(m, tl.max(z, 1))
    alpha = tl.exp2(m - new)
    p = tl.exp2(z - new[:, None])
    acc = tl.dot(p.to(q.dtype), v.to(q.dtype), acc * alpha[:, None])
    return new, l * alpha + tl.sum(p, 1), acc


@triton.jit
def _image(Q, C, U, UB, W, WB, S, LUT, PE, RIGHT, BOTTOM, V, VS, A, Stats,
           HEADS: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
           FIRST: tl.constexpr, INT4: tl.constexpr, LAYOUT: tl.constexpr):
    h = tl.program_id(1)
    row = tl.program_id(0)*M + tl.arange(0, M)
    d = tl.arange(0, 128)
    index = row*HEADS + h
    ix = index[:, None]*128 + d[None, :]
    q = tl.load(Q + ix)
    if FIRST:
        m = tl.full((M,), -float("inf"), tl.float32)
        l = tl.zeros((M,), tl.float32)
        a = tl.zeros((M,128), tl.float32)
    else:
        m = tl.load(Stats + index*2)
        l = tl.load(Stats + index*2 + 1)
        a = tl.load(A + ix)
    for t in tl.range(0, tl.cdiv(3528,N), num_stages=1):
        k, seq = _neighbors(C,U,UB,W,WB,S,LUT,PE,h,t,N//8,LAYOUT)
        v = _value(V,VS,h,seq,INT4)
        m,l,a = _step(q,k,v,t*N + tl.arange(0,N) < 3528,m,l,a)
    # Each center is stored post-RoPE. The 63 right-edge and 64 bottom tokens
    # are also kept post-RoPE. Every token contributes to the same denominator.
    for t in tl.range(0,tl.cdiv(568,64),num_stages=1):
        j = t*64 + tl.arange(0,64)
        center = j < 441
        right = (j >= 441) & (j < 504)
        bottom = (j >= 504) & (j < 568)
        kc = tl.load(C + (h*441+j)[:,None]*128 + d[None,:],center[:,None],0.)
        kr = tl.load(RIGHT + (h*63+j-441)[:,None]*128 + d[None,:],right[:,None],0.)
        kb = tl.load(BOTTOM + (h*64+j-504)[:,None]*128 + d[None,:],bottom[:,None],0.)
        seq = tl.where(center,(j//21*3+1)*64 + j%21*3+1,tl.where(right,(j-441)*64+63,4032+j-504))
        v = _value(V,VS,h,tl.minimum(seq,4095),INT4)
        m,l,a = _step(q,kc+kr+kb,v,j<568,m,l,a)
    tl.store(A+ix,a)
    tl.store(Stats+index*2,m)
    tl.store(Stats+index*2+1,l)


@triton.jit
def _finish(Q, K, V, TK, TV, A, Stats, OUT, TEXT, HEADS: tl.constexpr, M: tl.constexpr,
            ROTATED: tl.constexpr = True):
    h = tl.program_id(1)
    index = (tl.program_id(0)*M + tl.arange(0,M))*HEADS + h
    d = tl.arange(0,128)
    ix = index[:,None]*128 + d[None,:]
    q = tl.load(Q + ix)
    m = tl.load(Stats+index*2)
    l = tl.load(Stats+index*2+1)
    if ROTATED:
        # FWHT is linear. Apply the inverse once on the accumulated numerator.
        a0 = tl.load(A + index[:,None]*128 + tl.arange(0,64)[None,:])
        a1 = tl.load(A + index[:,None]*128 + 64 + tl.arange(0,64)[None,:])
        a = tl.reshape(tl.permute(tl.join(_fwht64_vec(a0), _fwht64_vec(a1)),(0,2,1)), (M,128))
    else:
        a = tl.load(A + ix)
    for t in range(0,tl.cdiv(TEXT,64)):
        j = t*64 + tl.arange(0,64)
        src = (j*HEADS+h)[:,None]*128 + d[None,:]
        k = tl.load(TK+src, j[:,None]<TEXT,0.)
        v = tl.load(TV+src, j[:,None]<TEXT,0.)
        m,l,a = _step(q,k,v,j<TEXT,m,l,a)
    for t in range(64):
        j = t*64 + tl.arange(0,64)
        src = (j*HEADS+h)[:,None]*128 + d[None,:]
        k = tl.load(K+src)
        v = tl.load(V+src)
        m,l,a = _step(q,k,v,j<4096,m,l,a)
    tl.store(OUT+ix,a/l[:,None])


@triton.jit
def _reuse(Q, Key, V, VS, A, Stats,
           HEADS: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
           FIRST: tl.constexpr, INT4: tl.constexpr):
    h = tl.program_id(1)
    index = (tl.program_id(0)*M + tl.arange(0,M))*HEADS + h
    d = tl.arange(0,128)
    ix = index[:,None]*128 + d[None,:]
    q = tl.load(Q + ix)
    if FIRST:
        m = tl.full((M,), -float("inf"), tl.float32)
        l = tl.zeros((M,), tl.float32)
        a = tl.zeros((M,128), tl.float32)
    else:
        m = tl.load(Stats + index*2)
        l = tl.load(Stats + index*2 + 1)
        a = tl.load(A + ix)
    for t in range(4096//N):
        seq = t*N + tl.arange(0,N)
        k = tl.load(Key + (h*4096 + seq)[:,None]*128 + d[None,:])
        v = _value(V,VS,h,seq,INT4)
        m,l,a = _step(q,k,v,seq<4096,m,l,a)
    tl.store(A+ix,a)
    tl.store(Stats+index*2,m)
    tl.store(Stats+index*2+1,l)


def attend(q, k, v, images, text, full):
    """Read two image streams and the dense tokens with one softmax per row.

    Q/K/V are contiguous BF16 tensors [1,4096,32,128]. Only the statistics
    and FP32 rotated numerator cross kernel launches in the full path.
    """
    heads = 32
    acc = torch.empty_like(q, dtype=torch.float32)
    stats = torch.empty((1, 4096, heads, 2), device=q.device, dtype=torch.float32)
    if full:
        lut = get_device_consts(q.device)["fp4_lut16"]
        lay = TIER_LAYOUTS["Pro"]
        layout = (lay.u_bytes_per_blk, lay.n_scales_per_blk, lay.u_offsets, lay.u_fmt_ids,
                  lay.u_scale_idx, lay.w_bytes_per_blk, lay.w_offsets, lay.w_fmt_ids, lay.w_scale_idx)
    else:
        key = q.new_empty((1, heads, 4096, 128))

    for i, (p, vs, pe) in enumerate(images):
        if full:
            _image[(64, heads)](
                q, p.centers_bf16, p.u_buf, p.u_buf.view(torch.bfloat16),
                p.w_buf, p.w_buf.view(torch.bfloat16), p.scales_fp16, lut, pe,
                p.bnd_right_bf16, p.bnd_bottom_bf16, vs.packed, vs.scale, acc, stats,
                heads, 64, 32, i == 0, vs.fmt == "int4", layout, num_warps=4, num_stages=1)
        else:
            decode_rank8_into_blhd_triton(p, key.transpose(1, 2), pe, "interleaved")
            _reuse[(32, heads)](
                q, key, vs.packed, vs.scale, acc, stats, heads, 128, 64,
                i == 0, vs.fmt == "int4", num_warps=8, num_stages=2)
    if not full:
        del key
    out = torch.empty_like(q)
    _finish[(64, heads)](q, k, v, text[:, 0], text[:, 1], acc, stats, out, text.shape[2],
                          heads, 64, num_stages=2, num_warps=4)
    return out.flatten(2)
