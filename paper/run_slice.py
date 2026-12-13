"""Rebuild a square grid of image keys using the six methods of Table 6.

Run without arguments for the two-column example. The optional input is a
torch.save dictionary containing post-RoPE image-only BF16 q and k tensors
[heads, side**2, 128]. Only the reconstructed values are compared. This does
not time a transformer, allocate a persistent K20 cache or install a node.
"""
import argparse
import json
from math import isqrt, sqrt
from pathlib import Path
import sys
import torch

from compare_formats import direct, metrics, small_changes

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import triton
import triton.language as tl
from afkv.square_triton import _component
from afkv.codec_triton import encode_convrot_from_blhd_triton,decode_convrot_into_blhd_triton

@triton.jit
def _power(Q,W,H:tl.constexpr,SB,SN,SH,N:tl.constexpr,BLOCK:tl.constexpr):
    bh=tl.program_id(0)
    d=tl.program_id(1)*32+tl.arange(0,32)
    t=tl.arange(0,BLOCK)
    ptr=Q+(bh//H)*SB+(bh%H)*SH
    q=tl.load(ptr+(t*16)[:,None]*SN+d[None,:],t[:,None]<N,0.).to(tl.float32)
    tl.store(W+bh*128+d,tl.sum(q*q,0)*(1./N))

@triton.jit
def _spatial(X,W,H:tl.constexpr,SB,SN,SH,B:tl.constexpr,ROWS:tl.constexpr,COLS:tl.constexpr):
    i=tl.program_id(0)
    n:tl.constexpr=ROWS*COLS//4
    bh=i//n
    j=i%n
    d=tl.arange(0,128)
    first=(j//(COLS//2))*2*COLS+j%(COLS//2)*2
    ptr=X+(bh//H)*SB+(bh%H)*SH+first*SN+d
    a=tl.load(ptr).to(tl.float32)
    b=tl.load(ptr+SN).to(tl.float32)
    c=tl.load(ptr+(COLS+1)*SN).to(tl.float32)
    f=tl.load(ptr+COLS*SN).to(tl.float32)
    w=tl.load(W+bh*128+d)
    p=_component(b-a,a,b,w,X,X,B,16,False,False)
    q=_component(f-a,a,f,w,X,X,B,8,False,False)
    h=a+p+q
    r=_component(c-h,h,c,w,X,X,B,16,False,False)
    b=a+p
    c=h+r
    f=a+q
    tl.store(ptr+SN,b)
    tl.store(ptr+(COLS+1)*SN,c)
    tl.store(ptr+COLS*SN,f)

def spatial(x, query, rows, cols):
    t, n, h, d = x.shape
    cnt = (n + 15) // 16
    w = x.new_empty((t, h, 128), dtype=torch.float32)
    _power[(t*h, 4)](query, w, h, *query.stride()[:3], cnt,
                     triton.next_power_of_2(cnt), num_warps=4)
    _spatial[(t*h*n//4,)](x, w, h, *x.stride()[:3], 6, rows, cols,
                          num_warps=1, enable_fp_fusion=False)


def rotate(x,rows,cols):
    pkt=encode_convrot_from_blhd_triton(x,rows,cols,'int8')
    decode_convrot_into_blhd_triton(pkt,x)


@torch.inference_mode()
def compare(k, q):
    if k.ndim != 3 or k.shape != q.shape or k.shape[-1] != 128 or k.shape[0] < 1:
        raise ValueError("Expected equal [heads, side**2, 128] shapes.")
    n = isqrt(k.shape[1])
    if n*n != k.shape[1] or n < 2 or n % 2:
        raise ValueError("Expected an even square spatial grid.")
    if k.dtype != torch.bfloat16 or q.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 q and k.")
    k, q = (x.cuda().contiguous() for x in (k, q))
    if not torch.isfinite(k).all() or not torch.isfinite(q).all():
        raise ValueError("Expected finite tensors.")
    result = {}
    for mode in ("INT8", "INT8C", "E4M3FN", "E5M2", "E4M3FN_scaled", "K20"):
        y = k.clone()
        layout = y.transpose(0, 1).unsqueeze(0)
        if mode == "K20":
            spatial(layout, q.transpose(0, 1).unsqueeze(0), n, n)
        elif mode == "INT8C":
            rotate(layout, n, n)
        else:
            y = direct(k, mode)
        info = metrics(k, y, n)
        info.update(small_changes(k, y, n))
        for name in ("k", "diff"):
            energy = info[name+"_sig2"]
            info[name+"_pct"] = 100*sqrt(info[name+"_err2"]/energy) if energy else None
        info["exact_grid"] = torch.equal(y, k)
        result[mode] = info
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path)
    args = parser.parse_args()
    if args.input is None:
        k = torch.full((8, 32*32, 128), 32., dtype=torch.bfloat16)
        k[:, 1::2] = 32.25
        report = compare(k, torch.ones_like(k))
    else:
        data = torch.load(args.input, weights_only=True, map_location="cpu")
        report = compare(data["k"], data["q"])
    print(json.dumps(report, allow_nan=False, indent=2))
