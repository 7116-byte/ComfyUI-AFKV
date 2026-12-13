"""Direct attention for clockwise Ring Fourier K with unquantized V."""
import torch
import triton
import triton.language as tl

from .ring_triton import _rotate, _spectrum, _center, _offset
from .direct_attention import _step, _finish


@triton.jit
def _plane(p, row, W: tl.constexpr):
    x = tl.load(p[:,None] + row[:,None]*(16*W) + tl.arange(0,16*W)[None,:]).to(tl.int32)
    if W < 8:
        x = tl.interleave(x & 15,x >> 4)
    if W == 1:
        x = tl.interleave(x & 3,x >> 2)
        x = tl.interleave(x & 1,x >> 1)
    return x


@triton.jit
def _scores(q, qh, C, P, S, h, tile, B: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    # Each group of 8 columns holds the Fourier coefficients of one cell.
    j = tile*N + tl.arange(0,N)
    cell = tl.minimum(j//8,440)
    row = j%8
    p = P + (h*441+cell)*(128*B)
    if B >= 8:
        code = _plane(p,row,8)
    else:
        code = _plane(p,row,4)
    if B & 1:
        code = code | (_plane(p+(B-1)*128,row,1) << (B-1))
    k = (code - (1 << (B-1))).to(tl.float32)
    step = tl.load(S + ((h*441+cell)*8+row)[:,None]*4 + tl.arange(0,4)[None,:])
    scaled = tl.reshape(tl.reshape(k,(N*4,32))*tl.reshape(step,(N*4,1)), (N,128))
    coeff_scores = tl.dot(qh,tl.trans(scaled.to(tl.float16)))
    residual = _spectrum(tl.reshape(coeff_scores,(M*(N//8),8)), True)

    # The same unmodified BF16 center contributes to all eight neighboring scores.
    col = tl.arange(0,16)
    c = tile*(N//8)+col
    key = tl.load(C + (h*568+c)[:,None]*128 + tl.arange(0,128)[None,:],
                  ((col<N//8)&(c<441))[:,None],0.)
    base = tl.dot(q,tl.trans(key))
    bias = tl.sum(tl.reshape(base,(M,128//N,N//8)),1)
    scores = tl.reshape(residual + tl.reshape(bias,(M*(N//8),1)),(M,N))
    return scores, _center(cell)+_offset(row)


@triton.jit
def _image(Q, C, P, S, V, A, Stats, B: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
           FIRST: tl.constexpr):
    h = tl.program_id(1)
    ix = (tl.program_id(0)*M+tl.arange(0,M))*32+h
    d = tl.arange(0,128)
    off = ix[:,None]*128+d[None,:]
    q = tl.load(Q+off)
    qh = _rotate(q.to(tl.float32)).to(tl.float16)
    if FIRST:
        m = tl.full((M,),-float("inf"),tl.float32)
        l = tl.zeros((M,),tl.float32)
        a = tl.zeros((M,128),tl.float32)
    else:
        m = tl.load(Stats+ix*2)
        l = tl.load(Stats+ix*2+1)
        a = tl.load(A+off)
    for t in range(tl.cdiv(3528,N)):
        z, seq = _scores(q,qh,C,P,S,h,t,B,M,N)
        v = tl.load(V + (h*4096+seq)[:,None]*128+d[None,:])
        scores = tl.where((t*N+tl.arange(0,N)<3528)[None,:],z*0.12751743082459868,-float('inf'))
        new = tl.maximum(m,tl.max(scores,1))
        alpha = tl.exp2(m-new)
        p = tl.exp2(scores-new[:,None])
        a = tl.dot(p.to(tl.bfloat16),v,a*alpha[:,None])
        l = l*alpha+tl.sum(p,1)
        m = new
    # Also include all 441 centers and 127 unmodified edge positions as independent tokens.
    for t in tl.range(0,9,num_stages=1):
        j = t*64+tl.arange(0,64)
        seq = tl.where(j<441,_center(j),tl.where(j<504,(j-441)*64+63,4032+j-504))
        k = tl.load(C + (h*568+j)[:,None]*128 + d[None,:],j[:,None]<568,0.)
        v = tl.load(V + (h*4096+seq)[:,None]*128 + d[None,:],j[:,None]<568,0.)
        m,l,a = _step(q,k,v,j<568,m,l,a)
    tl.store(A+off,a)
    tl.store(Stats+ix*2,m)
    tl.store(Stats+ix*2+1,l)


_TILE = (32, 128, 4, 1)


def attend_ring(q, k, v, images, text):
    rows, cols, warps, stages = _TILE
    acc = torch.empty_like(q, dtype=torch.float32)
    stats = torch.empty((4096,32,2), device=q.device, dtype=torch.float32)
    for j,(key, value) in enumerate(images):
        _image[(4096//rows,32)](q,key.exact,key.packed,key.scales,value.tensor,acc,stats,
                                key.bits,rows,cols,j==0,num_warps=warps,num_stages=stages)
    out = torch.empty_like(q)
    _finish[(64,32)](q,k,v,text[:,0],text[:,1],acc,stats,out,text.shape[2],
                     32,64,ROTATED=False,num_stages=2,num_warps=4)
    return out.flatten(2)

