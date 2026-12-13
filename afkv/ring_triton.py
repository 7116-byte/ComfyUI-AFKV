"""Ring Fourier K. One CUDA program reads a complete 3x3 cell."""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from .affine_triton import _codes, _save_plane


@triton.jit
def _spectrum(x, INVERSE: tl.constexpr):
    # x is [rows, 8]. Forward output order is DC, cos1, sin1, cos2, sin2, cos3, sin3, Nyquist.
    R: tl.constexpr = x.shape[0]
    even, odd = tl.split(tl.reshape(x, (R,4,2)))
    ae, cg = tl.split(tl.reshape(even, (R,2,2)))
    bf, dh = tl.split(tl.reshape(odd, (R,2,2)))
    a,e = tl.split(ae)
    b,f = tl.split(bf)
    c,g = tl.split(cg)
    d,h = tl.split(dh)
    K: tl.constexpr = 0.3535533905932738
    p = (b+f)*0.5 if INVERSE else (a-e)*0.5
    r = (c-g)*0.5
    m = (b-f)*K
    if INVERSE:
        u, v = (a+h)*K, (a-h)*K
        t, w = d*0.5, e*0.5
        n = (c+g)*K
        z04 = tl.join(u+t+p, u+t-p)
        z15 = tl.join(v+w+(m+n), v+w-(m+n))
        z26 = tl.join(u-t+r, u-t-r)
        z37 = tl.join(v-w+(n-m), v-w-(n-m))
    else:
        u,v,t,w = a+e,b+f,c+g,d+h
        n = (d-h)*K
        z04 = tl.join(((u+t)+(v+w))*K, (v-w)*0.5)
        z15 = tl.join(p+(m-n), p-(m-n))
        z26 = tl.join(r+(m+n), (m+n)-r)
        z37 = tl.join((u-t)*0.5, ((u+t)-(v+w))*K)
    return tl.reshape(tl.join(tl.join(z04,z26),tl.join(z15,z37)), (R,8))


@triton.jit
def _rotate(x):
    M: tl.constexpr = x.shape[0]
    a,b = tl.split(tl.reshape(x, (M,64,2)))
    y = tl.reshape(tl.join(a+b,a-b), (M,128))
    for i in tl.static_range(1,5):
        z = tl.permute(tl.reshape(y,(M,64//(1<<i),2,1<<i)),(0,1,3,2))
        a,b = tl.split(z)
        y = tl.reshape(tl.permute(tl.join(a+b,a-b),(0,1,3,2)),(M,128))
    return y * 0.1767766952966369


@triton.jit
def _center(j):
    return (j//21)*192 + (j%21)*3 + 65


@triton.jit
def _offset(i):
    # Clockwise from the upper left, last element next to the first.
    return (tl.where(i<3,-64,tl.where((i>=4)&(i<=6),64,0))
            + tl.where((i==0)|(i>=6),-1,tl.where((i>=2)&(i<=4),1,0)))


@triton.jit
def _cells(X, Exact, P, S, H, SB, SN, SH, B: tl.constexpr,
           PACK: tl.constexpr, UNPACK: tl.constexpr):
    i = tl.program_id(0)
    bh = i // 441
    j = i % 441
    base = X + (bh//H)*SB + (bh%H)*SH
    d = tl.arange(0,128)
    c = _center(j)
    original = base + c*SN + d
    exact = Exact + (bh*568+j)*128 + d
    idx = c + _offset(tl.arange(0,8))
    ptr = base + idx[:,None]*SN + d[None,:]
    MID: tl.constexpr = 1 << (B-1)
    if UNPACK:
        center = tl.load(exact)
        tl.store(original, center)
        code = _codes(P + i*128*B, B, 8) - MID
        scale = tl.load(S + i*32 + tl.arange(0,32)).to(tl.float32)
    else:
        center = tl.load(original)
        r = tl.load(ptr).to(tl.float32) - center[None,:].to(tl.float32)
        z = tl.reshape(_rotate(tl.trans(_spectrum(tl.trans(r), False))), (32,32))
        hi = tl.max(z, 1)
        neg = tl.max(-z, 1)
        step = tl.maximum(tl.maximum(hi,neg)/MID,tl.div_rn(tl.minimum(hi,neg),tl.full((32,),MID-1,tl.float32)))
        scale = (tl.where(hi>neg,-1.,1.)*tl.maximum(step,5.960464477539063e-8)).to(tl.float16).to(tl.float32)
        q = libdevice.rint(tl.div_rn(z, scale[:,None]+tl.zeros((32,32),tl.float32)))
        code = tl.reshape(tl.maximum(tl.minimum(q,MID-1),-MID).to(tl.int32),(8,128))
    if PACK:
        tl.store(exact, center)
        tl.store(S + i*32 + tl.arange(0,32), scale)
        p = P + i*128*B
        unsigned = code + MID
        if B >= 8:
            _save_plane(p,unsigned,8,8)
        else:
            _save_plane(p,unsigned,4,8)
        if B & 1:
            _save_plane(p+(B-1)*128,unsigned>>(B-1),1,8)
    else:
        coeff = tl.reshape(tl.reshape(code,(32,32)).to(tl.float32)*scale[:,None], (8,128))
        residual = tl.trans(_spectrum(tl.trans(_rotate(coeff)), True))
        tl.store(ptr,center[None,:].to(tl.float32)+residual)


@triton.jit
def _edges(X, Exact, H, SB, SN, SH, UNPACK: tl.constexpr):
    bh = tl.program_id(1)
    j = tl.program_id(0)*16+tl.arange(0,16)
    d = tl.arange(0,128)
    idx = tl.where(j<63, j*64+63, 4032+j-63)
    src = X + (bh//H)*SB + (bh%H)*SH + idx[:,None]*SN + d[None,:]
    dst = Exact + (bh*568+441+j[:,None])*128 + d[None,:]
    if UNPACK:
        tl.store(src,tl.load(dst,j[:,None]<127,0.),j[:,None]<127)
    else:
        tl.store(dst,tl.load(src,j[:,None]<127,0.),j[:,None]<127)


def _launch(x, packet, bits, unpack):
    b, _, h, _ = x.shape
    pack = packet is not None and not unpack
    exact, packed, scales = (packet.exact,packet.packed,packet.scales) if packet is not None else (x,x,x)
    # Do not modify the in-place target until the one transient kernel has compiled.
    _cells[(b*h*441,)](x, exact, packed, scales, h, *x.stride()[:3], bits, pack, unpack, num_warps=1, enable_fp_fusion=False)
    if packet is not None:
        _edges[(8,b*h)](x, exact, h, *x.stride()[:3], unpack, num_warps=2)


def encode(x, packet, bits):
    _launch(x, packet, bits, False)


def decode(packet, out):
    _launch(out, packet, packet.bits, True)

