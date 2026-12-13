"""Compare reconstruction in the original basis. Only PyTorch needed for the baseline functions."""
import torch

def direct(x, mode):
    """Unrotated INT8, two unscaled FP8 encodings, and a scaled E4M3FN control."""
    v=x.float()
    if mode=="INT8":
        step=(v.abs().amax(-1,keepdim=True)/127).clamp_min(1.e-7).half().float()
        return ((v/step.clamp_min(1.e-7)).round().clamp(-127,127)*step).bfloat16()
    dtype={"E4M3FN":torch.float8_e4m3fn,"E5M2":torch.float8_e5m2,"E4M3FN_scaled":torch.float8_e4m3fn}[mode]
    limit=torch.finfo(dtype).max
    if mode.endswith("_scaled"):
        step=(v.abs().amax(-1,keepdim=True)/limit).clamp_min(1.e-7).half().float()
        return ((v/step).clamp(-limit,limit).to(dtype).float()*step).bfloat16()
    return v.clamp(-limit,limit).to(dtype).float().bfloat16()

def metrics(x,y,side):
    """Input is [heads, side**2, 128], one head of one grid per batch item."""
    assert x.shape==y.shape and x.shape[1:]==(side*side,128)
    def energy(v):return v.square().sum(dtype=torch.float64)
    def spatial(v):
        z=v.reshape(-1,side,side,128)
        return energy(z[:,:,1:]-z[:,:,:-1])+energy(z[:,1:]-z[:,:-1])
    X=x.float()
    E=y.float()-X
    res=dict(k_sig2=energy(X),k_err2=energy(E),diff_sig2=spatial(X),diff_err2=spatial(E))
    assert torch.isfinite(res["k_err2"])
    return {k:float(v) for k,v in res.items()}


def small_changes(x, y, side):
    """Horizontal/vertical scalar changes in (0, mean local vector RMS / 64]."""
    data = x.float().reshape(-1, side, side, 128)
    rebuilt = y.float().reshape_as(data)
    rms = data.square().mean(-1, keepdim=True).sqrt()
    totals = {}
    for axis in (1, 2):
        def adjacent(t):
            return t.narrow(axis, 0, side - 1), t.narrow(axis, 1, side - 1)
        left, right = adjacent(rms)
        delta = data.diff(dim=axis)
        pred = rebuilt.diff(dim=axis)
        weak = (delta != 0) & (delta.abs() <= (left + right) / 128)
        for key, match in (("count", weak), ("sign", pred * delta > 0),
                           ("zero", pred == 0), ("exact", pred == delta)):
            name = "weak_" + key
            totals[name] = totals.get(name, 0) + (match & weak).sum()
    return {k: int(v) for k, v in totals.items()}
