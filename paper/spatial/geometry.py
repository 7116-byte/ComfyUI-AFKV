"""Geometric metrics, independent of MAE/SSIM. Input: unaligned uint8 luminance."""
from pathlib import Path
import json,math
import cv2
import numpy as np
from scipy.sparse import csr_matrix
from pairing import maximum
here=Path(__file__).resolve().parent
cfg=json.loads((here/'protocol.json').read_text())
cv2.setNumThreads(2)
cv2.ocl.setUseOpenCL(False)

def smoothed(gray,scale=1):
    if scale!=1:
        h,w=gray.shape
        gray=cv2.resize(gray,(w//scale,h//scale),interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(gray,(0,0),cfg['sigma'])

def edges(blur,thresholds):
    # Use the same signed 3x3 derivatives for hysteresis and contour orientation.
    dx=cv2.Sobel(blur,cv2.CV_16S,1,0,ksize=3,borderType=cv2.BORDER_REPLICATE)
    dy=cv2.Sobel(blur,cv2.CV_16S,0,1,ksize=3,borderType=cv2.BORDER_REPLICATE)
    pixels=cv2.Canny(dx,dy,*thresholds,L2gradient=True)
    y,x=np.nonzero(pixels)
    a=cv2.phase(dx[y,x].astype('f'),dy[y,x].astype('f'),angleInDegrees=True).reshape(-1)%180 if len(x) else np.empty(0,'f')
    return (blur.shape,y.astype('i'),x.astype('i'),a)

def graph(ref,pred,rmax,angle):
    # Each graph vertex is a single contour pixel. A padded raster prevents wrap at image edges.
    (h,w),y,x,a=ref
    shape,yp,xp,ap=pred
    assert (h,w)==shape
    pad=np.full((h+2*rmax,w+2*rmax),-1,dtype='i')
    pad[yp+rmax,xp+rmax]=np.arange(len(yp),dtype='i')
    rows=[];cols=[];dist=[]
    offsets=sorted((i*i+j*j,i,j) for i in range(-rmax,rmax+1) for j in range(-rmax,rmax+1) if i*i+j*j<=rmax*rmax)
    for d2,i,j in offsets:
        idx=pad[y+(rmax+i),x+(rmax+j)]
        p=np.flatnonzero(idx>=0).astype('i')
        if not len(p):continue
        q=idx[p]
        d=np.abs(a[p]-ap[q])
        ok=np.minimum(d,180-d)<=angle
        rows.append(p[ok]);cols.append(q[ok]);dist.append(np.full(int(ok.sum()),d2,dtype='B'))
    if not rows:return (np.empty(0,'i'),)*3
    return np.concatenate(rows),np.concatenate(cols),np.concatenate(dist)

def matches(ref,pred,radii,tiles=False):
    n,m=len(ref[1]),len(pred[1])
    rows,cols,d2=graph(ref,pred,max(radii),cfg['angle_mod_180_deg'])
    scores={};blocks=[]
    for r in radii:
        take=d2<=r*r
        # CSR storage order does not affect the maximum cardinality.
        g=csr_matrix((np.ones(int(take.sum()),dtype='B'),(rows[take],cols[take])),shape=(n,m))
        if n and m and g.nnz:
            mapping=maximum(g.indptr,g.indices,m)
        else:mapping=np.full(n,-1,dtype='i')
        valid=mapping>=0
        k=int(valid.sum())
        assert k<=min(n,m)
        scores[r]=dict(n_ref=n,n_test=m,matched=k,
            precision=k/m if m else float(not n),recall=k/n if n else float(not m),
            f1=2*k/(n+m) if n+m else 1.)
        if tiles and r==cfg['radius']:
            used=np.zeros(m,dtype=bool)
            used[mapping[valid]]=True
            assert int(used.sum())==k
            def counts(grid,ok=None):
                (h,w),y,x,_=grid
                ids=(y*8//h)*8+x*8//w
                return np.bincount(ids if ok is None else ids[ok],minlength=64)
            nr,nt=counts(ref),counts(pred)
            mr,mt=counts(ref,valid),counts(pred,used)
            for a,b,c,d in zip(nr,nt,mr,mt):
                # A cross-tile matched edge contributes one endpoint in each of the two tiles.
                blocks.append((int(a),int(b),int(c),int(d)))
    return scores,blocks

def keypoints(blur):
    t=cfg['keypoints']
    p=cv2.goodFeaturesToTrack(blur,t['max'],t['quality'],t['spacing'],blockSize=t['block'])
    assert p is not None
    return p

def track(blur0,blur1,p):
    t=cfg['keypoints'];h,w=blur0.shape
    options=dict(winSize=(t['window'],)*2,maxLevel=t['max_level'],criteria=(cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,30,.01))
    q,ok,_=cv2.calcOpticalFlowPyrLK(blur0,blur1,p,None,**options)
    back,rev,_=cv2.calcOpticalFlowPyrLK(blur1,blur0,q,None,**options)
    delta=np.linalg.norm(q-p,axis=2)[:,0]
    roundtrip=np.linalg.norm(back-p,axis=2)[:,0]
    reliable=(ok[:,0]==1)&(rev[:,0]==1)&(roundtrip<=t['forward_backward_px'])&(q[:,0,0]>=0)&(q[:,0,0]<w)&(q[:,0,1]>=0)&(q[:,0,1]<h)
    near=reliable&(delta<=t['near_px'])
    return dict(corners=len(p),valid=int(reliable.sum()),near8=int(near.sum()),valid_frac=float(reliable.mean()),
                near8_frac=float(near.mean()),median_valid=float(np.median(delta[reliable])) if reliable.any() else None),reliable,delta

def tests():
    # Same geometry, a pure luminance offset, and known translations.
    a=np.full((384,384),20,dtype='B')
    for i in range(12):
        cv2.rectangle(a,(30+73*(i%4),33+102*(i//4)),(68+73*(i%4),80+102*(i//4)),150+i*5,-1)
    def edge(x):return edges(smoothed(x),cfg['thresholds'])
    base=edge(a)
    assert matches(base,base,[2])[0][2]['f1']==1.
    assert matches(base,edge(a+20),[2])[0][2]['f1']==1.
    shifted=np.roll(a,10,axis=1)
    score=matches(base,edge(shifted),[1,2,3])[0]
    assert score[1]['f1']<=score[2]['f1']<=score[3]['f1']<.8
    p=keypoints(smoothed(a))
    s,mask,d=track(smoothed(a),smoothed(shifted),p)
    assert abs(float(np.median(d[mask]))-10)<.25 and s['near8']==0
    def tiny(y,x,angles):return ((16,16),np.array(y,'i'),np.array(x,'i'),np.array(angles,'f'))
    r=tiny([3,3],[3,5],[0,0]);q=tiny([3],[4],[179])
    assert matches(r,q,[2])[0][2]['matched']==1
    assert matches(r,tiny([3],[4],[90]),[2])[0][2]['matched']==0
    assert matches(r,tiny([3,3],[4,1],[0,0]),[2])[0][2]['matched']==2
    assert matches(r,tiny([3],[15],[0]),[2])[0][2]['matched']==0
    print('PASS identity, brightness, 10px shift, tolerance, unique assignment, orientation, border')
if __name__=='__main__':tests()
