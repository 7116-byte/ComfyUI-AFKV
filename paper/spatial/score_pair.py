"""Score an individual unregistered rendering against the corresponding native image."""
from geometry import *
import argparse,sys
from statistics import mean

def read(file):
    bgr=cv2.imdecode(np.fromfile(file,dtype='B'),cv2.IMREAD_UNCHANGED)
    if bgr is None or bgr.dtype!=np.uint8 or bgr.ndim!=3 or bgr.shape[2]!=3:
        raise ValueError('Provide an 8-bit RGB image.')
    return cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
def score(reference,candidate):
    x,y=read(reference),read(candidate)
    if x.shape!=y.shape or min(x.shape)<64 or any(k%4 for k in x.shape):
        raise ValueError('Use equal image sizes, with dimensions divisible by four and at least 64 pixels.')
    scores=[];motion=None
    for scale in cfg['scale']:
        a,b=[smoothed(img,scale) for img in (x,y)]
        if scale==1:
            try:p=keypoints(a)
            except AssertionError:p=None
            if p is not None:motion=track(a,b,p)[0]
        rr=cfg['radius']
        match=matches(edges(a,cfg['thresholds']),edges(b,cfg['thresholds']),[rr])[0][rr]
        scores.append(dict(scale=scale,**match))
    return dict(boundary_f1=mean(z['f1'] for z in scores),missing_ref=1-mean(z['recall'] for z in scores),
                extra_test=1-mean(z['precision'] for z in scores),scales=scores,reference_tracks=motion,
                size=[x.shape[1],x.shape[0]],empty_scale=any(not (s['n_ref'] or s['n_test']) for s in scores))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference',type=Path);p.add_argument('candidate',type=Path)
    args=p.parse_args()
    print(json.dumps(score(args.reference,args.candidate),allow_nan=False,indent=2))
