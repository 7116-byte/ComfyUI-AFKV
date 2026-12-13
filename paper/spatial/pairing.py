"""Sparse one-to-one matching, with a final no-augmenting-path certificate."""
import numpy as np
from numba import njit

@njit(cache=True)
def maximum(ptr,cols,m):
    n=len(ptr)-1
    a=np.full(n,-1,np.int32)
    b=np.full(m,-1,np.int32)
    q=np.empty(n,np.int32)
    parent=np.empty(n,np.int32)
    seen=np.full(n,-1,np.int32)
    # Start from a maximal matching, then augment residual paths.
    for i in range(n):
        for j in range(ptr[i],ptr[i+1]):
            c=cols[j]
            if b[c]==-1:
                a[i]=c;b[c]=i
                break
    for root in range(n):
        if a[root]!=-1 or ptr[root]==ptr[root+1]:continue
        q[0]=root
        seen[root]=root
        head=0;tail=1
        found=False
        while head<tail and not found:
            row=q[head];head+=1
            for j in range(ptr[row],ptr[row+1]):
                c=cols[j]
                nxt=b[c]
                if nxt<0:
                    found=True
                    while True:
                        old=a[row]
                        a[row]=c;b[c]=row
                        if row==root:break
                        row=parent[row];c=old
                    break
                if seen[nxt]!=root:
                    seen[nxt]=root
                    parent[nxt]=row
                    q[tail]=nxt;tail+=1
    # BFS from every unmatched source. No unmatched target may be reachable.
    head=0;tail=0
    for row in range(n):
        if a[row]<0:
            q[tail]=row;tail+=1;seen[row]=n
        else:assert b[a[row]]==row
    while head<tail:
        row=q[head];head+=1
        for j in range(ptr[row],ptr[row+1]):
            nxt=b[cols[j]]
            assert nxt>=0
            if seen[nxt]!=n:
                seen[nxt]=n
                q[tail]=nxt;tail+=1
    return a

def test():
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    rng=np.random.default_rng(4017)
    for k in range(250):
        n,m=rng.integers(1,180,2)
        g=csr_matrix(rng.random((n,m))<rng.uniform(0,.12))
        ours=maximum(g.indptr,g.indices,m)
        other=maximum_bipartite_matching(g,perm_type='column')
        assert np.sum(ours>=0)==np.sum(other>=0)
        for i in np.flatnonzero(ours>=0):assert g[i,ours[i]]
    print('PASS 250 sparse matching checks against SciPy')
if __name__=='__main__':test()
