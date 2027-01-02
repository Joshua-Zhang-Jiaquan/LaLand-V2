"""Mix two normalized forecasts using evidence strictly preceding the next token."""
import numpy as np
from scipy.special import logsumexp

GRID=np.arange(9,dtype=float)/8
SHARE=(0.,1/128,1/16)
STATES=("all","copy","native")
STATIC=tuple("constant"+str(i) for i in range(1,8))
ADAPTIVE=tuple(k+str(j) for k in STATES for j in range(3))
OPTIONS=("sparse",*STATIC,*ADAPTIVE)
ARMS=("plain","confidence","follow","credit")
EXITS=("initial","final")
READS=tuple(a+"."+b for a in ARMS for b in EXITS)
ORDER=("contextual",)+tuple(key+"."+option for family in
                           (("sparse",),STATIC,ADAPTIVE[:3],ADAPTIVE[3:6],ADAPTIVE[6:])
                           for key in READS for option in family)


def losses(central,other):
    if (central.shape!=other.shape or central.ndim!=1 or not len(central) or
        not np.isfinite(central).all() or not np.isfinite(other).all()
            or min(central.min(),other.min())< -1.e-5):
        raise ValueError("invalid predictive loss")
    a=np.log1p(-GRID[1:8])
    b=np.log(GRID[1:8])
    costs=-np.logaddexp(a-central[:,None],b-other[:,None])
    return np.column_stack((central,costs,other))


def states(copy,native):
    if (copy.ndim!=1 or copy.shape!=native.shape or min(copy.min(),native.min())< -1.e-7
        or max(copy.max(),native.max())>1.+1.e-6 or not np.isfinite(copy+native).all()):
        raise ValueError("invalid prior evidence")
    bucket=lambda x:np.clip((4*x).astype(int),0,3)
    return np.column_stack((np.zeros(len(copy),int),1+bucket(copy),5+bucket(native)))


def posterior(traces,groups):
    n=len(traces)
    if traces.shape!=(n,9) or groups.shape!=(n,3):raise ValueError("bad forecast table")
    # Axis one separates the three rates of prior replacement.
    prior=np.full((9,3,9),1./9.)
    weight=np.empty((n,3,3))
    other=np.empty_like(weight)
    u=np.asarray(SHARE)[None,:,None]
    relative=np.exp(traces.min(1)[:,None]-traces)
    for t,idx in enumerate(groups):
        if not (idx[0]==0 and 1<=idx[1]<=4 and 5<=idx[2]<=8):raise ArithmeticError("wrong state")
        before=prior[idx]
        weight[t]=before@GRID
        other[t]=before@(1.-GRID)
        changed=before*relative[t]
        changed/=changed.sum(-1,keepdims=True)
        prior[idx]=(1.-u)*changed+u/9.
    return weight,other


def direct(traces,indices,share):
    """Scalar-state independent calculation in log probability space."""
    cost=np.empty(len(traces))
    sparse=np.empty(len(traces))
    for k in np.unique(indices):
        state=np.full(9,-np.log(9.))
        for t in np.flatnonzero(indices==k):
            sparse[t]=np.exp(state)@GRID
            post=state-traces[t]
            cost[t]=-logsumexp(post)
            state=post+cost[t]
            if share:state=np.logaddexp(np.log1p(-share)+state,np.log(share/9.))
    return cost,sparse


def combine(central,other,copy,native,proof=False):
    table=losses(central,other)
    groups=states(copy,native)
    beta,alpha=posterior(table,groups)
    a=table[:,0]
    b=table[:,-1]
    result={"sparse":b}
    for j,key in enumerate(STATIC,1):result[key]=table[:,j]
    if np.any(beta<=0.) or np.any(alpha<=0.) or np.max(abs(alpha+beta-1.))>1.e-12:
        raise ValueError("missing endpoint")
    for i,k in enumerate(STATES):
        for j,s in enumerate(SHARE):
            w=beta[:,i,j]
            c=-np.logaddexp(np.log(alpha[:,i,j])-a,np.log(w)-b)
            if proof:
                gold,ref=direct(table,groups[:,i],s)
                np.testing.assert_allclose(ref,w,rtol=0,atol=1.e-11)
                np.testing.assert_allclose(gold,c,rtol=0,atol=1.e-11)
            result[k+str(j)]=c
    return result,beta
