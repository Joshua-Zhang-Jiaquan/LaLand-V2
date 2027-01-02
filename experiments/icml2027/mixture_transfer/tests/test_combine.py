from mixture_transfer import combine as m
import numpy as np


def test_full_law():
    rng=np.random.default_rng(9983)
    n,v=35,17
    a,b=rng.dirichlet(np.ones(v),size=(2,n))
    y=rng.integers(v,size=n)
    i=np.arange(n)
    f,z=m.combine(-np.log(a[i,y]),-np.log(b[i,y]),rng.random(n),a.max(1),proof=True)
    for k,beta in zip(m.ADAPTIVE,z.reshape(n,9).T,strict=True):
        p=a*(1.-beta[:,None])+b*beta[:,None]
        np.testing.assert_allclose(-np.log(p[i,y]),f[k],atol=2.e-12)
        np.testing.assert_allclose(p.sum(1),1.,atol=2.e-12)


def test_no_current_outcome():
    rng=np.random.default_rng(9831)
    signals=rng.random((2,16))
    a,b=rng.exponential(1.,size=(2,16))
    _,z=m.combine(a,b,*signals)
    for t in (0,3,15):
        v=b.copy()
        v[t:]+=6.
        g,u=m.combine(a,v,*signals)
        np.testing.assert_array_equal(z[:t+1],u[:t+1])
    assert tuple(g)==m.OPTIONS


def test_saturation():
    a=np.full(512,60.)
    b=np.full(512,.001)
    a[-1],b[-1]=b[-1],a[-1]
    f,q=m.combine(a,b,np.zeros(512),np.zeros(512),proof=True)
    assert np.isfinite(f["all0"]).all()
