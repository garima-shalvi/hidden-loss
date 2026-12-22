"""Reference cohort sets the normal limits; a separate cohort is followed as synapses are lost."""
from model import *
import sys, os
from multiprocessing import Pool
TESTS=[('strong',.70),('faint',.55),('lure',.70),('faint',.50),('faint',.60),('faint',.65),('faint',.80)]
D=np.round(np.arange(0,.81,.05),2)
def traits(seed):
    r=np.random.default_rng([seed,7]); return int(r.integers(40,141)), r.uniform(.5,.95), r.uniform(0,.10)
def ref(seed):                                       # healthy: 0-10% loss from ordinary ageing
    l,k,a=traits(seed); ok,t=Person(seed,l,k).battery(a,TESTS); return ok,t,l,k
def follow(seed):
    l,k,_=traits(seed); p=Person(seed,l,k); o=[p.battery(d,TESTS,i) for i,d in enumerate(D)]
    return np.array([x[0] for x in o]),np.array([x[1] for x in o]),l,k
def fixed(a):
    seed,k=a; p=Person(seed,90,k); o=[p.battery(d,TESTS[:3],i) for i,d in enumerate(D)]
    return np.array([x[0] for x in o]),np.array([x[1] for x in o])
if __name__=='__main__':
    n=int(sys.argv[1])
    with Pool(2) as P:
        R=P.map(ref,range(10000,10000+n),4); E=P.map(follow,range(20000,20000+n),2)
        ks=[0,.5,.7,.9,1.]; G=P.map(fixed,[(30000+i,k) for k in ks for i in range(40)],2)
    f=lambda S,i:np.array([s[i] for s in S])
    np.savez_compressed(os.environ.get('OUT','raw.npz'),D=D,r_ok=f(R,0),r_t=f(R,1),e_ok=f(E,0),e_t=f(E,1),e_load=f(E,2),e_k=f(E,3),
        g_ok=f(G,0).reshape(5,40,len(D),3,-1),g_t=f(G,1).reshape(5,40,len(D),3,-1),ks=ks)
