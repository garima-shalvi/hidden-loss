"""Same 300 people as experiment.py, but damage is concentrated: 30% of neurons lose
input synapses at twice the average rate, and the rest lose fewer so the total is the same.
Each neuron compensates for its own loss."""
from experiment import *
def damaged(p,d):
    v=np.random.default_rng([p.seed,55]).random(N)<.30; f=v.mean()
    hi=min(.97,2*d); lo=max(0,(d-f*hi)/(1-f)); di=np.where(v,hi,lo).astype(np.float32)
    return p.W*(p.U>=di[None,:])*(1+np.float32(p.k)*di/(1-di))[None,:]
def one(seed):
    l,k,_=traits(seed); p=Person(seed,l,k); p.damaged=lambda d:damaged(p,d)
    o=[p.battery(d,TESTS[:3],i) for i,d in enumerate(D)]
    return np.array([x[0] for x in o]),np.array([x[1] for x in o])
if __name__=='__main__':
    with Pool(2) as P: R=P.map(one,range(20000,20300),2)
    np.savez_compressed('uneven.npz',ok=np.array([r[0] for r in R]),t=np.array([r[1] for r in R]))
