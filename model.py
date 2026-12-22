"""Attractor memory network with synapse loss and partial homeostatic compensation.

Storage : sparse covariance rule (Tsodyks & Feigelman 1988) on N=900 units, 10% active.
Damage  : each synapse dies independently with probability d; the order is fixed per
          person, so damage is nested (a synapse lost at 20% is still lost at 40%).
Scaling : every surviving synapse is multiplied by 1 + k*d/(1-d). k=1 restores the mean
          input exactly, k=0 is no compensation (idea: Horn, Ruppin, Usher & Herrmann 1993).
"""
import numpy as np, ctypes, os
N,F,THETA=900,0.10,0.40; A=int(N*F); DT,STEPS=0.1,int(os.environ.get('STEPS',100)); NOISE=0.08; ITEMS=12; SHARE=0.5; OK=0.8
_e=ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'engine.so'))
_p=lambda a:a.ctypes.data_as(ctypes.c_void_p)

def patterns(r,n):
    X=np.zeros((n,N),np.float32)
    for x in X: x[r.choice(N,A,replace=False)]=1
    return X

class Person:
    def __init__(s,seed,load,k):
        r=np.random.default_rng(seed); s.seed,s.load,s.k=seed,load,k
        T=patterns(r,ITEMS); L=np.zeros_like(T); n=int(A*SHARE)
        for i in range(ITEMS):                       # a look-alike shares half its cells with the target
            L[i,r.choice(np.flatnonzero(T[i]),n,replace=False)]=1
            L[i,r.choice(np.flatnonzero(T[i]==0),A-n,replace=False)]=1
        X=np.vstack([T,L,patterns(r,load)])-F
        s.W=(X.T@X/(N*F*(1-F))).astype(np.float32); np.fill_diagonal(s.W,0)
        s.U=r.random((N,N),dtype=np.float32); s.T,s.L=T,L
    def damaged(s,d): return s.W*(s.U>=d)*np.float32(1+s.k*d/(1-d))
    def cue(s,kind,x,r):
        C=np.zeros((ITEMS,N),np.uint8)
        for i in range(ITEMS):
            C[i,r.choice(np.flatnonzero(s.T[i]),int(round(A*x)),replace=False)]=1
            if kind=='lure':                         # plus 30% wrong cells taken from the look-alike
                pool=np.flatnonzero((s.L[i]==1)&(s.T[i]==0)); C[i,r.choice(pool,int(A*.3),replace=False)]=1
        return C
    def battery(s,d,tests,visit=0):
        """-> ok[test,item], latency[test,item] in membrane time constants (nan if recall failed)"""
        W=np.ascontiguousarray(s.damaged(d)); r=np.random.default_rng([s.seed,visit])
        C=np.vstack([s.cue(k,x,r) for k,x in tests]); P=np.vstack([s.T]*len(tests)).astype(np.float32)
        m=np.empty((len(C),STEPS),np.float32)
        _e.run(_p(W),_p(C),_p(P),N,len(C),STEPS,ctypes.c_float(DT),ctypes.c_float(THETA),
               ctypes.c_float(NOISE*np.sqrt(1-(1-DT)**2)),ctypes.c_float(F),ctypes.c_uint64(s.seed*1000+visit),_p(m))
        ok=m[:,-5:].mean(1)>OK; t=((m>OK).argmax(1)+1)*DT
        return ok.reshape(len(tests),-1), np.where(ok,t,np.nan).reshape(len(tests),-1)
