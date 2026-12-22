"""Two challenges to the main result: (1) a tired but undamaged person, (2) uneven damage.
Also tests a tiredness-proof timing score: faint-hint time divided by standard-hint time,
compared with the same ratio at the person's own first visit."""
from analyse import *
u=np.load('uneven.npz')
def run(et,eok,slow=1.,seeds=20):
    acc=eok.sum(-1); acc_r=z['r_ok'].sum(-1); out={}
    for s in range(seeds):
        r=np.random.default_rng(s); pr=speed((300,1,1),.2,r); pe=speed((300,1,1),.2,r); n=lambda x:speed(x.shape,.25,r)
        rt,rb,eb=z['r_t'],b0['r'],b0['e']
        L=lat(rt*pr*n(rt)); R0=lat(rb*pr*n(rb)); E0=lat(eb*pe*n(eb)); E=lat(et*pe[:,None]*slow*n(et))
        f=dict(standard=sens(acc_r[:,0],acc[:,:,0],False),lure=sens(acc_r[:,2],acc[:,:,2],False),
          own=sens(L[:,1]/R0[:,1],E[:,:,1]/E0[:,1][:,None],True),
          ratio=sens((L[:,1]/L[:,0])/(R0[:,1]/R0[:,0]),(E[:,:,1]/E[:,:,0])/(E0[:,1]/E0[:,0])[:,None],True))
        f['both']=f['own']|f['lure']; f['both_ratio']=f['ratio']|f['lure']
        for k,v in f.items(): out[k]=out.get(k,0)+v/seeds
    return out
if __name__=='__main__':
    res={}; r=np.random.default_rng(0); B=[r.integers(0,300,300) for _ in range(1000)]
    for name,et,ok in(('random',z['e_t'][:,:,:3],z['e_ok'][:,:,:3]),('uneven',u['t'],u['ok'])):
        f=run(et,ok); res[name]={k:dict(onset=onset(v),ci=np.nanpercentile([onset(v[b]) for b in B],[2.5,97.5]).tolist(),s=v.mean(0).tolist()) for k,v in f.items()}
        print(name); [print('  %-11s'%k,round(x['onset'],3),np.round(x['ci'],3)) for k,x in res[name].items()]
    res['tired']={}
    for s in(1,1.1,1.2,1.3,1.5):
        f=run(z['e_t'][:,:1,:3],z['e_ok'][:,:1,:3],s); res['tired'][s]={k:float(v.mean()) for k,v in f.items()}; print('tired x',s,{k:round(v,3) for k,v in res['tired'][s].items()})
    json.dump(res,open('controls.json','w'))
