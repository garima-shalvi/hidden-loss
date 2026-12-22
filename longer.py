"""How long must the test be? Every timed item is answered m times, each with fresh response noise.
(Network noise is not redrawn, so this covers response noise only.)"""
from controls import *
def many(t,m,pers,r):
    return np.mean([lat(t*pers*speed(t.shape,.25,r)) for _ in range(m)],0)
def go(et,eok,m,slow=1.,seeds=20):
    o={}
    for s in range(seeds):
        r=np.random.default_rng(100+s); pr=speed((300,1,1),.2,r); pe=speed((300,1,1),.2,r)
        L,R0,E0,E=many(z['r_t'],m,pr,r),many(b0['r'],m,pr,r),many(b0['e'],m,pe,r),many(et,m,pe[:,None]*slow,r)
        ra=sens((L[:,1]/L[:,0])/(R0[:,1]/R0[:,0]),(E[:,:,1]/E[:,:,0])/(E0[:,1]/E0[:,0])[:,None],True)
        lu=sens(z['r_ok'].sum(-1)[:,2],eok.sum(-1)[:,:,2],False)
        for k,v in(('ratio',ra),('both_ratio',ra|lu)): o[k]=o.get(k,0)+v/seeds
    return o
if __name__=='__main__':
    C=json.load(open('controls.json')); C['longer']=[]; r=np.random.default_rng(0); B=[r.integers(0,300,300) for _ in range(1000)]
    for m in(1,2,4,8):
        a=go(z['e_t'][:,:,:3],z['e_ok'][:,:,:3],m); b=go(u['t'],u['ok'],m); t=go(z['e_t'][:,:1,:3],z['e_ok'][:,:1,:3],m,1.2)
        row=dict(m=m,ratio=onset(a['ratio']),both=onset(a['both_ratio']),ci=np.percentile([onset(a['both_ratio'][i]) for i in B],[2.5,97.5]).tolist(),uneven=onset(b['both_ratio']),tired=float(t['both_ratio'].mean()),healthy=float(a['both_ratio'][:,0].mean()),s=a['both_ratio'].mean(0).tolist())
        C['longer'].append(row); print({k:np.round(v,3).tolist() for k,v in row.items() if k!='s'})
    json.dump(C,open('controls.json','w'))
