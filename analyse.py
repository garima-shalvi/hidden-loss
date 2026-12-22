"""Turns raw recall trials into test scores, sets limits on the reference cohort, scores the other."""
import numpy as np, json
import sys; SHORT=len(sys.argv)>1; z=np.load('raw60.npz' if SHORT else 'raw.npz'); b0=np.load('base.npz'); D=z['D']; nm=['strong','faint','lure','f50','f60','f65','f80']
CENS=10.0  # failed recall: no latency; a person with no correct item is scored at the time limit
def lat(t): 
    with np.errstate(all='ignore'):
        import warnings; warnings.simplefilter('ignore'); m=np.nanmean(t,-1)
    return np.where(np.isnan(m),CENS,m)
def speed(shape,cv,r): s=np.sqrt(np.log(1+cv**2)); return np.exp(r.normal(-s*s/2,s,shape))
def sens(ref,x,hi): # limit = worst 5% of reference; strict, with tie-randomisation avoided (conservative)
    if hi: c=np.quantile(ref,.95); return x>c
    c=np.quantile(ref,.05); return x<c
def scores(person_cv=.20,trial_cv=.25,seed=1,j=1):
    r=np.random.default_rng(seed); rt,et=z['r_t'],z['e_t']
    pr,pe=speed((len(rt),1,1),person_cv,r),speed((len(et),1,1,1),person_cv,r)
    L=lat(rt*pr*speed(rt.shape,trial_cv,r)); E=lat(et*pe*speed(et.shape,trial_cv,r))
    R0=lat(b0['r']*pr*speed(b0['r'].shape,trial_cv,r)); E0=lat(b0['e']*pe[:,0]*speed(b0['e'].shape,trial_cv,r))  # earlier visits
    return L,E,R0,E0
ro,eo=z['r_ok'].sum(-1),z['e_ok'].sum(-1)
def flags(person_cv=.20,trial_cv=.25,seed=1,j=1):
    L,E,R0,E0=scores(person_cv,trial_cv,seed)
    o={}
    for i,n in enumerate(nm[:3]): o['acc_'+n]=sens(ro[:,i],eo[:,:,i],False)
    for i,n in enumerate(nm[:3]): o['lat_'+n]=sens(L[:,i],E[:,:,i],True)
    o['cost']=sens(L[:,j]/L[:,0],E[:,:,j]/E[:,:,0],True)
    o['own']=sens(L[:,j]/R0[:,j],E[:,:,j]/E0[:,j][:,None],True)
    o['both']=o['own']|o['acc_lure']
    return o
def onset(f,level=.5):      # damage at which half the cohort is flagged (linear interpolation)
    s=f.mean(0); i=np.argmax(s>=level)
    if s[i]<level: return np.nan
    return float(D[i]) if i==0 else float(D[i-1]+(level-s[i-1])/(s[i]-s[i-1])*(D[i]-D[i-1]))
def avg(**k):               # average over 20 draws of the human-speed noise
    fs=[flags(seed=s,**k) for s in range(20)]; return {n:np.mean([f[n] for f in fs],0) for n in fs[0]}
if __name__=='__main__':
    f=avg(); r=np.random.default_rng(0); n=len(eo); out={'D':D.tolist(),'n':n}
    boot=[r.integers(0,n,n) for _ in range(1000)]
    print('reference accuracy',ro[:,:3].mean(0),'5% limits',np.quantile(ro[:,:3],.05,axis=0)); print('D',D)
    for k,v in f.items():
        on=onset(v); b=[onset(v[i]) for i in boot]; out[k]=dict(s=v.mean(0).round(3).tolist(),onset=on,ci=np.nanpercentile(b,[2.5,97.5]).tolist())
        print('%-11s %.3f [%.3f %.3f]'%(k,on,*out[k]['ci']),(v.mean(0)*100).round().astype(int))
    for k in('lat_strong','lat_faint','cost','own','acc_lure','both'):
        d=[onset(f['acc_strong'][i])-onset(f[k][i]) for i in boot]; out['lead_'+k]=[onset(f['acc_strong'])-onset(f[k]),*np.percentile(d,[2.5,97.5])]
        print('lead',k,np.round(out['lead_'+k],3))
    print('mean strong acc',eo[:,:,0].mean(0).round(2)); print('mean faint acc',eo[:,:,1].mean(0).round(2))
    raw=lat(z['e_t']); print('median faint lat',np.median(raw[:,:,1],0).round(2))
    out.update(acc=eo[:,:,0].mean(0).tolist(),acc_f=eo[:,:,1].mean(0).tolist(),med=np.median(raw[:,:,1],0).tolist(),q=np.percentile(raw[:,:,1],[25,75],axis=0).tolist(),med_s=np.median(raw[:,:,0],0).tolist())
    perfect=eo[:,:,0]==12
    for i in(4,6,8,10,12): print('loss',D[i],'still 12/12:',perfect[:,i].mean().round(3),' of those flagged own',f['own'][perfect[:,i],i].mean().round(3),'faint',f['lat_faint'][perfect[:,i],i].mean().round(3))
    out['perfect']=perfect.mean(0).tolist(); out['own_perfect']=[float(f['own'][perfect[:,i],i].mean()) for i in range(13)]
    print('--- compensation tertiles'); q=np.quantile(z['e_k'],[1/3,2/3]); g=np.digitize(z['e_k'],q); out['tert']=[]
    for a in range(3):
        m=g==a; row=[onset(f[k][m]) for k in('acc_strong','lat_faint','own','acc_lure','both')]; out['tert'].append(row); print(a,np.round(row,3))
    print('--- noise sensitivity (own / faint / acc)'); out['sensi']=[]
    for p in(.1,.2,.3):
        for t in(.15,.25,.4): 
            x=avg(person_cv=p,trial_cv=t); row=[p,t]+[onset(x[k]) for k in('lat_faint','own','acc_strong')]; out['sensi'].append(row); print(np.round(row,3))
    print('--- cue strength sweep, own-baseline onset'); out['sweep']=[]
    for x,j in((.5,3),(.55,1),(.6,4),(.65,5),(.7,0),(.8,6)):
        a=avg(j=j); row=[x,onset(a['own']),float(ro[:,j].mean())]; out['sweep'].append(row); print(np.round(row,3))
    print('--- fixed compensation'); gt=lat(z['g_t']); go=z['g_ok'].sum(-1); out['fixed']=[]
    for i,k in enumerate(z['ks']):
        print(k,'acc',go[i,:,:,0].mean(0).round(1),'faint',np.median(gt[i,:,:,1],0).round(2)); out['fixed'].append(dict(k=float(k),acc=go[i,:,:,0].mean(0).tolist(),t=np.median(gt[i,:,:,1],0).tolist()))
    json.dump(out,open('results_short.json' if SHORT else 'results.json','w'))
