"""Mean-field prediction of recall time from a partial hint. No fitted parameters.
Target cells form two groups: those shared with the stored look-alike (extra support) and those not.
Noise = neural noise + crosstalk from other memories + randomness of which synapses died."""
import numpy as np, json
from math import erf,sqrt
Phi=lambda x:.5*(1+erf(x/sqrt(2)))
def latency(d,k,load,x,theta=.4,F=.1,N=900,A=90,noise=.08,dt=.02):
    c=1+k*d/(1-d); g=(1-d)*c; M=load+24; fs=fn=x; u=np.array([[1.,1.],[0.,0.]]); t=0.   # u[cued?][shared, not shared]
    while t<10:
        m=(fs+fn)/2; mL=.5*fs-.5*fn*F/(1-F)
        drive=g*np.array([(1-F)*(m+mL),(1-F)*m-F*mL])
        var=c*c*A*m*((1-d)*M/N**2+((1-F)/(N*F))**2*d*(1-d))
        u+=dt*(drive-u); t+=dt
        s=sqrt(noise**2*(1-np.exp(-2*t))+var*(1-np.exp(-t))**2)
        fs,fn=[x*Phi((u[0,i]-theta)/s)+(1-x)*Phi((u[1,i]-theta)/s) for i in(0,1)]
        if (fs+fn)/2>.8: return t
    return 10.
if __name__=='__main__':
    D=np.round(np.arange(0,.81,.05),2); R=json.load(open('results.json')); R['theory']=[]
    for row in R['fixed']:
        y=[latency(d,row['k'],90,50/90) for d in D]; R['theory'].append(y)
        sel=[i for i in range(17) if row['acc'][i]>11.5]
        a,b=np.array(y)[sel],np.array(row['t'])[sel]; print(row['k'],'theory',a.round(2),'sim',b.round(2),'mean abs err %.1f%%'%(100*np.mean(abs(a/a[0]-b/b[0]))))
    json.dump(R,open('results.json','w'))
