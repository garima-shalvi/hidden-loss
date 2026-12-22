// Leaky threshold-unit dynamics; cols[j*N+i] = weight from neuron j to neuron i.
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <stdlib.h>
static uint64_t z; static inline uint64_t nx(void){z^=z<<13;z^=z>>7;z^=z<<17;return z;}
#define TB 1048576
static float tab[TB+2048]; static int ready=0;
static void fill(void){uint64_t k=z;z=88172645463325252ULL;for(int i=0;i<TB;i+=2){double a=((nx()>>11)+1)/9007199254740993.0,b=(nx()>>11)/9007199254740992.0,r=sqrt(-2*log(a));tab[i]=r*cos(6.283185307*b);tab[i+1]=r*sin(6.283185307*b);}
 memcpy(tab+TB,tab,2048*sizeof(float));z=k;ready=1;}
// out[it*steps+t] = overlap of item it with its target at step t
void run(const float*cols,const uint8_t*cue,const float*pat,int N,int items,int steps,float dt,float theta,float sd,float F,uint64_t seed,float*out){
  z=seed*2654435769ULL+1234567; if(!ready)fill(); for(int i=0;i<20;i++)nx();
  float*u=malloc(N*4),*h=malloc(N*4);uint8_t*S=malloc(N);
  for(int q=0;q<items;q++){const uint8_t*c=cue+q*N;const float*p=pat+q*N;
    for(int i=0;i<N;i++){S[i]=c[i];u[i]=c[i];}
    for(int t=0;t<steps;t++){memset(h,0,N*4);
      for(int j=0;j<N;j++)if(S[j]){const float*w=cols+(size_t)j*N;for(int i=0;i<N;i++)h[i]+=w[i];}
      const float*g=tab+(nx()>>20)%TB;float m=0;
      for(int i=0;i<N;i++){u[i]+=dt*(h[i]-u[i])+sd*g[i];S[i]=u[i]>theta;m+=S[i]*(p[i]-F);}
      out[q*steps+t]=m/(N*F*(1-F));}}
  free(u);free(h);free(S);}
