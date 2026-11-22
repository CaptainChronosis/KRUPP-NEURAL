/* The nominal modal state does not depend on pickups or gain. Preserve its
   entire causal history before returning the tape at the requested window. */
#include <cmath>
#include <algorithm>
#include <array>
#include <vector>
#define KN_REAL float
#define KN_PREFIX(name) kn_step_##name
#define KN_ABS(x) std::abs(x)
#include "bridge_step.h"
extern "C" __declspec(dllexport) void tap(const float *f,const float *u,float *tape,int hops){
    float x[12]={},y[12]={},aux[2]={},fast[2]={},cell[4]={},dc[6]={},hf[4]={};
    const int len[4]={431,853,1543,2293};std::vector<float> line[4];int head[4]={};
    for(int k=0;k<4;++k)line[k].resize(len[k]);
    for(int h=0;h<hops;++h){
        const float *next=f+68*h,*prev=h?next-68:next;
        for(int j=0;j<64;++j){
            int n=h*64+j;float mix=(j+1)/64.f,p[68];
            for(int k=0;k<68;++k){
                float begin=prev[k];bool aperture=k>=48 && k<=50;
                if(aperture && h==0){p[k]=.5f*mix*next[k];continue;}
                if(aperture && h==1)begin*=.5f;
                p[k]=j==63?next[k]:begin+mix*(next[k]-begin);
            }
            float port[2],dot[2],square[2],kick[2],w[4],old[4],rad,bands[3];
            const float *b=p+53;
            kn_step_modal(x,y,aux,p,u[n],port,0,b[14]);
            for(int k=0;k<2;++k){dot[k]=p[49+k]*port[k];square[k]=p[49+k]*p[49+k];}
            for(int k=0;k<4;++k)old[k]=line[k][head[k]];
            kn_step_network(fast,cell,dc,hf,b,old,dot,square,kick,w,&rad,0);
            float out=kn_step_observe(x,y,aux,p,kick,rad,bands,0);
            for(int k=0;k<4;++k){line[k][head[k]]=w[k];if(++head[k]==len[k])head[k]=0;}
            float *d=tape+n*14;for(int k=0;k<12;++k)d[k]=1.55f*x[k];
            // Nominal t<=.004, which makes the H2 observation coefficient zero.
            d[12]=1.2f*(p[49]+p[50])*rad;d[13]=out;
        }
    }
}
