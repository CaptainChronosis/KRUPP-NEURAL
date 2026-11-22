/* Instantiated from the exact endpoint with float, double and symbolic scalars. */
#define KN_PREFIX(name) kn_step_##name
#include "bridge_step.h"
#undef KN_PREFIX
static inline void scene_step(int voices, KN_REAL *s,const KN_REAL *old,const KN_REAL *frame,
                              const KN_REAL *u,const KN_REAL *share,int half,
                              KN_REAL write[4],KN_REAL *out){
    KN_REAL dot[2]={},square[2]={},kick[2],rad;
    const KN_REAL *b=frame+53*voices;
    for(int v=0;v<voices;++v){
        const KN_REAL *f=frame+53*v;KN_REAL *x=s+26*v,p[2];
        kn_step_modal(x,x+12,x+24,f,u[v],p,half,b[14]);
        for(int j=0;j<2;++j){dot[j]+=f[49+j]*p[j];square[j]+=f[49+j]*f[49+j];}
    }
    KN_REAL *shared=s+26*voices;
    kn_step_network(shared,shared+2,shared+6,shared+12,b,old,dot,square,kick,write,&rad,half);
    KN_REAL sum=0;
    for(int v=0;v<voices;++v){
        KN_REAL *x=s+26*v,bands[3];
        sum+=kn_step_observe(x,x+12,x+24,frame+53*v,kick,rad*share[v],bands,half);
    }
    *out=b[13]*(sum+kn_step_inline(shared+16,b,sum));
}
