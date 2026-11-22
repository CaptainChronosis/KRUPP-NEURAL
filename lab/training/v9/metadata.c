/* Native unclipped decoder inputs for the exact delta of the baked Q12 channels. */
#include "voices.c"
#include <string.h>
__declspec(dllexport) void meta(const float *c,float *m,int n,int half){
    kr_boot();
    for(int i=0;i<n;++i,c+=5,m+=16){
        if(i && !memcmp(c,c-5,5*sizeof(float))){memcpy(m,m-16,16*sizeof(float));continue;}
        kr_set_controls(c[0],c[1],c[2],c[3]);const KrBank *b=&banks[selected];
        KNMemoryMix mix=kn_static_mix(c[3]);float loc[55],base[54],trim[3];
        kn_decode_mix(&kn_trained_model,&xy_cache[b->cache_index],c[0],c[1],mix,base);
        kr7_local_decode(c[0],c[1],mix,loc);kr8_hop_adjust(c[0],c[1],c[3],trim);
        for(int j=0;j<12;++j)m[j]=base[42+j]+loc[42+j];
        m[12]=loc[54];for(int j=0;j<3;++j)m[13+j]=trim[j];
    }
}
