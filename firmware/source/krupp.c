#include "krupp.h"
#include "fastmath.h"
#include "iron_step.h"
#include "iron_shape.h"
#ifdef KN_PI32
#define KN_AUDIO __attribute__((section(".audio_text.krupp_iron")))
#else
#define KN_AUDIO
#endif
int kn_validate(const KNModel *m){
    for(unsigned y=0;y<4;++y)for(unsigned x=0;x<4;++x)
        for(unsigned b=0;b<3;++b)for(unsigned k=0;k<4;++k){
            const float *v=m->vertex[y][x][b][k];
            if(!(v[0]>=.4f&&v[0]<=32.f&&v[1]>=.008f&&v[1]<=1.5f&&v[2]>=.08f&&v[2]<=1.5f&&
                 iron_abs(v[3])<=1.f&&iron_abs(v[4])<=.3f&&v[5]>=0.f&&v[5]<=1.f))return 0;
        }
    for(unsigned n=0;n<KN_HEADS;++n){
        const KNHead *h=m->head+n;
        for(unsigned i=0;i<32;++i){
            if(!(iron_abs(h->b1[i])<=64.f))return 0;
            for(unsigned j=0;j<2;++j)if(!(iron_abs(h->w1[i][j])<=64.f))return 0;
        }
        for(unsigned o=0;o<54;++o){
            if(!(iron_abs(h->b2[o])<=64.f))return 0;
            for(unsigned j=0;j<32;++j)if(!(iron_abs(h->w2[o][j])<=64.f))return 0;
        }
    }
    return 1;
}
KNMemoryMix kn_memory_mix(float sweep){return iron_memory_mix(sweep);}
KNReturnTaps kn_return_taps(float rec){return iron_taps(rec);}
static const float *decoded_head(const KNModel *model,KNHeadCache *cache,float x,float y,
                                 unsigned slot,float scratch[KN_OUT]){
    if(!cache){
        iron_decode_head(model->head+slot,x,y,scratch);
        return scratch;
    }
    if(!(cache->valid & (1u<<slot))){
        iron_decode_head(model->head+slot,x,y,cache->q[slot]);
        cache->valid|=1u<<slot;
    }
    return cache->q[slot];
}
void kn_decode_mix(const KNModel *m,KNHeadCache *cache,float x,float y,KNMemoryMix mix,float q[KN_OUT]){
    if(cache && (!cache->valid || cache->x!=x || cache->y!=y)){
        cache->x=x; cache->y=y; cache->valid=0;
    }
    unsigned first=mix.next_weight==1.f ? mix.right : mix.left;
    const float *left=decoded_head(m,cache,x,y,first,q);
    if(mix.next_weight>0.f && mix.next_weight<1.f){
        float scratch[KN_OUT];
        const float *right=decoded_head(m,cache,x,y,mix.right,scratch);
        iron_blend_q(left,right,mix.next_weight,q);
    }else if(left!=q){
        for(unsigned i=0;i<KN_OUT;++i)q[i]=left[i];
    }
}
void kn_cached_shape(const KNModel *m,KNHeadCache *cache,float x,float y,float rec,float sweep,KNShape *s){
    float q[KN_OUT];kn_decode_mix(m,cache,x,y,iron_memory_mix(sweep),q);
    iron_shape_q(m,x,y,rec,sweep,q,s);
}
void kn_shape(const KNModel *m,float x,float y,float rec,float sweep,KNShape *s){kn_cached_shape(m,0,x,y,rec,sweep,s);}
void kn_key(const KNShape *s,float hz,KNFrame *f){iron_key(s,hz,f);}
void kn_reset(KNState *s){*s=(KNState){.age=0u};}
void kn_delay_clear(KNState *s){s->age=s->cursor=0;s->low=s->return_signal=s->return_peak=0.f;}
void kn_scene_frame_q(const KNModel *m,const float c[5],const float q[54],float gate,float strike,KNState *s,KNFrame *f){
    (void)gate;(void)strike;(void)s;
    KNShape shape;iron_shape_q(m,c[0],c[1],c[2],c[3],q,&shape);iron_key(&shape,c[4],f);
}
int kn_scene_frame(const KNModel *m,const float c[5],float gate,float strike,KNState *s,KNFrame *f){
    (void)gate;(void)strike;(void)s;
    if(!(c[4]>=8.f&&c[4]<=12544.f))return 0;
    for(unsigned i=0;i<4;++i)if(!(c[i]>=0.f&&c[i]<=1.f))return 0;
    KNShape shape;kn_shape(m,c[0],c[1],c[2],c[3],&shape);
    iron_key(&shape,c[4],f);return 1;
}
KN_AUDIO void kn_render_line(KNState *s,const KNFrame *f,const float *u,float *out,unsigned n,float line[KN_DELAY]){
    s->return_peak=0.f;
    for(unsigned i=0;i<n;++i)out[i]=iron_step(s,f,iron_clip(u[i],-1.f,1.f),line);
    float level=iron_abs(s->return_peak);
    for(unsigned b=0;b<3;++b)for(unsigned m=0;m<4;++m){
        level=iron_max(level,iron_abs(s->x[b][m]));level=iron_max(level,iron_abs(s->y[b][m]));
    }
    s->level=level;
}
