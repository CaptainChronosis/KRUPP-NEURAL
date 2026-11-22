#ifndef KR_IRON_SHAPE_H
#define KR_IRON_SHAPE_H
/* Include iron_step.h, krupp.h and fastmath.h (or provide CUDA equivalents
   fm_{exp2f,log2f,expf,sinf,cosf}). Control-rate preparation only. */
KR_INLINE void iron_decode_head(const KNHead *m,float x,float y,float *q)
{
    float in[2]={2.f*x-1.f,2.f*y-1.f};
    float h[KN_HIDDEN];
    for (unsigned i=0;i<KN_HIDDEN;++i) {
        float v=m->b1[i];
        for (unsigned j=0;j<2;++j) v+=m->w1[i][j]*in[j];
        h[i]=iron_max(v,0.f);
    }
    for (unsigned i=0;i<KN_OUT;++i) {
        float v=m->b2[i];
        for (unsigned j=0;j<KN_HIDDEN;++j) v+=m->w2[i][j]*h[j];
        q[i]=iron_soft(v);
    }
}
KR_INLINE KNMemoryMix iron_memory_mix(float sweep)
{
    /* Absolute five-interval path H0 .. H5, independent of voice history.
       The endpoint belongs to the last interval at its exact right edge. */
    KNMemoryMix mix;
    mix.position=(float)(KN_HEADS-1)*sweep;
    mix.left=(unsigned)mix.position;
    if(mix.left>=KN_HEADS-1)mix.left=KN_HEADS-2;
    mix.right=mix.left+1;
    float w=mix.position-(float)mix.left;
    mix.next_weight=w*w*(3.f-2.f*w);
    return mix;
}
KR_INLINE void iron_blend_q(const float *left,const float *right,float w,float *q)
{
    if(w==1.f) {for(unsigned j=0;j<KN_OUT;++j)q[j]=right[j];return;}
    for(unsigned j=0;j<KN_OUT;++j)q[j]=left[j]+w*(right[j]-left[j]);
}
KR_INLINE void iron_shape_q(const KNModel *model,float x,float y,float rec,float sweep,
                            const float *q,KNShape *shape)
{
    unsigned ix=(unsigned)(x*3.f),iy=(unsigned)(y*3.f);
    if (ix>2) ix=2;
    if (iy>2) iy=2;
    float fx=x*3.f-ix, fy=y*3.f-iy;
    for (unsigned b=0;b<3;++b) {
        for (unsigned m=0;m<4;++m) {
            unsigned i=4*b+m;
            float *p=shape->mode[b][m];
            for (unsigned f=0;f<6;++f) {
                float a=model->vertex[iy][ix][b][m][f],d=model->vertex[iy+1][ix][b][m][f];
                float top=a+fx*(model->vertex[iy][ix+1][b][m][f]-a);
                float bot=d+fx*(model->vertex[iy+1][ix+1][b][m][f]-d);
                p[f]=top+fy*(bot-top);
            }
            if (i) p[KN_RATIO]*=fm_exp2f(.72f*q[i]);
            /* Increased mechanical Q opens a selected band even before the
               first returned sample. Radius remains strictly below unity. */
            /* The lowest bank's fourth partial also retains energy. It stays
               outside the instantaneous contact pair, so a bowed body can
               sustain this overtone while contact exchanges other modes. */
            float extension=.45f+1.6f*(m==1+b%3)+1.20f*(b==0 && m==3);
            p[KN_T60]*=fm_exp2f(1.55f*q[12+i])*(1.f+rec*extension);
            p[KN_GAIN]*=1.f+.65f*q[24+i];
            /* Absolute signed authority: a nearly silent mode in the old
               grid can carry the entire learned crossing after fitting. */
            p[KN_READOUT]=p[KN_READOUT]*(1.f+.4f*q[24+i])+.82f*q[42+i];
        }
        shape->loop[b]=1.f+.65f*q[36+b];
        shape->colour[b]=1.f+.7f*q[39+b];
    }
    shape->rec=rec; shape->sweep=sweep;
}
KR_INLINE void iron_key(const KNShape *shape,float hz,KNFrame *out)
{
    const float key=fm_log2f(hz/293.6647679174f);
    float pickup_norm=0.f;
    for (unsigned b=0;b<3;++b) {
        for (unsigned m=0;m<4;++m) {
            const float *p=shape->mode[b][m];
            float freq=(!b&&!m) ? hz : 293.6647679174f*p[KN_RATIO]*fm_exp2f(key*p[KN_TRACK]);
            float omega=(6.283185307179586f/44100.f)*(freq>19845.f ? 19845.f : freq);
            float radius=fm_expf(-6.907755279f/(44100.f*p[KN_T60]));
            float sine=fm_sinf(omega), cosine=fm_cosf(omega), *v=out->mode[b][m];
            v[KN_A]=radius*cosine; v[KN_B]=radius*sine;
            if (m==1u+b) {
                /* A short contact receiver at this actual decoded frequency. */
                float loss=.027f+.039f*shape->colour[b];
                out->contact[b][0]=(1.f-loss)*cosine;
                out->contact[b][1]=(1.f-loss)*sine;
                out->contact[b][2]=loss;
            }
            v[KN_G]=p[KN_GAIN]; v[KN_C]=p[KN_READOUT];
            v[KN_K]=(!b&&!m)?0.f:.35f*sine*p[KN_PULL];
            const float receive=(m&1u?-.85f:1.f)*shape->colour[b];
            v[KN_RECEIVE]=(1.f-radius)*receive;
            pickup_norm+=iron_abs(v[KN_C]*receive);
        }
        out->loop[b]=shape->rec*.060f*shape->loop[b];
    }
    /* Reserve headroom for the short contact resonators. Unlike the long
       receivers, whose gains must scale with tiny pole losses, their broader
       bandwidth admits a substantial incident wave on a moving gesture. */
    float normalize=.50f/(1.55f*iron_max(1.f,pickup_norm));
    for(unsigned b=0;b<3;++b)for(unsigned m=0;m<4;++m)out->mode[b][m][KN_RECEIVE]*=normalize;
    out->return_gain=.86f*shape->rec;
    out->taps=iron_taps(shape->rec);
    out->sweep=shape->sweep; out->rec=shape->rec;
}
#endif
