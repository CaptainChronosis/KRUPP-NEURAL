#define KN9_EXPORTED_FIELD 1
#define KN9_REGISTER_FIELD 1
#include "bridge.h"
#include <stddef.h>
#ifndef KN_PI32
#include <string.h>
#else
extern void *memset(void *,int,size_t);
extern void *memcpy(void *,const void *,size_t);
#endif
#include "bridge_field.h"
#ifdef KN_PI32
#include "fastmath.h"
#define KN_EXP2 fm_exp2f
#define KN_SIN fm_sinf
#define KN_COS fm_cosf
#define KN_SQRT fm_sqrtf
#define KN_HOT __attribute__((section(".audio_text.kn_bridge")))
#else
#include <math.h>
#define KN_EXP2 exp2f
#define KN_SIN sinf
#define KN_COS cosf
#define KN_SQRT sqrtf
#define KN_HOT
#endif
#define KN_REAL float
#define KN_PREFIX(name) kn_wave_##name
#define KN_ABS(value) __builtin_fabsf(value)
#define KN_INLINE static inline __attribute__((always_inline))
#include "bridge_step.h"
#ifdef KN9_EXPORTED_FIELD
#define KN9_FIELD_EXP2 KN_EXP2
#ifdef KN_PI32
#define KN9_FIELD_LOG2 fm_log2f
#else
#define KN9_FIELD_LOG2 log2f
#endif
#include "kn9_field.h"
#endif

static const unsigned lengths[2][4]={{431,853,1543,2293},{216,427,772,1147}};
static const unsigned offsets[2][4]={{0,431,1284,2827},{0,216,643,1415}};

static float unit(float x) {return x < 0.f ? 0.f : x > 1.f ? 1.f : x;}
static float ease(float x) {x=unit(x); return x*x*(3.f-2.f*x);}
static inline __attribute__((always_inline)) float magnitude(float x) {return x < 0.f ? -x : x;}

void kn9_read_aux(float x,float y,float k3,float k4,float out[4])
{
#ifdef KN9_EXPORTED_FIELD
    kn9_field(x,y,k3,k4,out);
#else
    /* Neutral fixture used by the independent equation/gradient bench. */
    (void)x;(void)y;(void)k4;
    float h=ease((127.f*k3-30.f)/97.f);
    out[0]=1.f-.25f*h; out[1]=1.f-.175f*h;
    out[2]=.32f*h; out[3]=KN_EXP2(.1f*h);
#endif
}

float kn9_register_gain(float x,float y,float hz)
{
#ifdef KN9_REGISTER_FIELD
    return kn9_register(x,y,hz);
#else
    (void)x;(void)y;(void)hz;
    return 1.f;
#endif
}

void kn_bridge_panel(KNBridge *b,float x,float y,float k3,unsigned n,int half)
{
    float p[3]={x,y,k3}, travel=0.f;
    for(unsigned i=0;i<3;++i) {
        float step=magnitude(p[i]-b->previous_panel[i]);
        if(step>travel)travel=step;
        b->previous_panel[i]=p[i];
    }
    if(!b->panel_valid) {travel=0.f;b->panel_valid=1;}
    float release=n==64u?.984004343f:KN_EXP2(-1.44269504089f*(float)n/3969.f);
    b->motion=release*b->motion+travel;
    float pole=1.f-.0002f*ease((b->motion-.1f)/.3f);
    b->retention=half?pole*pole:pole;
}

static void cubic(float x, int index[4], float w[4])
{
    float scaled=8.f*unit(x);
    int base=(int)scaled;
    float t=scaled-base, u=1.f-t;
    w[0]=u*u*u/6.f; w[3]=t*t*t/6.f;
    w[1]=(4.f-6.f*t*t+3.f*t*t*t)/6.f;
    w[2]=1.f-w[0]-w[1]-w[3];
    for (int k=0;k<4;++k) {
        int p=base+k-1;
        index[k]=p<0?0:p>8?8:p;
    }
}

void kn_bridge_reset_board(KNBridge *board)
{
    /* Ring contents become valid again individually on first wrap. */
    memset(board,0,offsetof(KNBridge,ring));
}

void kn_bridge_reset_voice(KNBridgeVoice *voice) {memset(voice,0,sizeof(*voice));}

static void tuning_field(const float panel[4], unsigned half, float tangents[2], float b[12])
{
    const float fs=half?22050.f:44100.f;
    float x=unit(panel[0]), y=unit(panel[1]), control=127.f*unit(panel[2]);
    float nominal=ease(control/30.f), hot=ease((control-30.f)/97.f);
    float spectral[4]={0}, wx[4],wy[4];
    int ix[4],iy[4];
    cubic(x,ix,wx); cubic(y,iy,wy);
    for (unsigned j=0;j<4;++j) for (unsigned i=0;i<4;++i) {
        float weight=wx[i]*wy[j];
        const float *knot=kn_bridge_field[iy[j]][ix[i]];
        for (unsigned k=0;k<4;++k) spectral[k]+=weight*knot[k];
    }
    for (unsigned band=0;band<2;++band) {
        float spread=unit(spectral[2*band+1]);
        float octave=spectral[2*band]+(band?.14f:-.17f)*hot;
        float center=KN_EXP2(octave);
        float bw=center*(.14f+.24f*spread+.05f*(1.f-hot));
        float angle=6.28318530718f*center/fs;
        float a=KN_EXP2(-9.06472028365f*bw/fs);
        b[4*band]=KN_COS(angle);
        b[4*band+1]=KN_SIN(angle);
        b[4*band+2]=a;
        b[4*band+3]=KN_SQRT(1.f-a*a);
        /* Tangent of half the junction angle. Use a stronger, unforced-passive
         * opening above nominal with a nonzero slope through most of the dial. */
        tangents[band]=(half?1.41421356237f:1.f)*
            (.004f*nominal + hot*((band?.055f:.045f)+.05f*spread));
    }
    float t60=.22f+.38f*hot+.16f*unit(spectral[1]);
    for (unsigned k=0;k<4;++k)
        b[8+k]=KN_EXP2(-9.96578428466f*(float)lengths[half][k]/(fs*t60));
}

static void prepare_voice(const float f57[57], const float panel[4], unsigned half,
                          float f[53], float b[15])
{
    for (unsigned m=0;m<12;++m) {
        float a=f57[m], q=f57[12+m], taper=1.f;
        if (half) {
            /* Suppress frequencies above the useful reduced-rate passband before
             * doubling the pole angle. Quench unsupported modes' stored motion. */
            float radius=KN_SQRT(a*a+q*q);
            taper=ease((a/(radius+1.e-12f)-.0911f)/(.2845f-.0911f));
            f[m]=taper*(a*a-q*q);
            f[12+m]=taper*(2.f*a*q);
            f[24+m]=2.f*taper*f57[24+m];
        } else {
            f[m]=a; f[12+m]=q; f[24+m]=f57[24+m];
        }
        f[36+m]=taper*f57[36+m];
    }
    f[48]=f57[55];
    float aux[4];
    if(f57[52]==panel[0] && f57[53]==panel[1] && f57[54]==9.f+panel[3] && f57[56]==panel[2])
        memcpy(aux,f57+48,sizeof(aux));
    else kn9_read_aux(panel[0],panel[1],panel[2],panel[3],aux);
    f[51]=aux[0]; f[52]=aux[1];
    b[12]=aux[2]; b[13]=aux[3]; b[14]=1.f;
}

void kn_bridge_prepare(const float f57[57], const float panel[4], int half_rate,
                       float f[53], float b[15])
{
    tuning_field(panel,half_rate!=0,f+49,b);
    prepare_voice(f57,panel,half_rate!=0,f,b);
}

static inline __attribute__((always_inline)) void slew(float *current,float *target,float *delta,const float *next,
                 unsigned values,unsigned n,unsigned *remaining,unsigned *first,unsigned *end)
{
    unsigned changed=0;
    while (changed<values && target[changed]==next[changed]) ++changed;
    if (changed==values) return;
    *first=0; *end=values;
    while (*first<*end && current[*first]==next[*first]) ++*first;
    while (*end>*first && current[*end-1]==next[*end-1]) --*end;
    /* A retarget may also cancel an in-flight ramp back at its current value. */
    for (unsigned k=0;k<values;++k) {
        target[k]=next[k];
        if (k>=*first && k<*end) delta[k]=(target[k]-current[k])/(float)n;
    }
    *remaining=*first<*end?n:0;
}

static void set_prepared_body(KNBridgeVoice *v,const float next[53],int half_rate)
{
    unsigned hop=half_rate?32u:64u;
    if (!v->initialized) {
        memcpy(v->current,next,sizeof(v->current));
        v->current[48]=v->current[49]=v->current[50]=0.f;
        v->initialized=1;
        memcpy(v->target,v->current,sizeof(v->target));
        slew(v->current,v->target,v->delta,next,53,2*hop,&v->remaining,&v->ramp_first,&v->ramp_end);
    } else {
        slew(v->current,v->target,v->delta,next,53,hop,&v->remaining,&v->ramp_first,&v->ramp_end);
    }
}

void kn_bridge_target_prepared(KNBridgeVoice *v,const float physical[53],const float tuning[15],int half_rate)
{
    memcpy(v->board_target,tuning,sizeof(v->board_target));
    set_prepared_body(v,physical,half_rate);
}

void kn_bridge_target(KNBridgeVoice *v,const float f57[57],float x,float y,
                      float k3,float k4,int half_rate)
{
    float next[53], panel[4]={x,y,k3,k4};
#ifdef KN_PI32
    /* Single audio owner. Other voices playing the same panel need only the body
     * conversion. The standalone preparation entry point remains reentrant. */
    static int valid, previous_rate;
    static float previous[3], tangents[2], board[12];
    if (!valid || previous_rate!=half_rate || previous[0]!=x || previous[1]!=y || previous[2]!=k3) {
        tuning_field(panel,half_rate!=0,tangents,board);
        previous[0]=x; previous[1]=y; previous[2]=k3;
        previous_rate=half_rate; valid=1;
    }
    next[49]=tangents[0]; next[50]=tangents[1];
    memcpy(v->board_target,board,sizeof(board));
    prepare_voice(f57,panel,half_rate!=0,next,v->board_target);
#else
    kn_bridge_prepare(f57,panel,half_rate,next,v->board_target);
#endif
    set_prepared_body(v,next,half_rate);
}

static inline __attribute__((always_inline)) void advance(float *current,const float *delta,const float *target,
                           unsigned first,unsigned end,unsigned *remaining)
{
    if (*remaining==0) return;
    if (--*remaining==0) {
        for (unsigned k=first;k<end;++k) current[k]=target[k];
    } else for (unsigned k=first;k<end;++k) current[k]+=delta[k];
}

KN_HOT void kn_bridge_render(KNBridge *b,KNBridgeVoice *voices[],const float *exc[],
                             float *out[],unsigned count,unsigned n,int half_rate,int flags)
{
    if (count>KN_BRIDGE_VOICES || !n) return;
    const unsigned half=half_rate!=0;
    if (count) {
        /* All voices read the common panel. The shared body stays charged
         * through additions, releases and note steals. */
        float next[15];
        memcpy(next,voices[0]->board_target,sizeof(next));
        if(b->panel_valid)next[14]=b->retention;
        if (!b->initialized) {
            memcpy(b->current,next,sizeof(b->current));
            memcpy(b->target,next,sizeof(b->target));
            b->initialized=1;
        } else slew(b->current,b->target,b->delta,next,15,half?32:64,&b->remaining,&b->ramp_first,&b->ramp_end);
    } else if (!b->initialized) return;
    float share=count?1.f/(float)count:0.f;
    float weight=(flags&KN_BRIDGE_MUTE_RADIATION)?0.f:share;
    const float fx_target=(flags&4)?1.f:0.f;
    float fx_delta=(fx_target-b->drive_mix)/(float)n;
    for (unsigned v=0;v<count;++v) voices[v]->return_peak=0.f;
    for (unsigned i=0;i<n;++i) {
        float dot[2]={0},tt[2]={0},old[4],write[4],kick[2],rad;
        b->drive_mix=(i+1==n)?fx_target:b->drive_mix+fx_delta;
        advance(b->current,b->delta,b->target,b->ramp_first,b->ramp_end,&b->remaining);
        for (unsigned v=0;v<count;++v) {
            KNBridgeVoice *voice=voices[v];
            float *f=voice->current, p[2];
            advance(f,voice->delta,voice->target,voice->ramp_first,voice->ramp_end,&voice->remaining);
            float force=exc[v][i];
            if(b->drive_mix>0.f) {
                float pushed=1.12f*force/(1.f+1.5f*magnitude(force));
                force+=b->drive_mix*(pushed-force);
            }
            kn_wave_modal(voice->x,voice->y,voice->aux,f,force,p,half,b->current[14]);
            for (unsigned j=0;j<2;++j) {
                dot[j]+=f[49+j]*p[j];
                tt[j]+=f[49+j]*f[49+j];
            }
        }
        for (unsigned j=0;j<4;++j)
            old[j]=b->age>=lengths[half][j]?b->ring[offsets[half][j]+b->position[j]]:0.f;
        kn_wave_network(b->fast,b->cell,b->dc,b->hf,b->current,old,dot,tt,kick,write,&rad,half);
        /* Dissipative soft termination on the returning short board waves. */
        if(b->drive_mix>0.f)for(unsigned j=0;j<2;++j) {
            float wave=b->fast[j];
            b->fast[j]=wave/(1.f+2.5f*b->drive_mix*magnitude(wave));
        }
        if (flags&KN_BRIDGE_BREAK_RETURN)
            for (unsigned j=0;j<2;++j) kick[j]=-2.f*dot[j]/(1.f+tt[j]);
        for (unsigned j=0;j<4;++j) {
            b->ring[offsets[half][j]+b->position[j]]=write[j];
            if (++b->position[j]==lengths[half][j]) b->position[j]=0;
        }
        if (b->age<KN_BRIDGE_RING) ++b->age;
        float observed=0.f;
        for (unsigned v=0;v<count;++v) {
            KNBridgeVoice *voice=voices[v];
            float *f=voice->current;
            out[v][i]=kn_wave_observe(voice->x,voice->y,voice->aux,f,kick,rad*weight,voice->band,half);
            observed+=out[v][i];
            voice->returned=f[49]*kick[0]+f[50]*kick[1];
            float amount=magnitude(voice->returned);
            if (amount>voice->return_peak) voice->return_peak=amount;
        }
        float correction=share*kn_wave_inline(b->phase,b->current,observed);
        /* The shared soundboard also radiates through an asymmetric
         * contact pickup. Its rectified component is DC-blocked. */
        if(b->drive_mix>0.f) {
            float a=magnitude(observed);
            float tube=observed*(1.f+.70f*observed/(.008f+a))/(1.f+2.5f*a);
            float difference=tube-observed;
            b->fx_dc+=(half?.0057f:.00285f)*(difference-b->fx_dc);
            correction+=share*b->drive_mix*(difference-b->fx_dc);
        } else b->fx_dc=0.f;
        for(unsigned v=0;v<count;++v) {
            KNBridgeVoice *voice=voices[v];
            out[v][i]=b->current[13]*(out[v][i]+correction);
            if(magnitude(out[v][i])>1.e-6f)voice->quiet=0;
            else if(voice->quiet<8192u)++voice->quiet;
        }
    }
    for (unsigned v=0;v<count;++v) {
        KNBridgeVoice *voice=voices[v];
        voice->age+=n;
        float peak=voice->return_peak;
        for (unsigned j=0;j<12;++j) {
            float x=magnitude(voice->x[j]), y=magnitude(voice->y[j]);
            if (x>peak) peak=x;
            if (y>peak) peak=y;
        }
        for (unsigned j=0;j<2;++j) if (magnitude(voice->aux[j])>peak) peak=magnitude(voice->aux[j]);
        voice->level=peak;
    }
}

#ifdef KN_BRIDGE_HOST
void kn_bridge_audit(const float *frames,const float *controls,const float *source,
                     float *out,int samples,int flags)
{
    KNBridge b;
    KNBridgeVoice voice;
    KNBridgeVoice *v[]={&voice};
    kn_bridge_reset_board(&b);
    kn_bridge_reset_voice(&voice);
    for (int offset=0;offset<samples;offset+=64) {
        const float *c=controls+(offset/64)*4;
        kn_bridge_target(&voice,frames+(offset/64)*57,c[0],c[1],c[2],c[3],0);
        unsigned n=samples-offset>64?64u:(unsigned)(samples-offset);
        kn_bridge_panel(&b,c[0],c[1],c[2],n,0);
        const float *exc[]={source+offset};
        float *y[]={out+offset};
        kn_bridge_render(&b,v,exc,y,1,n,0,flags);
    }
}
#endif
