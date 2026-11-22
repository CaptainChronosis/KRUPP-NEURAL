#include "voices.h"
#include "exciter.h"
#include "fastmath.h"
#define KR_INCLUDE_TERRAIN 2
#include "krupp_model.h"
#include "iron_body.h"
#include "iron_step.h"
#include "iron_shape.h"
#ifdef KR_RESONANT_V6
#if !defined(KR_MEMORY_SWEEP_LINEAR) || KR_MEMORY_SWEEP_LINEAR != 1
#error "Export v6 weights for the static linear MEMORY SWEEP endpoint"
#endif
#include "bridge.h"
#include "v8_hop.h"
#include "temperature.h"
#define kr_specimen_mix kn_static_mix
#include "v7_atlas.h"
#include "v7_atlas_decoder.h"
#include "tone_modes.h"
typedef struct {
    KNBridgeVoice core;
    KNFrame frame;
    unsigned revision;
    float frequency;
} KrRecurrentWork;
#else
#define kr_specimen_mix iron_memory_mix
#endif

float kr_plate_pickup(unsigned branch)
{
    if (branch>=3) return 0.f;
    return kn_trained_model.vertex[1][1][branch][1][KN_READOUT];
}
#include "telemetry.h"

typedef struct {

    KrExciter source;
    float *delay;
#ifdef KR_RESONANT_V6
    KrRecurrentWork *work;
#endif
    uint32_t age,released;
    uint16_t owner;
    uint8_t active, key, layer, held;
    float gate, attack;
} KrVoice;

typedef struct { unsigned key; KNFrame view; float physical[KN_BRIDGE_FRAME],tuning[KN_BRIDGE_TUNING]; } KrPreparedKey;
/* Two complete banks. Only foreground builds the inactive bank. The audio ISR
 * has exclusive ownership of voices, and foreground cannot interrupt it. */
typedef struct {
#ifdef KR_RESONANT_V6
    float decoded[KN_OUT],v7_gain,pickup[3],v9_aux[4];
    KNShape shape;
    KrPreparedKey cached[KR_DEFAULT_CAP];
    unsigned cached_count,cached_glo;
#else
    KNShape shape;
    KNFrame frame[128];
#endif
    float x,y,rec,sweep;
    unsigned revision,cache_index,panel_modes;
} KrBank;
static KNHeadCache xy_cache[2] __attribute__((section(".pool.iron_frames")));
static KrBank banks[2] __attribute__((section(".pool.iron_frames")));
/* Each keyed slot and the independent release spill own a different line.
   Voice transfers swap this pointer. No audio interrupt clears or copies it. */
#ifdef KR_RESONANT_V6

static KrRecurrentWork recurrent_work[KR_DEFAULT_CAP] __attribute__((section(".pool.iron_history")));
#else
static float lines[KR_MAX][KN_DELAY] __attribute__((section(".pool.iron_delay")));
#endif
#ifdef KR_PRIVATE_SPILL
static KrVoice spill;
#endif
static KrBodyLine body_line __attribute__((section(".pool.iron_body")));
static KrBodyHead body_head;
static volatile unsigned selected;
static float hz[128];
static KrVoice voices[KR_DEFAULT_CAP];
static KrEvent events[KR_QSIZE];
static volatile unsigned head, tail, panic_serial;
static unsigned seen_panic, sequence, throttle;
static unsigned stopped=1, last_focus_age, last_ui_active;
static volatile unsigned publication;
static KrDisplay display[2];
static int valid_model;
static float master_gain;
#define KR_BENCH_PRIVATE 1
#define KR_HIFI_CAP 3
#define KR_GLO_CAP 7
#include "bridge_mode.inc"
#include "line_output.h"
/* pi32's direct branch cannot reach the SRAM hot section from mapped flash. */
#ifdef KR_RESONANT_V6
static __typeof__(kn_bridge_render) *volatile render_hot=kn_bridge_render;
#else
static void (*volatile render_hot)(KNState *, const KNFrame *, const float *, float *, unsigned, float *) = kn_render_line;
#endif
volatile KrStats kr_stats;
#define KR_BARRIER() __asm__ volatile("" ::: "memory")
#include "output_analyzer.h"
#include "cache_bench.inc"

static unsigned kr_next_modes;
static float kr_env_mix;
void kr_panel_modes(unsigned bits) {kr_next_modes=bits&15u;}
static void kr_prime_keys(KrBank *bank);
static void kr_set_controls(float x,float y,float rec,float sweep)
{
    if (!valid_model) return;
    const unsigned active=selected;
    const KrBank *previous=&banks[active];
    const unsigned same_xy=previous->revision && previous->x==x && previous->y==y && !((previous->panel_modes^kr_next_modes)&4u);
    if (same_xy && previous->rec==rec && previous->sweep==sweep && previous->panel_modes==kr_next_modes) return;
    const unsigned index=1u-active;
    KrBank *bank=&banks[index];
    bank->panel_modes=kr_next_modes; bank->x=x; bank->y=y; bank->rec=rec; bank->sweep=sweep; bank->revision=previous->revision+1u;
    bank->cache_index=same_xy ? previous->cache_index : 1u-previous->cache_index;
#ifdef KR_RESONANT_V6
    /* XY selects the six specimens. K4 blends two in the foreground, so
       every sounding voice reads the same complete body until the next edit. */
    if(!same_xy) {
        KNHeadCache *cache=&xy_cache[bank->cache_index];
        for(unsigned h=0;h<KN_HEADS;++h)
            if(bank->panel_modes&4u) kr_cortex_head(&kn_trained_model.head[h],x,y,cache->q[h]);
            else iron_decode_head(&kn_trained_model.head[h],x,y,cache->q[h]);
        cache->valid=(1u<<KN_HEADS)-1u; cache->x=x; cache->y=y;
    }
    kr7_decoded_controls(&kn_trained_model,&xy_cache[bank->cache_index],x,y,sweep,bank->decoded,&bank->v7_gain);
    iron_shape_q(&kn_trained_model,x,y,.28f*fm_minf(rec,30.f/127.f),sweep,bank->decoded,&bank->shape);
    kr8_hop_adjust(x,y,sweep,bank->pickup);
    kn9_read_aux(x,y,rec,sweep,bank->v9_aux);
    kr_prime_keys(bank);
#else
    kn_cached_shape(&kn_trained_model,&xy_cache[bank->cache_index],x,y,rec,sweep,&bank->shape);
    for(unsigned key=0;key<128;++key)kn_key(&bank->shape,hz[key],&bank->frame[key]);
#endif
    KR_BARRIER();
    selected=index;
}

void kr_controls(const uint8_t knobs[4])
{
    kr_set_controls(knobs[0]/127.f,knobs[1]/127.f,knobs[2]/127.f,knobs[3]/127.f);
}

void kr_boot(void)
{
    /* POOL is NOLOAD. Only cache metadata needs initialization; no large
       delay or frame clear is permitted at the audio boundary. */
    kr_next_modes=banks[0].panel_modes=banks[1].panel_modes=0; kr_env_mix=0.f;
    selected=0;
    banks[0].cache_index=banks[0].revision=0;
    banks[1].cache_index=banks[1].revision=0;
    xy_cache[0].valid=xy_cache[1].valid=0;
    for (unsigned i=0;i<KR_DEFAULT_CAP;++i) {
        voices[i].delay=0;
#ifdef KR_RESONANT_V6
        voices[i].work=&recurrent_work[i];
#endif
    }
#ifdef KR_PRIVATE_SPILL
    spill.delay=0;
#ifdef KR_RESONANT_V6
    spill.work=0;
#endif
#endif
    kr_bridge_clear();
    valid_model = kn_validate(&kn_trained_model);
    for (unsigned i = 0; i < 128; ++i)
        hz[i] = 440.f * fm_exp2f(((float)i - 69.f) / 12.f);
    kr_stats.request = kr_stats.admitted = 3;
    kr_stats.layers = 1;
    kr_stats.last_note = 60;
}

void kr_hard_stop(void)
{
    ++panic_serial;
}

void kr_queue(KrEvent event)
{
    unsigned end = head, next = (end + 1) & (KR_QSIZE - 1);
    if (next == tail) { ++kr_stats.drops; kr_hard_stop(); return; }
    events[end] = event;
    KR_BARRIER();
    head = next;
}

static void kr_trim(unsigned limit)
{
    for (unsigned i = limit; i < KR_DEFAULT_CAP; ++i) voices[i].active = 0;
}

static void kr_reduce_keyed(void)
{
    ++kr_stats.overloads;
    if (!throttle && kr_stats.admitted > 1) {
        --kr_stats.admitted;
        kr_trim(kr_stats.admitted);
        throttle = 8;
    }
}

static void release_owner(unsigned owner)
{
    for (unsigned i = 0; i < kr_stats.admitted; ++i)
        if (voices[i].active && voices[i].owner == owner && voices[i].held) {
            voices[i].held = 0;
            voices[i].gate = 0.f;
            voices[i].released = 0;
        }
}

static unsigned slot(unsigned owner, unsigned layer)
{
    unsigned pick = 0, oldest = 0;
    for (unsigned i = 0; i < kr_stats.admitted; ++i)
        if (voices[i].active && voices[i].owner == owner && voices[i].layer == layer)
            return i;
    for (unsigned i = 0; i < kr_stats.admitted; ++i) {
        const KrVoice *v = &voices[i];
        if (!v->active) return i;
        unsigned score = ((sequence - v->age) & 0x3fffffffu) + (v->held ? 0 : 0x40000000u);
        if (i == 0 || score > oldest) { pick = i; oldest = score; }
    }
    return pick;
}

static const int8_t intervals[KR_GROUPS]={0,12,7,-12,19,-5,24,4};
static void apply(KrEvent e)
{
    if(e.op==KR_RETUNE) {
        for(unsigned i=0;i<kr_stats.admitted;++i) {
            KrVoice *v=&voices[i];
            if(!v->active || !v->held || v->owner!=e.owner)continue;
            int key=e.note+intervals[v->layer];
            v->key=(uint8_t)(key<0?0:(key>127?127:key));
            kr_stats.last_note=e.note;
        }
    } else if (e.op == KR_OFF) release_owner(e.owner);
    else if (e.op == KR_STOP) { kr_trim(0); stopped=1; master_gain=0.f; kr_body_clear(&body_head); }
    else if (e.op == KR_CAP) {
        unsigned cap = e.value < 1 ? 1 : (e.value > KR_DEFAULT_CAP ? KR_DEFAULT_CAP : e.value);
        kr_stats.request = kr_stats.admitted = cap;
        kr_trim(cap);
    } else if (e.op == KR_LAYERS)
        kr_stats.layers = e.value < 1 ? 1 : (e.value > KR_GROUPS ? KR_GROUPS : e.value);
}

static void capture_voice(KrDisplay *dst, const KrVoice *v, const KNFrame *frame,
                          const float *drive, unsigned frames)
{
    for (unsigned b=0;b<KR_TELEMETRY_BANDS;++b) {
        const float *x=v ? v->work->core.x+4*b : 0;
        const float *y=v ? v->work->core.y+4*b : 0;
        const float (*co)[KN_COEFFICIENTS]=frame->mode[b];
        float h=x ? .25f*((fm_fabsf(x[0])+fm_fabsf(x[1]))+(fm_fabsf(x[2])+fm_fabsf(x[3]))) : 0.f;
        dst->activity[b]=h; dst->fatigue[b]=0.f; dst->bus[b]=v ? v->work->core.band[b] : 0.f;
        for (unsigned m=0;m<4;++m) {
            KrModeDisplay *w=&dst->mode[4*b+m];
            w->a=co[m][0]; w->b=co[m][1]; w->g=co[m][2]; w->c=co[m][3]; w->k=co[m][KN_K]*co[m][KN_RECEIVE];
            w->x=x ? x[m] : 0.f; w->y=y ? y[m] : 0.f;
            w->weighted=w->x*w->c;
        }
    }
    dst->exciter=drive ? drive[frames-1] : 0.f;
    for (unsigned i=0;i<KR_UI_TRACE;++i)
        dst->input_trace[i]=drive ? drive[((i+1)*frames-1)/KR_UI_TRACE] : 0.f;
}

static void publish(KrDisplay *dst,const KrBank *bank,const KrVoice *focus,
                    const int32_t *out,unsigned frames,float peak)
{
    dst->active=kr_stats.active; dst->gated=kr_stats.held;
    dst->modes=4*KR_TELEMETRY_BANDS; dst->bands=KR_TELEMETRY_BANDS;
    dst->key=focus ? focus->key : 255;
    dst->coefficient_key=focus ? focus->key : kr_stats.last_note;
    dst->layer=focus ? focus->layer : 0; dst->stopped=stopped;
    dst->x=bank->x; dst->y=bank->y; dst->rec=bank->rec;
    dst->mem=bank->sweep;
    dst->specimen_phase=bank->sweep;
    dst->specimen_amount=bank->sweep;
    dst->delay_return=focus ? focus->work->core.return_peak : 0.f;
    dst->output_peak=peak;
    dst->output=frames ? (float)out[2*frames-2]*(1.f/8388607.f) : 0.f;
    unsigned n=frames<KN_HOP ? frames : KN_HOP;
    for (unsigned i=0;i<KR_UI_TRACE;++i) {
        unsigned offset=frames ? frames-n+((i+1)*n-1)/KR_UI_TRACE : 0;
        dst->output_trace[i]=frames ? (float)out[2*offset]*(1.f/8388607.f) : 0.f;
    }
#ifndef KR_RESONANT_V6
    for (unsigned m=0;m<dst->modes;++m) {
        const float *v=bank->shape.mode[m/4][m%4];
        dst->mode[m].ratio=v[KN_RATIO]; dst->mode[m].t60=v[KN_T60];
        dst->mode[m].pull=v[KN_PULL]; dst->mode[m].track=v[KN_TRACK];
    }
#endif
    dst->serial=publication+1u;
    KR_BARRIER(); publication=dst->serial;
    last_focus_age=focus ? focus->age : 0;
    last_ui_active=kr_stats.active;
}

void kr_ui_read(KrDisplay *out)
{
    /* Interrupt writer only touches the alternate slot. A preemption midway
       through this foreground copy is detected; the previous UI stays valid. */
    KrDisplay copy;
    for (unsigned try_read=0;try_read<3;++try_read) {
        unsigned before=publication;
        if (!before) return;
        KR_BARRIER(); copy=display[before&1u]; KR_BARRIER();
        if (before!=publication) continue;
#ifdef KR_RESONANT_V6
        /* Resting modal fields at the recorded head position. The live
           transition coefficients and state are captured separately above. */
        if (copy.modes && valid_model) {
            KNShape shape;
            KNHeadCache *cache=&xy_cache[banks[selected].cache_index];
            if(cache->x!=copy.x || cache->y!=copy.y)cache=0;
            float q[KN_OUT];
            float unused_gain; kr7_decoded_controls(&kn_trained_model,cache,copy.x,copy.y,copy.specimen_phase,q,&unused_gain);
            iron_shape_q(&kn_trained_model,copy.x,copy.y,.28f*fm_minf(copy.rec,30.f/127.f),copy.specimen_phase,q,&shape);
            for(unsigned i=0;i<copy.modes;++i) {
                const float *row=shape.mode[i/4][i%4];
                copy.mode[i].ratio=row[KN_RATIO]; copy.mode[i].t60=row[KN_T60];
                copy.mode[i].pull=row[KN_PULL]; copy.mode[i].track=row[KN_TRACK];
            }
        }
#endif
        *out=copy;
        return;
    }
}

void kr_ui_prior_pickups(float table[4][4][12])
{
    for(unsigned y=0;y<KN_GRID;++y)
        for(unsigned x=0;x<KN_GRID;++x)
            for(unsigned i=0;i<KN_BANDS*KN_MODES;++i)
                table[y][x][i]=kn_trained_model.vertex[y][x][i/KN_MODES][i%KN_MODES][KN_READOUT];
}

enum { KR_TERRAIN_POINTS=KR_TERRAIN_GRID*KR_TERRAIN_GRID };
#if !defined(KR_TERRAIN_PRECOMPUTED) || KR_TERRAIN_PRECOMPUTED < 2
/* Legacy exports are sampled progressively; each point covers the six heads
 * exactly once and supplies all intervals regardless of a moving K4. */
static float kr_terrain_coeffs[5][KR_TERRAIN_POINTS][7] __attribute__((section(".pool.iron_frames")));
static float kr_terrain_variation[KR_TERRAIN_POINTS] __attribute__((section(".pool.iron_frames")));
static unsigned kr_terrain_ready;
static void kr_terrain_point(unsigned point)
{
    const float x=(float)(point%KR_TERRAIN_GRID)/(KR_TERRAIN_GRID-1);
    const float y=(float)(point/KR_TERRAIN_GRID)/(KR_TERRAIN_GRID-1);
    float pickup[KN_HEADS][KR_UI_MODES],octave[KN_HEADS][KR_UI_MODES],power[KN_HEADS]={0};
    for(unsigned h=0;h<KN_HEADS;++h){
        KNShape shape;
        kn_shape(&kn_trained_model,x,y,0.f,(float)h/(KN_HEADS-1),&shape);
        for(unsigned i=0;i<KR_UI_MODES;++i){
            const float *m=shape.mode[i/4][i%4];
            octave[h][i]=i?fm_log2f(m[KN_RATIO]):0.f;
            pickup[h][i]=m[KN_READOUT];
            power[h]+=m[KN_READOUT]*m[KN_READOUT];
        }
    }
    for(unsigned h=0;h<KN_HEADS-1;++h){
        float *c=kr_terrain_coeffs[h][point];
        for(unsigned n=0;n<7;++n)c[n]=0.f;
        for(unsigned i=0;i<KR_UI_MODES;++i) {
            float fa=octave[h][i],fb=octave[h+1][i];
            float pa=pickup[h][i],pb=pickup[h+1][i],aa=pa*pa,ab=pa*pb,bb=pb*pb;
            c[0]+=aa; c[1]+=ab; c[2]+=bb;
            c[3]+=aa*fa; c[4]+=(aa*fb+2.f*ab*fa)/3.f;
            c[5]+=(bb*fa+2.f*ab*fb)/3.f; c[6]+=bb*fb;
        }
    }
    for(unsigned h=0;h<KN_HEADS;++h){
        float scale=power[h]>0.f?1.f/power[h]:0.f;
        for(unsigned i=0;i<KR_UI_MODES;++i)pickup[h][i]=pickup[h][i]*pickup[h][i]*scale;
    }
    float distance=0.f;
    for(unsigned h=1;h<KN_HEADS;++h)
        for(unsigned k=0;k<h;++k){
            if((power[h]>0.f)!=(power[k]>0.f)){distance+=1.f;continue;}
            for(unsigned i=0;i<KR_UI_MODES;++i)distance+=.5f*iron_abs(pickup[h][i]-pickup[k][i]);
        }
    kr_terrain_variation[point]=distance/15.f;
}
#endif

int kr_ui_terrain(float sweep,KrTerrainPoint out[KR_TERRAIN_GRID][KR_TERRAIN_GRID],unsigned budget)
{
    static float last_sweep=-1.f;
    static KrTerrainPoint previous[KR_TERRAIN_GRID][KR_TERRAIN_GRID];
    if(!valid_model || !(sweep>=0.f && sweep<=1.f))return 0;
    if(sweep!=last_sweep) {
        KNMemoryMix mix=kr_specimen_mix(sweep);
#if defined(KR_TERRAIN_PRECOMPUTED) && KR_TERRAIN_PRECOMPUTED >= 2
        (void)budget;
#else
        if(budget>2)budget=2;
        while(kr_terrain_ready<KR_TERRAIN_POINTS && budget) {
            kr_terrain_point(kr_terrain_ready);
            ++kr_terrain_ready; --budget;
        }
        if(kr_terrain_ready<KR_TERRAIN_POINTS)return 0;
#endif
        /* Signed pickups and log modal frequency interpolate linearly in the
         * head blend t. Their sum of powers is quadratic, the pickup-power
         * frequency numerator cubic. Bernstein weights evaluate both here. */
        float t=mix.next_weight,u=1.f-t,uu=u*u,tt=t*t,ut=u*t;
        float w[7]={uu,2.f*ut,tt,uu*u,3.f*uu*t,3.f*u*tt,tt*t};
        for(unsigned i=0;i<KR_TERRAIN_POINTS;++i) {
            const float *c=kr_terrain_coeffs[mix.left][i];
            float power=iron_max(0.f,c[0]*w[0]+c[1]*w[1]+c[2]*w[2]);
            float moment=c[3]*w[3]+c[4]*w[4]+c[5]*w[5]+c[6]*w[6];
            previous[i/KR_TERRAIN_GRID][i%KR_TERRAIN_GRID]=
                (KrTerrainPoint){power>1.e-7f?moment/power:0.f,power,kr_terrain_variation[i]};
        }
        last_sweep=sweep;
    }
    for(unsigned y=0;y<KR_TERRAIN_GRID;++y)
        for(unsigned x=0;x<KR_TERRAIN_GRID;++x)out[y][x]=previous[y][x];
    return 1;
}

/* Hidden coordinates of independently fitted heads may use different bases.
 * Keep this inspection in one named head; only its decoded outputs are
 * aligned along the memory sweep. No graph drawing or aggregation runs in audio. */
static void kr_ui_head(const KrDisplay *view,KrGraphDisplay *graph)
{
    static struct {
        float x,y,hidden[KN_HIDDEN],input_drive[4][2],drive[6][4];
        unsigned head,ready;
    } cache;
    if(!cache.ready || cache.x!=view->x || cache.y!=view->y || cache.head!=graph->head) {
        const KNHead *head=&kn_trained_model.head[graph->head];
        float x=2.f*view->x-1.f,y=2.f*view->y-1.f;
        for(unsigned i=0;i<KN_HIDDEN;++i) {
            if(i%8u==0u)cache.input_drive[i/8][0]=cache.input_drive[i/8][1]=0.f;
            float wx=head->w1[i][0]*x,wy=head->w1[i][1]*y;
            float h=head->b1[i];
            h+=wx; h+=wy;
            cache.hidden[i]=iron_max(h,0.f);
            cache.input_drive[i/8][0]+=iron_abs(wx)*.125f;
            cache.input_drive[i/8][1]+=iron_abs(wy)*.125f;
        }
        /* q0's nominal frequency output is bypassed by the pitch lock.
         * These six ranges follow iron_shape_q, including shared gain/pickup. */
        static const unsigned start[7]={1,12,24,36,39,42,KN_OUT};
        for(unsigned family=0;family<6;++family) {
            for(unsigned g=0;g<4;++g) cache.drive[family][g]=0.f;
            for(unsigned o=start[family];o<start[family+1];++o)
                for(unsigned i=0;i<KN_HIDDEN;++i)
                    cache.drive[family][i/8]+=iron_abs(head->w2[o][i]*cache.hidden[i]);
            float count=(float)((start[family+1]-start[family])*8u);
            for(unsigned g=0;g<4;++g) cache.drive[family][g]/=count;
        }
        cache.x=view->x; cache.y=view->y; cache.head=graph->head; cache.ready=1;
    }
    for(unsigned i=0;i<KN_HIDDEN;++i) graph->hidden[i]=cache.hidden[i];
    for(unsigned g=0;g<4;++g)
        for(unsigned axis=0;axis<2;++axis) graph->input_drive[g][axis]=cache.input_drive[g][axis];
    for(unsigned f=0;f<6;++f)
        for(unsigned g=0;g<4;++g) graph->drive[f][g]=cache.drive[f][g];
}

#ifdef KR_RESONANT_V6
#include "bridge_frames.inc"
#else
static const KNFrame *kr_idle_frame(const KrBank *bank,unsigned key) {return &bank->frame[key];}
#endif

KNReturnTaps kr_ui_return_taps(float rec)
{
#ifdef KR_RESONANT_V6
    (void)rec;
    return (KNReturnTaps){211,733};
#else
    return kn_return_taps(rec);
#endif
}

void kr_ui_graph(const KrDisplay *view,KrGraphDisplay *graph)
{
    if(!view->modes || !valid_model) {
        *graph=(KrGraphDisplay){.head=0};
        return;
    }
    float gx=3.f*view->x,gy=3.f*view->y;
    unsigned ix=(unsigned)gx,iy=(unsigned)gy;
    if(ix>2) ix=2;
    if(iy>2) iy=2;
    float fx=gx-(float)ix,fy=gy-(float)iy;
    for(unsigned y=0;y<KN_GRID;++y)
        for(unsigned x=0;x<KN_GRID;++x) graph->prior_mix[y][x]=0.f;
    graph->prior_mix[iy][ix]=(1.f-fx)*(1.f-fy);
    graph->prior_mix[iy][ix+1]=fx*(1.f-fy);
    graph->prior_mix[iy+1][ix]=(1.f-fx)*fy;
    graph->prior_mix[iy+1][ix+1]=fx*fy;

    KNMemoryMix mix=kr_specimen_mix(view->specimen_phase);
    for(unsigned i=0;i<KN_HEADS;++i) graph->head_mix[i]=0.f;
    graph->head_mix[mix.left]=1.f-mix.next_weight;
    graph->head_mix[mix.right]=mix.next_weight;
    graph->head=mix.next_weight>.5f ? mix.right : mix.left;
    kr_ui_head(view,graph);

    /* Only foreground code touches these lazy XY caches. If audio published
     * an older gesture, reuse the matching position if it is still resident.
     * A displaced snapshot can be inspected without evicting a live cache. */
    KNHeadCache *cache=0;
    for(unsigned i=0;i<2;++i)
        if(xy_cache[i].valid && xy_cache[i].x==view->x && xy_cache[i].y==view->y)
            cache=&xy_cache[i];
    float unused_gain; kr7_decoded_controls(&kn_trained_model,cache,view->x,view->y,view->specimen_phase,graph->residual,&unused_gain);
}

#include "bridge_mix.inc"
