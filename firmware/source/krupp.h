#ifndef KR_IRON_CORE_H
#define KR_IRON_CORE_H
#define KN_MODEL_ABI 5
#define KR_ENDPOINT_SPECIMENS 1

enum { KN_BANDS=3, KN_MODES=4, KN_GRID=4, KN_FIELDS=6, KN_COEFFICIENTS=6, KN_HOP=64,
       KN_HEADS=6, KN_HIDDEN=32, KN_OUT=54, KN_DELAY=4096 };
enum { KN_RATIO, KN_T60, KN_GAIN, KN_READOUT, KN_PULL, KN_TRACK };
enum { KN_A, KN_B, KN_G, KN_C, KN_K, KN_RECEIVE };
typedef struct { float w1[32][2],b1[32],w2[KN_OUT][32],b2[KN_OUT]; } KNHead;
typedef struct { float vertex[4][4][3][4][6]; KNHead head[KN_HEADS]; } KNModel;
typedef struct { unsigned short early,late; } KNReturnTaps;
enum { KN_RETURN_FADE=512 };
typedef struct {
    float mode[3][4][6],rec,sweep,loop[3],contact[3][3],return_gain;
    KNReturnTaps taps;
} KNFrame;
/* Delay samples have a separate arena: never memcpy a voice's delay or clear
   thousands of words in a callback. age masks all samples written before reset. */
typedef struct {
    float x[3][4],y[3][4],bus[3],level,return_signal,return_peak,low,contact_x[3],contact_y[3];
    unsigned cursor,age,quiet;
    KNReturnTaps taps,next_taps;
    unsigned fade_left;
    float return_gain;
} KNState;
typedef struct { float mode[3][4][6],loop[3],colour[3],rec,sweep; } KNShape;
typedef struct { unsigned left,right; float position,next_weight; } KNMemoryMix;
typedef struct { float q[KN_HEADS][KN_OUT],x,y; unsigned valid; } KNHeadCache;
void kn_shape(const KNModel *,float x,float y,float rec,float sweep,KNShape *);
void kn_key(const KNShape *,float hz,KNFrame *);
int kn_validate(const KNModel *);
KNMemoryMix kn_memory_mix(float sweep);
KNReturnTaps kn_return_taps(float rec);
void kn_reset(KNState *);
void kn_delay_clear(KNState *);
int kn_scene_frame(const KNModel *,const float c[5],float gate,float strike,KNState *,KNFrame *);
void kn_scene_frame_q(const KNModel *,const float c[5],const float q[54],float gate,float strike,KNState *,KNFrame *);
void kn_decode_mix(const KNModel *,KNHeadCache *,float x,float y,KNMemoryMix,float q[KN_OUT]);
void kn_cached_shape(const KNModel *,KNHeadCache *,float x,float y,float rec,float sweep,KNShape *);
void kn_render_line(KNState *,const KNFrame *,const float *u,float *out,unsigned n,float delay[KN_DELAY]);
#endif
