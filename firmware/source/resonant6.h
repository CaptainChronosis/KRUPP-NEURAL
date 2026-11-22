/* v6 recurrent voice. Raw decoded frames are stored once per 512 samples.
   Their impact tag is the largest 64-sample mean |drive| in the preceding
   eight hops. A reset invalidates all slots without clearing the pool. */
#ifndef KR_RESONANT6_H
#define KR_RESONANT6_H
#include "krupp.h"
enum { KN6_DELAY=512, KN6_SHORT=79, KN6_LONG=307, KN6_HISTORY=96, KN6_DECIMATE=8 };
typedef struct {
    float q[KN6_HISTORY][KN_OUT],impact[KN6_HISTORY],peak;
    unsigned tick,write,valid;
} KN6History;
void kn6_history_reset(KN6History *);
void kn6_prepare(const KNModel *,const float controls[5],const float q[54],float previous_drive,KN6History *,KNFrame *);
void kn6_render(KNState *,const KNFrame *,const float *,float *,unsigned,float delay[KN6_DELAY]);
#endif
