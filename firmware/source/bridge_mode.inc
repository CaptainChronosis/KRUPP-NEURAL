#include "reconstruct.h"
/* Private comparison boards are present only in the diagnostic image. */
#ifndef KR_BENCH_PRIVATE
#define KR_BENCH_PRIVATE 3
#endif
#ifndef KR_HIFI_CAP
#define KR_HIFI_CAP 4
#endif
#ifndef KR_GLO_CAP
#define KR_GLO_CAP 8
#endif
/* The stopped-device cache experiment borrows the lines. Its memory is
 * unavailable to the probe at any time a soundboard owns it. */
typedef union {
    KNBridge boards[KR_BENCH_PRIVATE];
    short cache_rows[sizeof(KNBridge)*KR_BENCH_PRIVATE/sizeof(short)];
} KrBoardArena;
static KrBoardArena kr_arena __attribute__((section(".pool.bridge_board"),aligned(32)));
#define kr_board kr_arena.boards
static KrGloFir kr_fir;
volatile unsigned kr_glo,kr_private;
volatile unsigned kr_bridge_flags;
void kr_bridge_sizes(unsigned *board,unsigned *voice,unsigned *boards)
{
    *board=sizeof(KNBridge);*voice=sizeof(KrRecurrentWork);*boards=KR_BENCH_PRIVATE;
}
unsigned kr_bridge_impulse(unsigned first,uint32_t *output,unsigned capacity)
{
    if(capacity<4 || first>=64)return 0;
    KrGloFir filter={{0},0};
    unsigned count=64u-first;
    if(count>capacity-3u)count=capacity-3u;
    output[0]=0x4b524649;output[1]=first;output[2]=count;
    for(unsigned n=0;n<32;++n) {
        float y[2];kr_glo_interpolate(&filter,n==0?1.f:0.f,y);
        for(unsigned p=0;p<2;++p) {
            unsigned t=2*n+p;
            if(t>=first && t<first+count) {
                union {float sample;uint32_t bits;} word;
                word.sample=y[p];output[3+t-first]=word.bits;
            }
        }
    }
    return count+3;
}
static volatile unsigned kr_want_glo,kr_want_private;
static unsigned kr_switch_pending,kr_fade_in;
static unsigned kr_saved_cap[2]={3,KR_GLO_CAP};
unsigned kr_bridge_limit(void)
{
    if(kr_private) return KR_BENCH_PRIVATE;
    return kr_glo ? KR_GLO_CAP : KR_HIFI_CAP;
}
void kr_bridge_mode(unsigned glo,unsigned separate)
{
    kr_want_glo=glo!=0;
    kr_want_private=KR_BENCH_PRIVATE>1 && separate;
}
static void kr_bridge_clear(void)
{
    for(unsigned i=0;i<KR_BENCH_PRIVATE;++i)kn_bridge_reset_board(&kr_board[i]);
    kr_fir=(KrGloFir){0};
}
