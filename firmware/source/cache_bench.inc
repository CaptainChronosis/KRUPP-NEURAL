/* Use the idle board arena to time physical Q12 reads from the actual
 * deployed table. The 3-board diagnostic fits all 53,460 bytes, the
 * single-board image fits two adjacent full heads (17,820 bytes). */
#ifdef KN_PI32
#include "plat.h"
static unsigned cache_times[6];
static unsigned __attribute__((noinline)) kr_read_trial(const volatile short *p,unsigned n,unsigned dispersed,unsigned *checksum)
{
    unsigned sum=0,idx=0;
    unsigned start=plat_ticks24();
    for(unsigned j=0;j<4096;++j) {
        idx+=dispersed?3191u:1u;
        if(idx>=n)idx-=n;
        sum+=(unsigned)(int)p[idx];
    }
    unsigned ticks=plat_ticks24()-start; *checksum=sum; return ticks;
}
void kr_cache_trial(void)
{
    if(!stopped || head!=tail || kr_stats.active || kr_stats.held || kr_stats.playing)return;
    const short *flash=(const short *)(const void *)kn7_local;
    unsigned n=(sizeof(kr_arena)>=sizeof(kn7_local)?6u:2u)*81u*55u;
    for(unsigned i=0;i<n;++i)kr_arena.cache_rows[i]=flash[i];
    unsigned a=0,b=0,ok=1;
    for(unsigned pat=0;pat<2;++pat) {
        unsigned shift=(cache_times[5]&1u);
        for(unsigned i=0;i<2;++i) {
            unsigned in_ram=(i+shift)&1u;
            cache_times[2*pat+in_ram]=kr_read_trial(in_ram?kr_arena.cache_rows:flash,n,pat,in_ram?&b:&a);
        }
        ok=ok && a==b;
    }
    cache_times[4]=ok;cache_times[5]++;
    kr_bridge_clear();
}
void kr_cache_result(unsigned *out){for(unsigned i=0;i<6;++i)out[i]=cache_times[i];}
#endif
