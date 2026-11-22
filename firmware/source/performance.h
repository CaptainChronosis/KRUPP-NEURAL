/* Front-panel controls, all called from the foreground. */
#pragma once
#include "walk_map.h"
#include "telemetry.h"

enum { KR_WALK_OWNER=0x6000 };
static unsigned kr_latch, kr_kept, kr_switches, kr_walk_on, kr_root_key=4;
static uint8_t kr_play_knobs[4];
static struct {
    unsigned stamp, age, hold, quiet, gated, site, next, count, random;
    int interval;
    float level, peak, pressure, burst, x, y, specimen, edge[KR_WALK_EDGES];
} kr_walk_state;

static float kr_unit(float v) {return v<0.f?0.f:(v>1.f?1.f:v);}
static int kr_limit_key(int key) {return key<0?0:(key>127?127:key);}
static float kr_draw_unit(void) {
    unsigned q=kr_walk_state.random;
    q^=q<<13;q^=q>>17;q^=q<<5;
    kr_walk_state.random=q;
    return (float)(q>>8)*(1.f/16777216.f);
}
static void kr_local_off(unsigned mask) {
    for(unsigned i=0;i<NKEYS;++i) if(mask&(1u<<i))
        kr_queue((KrEvent){(uint16_t)(0x4000u+i),KR_OFF,0,0});
}
static void kr_tune_local(int octave,unsigned held) {
    for(unsigned i=0;i<NKEYS;++i) if(held&(1u<<i))
        kr_queue((KrEvent){(uint16_t)(0x4000u+i),KR_RETUNE,(uint8_t)kr_limit_key(53+12*octave+(int)i),0});
    if(kr_walk_on && kr_walk_state.gated)
        kr_queue((KrEvent){KR_WALK_OWNER,KR_RETUNE,(uint8_t)kr_limit_key(53+12*octave+(int)kr_root_key+kr_walk_state.interval),0});
}
static void kr_walk_start(unsigned now,const uint8_t *home) {
    kr_walk_state=(__typeof__(kr_walk_state)){0};
    kr_walk_state.random=0x2979fb1du;kr_walk_state.stamp=now-25;
    kr_walk_state.x=home[0];kr_walk_state.y=home[1];
    int best=100000;
    for(unsigned i=0;i<32;++i) {
        int dx=kr_walk_xy[i][0]-home[0],dy=kr_walk_xy[i][1]-home[1];
        if(dx*dx+dy*dy<best) {best=dx*dx+dy*dy;kr_walk_state.next=i;}
    }
}
static void kr_walk_note(const uint8_t *home,int octave) {
    static const int intervals[8]={-7,-5,-2,0,3,5,7,12};
    unsigned here=kr_walk_state.next,target=here,best_edge=KR_WALK_EDGES;
    float spread=home[3]/127.f, best=-1.e10f;
    for(unsigned j=0;j<KR_WALK_EDGES;++j) {
        kr_walk_state.edge[j]*=.76f;
        unsigned a=kr_walk_links[j][0],b=kr_walk_links[j][1];
        if(a!=here && b!=here) continue;
        unsigned v=a==here?b:a;
        float dx=(kr_walk_xy[v][0]-home[0])/127.f,dy=(kr_walk_xy[v][1]-home[1])/127.f;
        float score=kr_draw_unit()*(.28f+.75f*spread)-(dx*dx+dy*dy)*2.5f-
            kr_walk_state.edge[j]+(kr_walk_state.pressure-.33f)*dy;
        if(score>best){best=score;best_edge=j;target=v;}
    }
    if(best_edge<KR_WALK_EDGES) kr_walk_state.edge[best_edge]+=1.35f;
    kr_walk_state.site=here;kr_walk_state.next=target;
    unsigned pick=(unsigned)(7.99f*kr_draw_unit());
    kr_walk_state.interval=spread<.12f?0:intervals[pick];
    kr_walk_state.specimen=127.f*kr_unit(spread+(.19f+.60f*spread)*(2.f*kr_draw_unit()-1.f));
    kr_walk_state.hold=(unsigned)(200.f+275.f*kr_draw_unit()+220.f*kr_walk_state.pressure);
    kr_walk_state.peak=0.f;kr_walk_state.quiet=kr_walk_state.age=0;
    kr_walk_state.gated=1;++kr_walk_state.count;
    unsigned key=kr_limit_key(53+12*octave+(int)kr_root_key+kr_walk_state.interval);
    kr_queue((KrEvent){KR_WALK_OWNER,KR_ON,(uint8_t)key,(uint8_t)(77.f+24.f*kr_draw_unit()+12.f*kr_walk_state.pressure)});
}
static void kr_walk_tick(unsigned now,const uint8_t *home,int octave) {
    unsigned dt=now-kr_walk_state.stamp;
    if(dt<25) return;
    kr_walk_state.stamp=now;
    if(dt>80)dt=80;
    KrDisplay view;kr_ui_read(&view);
    float low=0.f,upper=0.f;
    for(unsigned i=0;i<view.modes && i<12;++i) {
        float energy=view.mode[i].x*view.mode[i].x+view.mode[i].y*view.mode[i].y;
        if(i<4) low+=energy;else upper+=energy;
    }
    float level=view.output_peak,old=kr_walk_state.level;
    kr_walk_state.level+=(level-old)*((float)dt/(dt+(level>old?16.f:58.f)));
    float share=upper/(low+upper+.0000001f);
    kr_walk_state.pressure+=(share-kr_walk_state.pressure)*dt/(dt+145.f);
    float surge=kr_unit(3.f*(level-old)/(.028f+old)+.42f*share);
    kr_walk_state.burst+=(surge-kr_walk_state.burst)*dt/(dt+(surge>kr_walk_state.burst?18.f:180.f));
    kr_walk_state.age+=dt;
    if(level>kr_walk_state.peak)kr_walk_state.peak=level;
    if(kr_walk_state.gated && kr_walk_state.age>=kr_walk_state.hold) {
        kr_queue((KrEvent){KR_WALK_OWNER,KR_OFF,0,0});kr_walk_state.gated=0;
    }
    if(!kr_walk_state.gated) {
        if(kr_walk_state.level<.23f*kr_walk_state.peak+.00015f)kr_walk_state.quiet+=dt;
        else if(kr_walk_state.level>.34f*kr_walk_state.peak)kr_walk_state.quiet=0;
        if(!kr_walk_state.count || kr_walk_state.age>=kr_walk_state.hold+900 ||
           (kr_walk_state.age>=kr_walk_state.hold+80 && kr_walk_state.quiet>=50))kr_walk_note(home,octave);
    }
    float spread=.16f+.80f*home[3]/127.f;
    float tx=home[0]+spread*(kr_walk_xy[kr_walk_state.next][0]-home[0]);
    float ty=home[1]+spread*(kr_walk_xy[kr_walk_state.next][1]-home[1]);
    kr_walk_state.x+=(tx-kr_walk_state.x)*dt/(dt+155.f);
    kr_walk_state.y+=(ty-kr_walk_state.y)*dt/(dt+225.f);
    kr_play_knobs[0]=(uint8_t)(kr_walk_state.x+.5f);kr_play_knobs[1]=(uint8_t)(kr_walk_state.y+.5f);
    kr_play_knobs[2]=(uint8_t)(home[2]+(127-home[2])*.52f*kr_walk_state.burst+.5f);
    kr_play_knobs[3]=(uint8_t)(kr_walk_state.specimen+.5f);
    kr_controls(kr_play_knobs);
}
static unsigned kr_panel_leds(void) {
    return (kr_latch?LED_PLAY_GREEN:0u)|(kr_walk_on?1u<<B_LFO:0u)|
        ((kr_switches&1u)?1u<<B_ENV:0u)|((kr_switches&2u)?1u<<B_SEL:0u)|
        ((kr_switches&4u)?1u<<B_EDIT:0u)|((kr_switches&8u)?1u<<B_FX:0u);
}
