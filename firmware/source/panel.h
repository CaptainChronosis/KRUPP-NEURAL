/* KRUPP HOME. Drawing and phosphor envelopes run in the foreground. */
#pragma once
#include "telemetry.h"

#define KR_VOID RGB(3,1,1)
#define KR_RULE RGB(85,27,21)
#define KR_COPPER RGB(207,132,91)
#define KR_BONE RGB(255,230,175)
static KrDisplay kr_view;
static unsigned kr_ui_frames;
static unsigned kr_boot_at, kr_boot_lit, kr_last_rail, kr_rail_dirty = 1;
static unsigned kr_in_glow,kr_out_glow,kr_bus_glow[3],kr_mode_heat[12],kr_pickup_heat[12];
static unsigned kr_pickup_width[12],kr_pickup_negative[12],kr_cache_valid,kr_cache_key;
static uint8_t kr_cache_knob[4];
#ifdef KR_ENDPOINT_SPECIMENS
static unsigned kr_return_glow;
static KrGraphDisplay kr_graph;
static KrOutputAnalysis kr_analysis;
static void kr_field_tick(unsigned dt);
#endif
static int kr_trail_x[8], kr_trail_y[8];

static unsigned kr_level(float v, float knee)
{
    float mag = __builtin_fabsf(v);
    return (unsigned)(255.f * mag / (knee + mag));
}

/* At 50 ms between frames this gives an approximately 180 ms e-fold tail. */
static unsigned kr_decay(unsigned old, unsigned fresh, unsigned dt)
{
    unsigned residue = dt >= 700u ? 0u : old * 155u / (155u + dt);
    return fresh > residue ? fresh : residue;
}

static uint16_t kr_phosphor(unsigned heat, unsigned hollow)
{
    unsigned red = hollow ? 123 : 83, green = hollow ? 58 : 12, blue = hollow ? 33 : 19;
    if (heat < 144u)
        return RGB(red + (225u-red)*heat/144u,green + (68u-green)*heat/144u,blue + (34u-blue)*heat/144u);
    heat -= 144u;
    return RGB(225u+30u*heat/111u,68u+157u*heat/111u,34u+113u*heat/111u);
}

static void kr_outline(int x,int y,int w,int h,uint16_t ink)
{
    cv_rect(x,y,w,1,ink); cv_rect(x,y+h-1,w,1,ink);
    cv_rect(x,y,1,h,ink); cv_rect(x+w-1,y,1,h,ink);
}

static void kr_diamond(int x,int y,int r,uint16_t ink)
{
    cv_line(x-r,y,x,y-r,ink); cv_line(x,y-r,x+r,y,ink);
    cv_line(x+r,y,x,y+r,ink); cv_line(x,y+r,x-r,y,ink);
}

static void kr_digits(int x,int y,unsigned value,uint16_t ink)
{
    char s[4]; s[3]=0;
    s[2]=(char)('0'+value%10u); value/=10u;
    s[1]=(char)('0'+value%10u); value/=10u;
    s[0]=(char)('0'+value%10u);
    cv_text(x,y,&FONT_XS,s+(s[0]!='0'?0:s[1]!='0'?1:2),ink);
}

/* Stable cell pitch, with a bipolar pickup aperture inside each socket. */
static void kr_prepare_tiles(void)
{
    const float values[4]={kr_view.x,kr_view.y,kr_view.rec,kr_view.mem};
    unsigned changed=!kr_cache_valid || kr_cache_key!=kr_view.coefficient_key;
    for(unsigned k=0;k<4;++k) {
        uint8_t v=(uint8_t)(values[k]*127.f+.5f);
        changed |= kr_cache_knob[k]!=v;
        kr_cache_knob[k]=v;
    }
    if(!changed) return;
    for(unsigned i=0;i<kr_view.modes && i<12;++i) {
        float pickup=kr_view.mode[i].c;
        unsigned strength=kr_level(pickup,.20f);
        kr_pickup_width[i]=2u+(strength*12u+127u)/255u;
        kr_pickup_negative[i]=pickup<0.f;
    }
    kr_cache_key=kr_view.coefficient_key;
    kr_cache_valid=kr_view.modes!=0;
}

static void kr_sample_light(unsigned dt)
{
    kr_ui_read(&kr_view);
#ifdef KR_ENDPOINT_SPECIMENS
    kr_ui_analyse(kr_page!=0,&kr_analysis);
    if(kr_page) kr_ui_graph(&kr_view,&kr_graph);
#endif
    kr_prepare_tiles();
    unsigned stopped=kr_view.stopped && !kr_view.active;
    float drive=__builtin_fabsf(kr_view.exciter);
    for (unsigned i=0;i<16;++i) {
        float a=__builtin_fabsf(kr_view.input_trace[i]);
        if (a>drive) drive=a;
    }
    kr_in_glow=stopped?0:kr_decay(kr_in_glow,kr_level(drive,.032f),dt);
    kr_out_glow=stopped?0:kr_decay(kr_out_glow,kr_level(kr_view.output_peak,.009f),dt);
#ifdef KR_ENDPOINT_SPECIMENS
    kr_return_glow=stopped?0:kr_decay(kr_return_glow,kr_level(kr_view.delay_return,.025f),dt);
#endif
    for (unsigned b=0;b<kr_view.bands && b<3;++b) {
        kr_bus_glow[b]=stopped?0:kr_decay(kr_bus_glow[b],kr_level(kr_view.bus[b],.09f),dt);
    }
    for (unsigned i=0;i<kr_view.modes && i<12;++i) {
        float mag=__builtin_fabsf(kr_view.mode[i].x)+__builtin_fabsf(kr_view.mode[i].y);
        kr_mode_heat[i]=stopped?0:kr_decay(kr_mode_heat[i],kr_level(mag,.035f),dt);
        kr_pickup_heat[i]=stopped?0:kr_decay(kr_pickup_heat[i],kr_level(kr_view.mode[i].weighted,.008f),dt);
    }
    for (unsigned j=7;j>0;--j) {
        kr_trail_x[j]=stopped?0:kr_trail_x[j-1];
        kr_trail_y[j]=stopped?0:kr_trail_y[j-1];
    }
    float px=kr_view.mode[0].x,py=kr_view.mode[1].x;
    kr_trail_x[0]=stopped?0:(int)(16.f*px/(.07f+__builtin_fabsf(px)));
    kr_trail_y[0]=stopped?0:(int)(16.f*py/(.07f+__builtin_fabsf(py)));
#ifdef KR_ENDPOINT_SPECIMENS
    kr_field_tick(dt);
#endif
}

/* Each mode has the same physical socket. The centered aperture carries signed
 * pickup magnitude. Its frame and core have separate state and output lamps. */
static void kr_socket(int cx,int cy,unsigned mode,int wide)
{
    if(cy+cv_oy+11<cv_y0 || cy+cv_oy-11>=cv_y1) return;
    int hw=wide?13:10, hh=wide?8:6;
    unsigned state=kr_mode_heat[mode],pickup=kr_pickup_heat[mode];
    uint16_t rim=kr_phosphor(26u+state*229u/255u,0);
    if(wide) {
        /* The field uses an etched lozenge. At high activation the node's
           interior becomes incandescent without changing its footprint. */
        uint16_t fill=state>128u ? kr_phosphor((state-128u)/2u,0) : RGB(38,12,16);
        for(int row=-9;row<=9;++row) {
            int d=row<0?-row:row;
            int h=14-d;
            cv_rect(cx-h,cy+row,2*h+1,1,row==-9||row==9?rim:fill);
            if(d<9) {
                cv_rect(cx-h,cy+row,1,1,rim); cv_rect(cx+h,cy+row,1,1,rim);
            }
        }
        cv_rect(cx-4,cy-11,9,1,kr_phosphor(state/2u,0));
    } else {
        cv_rect(cx-hw,cy-hh,2*hw+1,2*hh+1,RGB(32,9,12));
        kr_outline(cx-hw,cy-hh,2*hw+1,2*hh+1,rim);
        cv_rect(cx-hw+1,cy+hh+2,2*hw+1,1,RGB(66,27,24));
    }
    int w=(int)kr_pickup_width[mode],x=cx-w/2;
    uint16_t ink=kr_phosphor(pickup,kr_pickup_negative[mode]);
    if(kr_pickup_negative[mode]) kr_outline(x,cy-2,w,5,ink);
    else cv_rect(x,cy-2,w,5,ink);
    if(state>112u) {
        int lip=wide?4:hw-2;
        cv_rect(cx-lip,cy-hh+1,2*lip+1,1,kr_phosphor(state,0));
    }
}

#ifdef KR_ENDPOINT_SPECIMENS
#include "panel_field.h"
#else
static void kr_corner(int right,int y,const char *name,unsigned pull)
{
    int w=text_w(&FONT_XS,name),x=right?225-w:15;
    cv_text(x,y,&FONT_XS,name,RGB(129+pull*105/127,77+pull*97/127,55+pull*54/127));
    int rail=right?119+8:15,len=98;
    cv_rect(rail,y==23?40:173,len,1,KR_RULE);
    int n=(int)(len*pull/127u);
    cv_rect(right?rail+len-n:rail,y==23?40:173,n,1,KR_COPPER);
}

static void kr_field(void)
{
    const unsigned x=kr_knob[0],y=kr_knob[1];
    kr_corner(0,23,"METAL",(127-x)*(127-y)/127);
    kr_corner(1,23,"SKIN",x*(127-y)/127);
    kr_corner(0,176,"BOW",(127-x)*y/127);
    kr_corner(1,176,"THROAT",x*y/127);
    /* Four pickups per parallel band. Ruled summing buses stay behind the
       sockets. XY is a separate playing coordinate over this active body. */
    for(unsigned b=0;b<kr_view.bands && b<3;++b) {
        int cy=68+38*(int)b;
        uint16_t rail=kr_phosphor(15u+kr_bus_glow[b]*4u/5u,0);
        cv_rect(34,cy+13,173,1,rail);
        for(unsigned j=0;j<4;++j) {
            int cx=51+46*(int)j;
            cv_rect(cx,cy+8,1,6,rail);
            kr_socket(cx,cy,b*4+j,1);
        }
        cv_rect(32,cy+12,3,3,rail); cv_rect(205,cy+12,3,3,rail);
    }
    /* Matching top and left verniers also locate the cursor over a lit cell. */
    for(unsigned k=0;k<=8;++k) {
        int t=(k%4==0)?5:2;
        cv_rect(26+(int)k*188/8,46,1,t,KR_RULE);
        cv_rect(16,51+(int)k*111/8,t,1,KR_RULE);
    }
    int cx=26+(int)x*188/127,cy=51+(int)y*111/127;
    cv_rect(cx-1,45,3,4,KR_COPPER); cv_rect(15,cy-1,4,3,KR_COPPER);
    for(int j=7;j>=0;--j) {
        int tx=cx+kr_trail_x[j],ty=cy+kr_trail_y[j];
        if((kr_trail_x[j]||kr_trail_y[j]) && tx>19 && tx<223 && ty>=48 && ty<=166)
            cv_rect(tx,ty,2,2,kr_phosphor(211u-(unsigned)j*19u,0));
    }
    kr_diamond(cx,cy,7,KR_VOID); kr_diamond(cx,cy,6,KR_BONE);
    cv_rect(cx-1,cy-1,3,3,KR_BONE);
    cv_rect(cx-11,cy,3,1,KR_COPPER); cv_rect(cx+9,cy,3,1,KR_COPPER);
}
#endif

static void kr_scope(int x,int y,const float *trace,unsigned heat,float knee)
{
    uint16_t ink=kr_phosphor(heat,0);
    cv_rect(x,y,50,1,RGB(65,28,24));
    int previous=y;
    for(unsigned j=0;j<KR_UI_TRACE;++j) {
        float v=trace[j];
        int h=(int)(7.f*v/(knee+__builtin_fabsf(v))),p=x+3*(int)j+2;
        if(j) cv_line(p-3,previous,p,y-h,ink);
        previous=y-h;
    }
}

#ifdef KR_ENDPOINT_SPECIMENS
#include "panel_crossbar.h"
#else
static void kr_crossbar(void)
{
    cv_text(15,26,&FONT_XS,"EXC",KR_COPPER);
    cv_text(203,26,&FONT_XS,"OUT",KR_COPPER);
    kr_scope(45,33,kr_view.input_trace,kr_in_glow,.045f);
    kr_scope(145,33,kr_view.output_trace,kr_out_glow,.012f);
    /* The top conductor feeds four parallel modes. The lower one collects
       their signed radiation. Neither page implies four serial filters. */
    unsigned bands=kr_view.bands<3?kr_view.bands:3;
    cv_rect(31,47,1,95,kr_phosphor(kr_in_glow/2,0));
    cv_rect(208,70,1,86,kr_phosphor(kr_out_glow/2,0));
    for(unsigned b=0;b<bands;++b) {
        int cy=60+35*(int)b;
        uint16_t in=kr_phosphor(kr_in_glow/2,0),out=kr_phosphor(kr_bus_glow[b]*3/4,0);
        cv_rect(31,cy-11,142,1,in); cv_rect(67,cy+11,142,1,out);
        cv_rect(29,cy-12,4,3,in); cv_rect(207,cy+10,4,3,out);
        for(unsigned j=0;j<4;++j) {
            int cx=67+35*(int)j;
            cv_rect(cx,cy-11,1,5,in); cv_rect(cx,cy+6,1,6,out);
            kr_socket(cx,cy,4*b+j,0);
        }
    }
    unsigned returned=kr_bus_glow[0];
    uint16_t feedback=kr_phosphor(returned,0);
    cv_rect(32,155,177,1,feedback); cv_rect(31,140,1,16,feedback);
    cv_line(28,144,31,140,feedback); cv_line(31,140,34,144,feedback);
    cv_rect(91,148,58,15,KR_VOID);
    cv_text(120-text_w(&FONT_XS,"RETURN")/2,148,&FONT_XS,"RETURN",feedback);
    cv_text(17,172,&FONT_XS,"BIAS",KR_COPPER);
    for(unsigned b=0;b<bands;++b) {
        unsigned heat=kr_level(kr_view.fatigue[b],.025f);
        kr_outline(82+46*(int)b,175,40,9,KR_RULE);
        cv_rect(84+46*(int)b,177,36u*heat/255u,5,kr_phosphor(heat,0));
    }
}
#endif

/* A short bright front leaves a longer copper wake on the engraved surface. */
static unsigned kr_glint(int behind,int lead,int wake)
{
    if(behind<=-lead || behind>=wake) return 0;
    return behind<0 ? (unsigned)((lead+behind)*255/lead)
                    : (unsigned)((wake-behind)*255/wake);
}

/* Cold identification plate. Three glass envelopes share a socket rail. The
 * heater warm-up is startup artwork; live state metering begins on HOME. */
static void kr_valve(int cx,int top,unsigned heat,int age)
{
    const int heel=115,rad=12;
    uint16_t glass=RGB(119,80,66),shade=RGB(74,40,36);
    uint16_t reflection=RGB(157,105,80);
    uint16_t plate=RGB(72u+heat/5u,28u+heat/12u,24u);
    uint16_t warmth=RGB(86u+heat*153u/255u,24u+heat*80u/255u,16u+heat*22u/255u);
    unsigned cathode_r=133u+heat*122u/255u,cathode_g=47u+heat*159u/255u,cathode_b=27u+heat*89u/255u;
    int crown=top+6;
    /* Pinched glass seal, sloped shoulders and a reflected streak on the left. */
    cv_line(cx-2,top+3,cx,top,glass); cv_line(cx,top,cx+2,top+3,glass);
    cv_line(cx-2,top+3,cx-2,crown,glass); cv_line(cx+2,top+3,cx+2,crown,glass);
    cv_line(cx-2,crown,cx-8,crown+2,glass); cv_line(cx+2,crown,cx+8,crown+2,glass);
    cv_line(cx-8,crown+2,cx-rad,crown+8,glass); cv_line(cx+8,crown+2,cx+rad,crown+8,shade);
    cv_rect(cx-rad,crown+8,1,heel-crown-8,glass); cv_rect(cx+rad,crown+8,1,heel-crown-8,shade);
    cv_rect(cx-rad+2,crown+12,1,8,reflection); cv_rect(cx-rad+2,crown+22,1,3,shade);
    /* Three turns of a side-wound heater sit below the electrode grid. */
    cv_rect(cx-6,crown+13,13,heel-crown-20,plate);
    cv_rect(cx-4,crown+14,9,heel-crown-21,RGB(31u+heat/9u,9u+heat/22u,12));
    /* The brief violet grid reflection climbs away from the hot winding. */
    for (int y=crown+16;y<heel-11;y+=5) {
        unsigned ion=kr_glint(age-(270+(heel-11-y)*14),120,210);
        cv_line(cx-6,y+1,cx+6,y-1,RGB(102u+heat/5u+ion/5u,44u+heat/11u+ion/4u,32u+ion*3u/4u));
    }
    /* Winding around a shaded ceramic rod: a dim back, bright front lip,
     * and offset lead give each turn depth at the native pixel pitch. */
    int turns=top<60?4:3,first=heel-5-turns*4;
    cv_rect(cx-5,first,11,turns*4,RGB(38u+heat/8u,15u+heat/20u,12));
    cv_rect(cx-1,first-2,3,turns*4+3,RGB(116u+heat/4u,69u+heat/9u,46));
    for(int t=0;t<turns;++t) {
        int y=first+t*4;
        cv_rect(cx-2,y,6,1,warmth);           /* rear half-turn */
        cv_rect(cx+4,y+1,2,2,warmth);
        unsigned spark=kr_glint(age-(170+(turns-1-t)*75),120,190);
        uint16_t lip=RGB(cathode_r+(255u-cathode_r)*spark/255u,
                         cathode_g+(237u-cathode_g)*spark/255u,
                         cathode_b+(169u-cathode_b)*spark/255u);
        cv_rect(cx+1,y+2,4,1,lip);           /* front lip winds toward the viewer */
        cv_rect(cx-3,y+3,5,1,lip);
        cv_rect(cx-5,y+2,2,2,RGB(116u+heat/2u,56u+heat/3u,33));
    }
    cv_rect(cx-5,heel-5,1,3,warmth);
    cv_rect(cx-10,heel,21,2,glass); cv_rect(cx-11,heel+2,23,5,RGB(62,40,34));
    cv_rect(cx-10,heel+3,21,1,RGB(153,102,76));
    for (int k=-1;k<=1;++k) cv_rect(cx+k*6,heel+7,1,5,RGB(134,79,51));
}

static unsigned kr_heater(unsigned elapsed,unsigned delay)
{
    if (elapsed<=delay) return 0;
    unsigned t=elapsed-delay;
    if (t>=620u) return 255u;
    return t*t*255u/(620u*620u);
}

/* All routes on the socket board are orthogonal. Pad edges and stamped
 * lettering share the 44..196 register; valve, output and hyphen share x=120. */
static void kr_plate_branch(unsigned branch,int cx,unsigned elapsed)
{
    const int axis=120,knee=cx<axis?108:132;
    int travel=(int)elapsed-265-(int)branch*165;
    uint16_t track=RGB(126,76,52);
    int mx=120,my=131;
    if (cx==axis) cv_rect(cx,124,1,17,track);
    else {
        cv_rect(cx,124,1,9,track);
        cv_rect(cx<knee?cx:knee,132,31,1,track);
        cv_rect(knee,132,1,9,track);
        cv_rect(knee<axis?knee:axis,140,13,1,track);
        mx=(cx+knee)/2; my=132;
    }
    int length=cx==axis?16:58;
    int front=travel*(length+16)/590-3;
    if(travel>=0 && front<length+14) {
        int start=front>13?front-13:0,end=front+2<length?front+2:length;
        for(int d=start;d<=end;++d) {
            int px=cx,py=124,dir=cx<axis?1:-1;
            if(cx==axis || d<8) py+=d;
            else if(d<38) { py=132; px+=dir*(d-8); }
            else if(d<46) { py=132+d-38; px=knee; }
            else { py=140; px=knee+dir*(d-46); }
            unsigned light=kr_glint(front-d,3,14);
            cv_rect(px,py,1,1,RGB(128+light/2,72-light/5,47+light/12));
            if(d==front) {
                cv_rect(px-1,py-1,3,3,RGB(153,115,255));
                cv_rect(px,py,1,1,RGB(235,242,255));
            }
        }
    }
    float weight=kr_plate_pickup(branch),magnitude=__builtin_fabsf(weight);
    unsigned side=3u;
    while(side<8u && (float)((side+1u)*(side+1u))<=9.f+135.f*magnitude) ++side;
    uint16_t ink=weight<0.f?RGB(219,150,111):RGB(186,87,53);
    unsigned pad=kr_glint(front-(cx==axis?7:23),9,17);
    if(pad) ink=RGB(209+pad/6,112+pad*2/5,66+pad/3);
    cv_rect(mx-(int)side/2-1,my-(int)side/2-1,(int)side+2,(int)side+2,KR_VOID);
    if (weight<0.f) kr_outline(mx-(int)side/2,my-(int)side/2,(int)side,(int)side,ink);
    else cv_rect(mx-(int)side/2,my-(int)side/2,(int)side,(int)side,ink);
}

/* Eight distinct steel-stamp glyphs. KRUPP uses broad punches; NEURAL uses
 * narrower punches at the same tracking so the two terms flank the center pin. */
static const uint8_t kr_punches[][10]={
    {17,17,18,20,24,24,20,18,17,17}, /* K */
    {30,17,17,17,30,20,20,18,17,17}, /* R */
    {17,17,17,17,17,17,17,17,17,14}, /* U */
    {30,17,17,17,17,30,16,16,16,16}, /* P */
    {17,25,25,21,21,21,19,19,17,17}, /* N */
    {31,16,16,16,30,16,16,16,16,31}, /* E */
    {14,17,17,17,17,31,17,17,17,17}, /* A */
    {16,16,16,16,16,16,16,16,16,31}  /* L */
};

static int kr_punch(int x,int width,unsigned letter,int front)
{
    const uint8_t *rows=kr_punches[letter];
    for(int col=0;col<5;++col) {
        int mask=16>>col;
        int left=x+col*width/5,w=(col+1)*width/5-col*width/5;
        int center=left+w/2,edge=center<120?center-44:196-center;
        unsigned ember=kr_glint(front-edge-9,8,24),spark=kr_glint(front-edge,5,7);
        uint16_t face=RGB(231-ember/12+spark/12,192-ember*3/5+spark/5,144-ember/3+spark*2/5);
        uint16_t lip=RGB(253,222-ember/2+spark/8,174-ember/4+spark*5/16);
        uint16_t foot=RGB(185+spark/4,135-ember*2/5+spark/4,93-ember/6+spark/3);
        for(int row=0;row<10;++row) {
            if(!(rows[row]&mask)) continue;
            int y=152+2*row;
            cv_rect(left,y,w,2,face);
            if(row==0 || !(rows[row-1]&mask)) cv_rect(left,y,w,1,lip);
            if(row==9 || !(rows[row+1]&mask)) cv_rect(left,y+1,w,1,foot);
        }
    }
    return x+width+2;
}

static void kr_plate_title(unsigned elapsed,unsigned glow)
{
    /* KRUPP-NEURAL, the hyphen is a machined slot directly under the output. */
    const unsigned left[5]={0,1,2,3,3},right[6]={4,5,2,1,6,7};
    const int lw[5]={12,12,12,11,11},rw[6]={10,9,10,9,9,9};
    /* Two reflected fronts meet below the summing pin at 1,100 ms. */
    int front=((int)elapsed-260)*76/840,x=44;
    for(unsigned i=0;i<5;++i) x=kr_punch(x,lw[i],left[i],front);
    cv_rect(116,161,9,2,RGB(238-glow/10,202+glow/8,153+glow*2/5));
    cv_rect(117,160,7,1,RGB(253,222+glow/8,174+glow*5/16));
    x=131;
    for(unsigned i=0;i<6;++i) x=kr_punch(x,rw[i],right[i],front);
}

static void kr_startup(unsigned elapsed)
{
    uint16_t copper=RGB(122,77,55);
    /* Probe pads on a pair of flat traces give the board and type common edges. */
    cv_rect(47,127,32,1,copper); cv_rect(162,127,32,1,copper);
    kr_outline(44,125,5,5,copper); kr_outline(192,125,5,5,copper);
    for (unsigned b=0;b<3;++b) kr_plate_branch(b,78+42*(int)b,elapsed);
    cv_rect(120,140,1,8,copper); cv_rect(118,147,5,1,copper);
    cv_rect(116,136,9,9,KR_VOID);
    unsigned glow=kr_glint((int)elapsed-1100,65,420);
    kr_outline(116,136,9,9,RGB(182+glow/12,103+glow/4,70+glow*2/3));
    unsigned arrival=kr_heater(elapsed,340u);
    cv_rect(119,139,3,3,RGB(71u+arrival*183u/255u-glow/5,29u+arrival*152u/255u+glow/5,
                             23u+arrival*75u/255u+glow*3u/5u));
    kr_valve(78,70,kr_heater(elapsed,0),(int)elapsed);
    kr_valve(120,54,kr_heater(elapsed,170),(int)elapsed-170);
    kr_valve(162,70,kr_heater(elapsed,340),(int)elapsed-340);
    kr_plate_title(elapsed,glow);
}

static void kr_main_band(int top,int height,unsigned boot,unsigned elapsed)
{
    cv_begin(240,(unsigned)height,KR_VOID);
    cv_oy=-top;
    if (boot) kr_startup(elapsed);
    else {
        kr_outline(8,22,224,172,KR_RULE);
        if (kr_page) kr_crossbar();
        else kr_field();
    }
    cv_blit(0,(unsigned)top);
}

void app_splash(void)
{
    lcd_fill(0,0,240,240,KR_VOID);
    kr_main_band(22,86,1,0);
    kr_main_band(108,86,1,0);
}

static void kr_rails(void)
{
    cv_begin(240,22,KR_VOID);
    if (kr_aux_hint && (unsigned)(plat_ms()-kr_aux_at)<1150u) {
        unsigned capacity = kr_aux_hint == 4u;
        cv_text(8,3,&FONT_XS,capacity?"LIMIT":"LAYERS",KR_COPPER);
        kr_digits(capacity?44:51,3,capacity?kr_stats.admitted:kr_stats.layers,KR_BONE);
    } else {
        cv_text(8,1,&FONT_B,"KRUPP",KR_COPPER);
    }
    cv_text(67,3,&FONT_XS,kr_page?"B / CROSSBAR":"A / FIELD",RGB(195,103,74));
    cv_rect(158,9,4,4,kr_stats.clipped?RGB(255,56,20):kr_phosphor(kr_out_glow,0));
    kr_digits(169,3,plat_cpu_pct(),KR_COPPER); cv_text(188,3,&FONT_XS,"%",KR_COPPER);
    kr_digits(205,3,kr_stats.active,KR_COPPER); cv_text(221,3,&FONT_XS,"V",KR_COPPER);
    cv_blit(0,0);
    cv_begin(240,46,KR_VOID);
    /* The outer edges follow the field at x=8 and x=231. Opposed inset
     * corner brackets echo the Xenolith faceplate in KRUPP's copper palette. */
    const uint16_t corner=RGB(158,68,45), dark=RGB(54,18,14);
    kr_outline(8,1,224,43,KR_RULE);
    cv_rect(10,3,16,1,corner); cv_rect(10,3,1,7,corner);
    cv_rect(214,41,16,1,corner); cv_rect(229,35,1,7,corner);
    cv_rect(119,5,1,13,dark); cv_rect(119,25,1,13,dark);
#ifdef KR_ENDPOINT_SPECIMENS
    const char *const names[4]={"LATENT X","LATENT Y","RECURRENT","MEMORY"};
#else
    cv_rect(14,21,98,1,dark); cv_rect(127,21,98,1,dark);
    const char *const names[4]={"LATENT X","LATENT Y","RECURRENCE","MEMORY SWEEP"};
#endif
    for (unsigned k=0;k<4;++k) {
        int x=13+112*(int)(k%2),y=4+19*(int)(k/2);
        int value_y=y,gauge_y=y+13;
#ifdef KR_ENDPOINT_SPECIMENS
        y=k<2?2:16; value_y=k<2?2:22; gauge_y=k<2?15:40;
        if(k>=2) cv_text(x,27,&FONT_XS,k==2?"RESONANCE":"SWEEP",KR_COPPER);
#endif
        unsigned value=(kr_knob[k]*100u+63u)/127u;
        char decimal[5]={(char)('0'+value/100u),'.',(char)('0'+value/10u%10u),(char)('0'+value%10u),0};
        cv_text(x,y,&FONT_XS,names[k],KR_COPPER);
        cv_text(x+80,value_y,&FONT_XS,decimal,KR_BONE);
        cv_rect(x,gauge_y,103,1,KR_RULE);
        cv_rect(x,gauge_y,103u*kr_knob[k]/127u,1,RGB(186,77,48));
    }
    cv_blit(0,194);
}

static void kr_draw(unsigned now,unsigned dt)
{
    kr_sample_light(dt);
    unsigned elapsed=now-kr_boot_at;
    if (elapsed>=1550u || kr_stats.active || kr_page) kr_boot_lit=0;
    kr_main_band(22,86,kr_boot_lit,elapsed);
    kr_main_band(108,86,kr_boot_lit,elapsed);
    if (!kr_boot_lit && (kr_rail_dirty || now-kr_last_rail>=175u)) {
        kr_rails(); kr_last_rail=now; kr_rail_dirty=0;
    }
    plat_leds((1u<<B_HOME)|(kr_glo<<B_GLO)|kr_panel_leds(),kr_prior_keys|kr_kept);
    ++kr_ui_frames;
}
