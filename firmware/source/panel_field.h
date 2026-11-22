/* The terrain is a reference-key acoustic measurement over XY. The diamond,
   two delay-time markers and the mode lamps read the current performance. */
#pragma once

typedef struct { int16_t x,y; } KrMeshPoint;
typedef struct { float x,y; unsigned time; } KrFieldPosition;
/* Display calibration. Lower tones mark locally similar specimens, warmer
   tones mark more redistribution across their twelve signed pickups. */
static const uint8_t kr_spread_palette[5][3]={
    {54,98,111},{108,77,133},{170,70,80},{216,127,72},{237,186,106}
};
static const float kr_relief_pixels=32.f,kr_shear_pixels=16.f,kr_spread_lift_pixels=13.f;
static const float kr_min_colour_span=.10f,kr_full_colour_spread=.08f;
enum { KR_GRID_LAST=KR_TERRAIN_GRID-1 };
static KrMeshPoint kr_mesh[KR_TERRAIN_GRID][KR_TERRAIN_GRID];
static KrTerrainPoint kr_height[KR_TERRAIN_GRID][KR_TERRAIN_GRID];
static uint8_t kr_tone[KR_TERRAIN_GRID][KR_TERRAIN_GRID];
static float kr_drawn_sweep;
static unsigned kr_mesh_ready,kr_field_clock,kr_positions;
static KrFieldPosition kr_path[8];

static float kr_field_bilerp(float a,float b,float d,float e,float u,float v)
{
    float top=a+u*(b-a),bot=d+u*(e-d);
    return top+v*(bot-top);
}

static uint16_t kr_field_ink(unsigned tone,unsigned shade,unsigned fire)
{
    unsigned slot=(tone*4u)/256u,frac=(tone*4u)%256u;
    unsigned rgb[3];
    for(unsigned k=0;k<3;++k) {
        unsigned a=kr_spread_palette[slot][k],b=kr_spread_palette[slot+1][k];
        unsigned base=(((256u-frac)*a+frac*b)*shade)>>16;
        unsigned peak=k==0?255u:(k==1?219u:149u);
        rgb[k]=(base*(255u-fire)+peak*fire)/255u;
    }
    return RGB(rgb[0],rgb[1],rgb[2]);
}

static void kr_prepare_terrain(void)
{
    float sweep=kr_view.specimen_phase;
    if(kr_mesh_ready==2 && sweep==kr_drawn_sweep) return;
    int ready=kr_ui_terrain(sweep,kr_height,4);
    if(!ready && kr_mesh_ready) return;
    const int last=KR_GRID_LAST;
    const KrTerrainPoint a=kr_height[0][0],b=kr_height[0][last],d=kr_height[last][0],e=kr_height[last][last];
    float lo=1.f,hi=0.f;
    for(int r=0;r<=last;++r) for(int c=0;c<=last;++c) {
        float spread=kr_height[r][c].variation;
        if(spread<lo)lo=spread;
        if(spread>hi)hi=spread;
    }
    /* Retain local contrast on a trained bank. Small absolute differences
       cannot turn a nearly collapsed bank into a multicoloured map. */
    float span=hi-lo>kr_min_colour_span?hi-lo:kr_min_colour_span;
    float visibility=hi<kr_full_colour_spread?hi/kr_full_colour_spread:1.f;
    for(int r=0;r<=last;++r) for(int c=0;c<=last;++c) {
        float u=(float)c/(float)last,v=(float)r/(float)last;
        KrTerrainPoint node=kr_height[r][c];
        float local=.5f+(node.variation-.5f*(lo+hi))/span;
        kr_tone[r][c]=(uint8_t)(255.f*visibility*(.85f*local+.15f*node.variation)+.5f);
        /* Remove the broad four-corner tilt. The remaining height captures
           curvature inside that terrain instead of pulling the panel down
           toward whichever corner has the highest mean frequency. */
        float plane=kr_field_bilerp(a.octave,b.octave,d.octave,e.octave,u,v);
        float dz=ready?node.octave-plane:0.f;
        float relief=kr_relief_pixels*dz/(1.f+.58f*__builtin_fabsf(dz));
        float power=kr_field_bilerp(a.pickup_power,b.pickup_power,d.pickup_power,e.pickup_power,u,v);
        float shear=(node.pickup_power-power)/(.2f+node.pickup_power+power);
        float x=18.f+(203.f+6.f*v)*u-3.f*v+4.f*u*(1.f-u)*kr_shear_pixels*shear;
        float corner_spread=kr_field_bilerp(a.variation,b.variation,d.variation,e.variation,u,v);
        float spread_ridge=visibility*(node.variation-corner_spread)/span;
        float y=46.f+116.f*v+3.f*(u-.5f)-relief-kr_spread_lift_pixels*spread_ridge;
        if(c && x<kr_mesh[r][c-1].x+7)x=(float)(kr_mesh[r][c-1].x+7);
        if(r && y<kr_mesh[r-1][c].y+3)y=(float)(kr_mesh[r-1][c].y+3);
        if(x>225.f-7.f*(last-c))x=225.f-7.f*(last-c);
        if(y>165.f-3.f*(last-r))y=165.f-3.f*(last-r);
        if(x<14.f)x=14.f;
        if(x>225.f)x=225.f;
        if(y<43.f)y=43.f;
        if(y>165.f)y=165.f;
        kr_mesh[r][c]=(KrMeshPoint){(int16_t)(x+.5f),(int16_t)(y+.5f)};
    }
    kr_mesh_ready=ready?2:1;
    if(ready) kr_drawn_sweep=sweep;
}

static KrMeshPoint kr_mesh_xy(float x,float y)
{
    float gx=x*KR_GRID_LAST,gy=y*KR_GRID_LAST;
    int c=(int)gx,r=(int)gy;
    if(c>=KR_GRID_LAST)c=KR_GRID_LAST-1;
    if(r>=KR_GRID_LAST)r=KR_GRID_LAST-1;
    float s=gx-(float)c,t=gy-(float)r;
    KrMeshPoint a=kr_mesh[r][c],b=kr_mesh[r][c+1],d=kr_mesh[r+1][c],e=kr_mesh[r+1][c+1];
    float top_x=a.x+s*(b.x-a.x),bottom_x=d.x+s*(e.x-d.x);
    float top_y=a.y+s*(b.y-a.y),bottom_y=d.y+s*(e.y-d.y);
    return (KrMeshPoint){(int16_t)(top_x+t*(bottom_x-top_x)+.5f),(int16_t)(top_y+t*(bottom_y-top_y)+.5f)};
}

static void kr_field_tick(unsigned dt)
{
    if(kr_page || kr_boot_lit) { kr_positions=0; return; }
    kr_prepare_terrain();
    kr_field_clock+=dt;
    if(kr_view.stopped && !kr_view.active) { kr_positions=0; return; }
    if(kr_positions<8u) ++kr_positions;
    for(unsigned i=kr_positions-1;i>0;--i) kr_path[i]=kr_path[i-1];
    kr_path[0]=(KrFieldPosition){kr_view.x,kr_view.y,kr_field_clock};
}

static KrMeshPoint kr_past_position(unsigned age)
{
    for(unsigned i=1;i<kr_positions;++i) {
        unsigned lo=kr_field_clock-kr_path[i-1].time,hi=kr_field_clock-kr_path[i].time;
        if(age<=hi && hi>lo) {
            float t=(float)(age-lo)/(float)(hi-lo);
            return kr_mesh_xy(kr_path[i-1].x+t*(kr_path[i].x-kr_path[i-1].x),
                              kr_path[i-1].y+t*(kr_path[i].y-kr_path[i-1].y));
        }
    }
    return kr_mesh_xy(kr_path[kr_positions-1].x,kr_path[kr_positions-1].y);
}

static void kr_mesh_edge(KrMeshPoint a,KrMeshPoint b,KrMeshPoint cursor,unsigned firing,
                         unsigned tone,unsigned transverse,unsigned rim)
{
    if((a.y+cv_oy<cv_y0 && b.y+cv_oy<cv_y0) ||
       (a.y+cv_oy>=cv_y1 && b.y+cv_oy>=cv_y1)) return;
    int dx=(a.x+b.x)/2-cursor.x,dy=(a.y+b.y)/2-cursor.y;
    int reach=54-((dx<0?-dx:dx)+(dy<0?-dy:dy));
    unsigned light=reach>0?(unsigned)reach*firing/54u:0;
    int rise=a.y-b.y;
    unsigned slope=(unsigned)(rise<0?-rise:rise);
    if(slope>15u)slope=15u;
    unsigned shade=(transverse?178u+slope*2u:140u)+(rim?26u:0u);
    cv_line(a.x,a.y,b.x,b.y,kr_field_ink(tone,shade,light));
}

static void kr_terrain_label(int right,int y,const char *name,float weight)
{
    int w=text_w(&FONT_XS,name),x=right?225-w:15;
    unsigned k=(unsigned)(weight*255.f);
    cv_text(x,y,&FONT_XS,name,RGB(160u+85u*k/255u,98u+88u*k/255u,68u+65u*k/255u));
    int rail=y<40?37:185,width=29,fill=(int)(weight*(float)width+.5f);
    cv_rect(right?225-width:15,rail,width,1,KR_RULE);
    cv_rect(right?225-fill:15,rail,fill,1,KR_COPPER);
}

static void kr_field(void)
{
    if(!kr_mesh_ready) kr_prepare_terrain();
    float x=kr_view.x,y=kr_view.y;
    KrMeshPoint cursor=kr_mesh_xy(x,y);
    unsigned firing=0;
    for(unsigned m=0;m<12;++m) if(kr_mode_heat[m]>firing) firing=kr_mode_heat[m];
    for(unsigned r=0;r<KR_TERRAIN_GRID;++r) for(unsigned c=0;c<KR_TERRAIN_GRID;++c) {
        KrMeshPoint a=kr_mesh[r][c];
        if(r<KR_GRID_LAST) kr_mesh_edge(a,kr_mesh[r+1][c],cursor,firing,(kr_tone[r][c]+kr_tone[r+1][c])/2u,0,c==0||c==KR_GRID_LAST);
        if(c<KR_GRID_LAST) kr_mesh_edge(a,kr_mesh[r][c+1],cursor,firing,(kr_tone[r][c]+kr_tone[r][c+1])/2u,1,r==0||r==KR_GRID_LAST);
    }
    if(kr_positions>1 && kr_return_glow>8 && kr_view.rec>0.f) {
        unsigned glow=(unsigned)((float)kr_return_glow*kr_view.rec);
        KNReturnTaps taps=kr_ui_return_taps(kr_view.rec);
        /* The display samples the path at the selected acoustic travel times. */
        KrMeshPoint old=kr_past_position((10u*taps.late+220u)/441u);
        KrMeshPoint recent=kr_past_position((10u*taps.early+220u)/441u);
        /* Each tap marks a sampled XY position without drawing a path across the mesh. */
        kr_diamond(old.x,old.y,2,kr_phosphor(30u+glow/2u,1));
        kr_diamond(recent.x,recent.y,2,kr_phosphor(48u+glow*3u/4u,0));
    }
    for(int i=7;i>=0;--i) {
        int tx=cursor.x+kr_trail_x[i]/2,ty=cursor.y+kr_trail_y[i]/2;
        if((kr_trail_x[i]||kr_trail_y[i]) && tx>=13 && tx<=226 && ty>=40 && ty<=169)
            cv_rect(tx,ty,2,2,kr_phosphor(195u-17u*(unsigned)i,0));
    }
    kr_diamond(cursor.x,cursor.y,5,KR_VOID);
    kr_diamond(cursor.x,cursor.y,4,KR_BONE);
    cv_rect(cursor.x-1,cursor.y-1,3,3,KR_BONE);
    kr_terrain_label(0,23,"METAL",(1.f-x)*(1.f-y)); kr_terrain_label(1,23,"SKIN",x*(1.f-y));
    kr_terrain_label(0,171,"BOW",(1.f-x)*y); kr_terrain_label(1,171,"THROAT",x*y);
    cv_text(84,23,&FONT_XS,"SPREAD",RGB(153,118,112));
    for(unsigned i=0;i<5;++i) cv_rect(124+6*(int)i,29,5,3,kr_field_ink(i*255u/4u,246,0));
    /* Twelve small lamps, ordered as the model's mode slots. */
    for(unsigned m=0;m<12;++m) {
        int px=69+8*(int)m+2*(int)(m/4);
        cv_rect(px,187,6,3,RGB(75,33,28));
        unsigned h=(kr_mode_heat[m]*6u+127u)/255u;
        if(h) cv_rect(px,190-(int)h,6,(int)h,kr_phosphor(50u+kr_mode_heat[m]*205u/255u,0));
    }
}
