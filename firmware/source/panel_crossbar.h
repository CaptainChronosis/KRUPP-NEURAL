/* HOME B. The decoder graph follows one inspected specimen on the left.
   The analyzer on the right measures the instrument's post-master audio. */
#pragma once

static uint16_t kr_cross_lamp(unsigned heat)
{
    return heat?kr_phosphor(48u+heat*198u/255u,0):RGB(99,47,40);
}

static unsigned kr_cross_drive(unsigned f,unsigned g)
{
    const float (*d)[4]=kr_graph.drive;
    /* Each original family meter is the mean over its own outputs. Weight
       these means by their channel counts to display equal per-output units. */
    float value=f==0?(11.f*d[0][g]+12.f*d[1][g])/23.f:
                f==1?(12.f*d[2][g]+3.f*d[3][g]+3.f*d[4][g])/18.f:d[5][g];
    return kr_level(value,.025f);
}

static void kr_cross_hidden(void)
{
    const uint16_t track=RGB(106,56,45);
    const int terminal[2]={65,101};
    for(unsigned k=0;k<2;++k) {
        int x=30+5*(int)k;
        cv_text(14,terminal[k]-7,&FONT_XS,k?"Y":"X",KR_COPPER);
        cv_rect(23,terminal[k],x-22,1,KR_COPPER);
        cv_rect(x,50+5*(int)k,1,64,track);
        for(unsigned g=0;g<4;++g) {
            int y=50+21*(int)g+5*(int)k;
            cv_rect(x,y,45-x,1,track);
            unsigned heat=kr_level(kr_graph.input_drive[g][k],.12f);
            cv_rect(x-1,y-1,3,3,kr_cross_lamp(heat));
        }
    }
    for(unsigned g=0;g<4;++g) {
        int y=52+21*(int)g;
        cv_rect(44,y-2,1,6,track);
        cv_rect(44,y,45,1,track);
        for(unsigned j=0;j<8;++j) {
            unsigned heat=kr_level(kr_graph.hidden[8*g+j],.42f);
            int x=49+5*(int)j;
            cv_rect(x-1,y-3,3,7,kr_cross_lamp(heat));
            if(!heat) cv_rect(x,y-2,1,5,KR_VOID);
        }
        int bus=98+9*(int)g;
        cv_rect(88,y,bus-87,1,track);
        cv_rect(bus-1,y-1,3,3,KR_COPPER);
    }
}

/* Each pad is one real connection group from eight neurons to one physical
   output family. Four shared trunks replace 24 individual fanout traces. */
static void kr_cross_projections(void)
{
    const uint16_t track=RGB(96,48,40);
    for(unsigned g=0;g<4;++g) {
        int x=98+9*(int)g,source=52+21*(int)g;
        int top=source<55?source:55,bottom=source>109?source:109;
        cv_rect(x,top,1,bottom-top+1,track);
    }
    for(unsigned f=0;f<3;++f) {
        int y=55+27*(int)f;
        cv_rect(98,y,44,1,track);
        for(unsigned g=0;g<4;++g) {
            unsigned heat=kr_cross_drive(f,g);
            cv_rect(97+9*(int)g,y-1,3,3,kr_cross_lamp(heat));
        }
        kr_diamond(145,y,3,RGB(163,89,57));
    }
}

static const uint16_t kr_fft_palette[16]={
    KR_VOID,RGB(34,12,17),RGB(49,13,22),RGB(68,18,26),
    RGB(88,22,31),RGB(109,28,34),RGB(130,39,37),RGB(153,54,39),
    RGB(173,71,42),RGB(191,90,45),RGB(208,113,53),RGB(225,138,64),
    RGB(238,163,78),RGB(247,185,102),RGB(253,210,139),RGB(255,231,178)
};

static void kr_cross_spectrogram(void)
{
    const uint16_t rim=RGB(97,47,38),tick=RGB(153,80,53);
    kr_outline(155,43,70,36,rim);
    for(unsigned t=0;t<KR_FFT_COLS;++t) {
        /* Bass to treble across, newest row below. Adjacent bins of the same
           colour share a fill. The 24 bands cover the complete 68-pixel axis. */
        for(unsigned b=0;b<KR_FFT_BANDS;) {
            unsigned first=b,ink=kr_analysis.spectrum[t][b++]>>4;
            while(b<KR_FFT_BANDS && (kr_analysis.spectrum[t][b]>>4)==ink) ++b;
            int left=68*(int)first/KR_FFT_BANDS,right=68*(int)b/KR_FFT_BANDS;
            if(ink) cv_rect(156+left,44+(int)t,right-left,1,kr_fft_palette[ink]);
        }
    }
    /* In the production 1024-point filterbank 1 kHz is in band 10,
       10 kHz in band 20. Ticks mark those bands' screen centres. */
    cv_rect(185,79,1,3,tick); cv_rect(214,79,1,3,tick);
    cv_text(156,80,&FONT_XS,"Hz",tick);
    cv_text(179,80,&FONT_XS,"1k",tick); cv_text(205,80,&FONT_XS,"10k",tick);
}

static void kr_cross_waveform(void)
{
    const uint16_t rim=RGB(97,47,38),rule=RGB(73,34,29);
    kr_outline(155,109,70,25,rim);
    cv_rect(156,121,68,1,rule);
    for(int x=173;x<=207;x+=17) cv_rect(x,120,1,3,rim);
    if(kr_analysis.scope!=KR_SCOPE_LOCKED && kr_analysis.scope!=KR_SCOPE_FREE) return;
    uint16_t ink=kr_analysis.scope==KR_SCOPE_LOCKED?RGB(255,202,134):RGB(205,134,90);
    int last_x=156,last_y=121-10*(int)kr_analysis.wave[0]/127;
    for(unsigned i=1;i<KR_SCOPE_POINTS;++i) {
        int x=156+(int)i*67/(KR_SCOPE_POINTS-1);
        int y=121-10*(int)kr_analysis.wave[i]/127;
        cv_line(last_x,last_y,x,y,ink);
        last_x=x; last_y=y;
    }
}

static void kr_cross_outputs(void)
{
    if(cv_oy+93>=cv_y0 && cv_oy+42<cv_y1) kr_cross_spectrogram();
    cv_text(156,94,&FONT_XS,"OSCILLOSCOPE",KR_COPPER);
    /* Trigger lamp: solid diamond for a single locked period, hollow for a
       free-running trace, dash for a deferred measurement; silent is dark. */
    if(kr_analysis.scope==KR_SCOPE_LOCKED) {
        uint16_t ink=RGB(255,202,134);
        kr_diamond(150,101,2,ink); cv_rect(149,100,3,3,ink);
    } else if(kr_analysis.scope==KR_SCOPE_FREE) kr_diamond(150,101,2,RGB(205,134,90));
    else if(kr_analysis.scope==KR_SCOPE_WAIT) cv_rect(149,101,3,1,RGB(153,100,77));
    if(cv_oy+134>=cv_y0 && cv_oy+109<cv_y1) kr_cross_waveform();
}

static void kr_cross_blend(void)
{
    cv_text(14,123,&FONT_XS,"BLEND",RGB(176,117,85));
    for(unsigned i=0;i<6;++i) {
        int x=50+9*(int)i;
        float share=kr_graph.head_mix[i];
        int h=(int)(6.f*share+.5f);
        cv_rect(x,126,6,6,RGB(72,34,29));
        if(h) cv_rect(x,132-h,6,h,kr_phosphor(64u+(unsigned)(share*177.f),0));
    }
    /* The read-head rail joins the three post-decoder mix junctions. */
    const uint16_t wire=RGB(89,43,33);
    cv_rect(104,129,42,1,wire);
    cv_rect(145,59,1,71,wire);
}

/* atan2(b,a) is the prepared pole angle in [0,pi]. Cross multiplication
   gives the true sounding order without trigonometry in the UI. */
static void kr_cross_pole_order(unsigned order[12])
{
    for(unsigned i=0;i<12;++i) {
        const KrModeDisplay *current=&kr_view.mode[i];
        unsigned j=i;
        while(j) {
            const KrModeDisplay *other=&kr_view.mode[order[j-1]];
            if(current->b*other->a>=other->b*current->a) break;
            order[j]=order[j-1]; --j;
        }
        order[j]=i;
    }
}

static void kr_cross_scope(int x,const float samples[16],unsigned heat,float scale)
{
    uint16_t ink=kr_phosphor(42u+heat*213u/255u,0);
    int last=166;
    cv_rect(x,166,15,1,KR_RULE);
    for(unsigned i=0;i<16;++i) {
        float s=samples[i];
        int y=166-(int)(8.f*s/(scale+__builtin_fabsf(s)));
        if(i) cv_line(x+((int)i-1)*14/15,last,x+(int)i*14/15,y,ink);
        last=y;
    }
}

static void kr_cross_body(void)
{
    const uint16_t label=RGB(187,125,88);
    cv_rect(14,138,211,1,RGB(116,61,45));
    cv_text(14,140,&FONT_XS,"EXC",label);
    cv_text(120-text_w(&FONT_XS,"12 MODES")/2,140,&FONT_XS,"12 MODES",label);
    cv_text(225-text_w(&FONT_XS,"OUT"),140,&FONT_XS,"OUT",label);
    unsigned order[12]; kr_cross_pole_order(order);
    uint16_t input=kr_phosphor(32u+kr_in_glow*189u/255u,0);
    uint16_t output=kr_phosphor(32u+kr_out_glow*189u/255u,1);
    uint16_t returned=kr_phosphor(26u+kr_return_glow*226u/255u,0);
    kr_cross_scope(13,kr_view.input_trace,kr_in_glow,.045f);
    kr_cross_scope(210,kr_view.output_trace,kr_out_glow,.012f);
    cv_rect(27,166,6,1,input); cv_rect(32,156,1,11,input);
    cv_rect(32,156,165,1,input);
    cv_rect(42,176,165,1,output); cv_rect(206,166,1,11,output); cv_rect(206,166,5,1,output);
    for(unsigned j=0;j<12;++j) {
        unsigned m=order[j],state=kr_mode_heat[m],pickup=kr_pickup_heat[m];
        int x=42+14*(int)j;
        cv_rect(x,157,1,4,input); cv_rect(x,172,1,4,output);
        cv_rect(x-3,160,7,13,RGB(67,32,30));
        int h=(int)((12u*state+127u)/255u);
        if(h) cv_rect(x-3,172-h,7,h,kr_phosphor(47u+state*175u/255u,0));
        cv_rect(x-3,172,7,1,kr_phosphor(31u+pickup*208u/255u,kr_pickup_negative[m]));
    }
    const char *delay="RECURRENT FEEDBACK";
    int w=text_w(&FONT_XS,delay),tx=120-w/2;
    cv_text(tx,178,&FONT_XS,delay,kr_phosphor(65u+kr_return_glow*178u/255u,1));
    cv_rect(32,186,tx-36,1,returned);
    cv_rect(tx+w+4,186,207-(tx+w+4),1,returned);
    cv_rect(206,177,1,10,returned); cv_rect(32,167,1,20,returned);
    cv_line(32,167,29,171,returned); cv_line(32,167,35,171,returned);
}

static void kr_crossbar(void)
{
    if(cv_oy+136>=cv_y0 && cv_oy+23<cv_y1) {
        char name[]="DECODER H0";
        name[9]=(char)('0'+kr_graph.head);
        cv_text(14,24,&FONT_XS,name,KR_COPPER);
        cv_text(153,24,&FONT_XS,"OUTPUT FFT",KR_COPPER);
        cv_rect(14,38,211,1,RGB(89,45,36));
        kr_cross_blend();
        kr_cross_projections();
        kr_cross_hidden();
        kr_cross_outputs();
    }
    if(cv_oy+192>=cv_y0 && cv_oy+138<cv_y1) kr_cross_body();
}
