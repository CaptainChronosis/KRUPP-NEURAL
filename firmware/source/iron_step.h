#ifndef KR_IRON_STEP_H
#define KR_IRON_STEP_H
#ifndef KR_INLINE
#define KR_INLINE static inline __attribute__((always_inline))
#endif
KR_INLINE float iron_abs(float x){return x<0.f?-x:x;}
KR_INLINE float iron_max(float a,float b){return a>b?a:b;}
KR_INLINE float iron_clip(float x,float lo,float hi){return x<lo?lo:(x>hi?hi:x);}
KR_INLINE float iron_soft(float x){return x/(1.f+iron_abs(x));}
KR_INLINE float iron_guard(float x){
    float mag=iron_abs(x),e=mag-.60f;
    if(e<=0.f)return x;
    float y=.60f+.34f*e/(.34f+e);
    return x<0.f?-y:y;
}
/* Lossless two-coordinate scattering. A velocity-dependent angle transfers
   energy between actual modes without creating energy in the scatter itself. */
KR_INLINE void iron_scatter(float *a,float *b,float t) {
    const float norm=1.f/(1.f+t*t),co=(1.f-t*t)*norm,si=2.f*t*norm;
    const float first=*a,second=*b;
    *a=co*first-si*second;
    *b=si*first+co*second;
}

/* K3 opens the same pair of paths from a small body to the original full
   throw. At 44.1 kHz the short path spans 7..29 ms and the long 23..83 ms. */
KR_INLINE KNReturnTaps iron_taps(float rec) {
    const float r=iron_clip(rec,0.f,1.f);
    KNReturnTaps taps={(unsigned short)(309.5f+970.f*r),(unsigned short)(1014.5f+2645.f*r)};
    return taps;
}
KR_INLINE float iron_read_taps(const KNState *s,const float *line,unsigned stride,KNReturnTaps t) {
    const unsigned mask=KN_DELAY-1u;
    const float early=s->age>=t.early?line[((s->cursor-t.early)&mask)*stride]:0.f;
    const float late=s->age>=t.late?line[((s->cursor-t.late)&mask)*stride]:0.f;
    return .64f*early-.36f*late;
}
/* Move between stationary heads with a unity-sum crossfade. A fast stream
   of knob changes coalesces to the latest target when this transition ends.
   There is no moving read clock or abrupt jump to another stored sample. */
KR_INLINE float iron_return(KNState *s,const KNFrame *f,const float *line,unsigned stride) {
    if(!s->age) {s->taps=f->taps; s->fade_left=0;}
    if(!s->fade_left && (s->taps.early!=f->taps.early || s->taps.late!=f->taps.late)) {
        s->next_taps=f->taps; s->fade_left=KN_RETURN_FADE;
    }
    float wave=iron_read_taps(s,line,stride,s->taps);
    if(s->fade_left) {
        float blend=(float)(KN_RETURN_FADE-s->fade_left)*(1.f/(float)KN_RETURN_FADE);
        wave+=blend*(iron_read_taps(s,line,stride,s->next_taps)-wave);
        if(!--s->fade_left) s->taps=s->next_taps;
    }
    return wave;
}
/* Two damped reflections of this voice's previously radiated sound return
   into its *current* modal coordinates. No external sample or knob-dependent
   pitch oscillator participates. Delay is separate from the stereo room FIR. */
KR_INLINE float iron_step_strided(KNState *s,const KNFrame *f,float u,float *line,unsigned stride){
    const unsigned mask=KN_DELAY-1u;
    const float tapped=iron_return(s,f,line,stride);
    s->low+=.195f*(tapped-s->low);
    if(!s->age) s->return_gain=f->return_gain;
    else if(s->return_gain!=f->return_gain) {
        const float step=.86f/(float)KN_RETURN_FADE;
        const float delta=f->return_gain-s->return_gain;
        if(delta>step) s->return_gain+=step;
        else if(delta< -step) s->return_gain-=step;
        else s->return_gain=f->return_gain;
    }
    const float returned=s->return_gain*s->low;
    s->return_signal=returned;
    s->return_peak=iron_max(s->return_peak,iron_abs(returned));
    /* The learned loop gains scale immediate inter-modal contact. Asymmetric
       state-dependent rotation changes the harmonic response with playing
       level. Both planes exclude the pitch pole. Auxiliary plate displacement
       and string momentum remain genuine coordinates of the current body. */
    if(f->rec>0.f) {
        const float v01=iron_clip(2.2f*s->bus[0]-s->bus[1],-1.f,1.f);
        const float v12=iron_clip(2.1f*s->bus[1]+s->bus[2],-1.f,1.f);
        iron_scatter(&s->x[0][1],&s->x[1][2],f->loop[0]*(.52f+.60f*v01+.13f*v01*v01));
        iron_scatter(&s->y[1][2],&s->x[2][3],f->loop[1]*(.49f+.47f*v12)+f->loop[2]*.18f*v12*v12);
    }
    float sum=0.f,contact=0.f;
    for(unsigned b=0;b<3;++b){
        float band=0.f;
        for(unsigned m=0;m<4;++m){
            const float *v=f->mode[b][m];
            const float x=s->x[b][m],y=s->y[b][m];
            const float rx=v[KN_A]*x-v[KN_B]*y,ry=v[KN_B]*x+v[KN_A]*y;
            s->x[b][m]=iron_clip(rx+v[KN_G]*u+v[KN_RECEIVE]*returned,-2.5f,2.5f);
            s->y[b][m]=iron_clip(ry+v[KN_K]*v[KN_RECEIVE]*returned,-2.5f,2.5f);
            band+=v[KN_C]*s->x[b][m];
        }
        const float *co=f->contact[b];
        const float cx=s->contact_x[b],cy=s->contact_y[b];
        s->contact_x[b]=co[0]*cx-co[1]*cy+co[2]*returned;
        s->contact_y[b]=co[1]*cx+co[0]*cy;
        contact+=s->contact_x[b];
        s->bus[b]=band;
        sum+=band;
    }
    const float out=iron_guard(1.55f*sum+.22f*contact);
    line[s->cursor*stride]=out; s->cursor=(s->cursor+1u)&mask;
    if(s->age<KN_DELAY)++s->age;
    if(iron_abs(out)>1.e-6f)s->quiet=0u;else if(s->quiet<KN_DELAY)++s->quiet;
    return out;
}
KR_INLINE float iron_step(KNState *s,const KNFrame *f,float u,float *line) {
    return iron_step_strided(s,f,u,line,1u);
}
#endif
