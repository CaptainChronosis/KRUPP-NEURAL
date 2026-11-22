/* Keyed voices and release tails share the junction on every internal sample.
 * Private A/B feeds identical force/notes to identical independent junctions. */
static void kr_render_voices(int32_t *out,unsigned count,unsigned volume)
{
    static float drive[KR_DEFAULT_CAP][KN_HOP] __attribute__((section(".pool.bridge_io")));
    static float sound[KR_DEFAULT_CAP][KN_HOP] __attribute__((section(".pool.bridge_io")));
    float mixed[KN_HOP];
    unsigned switching=kr_want_glo!=kr_glo || kr_want_private!=kr_private;
    if(kr_switch_pending) {
        kr_saved_cap[kr_glo]=kr_stats.request;
        kr_glo=kr_want_glo; kr_private=kr_want_private;
        unsigned cap=kr_saved_cap[kr_glo];
        if(cap>kr_bridge_limit())cap=kr_bridge_limit();
        kr_stats.request=kr_stats.admitted=cap; kr_trim(cap);
        kr_bridge_clear();
        for(unsigned v=0;v<KR_DEFAULT_CAP;++v) {
            kn_bridge_reset_voice(&voices[v].work->core);
            voices[v].work->revision=0; kr_reclaim[v]=(KrReclaim){0};
        }
        kr_switch_pending=0; kr_fade_in=1; switching=0;
    }
    const KrBank *bank=&banks[selected];
    unsigned keyed=kr_stats.admitted,active=0,held=0;
    KrVoice *focus=0;
    if(throttle)--throttle;
    for(unsigned j=0;j<keyed;++j)if(voices[j].active) {
        KrVoice *v=&voices[j]; ++active; held+=v->held;
        if(!focus || v->held>focus->held ||
           (v->held==focus->held && v->age>focus->age))focus=v;
    }
    if(!active && kr_stats.active)kr_bridge_clear();
    kr_stats.active=active;kr_stats.held=held;kr_stats.playing=active!=0;
    if(kr_stats.peak_active<active)kr_stats.peak_active=active;
    ++kr_stats.blocks;
    unsigned capture=!(kr_stats.blocks&3u)||!publication||last_ui_active!=active||
            (focus && focus->age!=last_focus_age)||stopped!=display[publication&1u].stopped;
    KrDisplay *next=&display[(publication+1u)&1u];
    float peak=0.f, goal=active ? ((float)volume*(1.f/4096.f))*1.82f/fm_sqrtf((float)active):0.f;
    for(unsigned base=0;base<count;base+=KN_HOP) {
        unsigned n=count-base<KN_HOP ? count-base:KN_HOP;
        unsigned ni=kr_glo?n/2u:n;
        float goal_flip=(bank->panel_modes&1u)?1.f:0.f;
        kr_env_mix+=.12f*(goal_flip-kr_env_mix);
        if(fm_fabsf(goal_flip-kr_env_mix)<.0001f)kr_env_mix=goal_flip;
        float force_x=bank->x+kr_env_mix*(1.f-2.f*bank->x);
        float force_y=bank->y+kr_env_mix*(1.f-2.f*bank->y);
        KNBridgeVoice *cores[KR_DEFAULT_CAP];
        const float *exc[KR_DEFAULT_CAP]; float *audio[KR_DEFAULT_CAP];
        unsigned slot_id[KR_DEFAULT_CAP],live=0;
        for(unsigned j=0;j<keyed;++j) {
            KrVoice *v=&voices[j];
            if(!v->active || !valid_model || !bank->revision)continue;
            kr_bridge_target(v,bank);
            kr_excite_block_rate(&v->source,drive[live],ni,force_x,force_y,hz[v->key],v->gate,v->attack,kr_glo);
            v->attack=0.f;
            cores[live]=&v->work->core; exc[live]=drive[live];audio[live]=sound[live];slot_id[live++]=j;
        }
        for(unsigned i=0;i<ni;++i)mixed[i]=0.f;
        if(kr_private) {
            for(unsigned i=0;i<live;++i) {
                kn_bridge_panel(&kr_board[slot_id[i]],bank->x,bank->y,bank->rec,n,kr_glo);
                render_hot(&kr_board[slot_id[i]],&cores[i],&exc[i],&audio[i],1u,ni,kr_glo,kr_bridge_flags|((bank->panel_modes&8u)?4:0));
            }
        } else if(live) {
            kn_bridge_panel(&kr_board[0],bank->x,bank->y,bank->rec,n,kr_glo);
            render_hot(&kr_board[0],cores,exc,audio,live,ni,kr_glo,kr_bridge_flags|((bank->panel_modes&8u)?4:0));
        }
        for(unsigned i=0;i<live;++i) {
            KrVoice *v=&voices[slot_id[i]];
            kr_reclaim_mix(v,audio[i],ni);
            if(capture && v==focus && base+n==count)capture_voice(next,v,&v->work->frame,exc[i],ni);
            if(!v->held && v->released+1024u>=132300u) {
                for(unsigned k=0;k<ni;++k)
                    mixed[k]+=audio[i][k]*fm_clampf((132300.f-(float)(v->released+(k<<kr_glo)))/1024.f,0.f,1.f);
            } else for(unsigned k=0;k<ni;++k)mixed[k]+=audio[i][k];
            if(!v->held) {
                v->released+=n;
                if((v->released>8192u && v->work->core.level<1.e-6f && v->work->core.quiet>=(4096u>>kr_glo))
                    || v->released>=132300u) v->active=0;
            }
        }
        for(unsigned i=0;i<ni;++i) {
            float sample[2]={mixed[i],0.f};
            if(kr_glo)kr_glo_interpolate(&kr_fir,mixed[i],sample);
            for(unsigned p=0;p<(1u<<kr_glo);++p) {
                unsigned t=base+(i<<kr_glo)+p;
                master_gain+=.004f*(goal-master_gain);
                float mid=sample[p]*master_gain;
                float side=(mid!=0.f||body_head.tail)?kr_body_side(&body_head,&body_line,mid):0.f;
                float l=(mid+side)*1.995262315f,r=(mid-side)*1.995262315f;
                float pk=fm_maxf(fm_fabsf(l),fm_fabsf(r));
                if(pk>.5f){float c=kr_line_scale(pk); l*=c; r*=c;}
                if(fm_fabsf(l)>.97f||fm_fabsf(r)>.97f)++kr_stats.clipped;
                float edge=1.f;
                if(switching && t+64u>=count)edge=(float)(count-1u-t)*(1.f/63.f);
                if(kr_fade_in && t<64u)edge=(float)t*(1.f/63.f);
                l=fm_clampf(l,-.97f,.97f)*edge;r=fm_clampf(r,-.97f,.97f)*edge;
                peak=fm_maxf(peak,fm_maxf(fm_fabsf(l),fm_fabsf(r)));
                out[2*t]=(int32_t)(l*8388607.f);out[2*t+1]=(int32_t)(r*8388607.f);
            }
        }
    }
    kr_fade_in=0;kr_switch_pending=switching;
    if(!active && !body_head.tail) master_gain=0.f;
    kr_stats.peak_q15=(unsigned)(peak*32767.f);
    if(capture) {
        if(!focus || !focus->active){focus=0;capture_voice(next,0,kr_idle_frame(bank,kr_stats.last_note),0,0);}
        publish(next,bank,focus,out,count,peak);
    }
}
