    unsigned trigger_stop=0, now=plat_ms();
    touch_poll();
    unsigned keys=touch_keys(), edges=keys^kr_prior_keys;
    unsigned changed=((pressed>>B_ENV)&1u)|(((pressed>>B_SEL)&1u)<<1)|
                     (((pressed>>B_EDIT)&1u)<<2)|(((pressed>>B_FX)&1u)<<3);
    if(changed) {
        kr_switches^=changed;
        kr_panel_modes(kr_switches);
        kr_pending_controls=kr_dirty=1;
    }
    if(pressed&(1u<<B_LFO)) {
        kr_walk_on^=1u;
        if(kr_walk_on)kr_walk_start(now,kr_knob);
        else kr_queue((KrEvent){KR_WALK_OWNER,KR_OFF,0,0});
        kr_pending_controls=kr_dirty=1;
    }
    if(pressed&(1u<<B_PLAY)) {
        kr_latch^=1u;
        if(kr_latch)kr_kept|=kr_prior_keys;
        else {kr_local_off(kr_kept&~keys);kr_kept=0;}
        kr_dirty=1;
    }
    if(pressed&((1u<<B_OCTDN)|(1u<<B_OCTUP))) {
        kr_octave+=((pressed>>B_OCTUP)&1u)-((pressed>>B_OCTDN)&1u);
        if(kr_octave< -3)kr_octave=-3;
        if(kr_octave>3)kr_octave=3;
        kr_tune_local(kr_octave,keys|kr_kept);
        kr_dirty=1;
    }
    if(kr_latch && !kr_prior_keys && keys) {kr_local_off(kr_kept);kr_kept=0;}
    for(unsigned k=0;edges && k<NKEYS;++k) {
        unsigned bit=1u<<k;
        if(!(edges&bit))continue;
        edges&=~bit;
        if(keys&bit) {
            kr_root_key=k;
            if(kr_latch)kr_kept|=bit;
            kr_queue((KrEvent){(uint16_t)(0x4000u+k),KR_ON,(uint8_t)kr_limit_key(53+12*kr_octave+(int)k),(uint8_t)touch_vel(k)});
        } else if(!kr_latch)kr_local_off(bit);
        kr_dirty=1;
    }
    kr_prior_keys=keys;
