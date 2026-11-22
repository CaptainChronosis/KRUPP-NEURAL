static void kr_bridge_frame(const KrBank *bank,float key,KNFrame *view,float frame[57])
{
    iron_key(&bank->shape,key,view);
    if(bank->panel_modes&2u)kr_modal_invert(view);
    for(unsigned m=0;m<12;++m) {
        float *row=view->mode[m/4][m%4];
        frame[m]=row[KN_A]; frame[12+m]=row[KN_B];
        frame[24+m]=row[KN_G]; frame[36+m]=row[KN_C]*bank->pickup[m/4];
        row[KN_C]=frame[36+m]; row[KN_K]=row[KN_RECEIVE]=0.f;
    }
    for(unsigned i=48;i<55;++i)frame[i]=0.f;
    for(unsigned i=0;i<4;++i)frame[48+i]=bank->v9_aux[i];
    frame[52]=bank->x; frame[53]=bank->y; frame[54]=9.f+bank->sweep;
    frame[55]=bank->v7_gain*kn9_register_gain(bank->x,bank->y,key);
    frame[56]=bank->rec;
}

/* On moves, key-dependent coefficient geometry for sounding notes can be
 * prepared by the foreground in the unpublished control bank. The interrupt
 * accepts a cached frame only on an exact MIDI key match. New/changed notes
 * fall back to direct preparation. This leaves the signal and slew identical. */
static void kr_prime_keys(KrBank *bank)
{
    bank->cached_count=0;
    bank->cached_glo=kr_glo;
    const float panel[4]={bank->x,bank->y,bank->rec,bank->sweep};
    for(unsigned slot=0;slot<KR_DEFAULT_CAP;++slot) {
        const volatile KrVoice *live=&voices[slot];
        if(!live->active)continue;
        unsigned key=live->key;
        unsigned i=0;
        for(;i<bank->cached_count;++i)if(bank->cached[i].key==key)break;
        if(i!=bank->cached_count)continue;
        KrPreparedKey *entry=&bank->cached[bank->cached_count++];
        float packed[57];
        entry->key=key;kr_bridge_frame(bank,hz[key],&entry->view,packed);
        kn_bridge_prepare(packed,panel,bank->cached_glo,entry->physical,entry->tuning);
    }
}

static const KNFrame *kr_idle_frame(const KrBank *bank,unsigned key)
{
    static unsigned revision,idle_key;
    static KNFrame idle;
    if(revision!=bank->revision || idle_key!=key) {
        float physical[57];
        kr_bridge_frame(bank,hz[key],&idle,physical);
        revision=bank->revision; idle_key=key;
    }
    return &idle;
}

static void kr_bridge_target(KrVoice *voice,const KrBank *bank)
{
    KrRecurrentWork *w=voice->work;
    float key=hz[voice->key];
    if(w->revision!=bank->revision || w->frequency!=key) {
        float physical[57];
        unsigned i=0;
        for(;i<bank->cached_count;++i)if(bank->cached[i].key==voice->key)break;
        if(i<bank->cached_count && kr_glo==bank->cached_glo) {
            const KrPreparedKey *p=&bank->cached[i];w->frame=p->view;
            kn_bridge_target_prepared(&w->core,p->physical,p->tuning,kr_glo);
        } else {
            kr_bridge_frame(bank,key,&w->frame,physical);
            kn_bridge_target(&w->core,physical,bank->x,bank->y,bank->rec,bank->sweep,kr_glo);
        }
        w->revision=bank->revision; w->frequency=key;
    }
}
