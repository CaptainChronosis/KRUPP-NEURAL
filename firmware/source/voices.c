/* One release-only spill beyond the public keyed capacity. */
#define KR_PRIVATE_SPILL
#include "voice_base.inc"

static unsigned spill_suspended;

static void iron_attack(KrEvent e)
{
    /* Layer intervals shared with live retuning. */
    release_owner(e.owner);
    stopped=0;
    unsigned layers=kr_stats.layers<kr_stats.admitted ? kr_stats.layers : kr_stats.admitted;
    for(unsigned layer=0;layer<layers;++layer) {
        int key=(int)e.note+intervals[layer];
        if (key<0 || key>127) continue;
        KrVoice *v=&voices[slot(e.owner,layer)];
        if (!(v->active && v->owner==e.owner && v->layer==layer && v->key==key)) {
            kr_reclaim_slot(v);

#ifdef KR_RESONANT_V6
            kn_bridge_reset_voice(&v->work->core);
            if(kr_private)kn_bridge_reset_board(&kr_board[v-voices]);
            v->work->revision=0;
#endif
            /* The canonical fresh strike belongs to the physical key and layer.
               Ongoing retriggers preserve excitation, modes and delayed sound. */
            const unsigned seed=0x42a151u+(unsigned)key*0x9e3779b9u+layer*0x85ebca6bu;
            kr_excite_reset(&v->source,seed);
        }
        v->age=++sequence;
        v->key=(uint8_t)key; v->owner=e.owner; v->layer=(uint8_t)layer;
        v->active=v->held=1; v->released=0;
        v->attack=v->gate=(float)e.value/127.f;
    }
    kr_stats.last_note=e.note;
}

void kr_audio(int32_t *out,unsigned count,unsigned volume)
{
    if (seen_panic!=panic_serial) {
        seen_panic=panic_serial;
        tail=head;
        kr_trim(0); spill.active=0;
        stopped=1; master_gain=0.f;
        kr_body_clear(&body_head); kr_bridge_clear();
        kr_tap_stop();
        kr_render_voices(out,count,volume);
        kr_tap_capture(out,count);
        return;
    }
    unsigned end=head;
    for(unsigned j=0;tail!=end && j<KR_QSIZE;++j) {
        KrEvent event=events[tail];
        tail=(tail+1u)&(KR_QSIZE-1u);
        if (event.op==KR_ON) {
            iron_attack(event);
        } else {
            if(event.op==KR_STOP) { spill.active=0; kr_bridge_clear(); kr_tap_stop(); }
            if(event.op==KR_CAP) {
                if(event.value>kr_bridge_limit()) event.value=kr_bridge_limit();
                spill_suspended=0;
                if(event.value<kr_stats.admitted) spill.active=0;
            }
            apply(event);
        }
    }
    kr_render_voices(out,count,volume);
    kr_tap_capture(out,count);
}

void kr_overload(void)
{
    if (spill.active) {
        spill.active=0;
        spill_suspended=1;
        ++kr_stats.overloads;
        return;
    }
    kr_reduce_keyed();
}
