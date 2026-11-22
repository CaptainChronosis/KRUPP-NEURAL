#include "exciter.h"

static float clip(float x, float lo, float hi) {
    return x < lo ? lo : x > hi ? hi : x;
}

static float smooth_unit(float t) {
    t=clip(t,0.f,1.f);
    return t*t*(3.f-2.f*t);
}

/* Quadratic correction at each moving waveform discontinuity. */
static float blep(float t, float dt) {
    if (t < dt) {
        t /= dt;
        return 2.f * t - t * t - 1.f;
    }
    if (t > 1.f - dt) {
        t = (t - 1.f) / dt;
        return t * t + 2.f * t + 1.f;
    }
    return 0.f;
}

void kr_excite_reset(KrExciter *e, uint32_t seed) {
    e->noise = seed ? seed : 1u;
    e->phase = 0.f;
    e->envelope = 0.f;
    e->hammer = 0.f;
    e->thump = 0.f;
    e->previous_noise = 0.f;
    e->bow_pressure = 0.f;
}

void kr_excite_block_rate(KrExciter *e, float *u, unsigned n, float x, float y,
                     float f0, float gated_velocity, float strike_velocity, unsigned half) {
    x = clip(x, 0.f, 1.f);
    y = clip(y, 0.f, 1.f);
    const float dt = clip(f0, 20.f, 4000.f) / (half?22050.f:44100.f);
    float noise_rate=half?.4071f:.23f, atk=half?.007984f:.004f,rel=half?.003996f:.002f;
    float hammer_decay=half?.5776f:.76f,thump_decay=half?.887364f:.942f;
    /* The bowed bar, strings and their neighbors acquire pressure progressively.
     * Areas with an impulsive drive or the pure airway retain their original attack.
     * Bow pressure follows the gate even while X/Y is elsewhere, so a mid-note
     * passage onto the strings does not restart the articulation or phase. */
    float bowed=smooth_unit((y-.59f)/.22f)*smooth_unit((.72f-x)/.25f);
    /* A glottal onset opens from air pressure at the far voiced cavity.
     * Breath articulation nearer the wind corridor keeps its original edge. */
    float voiced=smooth_unit((y-.78f)/.20f)*smooth_unit((x-.76f)/.22f);
    float pressure_region=bowed+.80f*voiced;
    float strike_share=(1.f-.88f*y)*(1.f-bowed-voiced);
    const float pressure_attack=half?.00251636f:.00125897f;
    const float pressure_release=half?.00452488f:.002265f;
    const float gate = clip(gated_velocity, 0.f, 1.f);
    if (strike_velocity > 0.f) {
        e->hammer = clip(strike_velocity, 0.f, 1.f);
        e->thump = e->hammer;
    }
    for (unsigned i = 0; i < n; ++i) {
        e->noise = 1664525u * e->noise + 1013904223u;
        const float white = (float)(e->noise >> 8) * (2.f / 16777216.f) - 1.f;
        e->previous_noise += noise_rate * (white - e->previous_noise);
        e->envelope += (gate - e->envelope) * (gate > e->envelope ? atk : rel);
        e->bow_pressure+=(e->envelope-e->bow_pressure)*(e->envelope>e->bow_pressure?pressure_attack:pressure_release);
        const float saw = 2.f * e->phase - 1.f - blep(e->phase, dt);
        float edge = e->phase - .18f;
        if (edge < 0.f) edge += 1.f;
        const float reed = (e->phase < .18f ? .82f : -.18f)
                           + .5f * (blep(e->phase, dt) - blep(edge, dt));
        const float tine = .24f * e->hammer;
        const float skin = .058f * e->thump * (1.f + .7f * e->previous_noise);
        const float bow = .0019f * (saw + .10f * e->previous_noise);
        const float breath = .018f * (reed + .12f * e->previous_noise);
        const float strike = tine + x * (skin - tine);
        const float pressure=e->envelope+pressure_region*(e->bow_pressure-e->envelope);
        const float held = pressure * (bow + x * (breath - bow));
        u[i] = strike_share * strike + y * held;
        e->hammer *= hammer_decay;
        e->thump *= thump_decay;
        if (e->hammer < 1.e-12f) e->hammer = 0.f;
        if (e->thump < 1.e-12f) e->thump = 0.f;
        if (gate == 0.f && e->envelope < 1.e-8f) e->envelope = 0.f;
        e->phase += dt;
        if (e->phase >= 1.f) e->phase -= 1.f;
    }
}

void kr_excite_block(KrExciter *e,float *u,unsigned n,float x,float y,float key,float gate,float hit){kr_excite_block_rate(e,u,n,x,y,key,gate,hit,0);}

#ifdef KN9_EXCITER_HOST
__declspec(dllexport) void kr9_played_force(float *out,const float *panel,const float *gate,
                          const float *strike,unsigned hops,unsigned seed,unsigned half)
{
    KrExciter e;kr_excite_reset(&e,seed);
    unsigned n=half?32u:64u;
    for(unsigned i=0;i<hops;++i)
        kr_excite_block_rate(&e,out+i*n,n,panel[5*i],panel[5*i+1],panel[5*i+4],gate[i],strike[i],half);
}
#endif
