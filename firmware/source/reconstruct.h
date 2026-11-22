/* SPDX-License-Identifier: MPL-2.0
 * 2x interpolation. The nonzero taps correspond to the 63-tap, beta 8.6
 * halfband design in XENOLITH/source/xenolith_quality.c. One history per
 * mono mix, before stereo radiation. Both polyphases have unit DC gain. */
#pragma once
typedef struct { float hist[64]; unsigned write; } KrGloFir;
static inline void kr_glo_interpolate(KrGloFir *state, float input, float pair[2])
{
    static const float taper[16] = {
        -.000013682310342f,.000073679824780f,-.00021592065572f,.00049873709007f,
        -.0010020225852f,.0018300546271f,-.0031149912511f,.0050232894202f,
        -.0077699291801f,.011651144673f,-.017121129290f,.024981912269f,
        -.036911386447f,.057271132152f,-.10215353194f,.31697309061f
    };
    unsigned index=state->write;
    state->hist[index]=state->hist[index+32]=input;
    const float *newest=&state->hist[index+32];
    float sum=0.f;
    for(int k=0;k<16;++k) sum+=taper[k]*(newest[-k]+newest[k-31]);
    pair[0]=sum*1.9999964237f;
    pair[1]=newest[-15];
    state->write=(index+1u)&31u;
}
