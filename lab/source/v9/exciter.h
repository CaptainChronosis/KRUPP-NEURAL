#ifndef KRUPP_EXCITER_H
#define KRUPP_EXCITER_H

#include <stdint.h>

/* Mono normalized drive at 44.1 kHz. All state belongs to one voice. */
typedef struct {
    uint32_t noise;
    float phase, envelope, hammer, thump, previous_noise, bow_pressure;
} KrExciter;

void kr_excite_reset(KrExciter *e, uint32_t seed);
void kr_excite_block(KrExciter *e, float *u, unsigned n, float x, float y,
                     float f0, float gated_velocity, float strike_velocity);

void kr_excite_block_rate(KrExciter *,float *,unsigned,float,float,float,float,float,unsigned);
#endif
