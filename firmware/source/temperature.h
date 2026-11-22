/* Uniform MEMORY SWEEP coordinate shared by every voice and both HOME views. */
#pragma once
#include "krupp.h"

static inline KNMemoryMix kn_static_mix(float sweep)
{
    if (sweep <= 0.f) return (KNMemoryMix){0, 1, 0.f, 0.f};
    if (sweep >= 1.f) return (KNMemoryMix){KN_HEADS-2, KN_HEADS-1, KN_HEADS-1, 1.f};
    float position = sweep * (KN_HEADS-1);
    unsigned left = (unsigned)position;
    return (KNMemoryMix){left, left+1, position, position-(float)left};
}
