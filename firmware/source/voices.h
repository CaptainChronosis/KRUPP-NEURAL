#pragma once
#include <stdint.h>
#include "krupp.h"
#define KR_TELEMETRY_BANDS 3
/* Three keyed voices and one independent release body. */
enum { KR_MAX=8, KR_GROUPS=8, KR_DEFAULT_CAP=8, KR_QSIZE=64 };
enum { KR_ON, KR_OFF, KR_CAP, KR_LAYERS, KR_STOP, KR_RETUNE };
typedef struct { uint16_t owner; uint8_t op, note, value; } KrEvent;
typedef struct {
    unsigned active, held, request, admitted, layers, overloads, drops, blocks, peak_active;
    unsigned peak_q15, last_note, playing, clipped;
} KrStats;
extern volatile KrStats kr_stats;
void kr_boot(void);
void kr_panel_modes(unsigned bits);
void kr_controls(const uint8_t knobs[4]);
void kr_queue(KrEvent event);
void kr_hard_stop(void);
void kr_overload(void);
void kr_audio(int32_t *out,unsigned frames,unsigned gain);

extern volatile unsigned kr_glo,kr_private,kr_bridge_flags;
unsigned kr_bridge_limit(void);
void kr_bridge_mode(unsigned glo,unsigned separate);
void kr_cache_trial(void);
void kr_cache_result(unsigned *);
void kr_bridge_sizes(unsigned *board,unsigned *voice,unsigned *boards);
unsigned kr_bridge_impulse(unsigned first,uint32_t *output,unsigned capacity);
