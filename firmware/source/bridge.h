#ifndef KN9_SHARED_BRIDGE_H
#define KN9_SHARED_BRIDGE_H

enum { KN_BRIDGE_VOICES=8, KN_BRIDGE_RING=5120, KN_BRIDGE_FRAME=53, KN_BRIDGE_TUNING=15 };
enum { KN_BRIDGE_MUTE_RADIATION=1, KN_BRIDGE_BREAK_RETURN=2 };

typedef struct {
    float x[12], y[12], aux[2], band[3], level, returned, return_peak;
    unsigned age, quiet, initialized, remaining, ramp_first, ramp_end;
    float current[KN_BRIDGE_FRAME], target[KN_BRIDGE_FRAME], delta[KN_BRIDGE_FRAME];
    float board_target[KN_BRIDGE_TUNING];
} KNBridgeVoice;

typedef struct {
    float fast[2], cell[4], dc[6], hf[4], phase[4];
    float previous_panel[3], motion, retention;
    float drive_mix, fx_dc;
    unsigned panel_valid;
    float current[KN_BRIDGE_TUNING], target[KN_BRIDGE_TUNING], delta[KN_BRIDGE_TUNING];
    unsigned position[4], age, initialized, remaining, ramp_first, ramp_end;
    float ring[KN_BRIDGE_RING];
} KNBridge;

void kn_bridge_reset_board(KNBridge *board);
void kn_bridge_reset_voice(KNBridgeVoice *voice);
void kn9_read_aux(float x,float y,float k3,float k4,float out[4]);
float kn9_register_gain(float x,float y,float hz);
void kn_bridge_panel(KNBridge *board,float x,float y,float k3,unsigned output_samples,int half_rate);
/* f57 contains the legacy full-rate body decoded at min(K3,30).
 * Panel controls X,Y,K3,K4 are normalized to [0,1]. */
void kn_bridge_prepare(const float f57[57], const float panel[4], int half_rate,
                       float physical[KN_BRIDGE_FRAME], float tuning[KN_BRIDGE_TUNING]);
void kn_bridge_target_prepared(KNBridgeVoice *voice,const float physical[KN_BRIDGE_FRAME],
                               const float tuning[KN_BRIDGE_TUNING],int half_rate);
void kn_bridge_target(KNBridgeVoice *voice, const float f57[57], float x, float y,
                      float k3, float k4, int half_rate);
void kn_bridge_render(KNBridge *board, KNBridgeVoice *voices[], const float *excitation[],
                      float *audio[], unsigned count, unsigned frames, int half_rate, int flags);
#ifdef KN_BRIDGE_HOST
void kn_bridge_audit(const float *f57, const float *xykm, const float *excitation,
                     float *audio, int samples, int flags);
#endif
#endif
