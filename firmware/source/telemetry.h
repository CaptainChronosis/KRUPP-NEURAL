#ifndef KR_TELEMETRY_H
#define KR_TELEMETRY_H
#include <stdint.h>

enum { KR_UI_MODES=12, KR_UI_BANDS=3, KR_UI_TRACE=16 };
typedef struct {
    float x,y;                 /* actual complex modal coordinates */
    float a,b,g,c,k,weighted;   /* prepared coefficients and signed c*x at the same instant */
    float ratio,t60,pull,track; /* learned fields at the capture's XY */
} KrModeDisplay;
typedef struct {
    uint32_t serial,active,gated,modes,bands,key,coefficient_key,layer,stopped;
    float x,y,rec,mem,exciter,output,output_peak;
    float activity[KR_UI_BANDS],fatigue[KR_UI_BANDS],bus[KR_UI_BANDS];
    KrModeDisplay mode[KR_UI_MODES];
    float input_trace[KR_UI_TRACE],output_trace[KR_UI_TRACE];
#ifdef KR_ENDPOINT_SPECIMENS
    float specimen_phase,specimen_amount,delay_return; /* normalized position, K4, peak return */
#endif
} KrDisplay;
#ifdef KR_ENDPOINT_SPECIMENS
enum { KR_FFT_N=1024, KR_FFT_BANDS=24, KR_FFT_COLS=34, KR_SCOPE_POINTS=64 };
KNReturnTaps kr_ui_return_taps(float rec);
enum { KR_SCOPE_QUIET, KR_SCOPE_FREE, KR_SCOPE_LOCKED, KR_SCOPE_WAIT };
typedef struct { float re[KR_FFT_N],im[KR_FFT_N]; } KrFftScratch;
void kr_fft_bands(const int16_t pcm[KR_FFT_N], uint8_t bands[KR_FFT_BANDS], KrFftScratch *scratch);
/* Foreground dispatcher: +1 supplies the completed bands, 0 requests a local
 * FFT, and -1 drops the analysis frame. CPU1 must own its scratch and input. */
typedef int (*KrFftDispatch)(const int16_t pcm[KR_FFT_N],uint8_t bands[KR_FFT_BANDS]);
void kr_set_fft_dispatch(KrFftDispatch dispatch);
typedef struct {
    uint8_t spectrum[KR_FFT_COLS][KR_FFT_BANDS]; /* chronological, bass first */
    int8_t wave[KR_SCOPE_POINTS];
    unsigned scope;
    float frequency;
    unsigned serial; /* exclusive 44.1 kHz sample time relative to page entry/Stop */
} KrOutputAnalysis;
/* Pass the same foreground-owned, zero-initialized result on each UI tick. */
void kr_ui_analyse(unsigned enabled,KrOutputAnalysis *out);
/* Foreground graph of the same model, XY and memory position as the captured voice.
 * Hidden units belong to the dominant head. Residuals are the combined
 * bounded outputs of all contributing heads, before the modal transforms. */
typedef struct {
    float prior_mix[4][4],head_mix[6];
    unsigned head;
    float hidden[32],residual[54];
    float drive[6][4]; /* mean |weight * ReLU| by output family and eight-unit hidden group */
    float input_drive[4][2]; /* mean |W1 * centered X or Y| per eight hidden units */
} KrGraphDisplay;
void kr_ui_graph(const KrDisplay *view,KrGraphDisplay *graph);
void kr_ui_prior_pickups(float table[4][4][12]);
#define KR_TERRAIN_GRID 13
typedef struct { float octave,pickup_power,variation; } KrTerrainPoint;
/* [row][column] samples (column/12,row/12) at the reference pitch D4.
 * Octaves are weighted by squared signed pickups. Variation is the mean
 * of all 15 total-variation distances between pure-head modal pickup-power
 * distributions. Legacy exports can prepare two nodes per foreground call;
 * an incomplete result returns 0 and leaves the destination unchanged. */
int kr_ui_terrain(float sweep,KrTerrainPoint out[KR_TERRAIN_GRID][KR_TERRAIN_GRID],unsigned budget);
#endif
/* Foreground only. Read the last complete publication, including silent coefficients. */
void kr_ui_read(KrDisplay *out);
/* One landmark pickup per branch, available from flash before audio starts. */
float kr_plate_pickup(unsigned branch);
#endif
