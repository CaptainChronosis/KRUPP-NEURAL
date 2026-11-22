/* KRUPP-NEURAL panel and platform adapter. Compiled inside fm1-base unity.c. */
#include "voices.h"
#if defined(KR_ENDPOINT_SPECIMENS) && FM1B_CPU2
#include "telemetry.h"
#include "output_worker.h"
#endif

static uint8_t kr_knob[4] = {40, 50, 30, 32};
static uint8_t kr_poly = 3, kr_stack = 1;
static int kr_octave;
#include "performance.h"
#include "physical_replay.inc"
#include "diagnostic.inc"
static unsigned kr_prior_keys, kr_midi_events, kr_last_ui, kr_dirty = 1;
static unsigned kr_pending_controls, kr_page;
static unsigned kr_aux_hint, kr_aux_at;
#ifdef KR_ENDPOINT_SPECIMENS
static volatile uint8_t kr_diagnostic_mute;
#endif

static unsigned kr_clamp_int(int v, int lo, int hi)
{
    return (unsigned)(v < lo ? lo : (v > hi ? hi : v));
}

static void kr_change(unsigned which, unsigned value)
{
    if (which < 4) {
        if (value != kr_knob[which]) {
            kr_knob[which] = (uint8_t)value;
            kr_pending_controls = 1;
        }
    } else if (which == 4) {
        kr_poly = (uint8_t)kr_clamp_int((int)value, 1, KR_MAX);
        kr_queue((KrEvent){0, KR_CAP, 0, kr_poly});
        kr_aux_hint=4; kr_aux_at=plat_ms();
    } else if (which == 5) {
        kr_stack = (uint8_t)kr_clamp_int((int)value, 1, KR_GROUPS);
        kr_queue((KrEvent){0, KR_LAYERS, 0, kr_stack});
        kr_aux_hint=5; kr_aux_at=plat_ms();
    }
    kr_dirty = 1;
}

static void kr_inputs(void)
{
    unsigned held, pressed;
    plat_button_snapshot(&held, &pressed);
    if (pressed & (1u<<B_GLO)) {kr_bridge_mode(!kr_glo,kr_private);kr_dirty=1;}
    if (pressed & (1u << B_HOME)) { kr_page ^= 1u; kr_dirty = 1; }
#include "scan_panel.inc"
    for (unsigned k = 0; k < 4; ++k) {
        int delta = plat_enc(EN_K1+(int)k);
        if (delta) kr_change(k, kr_clamp_int((int)kr_knob[k]+delta, 0, 127));
    }
    int ds = plat_enc(EN_ALGO), dp = plat_enc(EN_PRESET);
    if (ds) kr_change(5, kr_clamp_int((int)kr_stack+ds, 1, KR_GROUPS));
    if (dp) kr_change(4, kr_clamp_int((int)kr_poly+dp, 1, KR_MAX));
    uint32_t packet;
    int port;
    for (unsigned i = 0; i < 64 && plat_midi_in(&packet, &port); ++i) {
        unsigned status = (packet >> 8) & 255, op = status >> 4;
        unsigned a = (packet >> 16) & 127, b = (packet >> 24) & 127;
        uint16_t owner = (uint16_t)(((unsigned)port << 11) | ((status & 15u) << 7) | a);
        if (op == 8 || op == 9) {
            kr_queue((KrEvent){owner, (uint8_t)(op == 9 && b ? KR_ON : KR_OFF), (uint8_t)a, (uint8_t)b});
            kr_dirty = 1; ++kr_midi_events;
        } else if (op == 11) {
#ifdef KR_ENDPOINT_SPECIMENS
            /* Private bench interlock, MIDI channel 16. Mute both DAC and USB
               after the normal renderer has published its internal meters. */
            if(status==0xbfu) {
                if(a==113u)kr_bridge_flags=b&3u;
                if(a==114u)kr_bridge_mode(kr_glo,b!=0);
                if(a==115u)kr_cache_trial();
                if(a==116u && kr_diagnostic_mute && !kr_stats.active)kr_replay_begin(b);
                if(a==117u)++kr_diag_epoch;
                if(a==118u)kr_diag_page=b;
            }
            if (status == 0xbfu && a == 119u) kr_diagnostic_mute = b == 127u;
#endif
            if (a >= 16 && a <= 21) kr_change(a-16,b);
            if (a == 120 || a == 123) trigger_stop = 1;
            ++kr_midi_events;
        }
    }
    if (trigger_stop) {
        kr_latch=kr_kept=kr_walk_on=0; kr_dirty=kr_pending_controls=1;
        kr_queue((KrEvent){0,KR_STOP,0,0});
    }
    if (kr_pending_controls) {
        kr_pending_controls = 0;
        if(!kr_walk_on)kr_controls(kr_knob);
        else kr_walk_state.stamp=now-25;
    }
    if(kr_walk_on)kr_walk_tick(now,kr_knob,kr_octave);
}

void app_init(void) {
    kr_boot();
    kr_controls(kr_knob);
#if defined(KR_ENDPOINT_SPECIMENS) && FM1B_CPU2
    kr_worker_init();
#endif
}
void app_input_only(void) { kr_inputs(); }
void app_render(int32_t *lr, uint32_t n, uint32_t master_q12) {
#ifdef KR_ENDPOINT_SPECIMENS
    kr_observe_callback();
    if (kr_diagnostic_mute) {
        kr_replay_before();
        kr_audio(lr,n,4096u);
        if(kr_replay_block)kr_replay_after(lr,n);
        for (uint32_t i=0; i<2*n; ++i) lr[i]=0;
        return;
    }
#endif
    kr_audio(lr,n,master_q12);
}
void app_panic(void) { kr_hard_stop(); }
void app_overload(void) { kr_overload(); }

#include "panel.h"

uint32_t app_diagnostic_snapshot(uint32_t *values, uint32_t capacity)
{
    if(kr_diag_page==120u && capacity>=10) {
        values[0]=0x4b39504cu;values[1]=kr_switches;values[2]=kr_latch;values[3]=kr_walk_on;
        values[4]=kr_walk_state.count;values[5]=kr_stats.last_note;values[6]=kr_kept;
        values[7]=(uint32_t)(kr_octave+3);values[8]=kr_panel_leds();values[9]=kr_stats.held;
        return 10;
    }
    if(kr_diag_page)return kr_diagnostic_bridge(values,capacity);
    if (capacity < 18) return 0;
    values[0] = 0x4b4e3031u; values[1] = 1;
    values[2] = kr_stats.active; values[3] = kr_stats.held;
    values[4] = kr_stats.request; values[5] = kr_stats.admitted;
    values[6] = kr_stats.layers; values[7] = kr_stats.overloads; values[8] = kr_stats.drops;
    for (unsigned k = 0; k < 4; ++k) values[9+k] = kr_knob[k];
    values[13] = kr_stats.blocks; values[14] = kr_stats.peak_active;
    values[15] = kr_midi_events; values[16] = kr_stats.peak_q15; values[17] = kr_stats.clipped;
    if (capacity < 24) return 18;
    values[18]=kr_page; values[19]=kr_ui_frames;
    values[20]=kr_in_glow; values[21]=kr_out_glow;
    values[22]=kr_view.modes; values[23]=kr_view.serial;
#if defined(KR_ENDPOINT_SPECIMENS) && FM1B_CPU2
    if(capacity>=32) {
        values[24]=(uint32_t)plat_cpu2_on(); values[25]=kr_fft_jobs;
        values[26]=kr_fft_local; values[27]=kr_fft_skipped;
        values[28]=kr_fft_faults; values[29]=kr_join_peak_us;
        values[30]=(uint32_t)plat_cpu2_gave_up(); values[31]=plat_cpu2_stack();
        return 32;
    }
#endif
    return 24;
}

void app_say(const char *a, const char *b) { (void)a; (void)b; kr_dirty=1; }
void app_ui_init(void)
{
    touch_on(1);
    kr_aux_hint=0;
    kr_boot_at=plat_ms(); kr_boot_lit=1;
    /* Clear the HOME rails on a warm UI restart while retaining the cold plate. */
    lcd_fill(0,0,240,22,KR_VOID); lcd_fill(0,194,240,46,KR_VOID);
    kr_rail_dirty=1;
    kr_draw(kr_boot_at,50u);
    kr_last_ui=kr_boot_at;
}
void app_frame(void)
{
    unsigned now=plat_ms();
    kr_inputs();
    unsigned dt=now-kr_last_ui;
    unsigned animated=kr_boot_lit || kr_stats.active || kr_out_glow>4u || kr_in_glow>4u;
    if (dt >= (kr_boot_lit ? 33u : (animated || kr_dirty ? 50u : 250u))) {
        if (kr_dirty) kr_rail_dirty=1;
        kr_dirty=0;
        kr_last_ui=now;
        kr_draw(now,dt);
    }
}
