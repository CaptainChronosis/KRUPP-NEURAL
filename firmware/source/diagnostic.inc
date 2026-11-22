/* Private benchmark interface over the existing application diagnostics.
 * Elapsed MCU time is over an identical load order and value checksum. */
static unsigned kr_diag_page;
static volatile unsigned kr_diag_epoch;
static unsigned kr_diag_seen_epoch,kr_prev_epoch,kr_prev_valid;
static unsigned kr_window_max,kr_window_count;
/* Device BSP publishes last_us after completing app, USB and gain handling.
 * Sample it at the next app entry, attributed to the prior render epoch. */
extern volatile const uint32_t kr_dma_count_state[] __asm__("fm1b_dbg");
static void kr_observe_callback(void)
{
    if(kr_diag_seen_epoch!=kr_diag_epoch) {
        kr_window_count=kr_window_max=0; kr_diag_seen_epoch=kr_diag_epoch;
    }
    if(kr_prev_valid && kr_prev_epoch==kr_diag_seen_epoch) {
        unsigned us=kr_dma_count_state[8];
        if(us>kr_window_max)kr_window_max=us;
        ++kr_window_count;
    }
    kr_prev_epoch=kr_diag_seen_epoch;kr_prev_valid=1;
}
extern uint32_t _data_start[],_data_end[],_bss_start[],_bss_end[],_pool_start[],_pool_end[];
static unsigned kr_diagnostic_bridge(uint32_t *v,unsigned capacity)
{
    if(kr_diag_page==5 || kr_diag_page>=8)return kr_bridge_replay_read(kr_diag_page,v,capacity);
    if(kr_diag_page>=2 && kr_diag_page<=4)return kr_bridge_impulse((kr_diag_page-2u)*29u,v,capacity);
    if(capacity<25)return 0;
    v[0]=0x4b524252;v[1]=2;
    v[2]=kr_glo;v[3]=kr_private;v[4]=kr_window_max;v[5]=kr_window_count;
    v[6]=kr_diag_seen_epoch;v[7]=kr_bridge_limit();
    v[8]=(uint32_t)(uintptr_t)_rt_start; v[9]=(uint32_t)(uintptr_t)_rt_end;
    v[10]=(uint32_t)(uintptr_t)_data_start; v[11]=(uint32_t)(uintptr_t)_data_end;
    v[12]=(uint32_t)(uintptr_t)_bss_start; v[13]=(uint32_t)(uintptr_t)_bss_end;
    v[14]=(uint32_t)(uintptr_t)_pool_start; v[15]=(uint32_t)(uintptr_t)_pool_end;
    v[16]=(uint32_t)(uintptr_t)_guard0;v[17]=(uint32_t)(uintptr_t)_sstack_top;
    v[18]=plat_cpu2_stack();v[19]=FM1_C0_WR_LIMIT_EN;v[20]=FM1_EMU_CON;
    kr_bridge_sizes(&v[21],&v[22],&v[23]); v[24]=kr_bridge_flags;
    if(capacity<31)return 25;
    kr_cache_result(v+25);return 31;
}
