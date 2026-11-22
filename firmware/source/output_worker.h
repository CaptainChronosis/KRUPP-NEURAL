/* CPU0 foreground owns publication. CPU1 may touch only its private copy of
   the window, FFT workspace and result while a synchronous job is outstanding. */
#pragma once
static struct {
    int16_t pcm[KR_FFT_N];
    KrFftScratch scratch;
    uint8_t bands[KR_FFT_BANDS];
} kr_fft_job __attribute__((aligned(8),section(".pool")));
static volatile uint32_t kr_fft_done,kr_fft_inverse;
static uint32_t kr_fft_ticket,kr_fft_jobs,kr_fft_local,kr_fft_skipped,kr_fft_faults,kr_join_peak_us;
static uint32_t kr_fft_xruns,kr_pressure_time,kr_local_time;
static int kr_pressure_active,kr_local_started;

static void kr_worker_fft(uint32_t ticket)
{
    kr_fft_bands(kr_fft_job.pcm,kr_fft_job.bands,&kr_fft_job.scratch);
    plat_cpu2_sync();
    kr_fft_done=ticket; kr_fft_inverse=~ticket;
    plat_cpu2_sync();
}

static int kr_dispatch_fft(const int16_t pcm[KR_FFT_N],uint8_t bands[KR_FFT_BANDS])
{
    uint32_t now=plat_ms(),load=plat_cpu_pct(),xruns=plat_xruns();
    if(xruns!=kr_fft_xruns || load>=90u) {
        kr_fft_xruns=xruns; kr_pressure_time=now; kr_pressure_active=1;
    }
    if(kr_pressure_active && now-kr_pressure_time<250u) {++kr_fft_skipped; return -1;}
    kr_pressure_active=0;
    if(plat_cpu2_on()) {
        for(unsigned i=0;i<KR_FFT_N;++i) kr_fft_job.pcm[i]=pcm[i];
        uint32_t ticket=++kr_fft_ticket;
        if(!ticket) ticket=++kr_fft_ticket;
        kr_fft_done=0; kr_fft_inverse=0;
        plat_cpu2_sync();
        uint32_t start=plat_ticks24();
        if(plat_cpu2_run(kr_worker_fft,ticket)) {
            /* The BSP holds a failed worker before wait returns. Always join,
               even when an immediately completed job is no longer busy. */
            int result=plat_cpu2_wait();
            plat_cpu2_sync();
            uint32_t us=(plat_ticks24()-start)/PLAT_TICKS_PER_US;
            if(us>kr_join_peak_us) kr_join_peak_us=us;
            if(!result && kr_fft_done==ticket && kr_fft_inverse==~ticket) {
                for(unsigned i=0;i<KR_FFT_BANDS;++i) bands[i]=kr_fft_job.bands[i];
                ++kr_fft_jobs;
                return 1;
            }
            if(!result) plat_cpu2_set(0);
            ++kr_fft_faults;
        }
    }
    if(load>=82u || (kr_local_started && now-kr_local_time<100u)) {
        ++kr_fft_skipped;
        return -1;
    }
    kr_local_started=1; kr_local_time=now;
    ++kr_fft_local;
    return 0;
}

static void kr_worker_init(void)
{
    plat_cpu2_set(1);
    kr_fft_xruns=plat_xruns();
    kr_set_fft_dispatch(kr_dispatch_fft);
}
