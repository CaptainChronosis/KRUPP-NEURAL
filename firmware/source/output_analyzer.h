/* Iron-only display tap. Included by the mixer after fastmath and KR_BARRIER. */
#ifndef KR_OUTPUT_ANALYZER_H
#define KR_OUTPUT_ANALYZER_H

enum { KR_TAP_RING=8192, KR_TAP_WINDOW=4096, KR_TAP_HOP=2205 };
#define KR_ANALYSIS_POOL __attribute__((section(".pool.iron_analyzer")))
static int16_t kr_tap_ring[KR_TAP_RING] KR_ANALYSIS_POOL;
static int16_t kr_tap_window[KR_TAP_WINDOW] KR_ANALYSIS_POOL;
static KrFftScratch kr_local_fft KR_ANALYSIS_POOL;
static volatile unsigned kr_tap_enabled,kr_tap_write,kr_tap_generation,kr_tap_cut;
static unsigned kr_tap_seen,kr_tap_cursor,kr_tap_valid;
static KrFftDispatch kr_dispatch;

/* Only the audio ISR writes the ring or publishes a cut/write cursor. Stop,
 * including queue-overflow panic, invalidates all earlier frames at once. */
static void kr_tap_stop(void)
{
    kr_tap_cut=kr_tap_write;
    KR_BARRIER();
    ++kr_tap_generation;
}

static void kr_tap_capture(const int32_t *stereo,unsigned count)
{
    if (!kr_tap_enabled) return;
    unsigned write=kr_tap_write,begin=count>KR_TAP_RING ? count-KR_TAP_RING : 0;
    for (unsigned i=begin;i<count;++i)
        kr_tap_ring[(write+i)&(KR_TAP_RING-1)]=(int16_t)((stereo[2*i]+stereo[2*i+1])>>9);
    KR_BARRIER();
    kr_tap_write=write+count;
}

void kr_set_fft_dispatch(KrFftDispatch dispatch) { kr_dispatch=dispatch; }

/* Full-rate Hann, 43.07 Hz bins. Measure the largest coherent one-sided
 * amplitude in each band, including Nyquist at its proper single-sided gain.
 * DC is stripped before tapering. No shared scratch or mutable FFT tables. */
void kr_fft_bands(const int16_t pcm[KR_FFT_N],uint8_t bands[KR_FFT_BANDS],KrFftScratch *s)
{
    static const uint16_t edge[KR_FFT_BANDS+1]={
        1,2,3,4,5,6,8,10,13,16,20,25,32,40,50,63,79,100,126,158,200,252,318,400,513
    };
    int sum=0;
    for (unsigned i=0;i<KR_FFT_N;++i) sum+=pcm[i];
    float mean=(float)sum/KR_FFT_N,cs=1.f,sn=0.f;
    unsigned rev=0;
    for (unsigned i=0;i<KR_FFT_N;++i) {
        /* Include calibrated 4/N scale and PCM16 normalization at the input. */
        s->re[rev]=((float)pcm[i]-mean)*(1.f-cs)*(2.f/(32768.f*KR_FFT_N));
        s->im[rev]=0.f;
        float next=cs*.9999811752826f-sn*.0061358846492f;
        sn=sn*.9999811752826f+cs*.0061358846492f; cs=next;
        unsigned bit=KR_FFT_N>>1;
        while (bit && (rev&bit)) { rev^=bit; bit>>=1; }
        rev^=bit;
    }
    for (unsigned width=2;width<=KR_FFT_N;width<<=1) {
        unsigned half=width>>1;
        float angle=-FM_TWO_PI/(float)width;
        float cstep=fm_cosf(angle),sstep=fm_sinf(angle),wr=1.f,wi=0.f;
        for (unsigned j=0;j<half;++j) {
            for (unsigned a=j;a<KR_FFT_N;a+=width) {
                unsigned b=a+half;
                float tr=wr*s->re[b]-wi*s->im[b],ti=wr*s->im[b]+wi*s->re[b];
                s->re[b]=s->re[a]-tr; s->im[b]=s->im[a]-ti;
                s->re[a]+=tr; s->im[a]+=ti;
            }
            float next=wr*cstep-wi*sstep;
            wi=wi*cstep+wr*sstep; wr=next;
        }
    }
    s->re[KR_FFT_N/2]*=.5f; s->im[KR_FFT_N/2]*=.5f;
    for (unsigned b=0;b<KR_FFT_BANDS;++b) {
        float power=0.f;
        for (unsigned k=edge[b];k<edge[b+1];++k) {
            float p=s->re[k]*s->re[k]+s->im[k]*s->im[k];
            if (p>power) power=p;
        }
        float value=power>6.30957345e-8f ? (72.f+3.01029996f*fm_log2f(power))*(255.f/72.f) : 0.f;
        bands[b]=(uint8_t)(value>=255.f ? 255 : (int)(value+.5f));
    }
}

static float kr_tap_at(const int16_t *pcm,float position)
{
    unsigned i=(unsigned)position;
    return pcm[i]+(position-(float)i)*(float)(pcm[i+1]-pcm[i]);
}

/* Test repeatability at staggered offsets across the actual mixed waveform.
 * Both positive correlation and a similar envelope are required. */
static int kr_scope_repeats(const int16_t *pcm,unsigned end,unsigned span,float lag,float mean,float similarity)
{
    float aa=0.f,bb=0.f,ab=0.f;
    for (unsigned j=0;j<64;++j) {
        unsigned pos=end-(j*(span-1)+(j&1u)*((span-1)/4u))/64u;
        float a=pcm[pos]-mean,b=kr_tap_at(pcm,(float)pos-lag)-mean;
        aa+=a*a; bb+=b*b; ab+=a*b;
    }
    return ab>0.f && aa>100.f && bb>100.f && aa>=.36f*bb && bb>=.36f*aa && ab*ab>=similarity*aa*bb;
}

/* Positive-going mean crossings propose periods. A brief near-coincidence
 * in a chord can imitate a cycle. Compare up to six cycles back as well. */
static float kr_scope_period(const int16_t *pcm,unsigned n,float mean,float *trigger)
{
    int last=(int)n-2;
    while (last>1 && !(pcm[last]<=mean && pcm[last+1]>mean)) --last;
    if (last<17) return 0.f;
    float end=last+(mean-pcm[last])/(float)(pcm[last+1]-pcm[last]);
    unsigned trials=0;
    for (int i=last-7;i>0 && last-i<=1471;--i) {
        if (!(pcm[i]<=mean && pcm[i+1]>mean)) continue;
        float cross=i+(mean-pcm[i])/(float)(pcm[i+1]-pcm[i]);
        float lag=end-cross;
        if (lag<8.f) continue;
        if ((float)(n-1)-end>1.15f*lag) continue;
        if (++trials>64) break;
        unsigned span=(unsigned)lag*2u+8u;
        if (span<192) span=192;
        unsigned room=(unsigned)(end-lag);
        if (span>room) span=room;
        if (span<(unsigned)lag || span<96) break;
        /* A high-order common subperiod of unrelated notes is a poor trigger
         * unless the entire shape really does repeat almost exactly. */
        float similarity=trials>5 ? .9995f : .93f;
        if (!kr_scope_repeats(pcm,(unsigned)end,span,lag,mean,similarity)) continue;
        unsigned repeats=(unsigned)((end-(float)span)/lag);
        if (repeats>6) repeats=6;
        if (repeats>=2 && !kr_scope_repeats(pcm,(unsigned)end,span,(float)repeats*lag,mean,similarity)) continue;
        /* Adjacent trigger candidates inside one complex cycle may look
         * different. Choose its steepest rising edge for a stable phase. */
        float start=cross,strong=0.f;
        int first=i-(int)lag;
        if (first<0) first=0;
        for (int t=first;t<=i;++t) {
            if (pcm[t]<=mean && pcm[t+1]>mean) {
                float slope=(float)(pcm[t+1]-pcm[t]);
                if (slope>strong) { strong=slope; start=t+(mean-pcm[t])/slope; }
            }
        }
        *trigger=start;
        return lag;
    }
    return 0.f;
}

static void kr_scope(const int16_t *pcm,unsigned n,KrOutputAnalysis *out)
{
    int sum=0,lo=32767,hi=-32768;
    unsigned begin=n-KR_FFT_N;
    for (unsigned i=begin;i<n;++i) {
        int sample=pcm[i];
        sum+=sample;
        if (sample<lo) lo=sample;
        if (sample>hi) hi=sample;
    }
    out->frequency=0.f;
    if (hi-lo<16) {
        out->scope=KR_SCOPE_QUIET;
        for (unsigned i=0;i<KR_SCOPE_POINTS;++i) out->wave[i]=0;
        return;
    }
    float mean=(float)sum/KR_FFT_N,start=0.f;
    float span=kr_scope_period(pcm,n,mean,&start);
    if (span>0.f) {
        out->scope=KR_SCOPE_LOCKED; out->frequency=44100.f/span;
    } else {
        out->scope=KR_SCOPE_FREE; span=255.f; start=(float)n-257.f;
    }
    float points[KR_SCOPE_POINTS],peak=256.f;
    for (unsigned j=0;j<KR_SCOPE_POINTS;++j) {
        points[j]=kr_tap_at(pcm,start+span*((float)j/(KR_SCOPE_POINTS-1)))-mean;
        float a=fm_fabsf(points[j]);
        if (a>peak) peak=a;
    }
    for (unsigned j=0;j<KR_SCOPE_POINTS;++j) {
        float y=points[j]*(127.f/peak);
        out->wave[j]=(int8_t)(int)(y+(y<0.f ? -.5f : .5f));
    }
}

static void kr_tap_reset(unsigned cursor,KrOutputAnalysis *out)
{
    kr_tap_cursor=cursor; kr_tap_valid=0;
    __builtin_memset(out,0,sizeof(*out));
}

void kr_ui_analyse(unsigned enabled,KrOutputAnalysis *out)
{
    if (!enabled || !kr_tap_enabled) {
        if (enabled || kr_tap_enabled) {
            kr_tap_enabled=0;
            kr_tap_seen=kr_tap_generation;
            kr_tap_reset(kr_tap_write,out);
            KR_BARRIER();
            kr_tap_enabled=!!enabled;
        }
        return;
    }
    unsigned generation=kr_tap_generation;
    if (kr_tap_seen!=generation) {
        kr_tap_seen=generation;
        kr_tap_reset(kr_tap_cut,out);
    }
    unsigned wr=kr_tap_write,elapsed=wr-kr_tap_cursor,steps=elapsed/KR_TAP_HOP;
    if (!steps) return;
    unsigned delta=steps*KR_TAP_HOP,end=kr_tap_cursor+delta;
    unsigned n=steps>=2 ? KR_TAP_WINDOW : kr_tap_valid+KR_TAP_HOP;
    if (n>KR_TAP_WINDOW) n=KR_TAP_WINDOW;
    unsigned start=end-n;
    KR_BARRIER();
    for (unsigned i=0;i<n;++i) kr_tap_window[i]=kr_tap_ring[(start+i)&(KR_TAP_RING-1)];
    KR_BARRIER();
    if (generation!=kr_tap_generation) {
        kr_tap_seen=kr_tap_generation;
        kr_tap_reset(kr_tap_cut,out);
        return;
    }
    if (kr_tap_write-start>KR_TAP_RING) return;
    uint8_t bands[KR_FFT_BANDS]={0};
    const int16_t *pcm=kr_tap_window+n-KR_FFT_N;
    int status=kr_dispatch ? kr_dispatch(pcm,bands) : 0;
    if (status>=0) {
        if (status==0) kr_fft_bands(pcm,bands,&kr_local_fft);
        kr_scope(kr_tap_window,n,out);
    } else {
        out->scope=KR_SCOPE_WAIT; out->frequency=0.f;
        for (unsigned i=0;i<KR_SCOPE_POINTS;++i) out->wave[i]=0;
    }
    if (generation!=kr_tap_generation) {
        kr_tap_seen=kr_tap_generation;
        kr_tap_reset(kr_tap_cut,out);
        return;
    }
    unsigned shift=steps>=KR_FFT_COLS ? KR_FFT_COLS : steps;
    for (unsigned col=0;col<KR_FFT_COLS;++col) {
        for (unsigned b=0;b<KR_FFT_BANDS;++b)
            out->spectrum[col][b]=col+shift<KR_FFT_COLS ? out->spectrum[col+shift][b] : 0;
    }
    if (status>=0)
        for (unsigned b=0;b<KR_FFT_BANDS;++b) out->spectrum[KR_FFT_COLS-1][b]=bands[b];
    kr_tap_valid=n; kr_tap_cursor=end; out->serial+=delta;
}
#endif
