/* The three recurrent bodies finish their own releases until a new key
 * needs the slot. At that instant retain the last mixed sample for 2.18 ms. */
enum { KR_RECLAIM_SAMPLES=96 };
typedef struct { float last, origin; unsigned left; } KrReclaim;
static KrReclaim kr_reclaim[KR_DEFAULT_CAP];
unsigned kr_output_knee_frames, kr_reclaimed_slots;

static void kr_reclaim_slot(KrVoice *voice)
{
    KrReclaim *fade=&kr_reclaim[voice-voices];
    fade->origin=voice->active ? fade->last : 0.f;
    fade->left=fade->origin!=0.f ? (KR_RECLAIM_SAMPLES>>kr_glo) : 0u;
    if (voice->active) ++kr_reclaimed_slots;
}

static void kr_reclaim_mix(KrVoice *voice,float *sound,unsigned n)
{
    KrReclaim *fade=&kr_reclaim[voice-voices];
    unsigned length=fade->left<n ? fade->left : n;
    for(unsigned i=0;i<length;++i) {
        float u=(float)(fade->left-1u)*(1.f/(float)((KR_RECLAIM_SAMPLES>>kr_glo)-1u));
        sound[i]+=fade->origin*u*u*(3.f-2.f*u);
        --fade->left;
    }
    if(n) {
        fade->last=sound[n-1u];
        if(!voice->held && voice->released+1024u>=132300u)
            fade->last*=fm_clampf((132300.f-(float)(voice->released+n-1u))/1024.f,0.f,1.f);
    }
}

/* Ordinary signal is already doubled in the block master. A common
 * scale preserves the stereo image in louder events. Unity slope at
 * the knee, monotone approach to .95 and the existing .97 guard remain. */
static float kr_line_scale(float peak)
{
    const float excess=peak-.5f;
    ++kr_output_knee_frames;
    return (.5f+.45f*excess/(.45f+excess))/peak;
}
