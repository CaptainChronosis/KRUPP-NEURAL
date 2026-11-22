/* Phase-matched silicon return ablation. The app remains digitally muted.
 * 384 evenly timed PCM samples are diagnostic witnesses, not an audio reel. */
static volatile unsigned kr_replay_request;
static unsigned kr_replay_block,kr_replay_done,kr_replay_count;
static int32_t kr_replay_pcm[384] __attribute__((section(".pool.bridge_witness")));
static void kr_replay_begin(unsigned flags)
{
    kr_replay_done=0;kr_replay_request=1+(flags&3u);
}
static void kr_replay_before(void)
{
    if(kr_replay_request) {
        kr_bridge_flags=kr_replay_request-1u;kr_replay_request=0;
        kr_hard_stop();kr_replay_block=1; kr_replay_count=0;
    } else if(kr_replay_block==2 || kr_replay_block==54) {
        const unsigned note[3]={55,62,67};
        for(unsigned i=0;i<3;++i)kr_queue((KrEvent){0x7000u+i,kr_replay_block==2?KR_ON:KR_OFF,note[i],kr_replay_block==2?80u:0u});
    }
}
static void kr_replay_after(const int32_t *stereo,unsigned n)
{
    if(!kr_replay_block)return;
    if(kr_replay_block>=2 && kr_replay_block<=97) {
        for(unsigned i=32;i<n;i+=64)if(kr_replay_count<384)
            kr_replay_pcm[kr_replay_count++]=(stereo[2*i]+stereo[2*i+1])/2;
    }
    if(kr_replay_block++==97) {kr_replay_block=0;kr_replay_done=1;kr_hard_stop();}
}
static unsigned kr_bridge_replay_read(unsigned page,uint32_t *v,unsigned capacity)
{
    if(capacity<6)return 0;
    if(page==5) {
        v[0]=0x4b525750;v[1]=kr_replay_done;v[2]=kr_replay_count;v[3]=kr_replay_block;v[4]=kr_glo;v[5]=kr_private;
        return 6;
    }
    unsigned first=(page-8u)*29u;
    if(first>=kr_replay_count)return 0;
    unsigned count=kr_replay_count-first;
    if(count>capacity-3u)count=capacity-3u;
    v[0]=0x4b525750;v[1]=first;v[2]=count;
    for(unsigned i=0;i<count;++i)v[3+i]=(uint32_t)kr_replay_pcm[first+i];
    return count+3u;
}
