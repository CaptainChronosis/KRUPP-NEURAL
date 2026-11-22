/* Foreground bank / per-key preparation. The audio interrupt receives complete
 * frames and slews them through the existing bridge interpolation. */
static void kr_cortex_head(const KNHead *head,float x,float y,float out[KN_OUT])
{
    const float dx=2.f*x-1.f,dy=2.f*y-1.f;
    float hidden[KN_HIDDEN],bent[KN_HIDDEN];
    for(unsigned i=0;i<KN_HIDDEN;++i) {
        float h=iron_max(head->b1[i]+dx*head->w1[i][0]+dy*head->w1[i][1],0.f);
        /* A fixed mask makes a return to a specimen exactly repeatable. */
        hidden[i]=h;
        switch(i%7u) {
            case 1: h=-.65f*h; break;
            case 4: h=0.f; break;
        }
        bent[i]=h;
    }
    for(unsigned o=0;o<KN_OUT;++o) {
        /* The signed pickups and excitation gains set the recording-calibrated
         * levels. Keep them and mode 0's dry calibration. Disturb the genuine
         * hidden projections into the eleven upper mode spacings and decays. */
        unsigned upper=(o>0&&o<12)||(o>12&&o<24);
        const float *h=upper?bent:hidden;
        float sum=head->b2[o];
        for(unsigned i=0;i<KN_HIDDEN;++i)sum+=head->w2[o][i]*h[i];
        out[o]=iron_soft(sum);
    }
}

static void kr_modal_invert(KNFrame *view)
{
    float radius[12],force[12];
    unsigned order[11];
    for(unsigned m=1;m<12;++m) {
        const float *row=view->mode[m/4][m%4];
        radius[m]=fm_sqrtf(row[KN_A]*row[KN_A]+row[KN_B]*row[KN_B]);
        force[m]=row[KN_G];
        unsigned at=m-1u;
        /* All realized pole angles lie in [0, .9*pi]. The cross product
         * therefore orders actual frequencies, including key-tracked poles. */
        while(at) {
            const unsigned prev=order[at-1];
            const float *other=view->mode[prev/4][prev%4];
            if(other[KN_A]*row[KN_B]>=other[KN_B]*row[KN_A])break;
            order[at]=prev;
            --at;
        }
        order[at]=m;
    }
    for(unsigned k=0;k<11;++k) {
        unsigned m=order[k],donor=order[10-k];
        float *row=view->mode[m/4][m%4];
        float scale=radius[donor]/radius[m];
        row[KN_A]*=scale; row[KN_B]*=scale;
        row[KN_G]=force[donor];
    }
}
