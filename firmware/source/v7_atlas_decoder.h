/* Include after v7_atlas.h and the v6 prior. RBF features live in the
 * foreground control thread. Only two adjacent realizations are evaluated. */
static void kr7_local_decode(float x,float y,KNMemoryMix mix,float out[55])
{
    float weight[81],total=0.f,closest=4.f;
    unsigned near=0;
    for(unsigned j=0;j<81;++j) {
        float dx=x-kn7_center[j][0],dy=y-kn7_center[j][1],distance=dx*dx+dy*dy;
        float p=1.f-distance*kn7_inv_radius2[j];
        weight[j]=p>0.f?p*p*p:0.f; total+=weight[j];
        if(distance<closest) {closest=distance;near=j;}
    }
    if(total<=1.e-12f) {weight[near]=1.f;total=1.f;}
    for(unsigned o=0;o<55;++o)out[o]=0.f;
    float scale=1.f/total;
    for(unsigned j=0;j<81;++j) if(weight[j]>0.f) {
        float wl=(weight[j]*scale*(1.f/4096.f))*(1.f-mix.next_weight),wr=(weight[j]*scale*(1.f/4096.f))*mix.next_weight;
        const short *left=kn7_local[mix.left][j],*right=kn7_local[mix.right][j];
        for(unsigned o=0;o<55;++o)out[o]+=wl*left[o]+wr*right[o];
    }
}

static void kr7_decoded_controls(const KNModel *model,KNHeadCache *cache,float x,float y,
                                 float sweep,float q[54],float *gain)
{
    float local[55];
    KNMemoryMix mix=kn_static_mix(sweep);
    kn_decode_mix(model,cache,x,y,mix,q);
    kr7_local_decode(x,y,mix,local);
    for(unsigned i=0;i<54;++i)q[i]=iron_clip(q[i]+local[i],-1.f,1.f);
    *gain=fm_exp2f(iron_clip(local[54],-3.f,6.f));
}
