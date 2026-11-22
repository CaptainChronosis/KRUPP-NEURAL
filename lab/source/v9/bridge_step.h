/* The native instrument and differentiable renderer instantiate this same step.
 * KN_PREFIX(name) supplies the exported name, KN_REAL the scalar representation.
 * There is deliberately no include guard: a host may instantiate multiple types. */
#ifndef KN_INLINE
#define KN_INLINE static inline
#endif

KN_INLINE KN_REAL KN_PREFIX(unit)(KN_REAL t)
{
    return (KN_REAL)0.5*(KN_ABS(t)-KN_ABS(t-(KN_REAL)1)+(KN_REAL)1);
}

KN_INLINE KN_REAL KN_PREFIX(heat)(const KN_REAL f[53], int half_rate)
{
    KN_REAL t=(f[49]*(half_rate?(KN_REAL)0.7071067811865475:(KN_REAL)1)-
               (KN_REAL)0.004)/(KN_REAL)0.075;
    /* f[0] is the keyed pole's real part at the ACTUAL internal rate.
     * Begin opening the H2 pickup below its reconstruction transition band. */
    KN_REAL key=KN_PREFIX(unit)((f[0]-(KN_REAL)0.07)/(KN_REAL)0.215);
    return KN_PREFIX(unit)(t)*key*key*((KN_REAL)3-(KN_REAL)2*key);
}

KN_INLINE void KN_PREFIX(modal)(KN_REAL x[12], KN_REAL y[12], KN_REAL aux[2],
                                const KN_REAL f[53], KN_REAL drive, KN_REAL port[2], int half_rate,
                                KN_REAL retention)
{
    /* Spend only the prior sample's keyed-pole dissipation on a phase-doubled
     * sympathetic mode. The external force at this step is accounted separately. */
    KN_REAL a=f[0], b=f[12], r2=a*a+b*b;
    KN_REAL loss=(KN_REAL)1-r2;
    KN_REAL inverse=(KN_REAL)1+(KN_REAL)0.5*loss;
    KN_REAL c=(a*a-b*b)*inverse, s=(KN_REAL)2*a*b*inverse;
    KN_REAL xx=retention*x[0], yy=retention*y[0];
    KN_REAL previous_r=retention*aux[0], previous_i=retention*aux[1];
    KN_REAL alpha=KN_PREFIX(heat)(f,half_rate);
    KN_REAL factor=alpha*loss/(KN_ABS(xx)+KN_ABS(yy)+(KN_REAL)1.e-15);
    aux[0]=c*previous_r-s*previous_i+factor*(xx*xx-yy*yy);
    aux[1]=s*previous_r+c*previous_i+factor*(KN_REAL)2*xx*yy;
    for (unsigned i = 0; i < 12; ++i) {
        KN_REAL old_x = retention*x[i], old_y = retention*y[i];
        x[i] = f[i]*old_x - f[12+i]*old_y + f[24+i]*drive;
        y[i] = f[12+i]*old_x + f[i]*old_y;
    }
    port[0] = (KN_REAL)0.9927738916792685 * (KN_REAL)0.22941573387056174 *
              (x[1]+x[5] + (KN_REAL)2*(x[2]+x[4]) + (KN_REAL)3*x[3]) + (KN_REAL)0.12*f[52]*aux[0];
    port[1] = (KN_REAL)0.1889822365046136 *
              (x[6]+x[11] + (KN_REAL)2*(x[7]+x[10]) + (KN_REAL)3*(x[8]+x[9]));
}

/* A normalized first order allpass split. Take the difference for the DC block
 * and a blend of the sum and difference for high frequency absorption. */
KN_INLINE KN_REAL KN_PREFIX(dc_reject)(KN_REAL input, KN_REAL *storage,
                                       KN_REAL reflection, KN_REAL transmission)
{
    KN_REAL root_half = (KN_REAL)0.7071067811865475;
    KN_REAL split = root_half*input;
    KN_REAL ap = transmission*(*storage) - reflection*split;
    *storage = reflection*(*storage) + transmission*split;
    return root_half*(split-ap);
}

KN_INLINE void KN_PREFIX(network)(KN_REAL fast[2], KN_REAL cell[4], KN_REAL dc[6],
                                  KN_REAL hf[4], const KN_REAL b[12], const KN_REAL old[4],
                                  const KN_REAL dot[2], const KN_REAL tt[2], KN_REAL kick[2],
                                  KN_REAL write[4], KN_REAL *radiation, int half_rate)
{
    KN_REAL root_half = (KN_REAL)0.7071067811865475;
    KN_REAL long_mix = (KN_REAL)0.5, short_mix = (KN_REAL)0.8660254037844386;
    KN_REAL dc_r = half_rate ? (KN_REAL)0.9965864123444994 : (KN_REAL)0.9982917496028542;
    KN_REAL dc_t = half_rate ? (KN_REAL)0.08255617923765234 : (KN_REAL)0.058425873334271614;
    KN_REAL hf_r = half_rate ? (KN_REAL)0.31041062321168084 : (KN_REAL)0.6037730796020235;
    KN_REAL hf_t = half_rate ? (KN_REAL)0.95060256942496 : (KN_REAL)0.7971562383547459;
    KN_REAL line_port[2], delta[2];
    line_port[0] = (KN_REAL)0.5*(old[0]+old[1]+old[2]+old[3]);
    line_port[1] = (KN_REAL)0.5*(old[0]-old[1]+old[2]-old[3]);
    *radiation = (KN_REAL)0.5*(old[0]+old[1]-old[2]-old[3]);

    for (unsigned j = 0; j < 2; ++j) {
        KN_REAL incoming = long_mix*line_port[j] + short_mix*fast[j];
        KN_REAL other = -short_mix*line_port[j] + long_mix*fast[j];
        kick[j] = (KN_REAL)2*(incoming-dot[j])/((KN_REAL)1+tt[j]);
        KN_REAL outgoing = kick[j]-incoming;
        delta[j] = long_mix*outgoing - short_mix*other - line_port[j];
        KN_REAL split = root_half*(short_mix*outgoing + long_mix*other);
        const KN_REAL *c = &b[4*j];
        KN_REAL h0 = cell[2*j], h1 = cell[2*j+1];
        KN_REAL rotated = c[0]*h0 - c[1]*h1;
        cell[2*j+1] = c[1]*h0 + c[0]*h1;
        KN_REAL ap = -c[2]*split + c[3]*rotated;
        cell[2*j] = c[3]*split + c[2]*rotated;
        KN_REAL reflected = KN_PREFIX(dc_reject)(root_half*(split-ap), &dc[4+j], dc_r, dc_t);
        if (j == 1)
            reflected = reflected*((KN_REAL)0.5 + (KN_REAL)0.5/((KN_REAL)1+(KN_REAL)9*reflected*reflected));
        fast[j] = (KN_REAL)-0.97*reflected;
    }
    /* Apply I-2uu^T, u=(1,1,1,1)/2, to the new four waves. */
    KN_REAL sum = line_port[0]+delta[0];
    for (unsigned j = 0; j < 4; ++j) {
        KN_REAL alternative = (j & 1) ? -delta[1] : delta[1];
        KN_REAL incoming = old[j] + (KN_REAL)0.5*(delta[0]+alternative) - sum;
        KN_REAL hp = KN_PREFIX(dc_reject)(incoming,&dc[j],dc_r,dc_t);
        KN_REAL split = root_half*hp;
        KN_REAL ap = hf_t*hf[j] - hf_r*split;
        hf[j] = hf_r*hf[j] + hf_t*split;
        /* Low band unity, high band 0.4. Orthogonal synthesis, other port terminated. */
        write[j] = b[8+j]*root_half*((KN_REAL)1.4*split+(KN_REAL)0.6*ap);
    }
}

KN_INLINE KN_REAL KN_PREFIX(observe)(KN_REAL x[12], KN_REAL y[12], KN_REAL aux[2],
                                     const KN_REAL f[53], const KN_REAL kick[2], KN_REAL rad,
                                     KN_REAL bands[3], int half_rate)
{
    (void)y;
    KN_REAL lo = (KN_REAL)0.9927738916792685*(KN_REAL)0.22941573387056174*f[49]*kick[0];
    KN_REAL hi = (KN_REAL)0.1889822365046136*f[50]*kick[1];
    x[1]+=lo; x[2]+=(KN_REAL)2*lo; x[3]+=(KN_REAL)3*lo; x[4]+=(KN_REAL)2*lo; x[5]+=lo;
    x[6]+=hi; x[7]+=(KN_REAL)2*hi; x[8]+=(KN_REAL)3*hi; x[9]+=(KN_REAL)3*hi;
    x[10]+=(KN_REAL)2*hi; x[11]+=hi;
    aux[0]+=(KN_REAL)0.12*f[52]*f[49]*kick[0];
    for (unsigned j = 0; j < 3; ++j) {
        KN_REAL band = (KN_REAL)0;
        for (unsigned m = 4*j; m < 4*j+4; ++m) band += f[36+m]*x[m];
        bands[j] = band;
    }
    KN_REAL mix=(KN_REAL)0.48*KN_PREFIX(heat)(f,half_rate)*f[51];
    KN_REAL mix2=mix*mix;
    KN_REAL dry_delta=-mix2*((KN_REAL)0.5+(KN_REAL)0.15*mix2);
    bands[0]+=f[36]*(dry_delta*x[0]+mix*aux[0]);
    return f[48]*((KN_REAL)1.55*(bands[0]+bands[1]+bands[2]) +
                  (KN_REAL)1.2*(f[49]+f[50])*rad);
}

KN_INLINE KN_REAL KN_PREFIX(phase_cell)(KN_REAL state[2], const KN_REAL c[4], KN_REAL in)
{
    KN_REAL rotated = c[0]*state[0]-c[1]*state[1];
    state[1] = c[1]*state[0]+c[0]*state[1];
    KN_REAL out = -c[2]*in+c[3]*rotated;
    state[0] = c[3]*in+c[2]*rotated;
    return out;
}

/* One observation per shared board. Returns a correction to the original
 * pickup; the caller applies the learned static gain after adding it. */
KN_INLINE KN_REAL KN_PREFIX(inline)(KN_REAL state[4],const KN_REAL b[15],KN_REAL in)
{
    KN_REAL low=KN_PREFIX(phase_cell)(state,b,in);
    KN_REAL high=KN_PREFIX(phase_cell)(state+2,b+4,in);
    return b[12]*((KN_REAL)-0.5*(low+high)-in);
}
