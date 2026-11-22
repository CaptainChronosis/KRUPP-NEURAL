#include <faust/dsp/dsp.h>
#include <faust/gui/MapUI.h>
#include <faust/gui/meta.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <string>
#include "body.generated.cpp"
#include "settings.h"
#include "specimen_field.h"

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif
// Keep the sample-accurate DSP in Faust. Hop-rate excitation energy and the
// recoverable reservoir are known responses to observable player gestures.
static int render(float* dest,float* levels,const float* u,const float* p,
                  const float* gate,const float* strike,unsigned blocks,
                  const float* offsets,const float* routes,const float* picture_by_hop,const float* trim) {
    auto instrument=std::make_unique<mydsp>();
    instrument->init(176400);
    MapUI ui;
    instrument->buildUserInterface(&ui);
    const char* names[]={"X","Y","REC","MEM","Hz","Gate","Impact","Charge"};
    std::array<FAUSTFLOAT*,8> zones;
    for(unsigned j=0;j<zones.size();++j) {
        zones[j]=ui.getParamZone(names[j]);
        if(!zones[j] && j>=2) return 1;
    }
    std::array<FAUSTFLOAT*,12> physical;
    for(unsigned j=0;j<12;++j) {
        physical[j]=ui.getParamZone("C"+std::to_string(j));
        if(!physical[j]) return 2;
    }
    auto* reg=ui.getParamZone("RegisterCents");
    if(!reg)return 4;
    std::array<FAUSTFLOAT*,27> material{};
    for(unsigned j=0;j<material.size();++j) {
        material[j]=ui.getParamZone("L"+std::to_string(j));
        if(!material[j])return 3;
    }
    constexpr unsigned bw=256, back=128;
    constexpr double dt=64.0/44100.0;
    const double impactPole=std::exp(-dt/.18);
    double energy=0.0, charge=0.0; float previous=0.0f;
    const double lp=1.0-std::exp(-2*3.141592653589793*1000.0/44100.0);
    double low=0.0;
    FAUSTFLOAT in[bw],out[bw];FAUSTFLOAT* ins[]={in};FAUSTFLOAT* outs[]={out};
    std::array<double,bw+back> history{};
    for(unsigned k=0;k<blocks;++k) {
        for(unsigned j=0;j<5;++j) if(zones[j]) *zones[j]=p[k*5+j];

        for(unsigned j=0;j<12;++j) *physical[j]=offsets[k*12+j];
        for(unsigned j=0;j<27;++j) *material[j]=routes[k*27+j];
        *reg=trim[k];
        energy=std::max(energy*impactPole,double(strike[k]));
        charge+=.18*strike[k]*(1.0-charge);
        const double loading=std::max(0.0,double(gate[k]))*2.20;
        const double rate=loading+1/1.55;
        const double equilibrium=loading/rate;
        charge=equilibrium+(charge-equilibrium)*std::exp(-rate*dt);
        *zones[5]=gate[k]; *zones[6]=energy; *zones[7]=charge;
        for(unsigned j=0;j<64;++j) {
            const float now=u[64*k+j];
            for(unsigned sub=0;sub<4;++sub) in[4*j+sub]=previous+(now-previous)*((sub+1)*.25);
            previous=now;
        }
        instrument->compute(bw,ins,outs);
        std::copy(out,out+bw,history.begin()+back);
        const double picture=picture_by_hop[k];
        for(unsigned j=0;j<64;++j) {
            double sample=0;
            for(unsigned i=0;i<=back;++i) sample+=kFilter[i]*history[4*j+3+i];
            // The calibration fitter replays this projection on captured float samples.
            const double dry=double(float(sample));
            low+=lp*(dry-low);
            dest[64*k+j]=float(dry+(picture-1)*(dry-low));
        }
        std::copy(history.end()-back,history.end(),history.begin());
        levels[k]=float(charge);
    }
    return 0;
}

EXPORT int kr_landmark(float* y,float* q,const float* u,const float* p,const float* g,const float* s,
                       unsigned n,const float* params,const float* routes,const float* picture,const float* trim){
    return render(y,q,u,p,g,s,n,params,routes,picture,trim);
}
