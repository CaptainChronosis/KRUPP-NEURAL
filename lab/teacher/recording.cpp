#define mydsp KruppRecorded32
#include <faust/dsp/dsp.h>
#include <faust/gui/MapUI.h>
#include <faust/gui/meta.h>
#include <memory>
#include <mutex>
#include "studio.generated.cpp"

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif
EXPORT int kr_studio(float* rendered,float* close,float* sends,float* input,
                     const float* controls,unsigned hops,float enable,const float* routing) {
    static std::once_flag tables;
    std::call_once(tables,[]{mydsp::classInit(44100);});
    auto desk=std::make_unique<mydsp>();
    desk->instanceInit(44100);
    MapUI ui;
    desk->buildUserInterface(&ui);
    auto x=ui.getParamZone("X"),y=ui.getParamZone("Y"),k=ui.getParamZone("Rec");
    auto hz=ui.getParamZone("Hz"),room=ui.getParamZone("Room");
    if(!x || !y || !k || !hz || !room)return 1;
    FAUSTFLOAT* mass[4];
    for(unsigned j=0;j<4;++j) {
        mass[j]=ui.getParamZone("M"+std::to_string(j)); if(!mass[j])return 1;
    } *room=enable;
    for(unsigned h=0;h<hops;++h) {
        const float* p=controls+5*h;
        *x=p[0]; *y=p[1]; *k=p[2]; *hz=p[4];
        for(unsigned j=0;j<4;++j) *mass[j]=routing[4*h+j];
        float send[64];
        FAUSTFLOAT* in[]={input+64*h};
        FAUSTFLOAT* out[]={rendered+64*h,close+64*h,send};
        desk->compute(64,in,out);
        sends[h]=send[0];
    }
    return 0;
}
