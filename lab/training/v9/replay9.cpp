/* Independent flat-buffer native driver. This uses physical circular delay RAM;
   CUDA uses a full-history tape and reverse delayed indexing. */
#include <algorithm>
#include <cmath>
#include <vector>
#define KN_ABS(x) std::abs(x)
#define KN_SQRT(x) std::sqrt(x)
#define KN_CLIP01(x) std::clamp((x),KN_REAL(0),KN_REAL(1))
namespace f32 {
#define KN_REAL float
#include "topology9.h"
#undef KN_REAL
}
namespace f64 {
#define KN_REAL double
#include "topology9.h"
#undef KN_REAL
}

template<class T, class Tick>
static void replay(const T *frames,const T *drive,const unsigned char *active,const unsigned char *resets,
                   T *audio,int B,int H,int V,int half,T radiation,Tick tick) {
    int K=half?32:64,P=53*V+15,S=26*V+20;
    const int full[]={431,853,1543,2293},low[]={216,427,772,1147};
    const int *delay=half?low:full;
    for(int row=0;row<B;++row) {
        std::vector<T> z(S), f(P), weight(V);
        std::vector<T> ring[4];for(int j=0;j<4;++j)ring[j].resize(delay[j]);
        for(int h=0;h<H;++h) {
            int scene=row*H+h;
            const T *now=frames+scene*P,*prev=h?now-P:now;
            int live=0;
            for(int v=0;v<V;++v) {
                live+=active[scene*V+v]!=0;
                if(resets[scene*V+v])std::fill(z.begin()+26*v,z.begin()+26*(v+1),T(0));
            }
            for(int v=0;v<V;++v)weight[v]=active[scene*V+v]?radiation/std::max(1,live):T(0);
            for(int j=0;j<K;++j) {
                int n=h*K+j; T mix=T(j+1)/K;
                for(int p=0;p<P;++p) {
                    bool cold=p<53*V && resets[scene*V+p/53];
                    bool silent=p<53*V && !active[scene*V+p/53];
                    bool aperture=p<53*V && p%53>=48 && p%53<=50;
                    bool second=aperture && h && resets[(scene-1)*V+p/53];
                    T prior=second?T(.5)*prev[p]:prev[p];
                    f[p]=silent?T(0):cold?(aperture?T(.5)*mix*now[p]:now[p]):
                          j==K-1?now[p]:prior+mix*(now[p]-prior);
                }
                T read[4],write[4];
                for(int k=0;k<4;++k)read[k]=ring[k][n%delay[k]];
                tick(V,z.data(),read,f.data(),drive+(row*H*K+n)*V,weight.data(),half,write,audio+row*H*K+n);
                for(int k=0;k<4;++k)ring[k][n%delay[k]]=write[k];
            }
        }
    }
}
#define DECLARE_REPLAY(name,T,ns) \
extern "C" __declspec(dllexport) void name(const T *f,const T *u,const unsigned char *a,const unsigned char *r, \
 T *y,int b,int h,int v,int half,T radiation){replay(f,u,a,r,y,b,h,v,half,radiation,ns::scene_step);}
DECLARE_REPLAY(replay32,float,f32)
DECLARE_REPLAY(replay64,double,f64)
