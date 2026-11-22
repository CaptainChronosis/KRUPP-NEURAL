// T, B-independent sizes, and forward_step/backward_step are generated from bridge_step.h.
// Batch index is the fastest stride on the audio tape to coalesce independent performances.
__device__ __forceinline__ int delay_length(int i) {
    return HALF ? (i==0?216:i==1?427:i==2?772:1147) : (i==0?431:i==1?853:i==2?1543:2293);
}
__device__ __forceinline__ void inputs(T*x,const T*f,const T*u,const unsigned char*live,
    const unsigned char*reset,const T*states,const T*writes,int B,int H,int n,int row,T radiation) {
    int h=n/K,j=n%K,scene=row*H+h,live_count=0;
    const T *now=f+scene*P,*prev=h?now-P:now;
    for(int v=0;v<V;++v)live_count+=live[scene*V+v]!=0;
    for(int i=0;i<S;++i)x[i]=(j==0 && i<26*V && reset[scene*V+i/26]) ? T(0) : states[((long long)n*S+i)*B+row];
    for(int i=0;i<4;++i){
        int d=n-delay_length(i);
        x[S+i]=d<0 ? T(0) : writes[((long long)d*4+i)*B+row];
    }
    T mix=T(j+1)/K;
    for(int i=0;i<P;++i){
        bool cold=i<53*V && reset[scene*V+i/53];
        bool silent=i<53*V && !live[scene*V+i/53];
        bool aperture=i<53*V && i%53>=48 && i%53<=50;
        bool second=aperture && h && reset[(scene-1)*V+i/53];
        T prior=second?T(.5)*prev[i]:prev[i];
        x[S+4+i]=silent?T(0):(cold?(aperture?T(.5)*mix*now[i]:now[i]):
                    (j==K-1?now[i]:prior+mix*(now[i]-prior)));
    }
    for(int i=0;i<V;++i) {
        x[S+4+P+i]=u[((long long)row*H*K+n)*V+i];
        x[S+4+P+V+i]=live[scene*V+i]?radiation/T(live_count):T(0);
    }
}
extern "C" __global__ void advance(const T*f,const T*u,const unsigned char*live,const unsigned char*reset,
    T*states,T*writes,T*out,int B,int H,int start,int end,T radiation) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=B)return;
    T x[X],y[S+5];
    for(int n=start*K;n<end*K;++n) {
        inputs(x,f,u,live,reset,states,writes,B,H,n,row,radiation);
        forward_step(x,y);
        for(int i=0;i<S;++i)states[((long long)(n+1)*S+i)*B+row]=y[i];
        for(int i=0;i<4;++i)writes[((long long)n*4+i)*B+row]=y[S+i];
        out[(long long)row*H*K+n]=y[S+4];
    }
}
extern "C" __global__ void adjoint(const T*f,const T*u,const unsigned char*live,const unsigned char*reset,
    const T*states,const T*writes,const T*cost,T*df,T*du,T*delayed_grad,T*carry,
    int B,int H,int start,int end,T radiation) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=B)return;
    T x[X], dx[X], dy[S+5], nowgrad[P], prevgrad[P];
    for(int i=0;i<S;++i)dy[i]=carry[i*B+row];
    for(int h=end-1;h>=start;--h) {
        for(int i=0;i<P;++i){nowgrad[i]=T(0); prevgrad[i]=T(0);}
        int scene=row*H+h;
        for(int j=K-1;j>=0;--j) {
            int n=h*K+j;
            inputs(x,f,u,live,reset,states,writes,B,H,n,row,radiation);
            for(int k=0;k<4;++k)dy[S+k]=delayed_grad[((long long)n*4+k)*B+row];
            dy[S+4]=cost[(long long)row*H*K+n];
            backward_step(x,dy,dx);
            for(int i=0;i<S;++i)dy[i]=(j==0 && i<26*V && reset[scene*V+i/26])?T(0):dx[i];
            for(int k=0;k<4;++k) {
                int past=n-delay_length(k);
                if(past>=0)delayed_grad[((long long)past*4+k)*B+row]=dx[S+k];
            }
            for(int i=0;i<V;++i)du[((long long)row*H*K+n)*V+i]=dx[S+4+P+i];
            for(int i=0;i<P;++i) {
                T g=(i<53*V && !live[scene*V+i/53])?T(0):dx[S+4+i];
                bool aperture=i<53*V && i%53>=48 && i%53<=50;
                bool cold=i<53*V && reset[scene*V+i/53];
                bool second=aperture && h && reset[(scene-1)*V+i/53];
                T ramp=T(j+1)/K;
                T w=cold?(aperture?T(.5)*ramp:T(1)):!h?T(1):ramp;
                nowgrad[i]+=w*g;
                if(h && !cold)prevgrad[i]+=(T(1)-ramp)*(second?T(.5):T(1))*g;
            }
        }
        for(int i=0;i<P;++i){
            df[scene*P+i]+=nowgrad[i]; if(h)df[(scene-1)*P+i]+=prevgrad[i];
        }
    }
    for(int i=0;i<S;++i)carry[i*B+row]=dy[i];
}
