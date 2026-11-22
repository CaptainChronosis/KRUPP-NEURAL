/* Trace the production step's scalar arithmetic once at build time.
   Its only branches select fixed rate, mode, or voice; no audio branches are traced. */
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

struct Node { char op; int a, b; double value; };
static std::vector<Node> tape;
struct Scalar {
    int id;
    Scalar(double value = 0) : id((int)tape.size()) { tape.push_back({'c', 0, 0, value}); }
    static Scalar node(char op, int a=0, int b=0) {
        Scalar s; tape[s.id] = {op, a, b, 0}; return s;
    }
    Scalar &operator+=(Scalar b) { *this=node('+',id,b.id); return *this; }
};
static Scalar operator+(Scalar a,Scalar b){return Scalar::node('+',a.id,b.id);}
static Scalar operator-(Scalar a,Scalar b){return Scalar::node('-',a.id,b.id);}
static Scalar operator*(Scalar a,Scalar b){return Scalar::node('*',a.id,b.id);}
static Scalar operator/(Scalar a,Scalar b){return Scalar::node('/',a.id,b.id);}
static Scalar operator-(Scalar a){return Scalar::node('n',a.id);}
#define KN_ABS(x) Scalar::node('a',(x).id)
#define KN_SQRT(x) Scalar::node('s',(x).id)
#define KN_CLIP01(x) Scalar::node('k',(x).id)
#define KN_REAL Scalar
#include "topology9.h"

int main(int argc,char **argv) {
    if (argc!=3) return 1;
    int count=std::atoi(argv[1]),half=std::atoi(argv[2]); if(count<1 || count>8) return 2;
    std::vector<Scalar> state(26*count+20),old(4),f(53*count+15),u(count),share(count);
    int input=0;
    for(auto list:{&state,&old,&f,&u,&share})
        for(auto &s:*list) s=Scalar::node('i',input++);
    Scalar write[4],audio;
    scene_step(count,state.data(),old.data(),f.data(),u.data(),share.data(),half,write,&audio);
    std::cout<<std::setprecision(17);
    for(const auto &n:tape) std::cout<<n.op<<" "<<n.a<<" "<<n.b<<" "<<n.value<<"\n";
    std::cout<<"outputs";for(auto v:state)std::cout<<" "<<v.id;
    for(auto v:write)std::cout<<" "<<v.id;
    std::cout<<" "<<audio.id<<"\n";
}
