#pragma once
#include <algorithm>
#include <cmath>

namespace grounded {
// Geometry is expressed inward from the four anchors in metal/skin/bow/throat
// order. The radius and cubic window give zero radial slope at center and rim.
inline double specimen_influence(double dx,double dy) {
    constexpr double radius=.18;
    const double squared=dx*dx+dy*dy;
    if(squared>=radius*radius)return 0.;
    const double t=std::sqrt(squared)/radius;
    return (1.-t)*(1.-t)*(1.+2.*t);
}

// Layout [family][representative or specimen][recurrence knot][parameter].
// Missing alternatives have exactly zero weight and do not affect overlap.
inline void specimen_offsets(const float* profiles,const int* counts,double x,
                             double y,double recurrence,double* physical) {
    const double position=2.*std::clamp(recurrence,0.,1.);
    const int left=position>=1.?1:0;
    const double blend=position-left;
    for(int family=0;family<4;++family) {
        const double inward_x=(family%2)?1.-x:x;
        const double inward_y=(family>=2)?1.-y:y;
        const double a=counts[family]>=1?specimen_influence(inward_x-.20,inward_y):0.;
        const double b=counts[family]>=2?specimen_influence(inward_x,inward_y-.20):0.;
        const double w1=a*(1.-.5*b),w2=b*(1.-.5*a);
        for(int j=0;j<3;++j) {
            const float* start=profiles+family*27+left*3+j;
            auto at=[&](int slot) {
                const double lo=start[slot*9],hi=start[slot*9+3];
                return lo+(hi-lo)*blend;
            };
            const double p=at(0);
            physical[3*family+j]=std::clamp(p+w1*(at(1)-p)+w2*(at(2)-p),-1.,1.);
        }
    }
}
}
