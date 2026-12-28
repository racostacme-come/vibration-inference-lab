#include "greybox.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

void check(bool ok) { if (!ok) throw std::runtime_error("Native invariant failed"); }
void near(double a,double b) { check(std::abs(a-b)<=1e-11*std::max({1.,std::abs(a),std::abs(b)})); }
int main() {
    try {
        check(gb_abi_version()==1);
        double model[]{2.,0.,.7,.08},f[4],q[4];
        const double h=.37,w=model[0],s2=model[2]*model[2];
        check(gb_transition(model,h,0,f,q)==0);
        near(f[0],std::cos(w*h)); near(f[1],std::sin(w*h)/w);
        near(f[2],-w*std::sin(w*h)); near(f[3],std::cos(w*h));
        // Undamped forced oscillator: closed-form covariance integrals.
        near(q[0],s2*(h/2.-std::sin(2*w*h)/(4*w))/(w*w));
        near(q[1],s2*std::pow(std::sin(w*h),2)/(2*w*w));
        near(q[2],q[1]); near(q[3],s2*(h/2.+std::sin(2*w*h)/(4*w)));
        model[1]=1.;
        check(gb_transition(model,h,0,f,q)==0);
        near(f[0],std::exp(-w*h)*(1+w*h)); near(f[1],h*std::exp(-w*h));
        near(f[2],-w*w*h*std::exp(-w*h)); near(f[3],std::exp(-w*h)*(1-w*h));
        model[1]=.12;
        check(gb_transition(model,1000.,0,f,q)==0);
        // Stationary Lyapunov covariance for positive damping.
        near(q[3],s2/(4*model[1]*w)); near(q[0],q[3]/(w*w)); near(q[1],0.);
        check(gb_transition(model,0.,0,f,q)==0);
        near(f[0],1.); near(f[3],1.); for(double v:q) near(v,0.);
        check(gb_transition(model,-1.,0,f,q)==1);
        check(gb_transition(model,1e13,0,f,q)==1);
        check(gb_transition(model,1.,7,f,q)==1);
        check(gb_transition(nullptr,1.,0,f,q)==1);
        check(gb_transition(model,1.,0,nullptr,q)==1);
        const double t[]{0.},y[]{.2},m[]{.03,-.01},p[]{.04,0.,0.,.09};
        double pred[2],fm[2],fp[4],lp; std::size_t count;
        check(gb_likelihood(model,1,t,y,m,p,0,pred,fm,fp,&lp,&count)==0);
        const double variance=.04+.08*.08,residual=.17;
        near(lp,-.5*(std::log(2*std::acos(-1.)*variance)+residual*residual/variance));
        near(pred[0],.03); near(pred[1],variance); check(count==1);
        near(fm[0],.03+.04/variance*residual); near(fp[0],.04*.08*.08/variance);
        const double missing[]{std::numeric_limits<double>::quiet_NaN()};
        check(gb_likelihood(model,1,t,missing,m,p,0,pred,fm,fp,&lp,&count)==0);
        near(lp,0.); check(count==0); near(fm[0],m[0]); near(fp[0],p[0]);
        const double invalid[]{1.,2.,2.,1.};
        check(gb_likelihood(model,1,t,y,m,invalid,0,pred,fm,fp,&lp,&count)==1);
        check(gb_likelihood(model,0,t,y,m,p,0,pred,fm,fp,&lp,&count)==1);
        std::cout << "Native analytic covariance, critical damping, stationarity, scalar likelihood and ABI checks passed\n";
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
    return 0;
}
