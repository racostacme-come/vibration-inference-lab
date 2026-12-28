#include "greybox.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace {
using Mat = std::array<double, 4>;
constexpr Mat identity{1., 0., 0., 1.};
void require(bool ok) { if (!ok) throw std::invalid_argument("Invalid grey-box state"); }
Mat add(const Mat& a, const Mat& b) {
    return {a[0]+b[0], a[1]+b[1], a[2]+b[2], a[3]+b[3]};
}
Mat scale(const Mat& a, double s) { return {a[0]*s,a[1]*s,a[2]*s,a[3]*s}; }
Mat transpose(const Mat& a) { return {a[0],a[2],a[1],a[3]}; }
Mat mul(const Mat& a, const Mat& b) {
    return {a[0]*b[0]+a[1]*b[2], a[0]*b[1]+a[1]*b[3],
            a[2]*b[0]+a[3]*b[2], a[2]*b[1]+a[3]*b[3]};
}
Mat sandwich(const Mat& f, const Mat& p) { return mul(mul(f,p),transpose(f)); }
void finite(const Mat& a) { for (double v : a) require(std::isfinite(v)); }
Mat read(const double* p) { require(p != nullptr); return {p[0],p[1],p[2],p[3]}; }
void write(const Mat& a, double* p) { std::copy(a.begin(),a.end(),p); }
Mat covariance(Mat p) {
    finite(p);
    double norm = 0.;
    for (double v : p) norm = std::hypot(norm,v);
    const double tol = 1e-12*std::max(1.,norm);
    require(std::abs(p[1]-p[2]) <= tol);
    p[1] = p[2] = .5*p[1]+.5*p[2];
    const double minimum = .5*p[0]+.5*p[3]-std::hypot(.5*p[0]-.5*p[3],p[1]);
    require(minimum >= -tol);
    return p;
}
Mat drift(const double* model) {
    const Mat m = read(model);
    finite(m);
    require(m[0]>0. && m[1]>=0. && m[2]>=0. && m[3]>=0.);
    Mat a{0.,1.,-m[0]*m[0],-2.*m[1]*m[0]};
    finite(a);
    require(std::isfinite(m[2]*m[2]) && std::isfinite(m[3]*m[3]));
    return a;
}
struct Step { Mat f; Mat q; };
Step transition(const double* model, double dt, int method) {
    const Mat a = drift(model), d{0.,0.,0.,model[2]*model[2]};
    require(std::isfinite(dt) && dt>=0. && (method==0 || method==1));
    if (method==1) {
        const Mat f = add(identity,scale(a,dt));
        finite(f);
        return {f,covariance(scale(d,dt))};
    }
    double size = std::max(std::abs(a[0])+std::abs(a[2]),std::abs(a[1])+std::abs(a[3]))*dt;
    require(std::isfinite(size) && size<=1e12);
    int doublings = 0;
    while (size>.25) { size*=.5; ++doublings; }
    const double h = std::ldexp(dt,-doublings);
    const Mat b = scale(a,h);
    // Independent of the Python block exponential: Taylor exp(B), and the
    // integrated Lyapunov series Q=h sum L_B^k(D)/(k+1)! at ||B||_1<=1/4.
    // 32 terms put truncation far below double roundoff on this bounded step.
    Mat f = identity, ft = identity, qt = scale(d,h), q = qt;
    for (int k=1; k<=32; ++k) {
        ft = scale(mul(b,ft),1./k);
        f = add(f,ft);
        qt = scale(add(mul(b,qt),mul(qt,transpose(b))),1./(k+1));
        q = add(q,qt);
    }
    for (int k=0; k<doublings; ++k) {
        q = covariance(add(q,sandwich(f,q)));
        f = mul(f,f);
        finite(f);
    }
    finite(f);
    return {f,covariance(q)};
}
}

int gb_abi_version() noexcept { return 1; }
int gb_transition(const double* model,double dt,int method,double* f,double* q) noexcept {
    try {
        require(f && q);
        const Step s = transition(model,dt,method);
        write(s.f,f); write(s.q,q);
        return 0;
    } catch (const std::invalid_argument&) { return 1; } catch (...) { return 2; }
}
int gb_likelihood(const double* model,std::size_t n,const double* t,const double* y,
    const double* mean,const double* prior,int method,double* predictions,
    double* final_mean,double* final_cov,double* logp,std::size_t* count) noexcept {
    try {
        require(n>0 && t && y && mean && prior && predictions && final_mean && final_cov && logp && count);
        drift(model);
        require(method==0 || method==1);
        double m0=mean[0],m1=mean[1],total=0.;
        require(std::isfinite(m0) && std::isfinite(m1));
        Mat p=covariance(read(prior));
        const double r=model[3]*model[3];
        std::size_t observed=0;
        for (std::size_t i=0;i<n;++i) {
            require(std::isfinite(t[i]) && !std::isinf(y[i]));
            if (i) {
                require(t[i]>t[i-1]);
                const Step s=transition(model,t[i]-t[i-1],method);
                const double next0=s.f[0]*m0+s.f[1]*m1;
                m1=s.f[2]*m0+s.f[3]*m1; m0=next0;
                p=covariance(add(sandwich(s.f,p),s.q));
            }
            const double variance=p[0]+r;
            require(std::isfinite(m0) && std::isfinite(m1) && std::isfinite(variance));
            predictions[2*i]=m0; predictions[2*i+1]=variance;
            if (std::isnan(y[i])) continue;
            require(variance>0.);
            const double residual=y[i]-m0;
            constexpr double log_two_pi=1.83787706640934548356;
            total-=.5*(log_two_pi+std::log(variance)+residual*residual/variance);
            const double k0=p[0]/variance,k1=p[2]/variance;
            m0+=k0*residual; m1+=k1*residual;
            const Mat b{1.-k0,0.,-k1,1.}, noise{r*k0*k0,r*k0*k1,r*k1*k0,r*k1*k1};
            p=covariance(add(sandwich(b,p),noise));
            require(std::isfinite(m0) && std::isfinite(m1) && std::isfinite(total));
            ++observed;
        }
        final_mean[0]=m0; final_mean[1]=m1; write(p,final_cov);
        *logp=total; *count=observed;
        return 0;
    } catch (const std::invalid_argument&) { return 1; } catch (...) { return 2; }
}
