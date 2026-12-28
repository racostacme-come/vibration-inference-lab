#pragma once
#include <cstddef>
#ifdef _WIN32
#ifdef GREYBOX_BUILD
#define GB_API __declspec(dllexport)
#else
#define GB_API __declspec(dllimport)
#endif
#else
#define GB_API __attribute__((visibility("default")))
#endif

// C ABI v1. Caller owns contiguous row-major buffers; no retained pointers.
// model = [omega, damping, forcing SD, measurement SD], method 0 exact / 1 Euler.
// Return 0 success, 1 invalid input/numerical state, 2 unexpected failure.
// Outputs are unspecified on failure. No exception crosses the ABI.
extern "C" {
GB_API int gb_abi_version() noexcept;
GB_API int gb_transition(const double* model, double dt, int method,
                         double* f, double* q) noexcept;
// t,y have n entries; mean 2, prior 4, predictions 2*n (mean,variance),
// final_mean 2, final_cov 4, logp/count one entry each. NaN y means missing.
GB_API int gb_likelihood(const double* model, std::size_t n, const double* t,
    const double* y, const double* mean, const double* prior, int method,
    double* predictions, double* final_mean, double* final_cov,
    double* logp, std::size_t* count) noexcept;
}
