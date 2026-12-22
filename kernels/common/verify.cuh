#pragma once
#include <cmath>
#include <cstddef>
#include <algorithm>

struct VerifyResult {
    bool passed = true;
    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    size_t nan_inf_count = 0;
};

inline VerifyResult verify_arrays(const float* out,
                                  const float* ref,
                                  size_t n,
                                  double rtol = 1e-4,
                                  double atol = 1e-5) {
    VerifyResult r;
    for (size_t i = 0; i < n; ++i) {
        float a = out[i];
        float b = ref[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            r.nan_inf_count++;
            r.passed = false;
            continue;
        }
        double abs_err = std::fabs(static_cast<double>(a) - static_cast<double>(b));
        double rel_err = abs_err / std::max(std::fabs(static_cast<double>(b)), 1e-8);
        r.max_abs_err = std::max(r.max_abs_err, abs_err);
        r.max_rel_err = std::max(r.max_rel_err, rel_err);
        if (abs_err > atol + rtol * std::fabs(static_cast<double>(b))) {
            r.passed = false;
        }
    }
    return r;
}
