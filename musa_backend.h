#pragma once

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

int schnetpack_musa_scatter_add_f32(
    const float* x,
    const int64_t* idx,
    float* y,
    int64_t n_src,
    int64_t n_feat,
    int64_t dim_size,
    uintptr_t stream,
    int device);

int schnetpack_musa_scatter_add_f64(
    const double* x,
    const int64_t* idx,
    double* y,
    int64_t n_src,
    int64_t n_feat,
    int64_t dim_size,
    uintptr_t stream,
    int device);

int schnetpack_musa_scatter_add_f32_1d(
    const float* x,
    const int64_t* idx,
    float* y,
    int64_t n_src,
    int64_t dim_size,
    uintptr_t stream,
    int device);

int schnetpack_musa_scatter_add_f64_1d(
    const double* x,
    const int64_t* idx,
    double* y,
    int64_t n_src,
    int64_t dim_size,
    uintptr_t stream,
    int device);

#ifdef __cplusplus
}
#endif
#ifdef __cplusplus
extern "C" {
#endif

int schnetpack_musa_exp_f64(
    const double* x, double* y, int64_t n, uintptr_t stream, int device);

int schnetpack_musa_log_f64(
    const double* x, double* y, int64_t n, uintptr_t stream, int device);

int schnetpack_musa_log1p_f64(
    const double* x, double* y, int64_t n, uintptr_t stream, int device);

int schnetpack_musa_sqrt_f64(
    const double* x,
    double* y,
    int64_t n,
    uintptr_t stream,
    int device);

int schnetpack_musa_expm1_f64(
    const double* x, double* y, int64_t n, uintptr_t stream, int device);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
extern "C" {
#endif

int schnetpack_musa_softplus_f64(
    const double* x, double* y, int64_t n, uintptr_t stream, int device);

#ifdef __cplusplus
}
#endif
