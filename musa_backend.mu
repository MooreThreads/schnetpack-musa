#include "musa_backend.h"

#include <musa_runtime.h>
#include <cstdint>

namespace {

constexpr int kThreads = 256;

template <typename T>
__global__ void scatter_add_2d_kernel(
    const T* __restrict__ x,
    const int64_t* __restrict__ idx,
    T* __restrict__ y,
    int64_t n_src,
    int64_t n_feat,
    int64_t dim_size) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t n = n_src * n_feat;
  if (tid >= n) {
    return;
  }
  const int64_t src = tid / n_feat;
  const int64_t feat = tid % n_feat;
  const int64_t out = idx[src];
  if (out < 0 || out >= dim_size) {
    return;
  }
  atomicAdd(y + out * n_feat + feat, x[tid]);
}

template <typename T>
__global__ void scatter_add_1d_kernel(
    const T* __restrict__ x,
    const int64_t* __restrict__ idx,
    T* __restrict__ y,
    int64_t n_src,
    int64_t dim_size) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= n_src) {
    return;
  }
  const int64_t out = idx[tid];
  if (out < 0 || out >= dim_size) {
    return;
  }
  atomicAdd(y + out, x[tid]);
}

template <typename T>
int launch_scatter_add_2d(
    const T* x,
    const int64_t* idx,
    T* y,
    int64_t n_src,
    int64_t n_feat,
    int64_t dim_size,
    musaStream_t stream) {
  if (n_src <= 0 || n_feat <= 0 || dim_size <= 0) {
    return 0;
  }
  const int64_t n = n_src * n_feat;
  const int blocks = static_cast<int>((n + kThreads - 1) / kThreads);
  scatter_add_2d_kernel<T><<<blocks, kThreads, 0, stream>>>(
      x, idx, y, n_src, n_feat, dim_size);
  return static_cast<int>(musaGetLastError());
}

template <typename T>
int launch_scatter_add_1d(
    const T* x,
    const int64_t* idx,
    T* y,
    int64_t n_src,
    int64_t dim_size,
    musaStream_t stream) {
  if (n_src <= 0 || dim_size <= 0) {
    return 0;
  }
  const int blocks = static_cast<int>((n_src + kThreads - 1) / kThreads);
  scatter_add_1d_kernel<T><<<blocks, kThreads, 0, stream>>>(
      x, idx, y, n_src, dim_size);
  return static_cast<int>(musaGetLastError());
}

}  // namespace

template <typename T>
int launch_on_device(
    const T* x,
    const int64_t* idx,
    T* y,
    int64_t n_src,
    int64_t n_feat,
    int64_t dim_size,
    uintptr_t stream,
    int device) {
  int previous_device = 0;
  musaError_t status = musaGetDevice(&previous_device);
  if (status != musaSuccess) {
    return static_cast<int>(status);
  }
  if (previous_device != device) {
    status = musaSetDevice(device);
    if (status != musaSuccess) {
      return static_cast<int>(status);
    }
  }
  const int result = launch_scatter_add_2d(
      x, idx, y, n_src, n_feat, dim_size,
      reinterpret_cast<musaStream_t>(stream));
  if (previous_device != device) {
    const musaError_t restore_status = musaSetDevice(previous_device);
    if (result == 0 && restore_status != musaSuccess) {
      return static_cast<int>(restore_status);
    }
  }
  return result;
}

template <typename T>
int launch_on_device_1d(
    const T* x,
    const int64_t* idx,
    T* y,
    int64_t n_src,
    int64_t dim_size,
    uintptr_t stream,
    int device) {
  int previous_device = 0;
  musaError_t status = musaGetDevice(&previous_device);
  if (status != musaSuccess) {
    return static_cast<int>(status);
  }
  if (previous_device != device) {
    status = musaSetDevice(device);
    if (status != musaSuccess) {
      return static_cast<int>(status);
    }
  }
  const int result = launch_scatter_add_1d(
      x, idx, y, n_src, dim_size,
      reinterpret_cast<musaStream_t>(stream));
  if (previous_device != device) {
    const musaError_t restore_status = musaSetDevice(previous_device);
    if (result == 0 && restore_status != musaSuccess) {
      return static_cast<int>(restore_status);
    }
  }
  return result;
}

extern "C" int schnetpack_musa_scatter_add_f32(
    const float* x,
    const int64_t* idx,
    float* y,
    int64_t n_src,
    int64_t n_feat,
    int64_t dim_size,
    uintptr_t stream,
    int device) {
  return launch_on_device(
      x, idx, y, n_src, n_feat, dim_size, stream, device);
}

extern "C" int schnetpack_musa_scatter_add_f64(
    const double* x,
    const int64_t* idx,
    double* y,
    int64_t n_src,
    int64_t n_feat,
    int64_t dim_size,
    uintptr_t stream,
    int device) {
  return launch_on_device(
      x, idx, y, n_src, n_feat, dim_size, stream, device);
}

extern "C" int schnetpack_musa_scatter_add_f32_1d(
    const float* x,
    const int64_t* idx,
    float* y,
    int64_t n_src,
    int64_t dim_size,
    uintptr_t stream,
    int device) {
  return launch_on_device_1d(
      x, idx, y, n_src, dim_size, stream, device);
}

extern "C" int schnetpack_musa_scatter_add_f64_1d(
    const double* x,
    const int64_t* idx,
    double* y,
    int64_t n_src,
    int64_t dim_size,
    uintptr_t stream,
    int device) {
  return launch_on_device_1d(
      x, idx, y, n_src, dim_size, stream, device);
}

namespace {

// Double-precision elementwise transcendentals.  muDNN rejects DOUBLE for
// EXP/LOG, so these go straight to the device math library (libdevice) through
// the MUSA compiler instead of silently dropping to single precision or to the
// host.  Kept separate from scatter_add so both share one deliverable library.
template <int kOp>
__global__ void unary_f64_kernel(
    const double* __restrict__ x,
    double* __restrict__ y,
    int64_t n) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= n) {
    return;
  }
  const double v = x[tid];
  if (kOp == 0) {
    y[tid] = exp(v);
  } else if (kOp == 1) {
    y[tid] = log(v);
  } else if (kOp == 2) {
    y[tid] = log1p(v);
  } else if (kOp == 3) {
    y[tid] = expm1(v);
  } else {
    y[tid] = sqrt(v);
  }
}

template <int kOp>
int launch_unary_f64(
    const double* x,
    double* y,
    int64_t n,
    musaStream_t stream) {
  if (n <= 0) {
    return 0;
  }
  const int64_t blocks = (n + kThreads - 1) / kThreads;
  if (blocks > static_cast<int64_t>(0x7fffffff)) {
    return static_cast<int>(musaErrorInvalidValue);
  }
  unary_f64_kernel<kOp><<<static_cast<int>(blocks), kThreads, 0, stream>>>(x, y, n);
  return static_cast<int>(musaGetLastError());
}

template <int kOp>
int launch_unary_f64_on_device(
    const double* x,
    double* y,
    int64_t n,
    uintptr_t stream,
    int device) {
  int previous_device = 0;
  musaError_t status = musaGetDevice(&previous_device);
  if (status != musaSuccess) {
    return static_cast<int>(status);
  }
  if (previous_device != device) {
    status = musaSetDevice(device);
    if (status != musaSuccess) {
      return static_cast<int>(status);
    }
  }
  const int result = launch_unary_f64<kOp>(
      x, y, n, reinterpret_cast<musaStream_t>(stream));
  if (previous_device != device) {
    const musaError_t restore_status = musaSetDevice(previous_device);
    if (result == 0 && restore_status != musaSuccess) {
      return static_cast<int>(restore_status);
    }
  }
  return result;
}

}  // namespace

extern "C" int schnetpack_musa_exp_f64(
    const double* x, double* y, int64_t n, uintptr_t stream, int device) {
  return launch_unary_f64_on_device<0>(x, y, n, stream, device);
}

extern "C" int schnetpack_musa_log_f64(
    const double* x, double* y, int64_t n, uintptr_t stream, int device) {
  return launch_unary_f64_on_device<1>(x, y, n, stream, device);
}

extern "C" int schnetpack_musa_log1p_f64(
    const double* x, double* y, int64_t n, uintptr_t stream, int device) {
  return launch_unary_f64_on_device<2>(x, y, n, stream, device);
}

extern "C" int schnetpack_musa_expm1_f64(
    const double* x, double* y, int64_t n, uintptr_t stream, int device) {
  return launch_unary_f64_on_device<3>(x, y, n, stream, device);
}

extern "C" int schnetpack_musa_sqrt_f64(
    const double* x, double* y, int64_t n, uintptr_t stream, int device) {
  return launch_unary_f64_on_device<4>(x, y, n, stream, device);
}

namespace {

// Stable double softplus log(1+e^x): linear tail above 20, definitional form
// for 0<=x<=20, log1p for x<0 so tiny outputs keep full relative precision.
__device__ double softplus1_f64(double x) {
  const double threshold = 20.0;
  if (x > threshold) {
    return x + log1p(exp(-x));
  }
  if (x >= 0.0) {
    return log(1.0 + exp(x));
  }
  return log1p(exp(x));
}

__global__ void softplus_f64_kernel(
    const double* __restrict__ x,
    double* __restrict__ y,
    int64_t n) {
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= n) {
    return;
  }
  y[tid] = softplus1_f64(x[tid]);
}

}  // namespace

extern "C" int schnetpack_musa_softplus_f64(
    const double* x, double* y, int64_t n, uintptr_t stream, int device) {
  int previous_device = 0;
  musaError_t status = musaGetDevice(&previous_device);
  if (status != musaSuccess) {
    return static_cast<int>(status);
  }
  if (previous_device != device) {
    status = musaSetDevice(device);
    if (status != musaSuccess) {
      return static_cast<int>(status);
    }
  }
  int result = 0;
  if (n > 0) {
    const int64_t blocks = (n + kThreads - 1) / kThreads;
    if (blocks > static_cast<int64_t>(0x7fffffff)) {
      result = static_cast<int>(musaErrorInvalidValue);
    } else {
      softplus_f64_kernel<<<static_cast<int>(blocks), kThreads, 0,
                            reinterpret_cast<musaStream_t>(stream)>>>(x, y, n);
      result = static_cast<int>(musaGetLastError());
    }
  }
  if (previous_device != device) {
    const musaError_t restore_status = musaSetDevice(previous_device);
    if (result == 0 && restore_status != musaSuccess) {
      result = static_cast<int>(restore_status);
    }
  }
  return result;
}
