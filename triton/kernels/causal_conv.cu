// CAUSAL_CONV1D (io.tlaloc.ir.CausalConv1dAttrs) for prefill chunks (T >= 16,
// K <= 16, F32 or BF16 x/y with F32 weight/pool, non-records): computes depthwise
// causal 1D convolution directly from x and the history pool without padding/gathering
// [B, 2T, C] temporaries, with optional fused SiLU activation.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace cconv {

struct Shape {
  int B, T, C, K, S;
};

struct Commit {
  const int* rows = nullptr;
  float* records = nullptr;
  int R = 0;
  bool committed = false;
  bool writeRecords = false;
};

constexpr int kThreads = 256;
constexpr int kTimeTile = 64;
constexpr int kMaxK = 16;

__device__ __forceinline__ float Silu(float v) { return v / (1.0f + __expf(-v)); }

template <typename T>
__device__ __forceinline__ float LoadElem(const T* p);
template <>
__device__ __forceinline__ float LoadElem<float>(const float* p) { return *p; }
template <>
__device__ __forceinline__ float LoadElem<__nv_bfloat16>(const __nv_bfloat16* p) { return __bfloat162float(*p); }

template <typename T>
__device__ __forceinline__ void StoreElem(T* p, float v);
template <>
__device__ __forceinline__ void StoreElem<float>(float* p, float v) { *p = v; }
template <>
__device__ __forceinline__ void StoreElem<__nv_bfloat16>(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }

__device__ __forceinline__ int FindFirstLive(const int* slots, int b, int T)
{
  const int* s = slots + static_cast<size_t>(b) * T;
  for (int t = 0; t < T; ++t) {
    if (s[t] >= 0) return t;
  }
  return T;
}

__device__ __forceinline__ float LoadHist(
    const float* pool, const Commit& cm, int slot, int count, int Km1, int C, int ch, int j)
{
  if (!cm.committed || count == 0) {
    return pool[(static_cast<size_t>(slot) * Km1 + j) * C + ch];
  }
  const int srcIdx = count + j;
  if (srcIdx < Km1) {
    return pool[(static_cast<size_t>(slot) * Km1 + srcIdx) * C + ch];
  }
  return cm.records[(static_cast<size_t>(slot) * cm.R + (srcIdx - Km1)) * C + ch];
}

__device__ __forceinline__ float4 LoadHist4(
    const float* pool, const Commit& cm, int slot, int count, int Km1, int C, int c4, int j)
{
  if (!cm.committed || count == 0) {
    return *reinterpret_cast<const float4*>(pool + (static_cast<size_t>(slot) * Km1 + j) * C + c4);
  }
  const int srcIdx = count + j;
  if (srcIdx < Km1) {
    return *reinterpret_cast<const float4*>(pool + (static_cast<size_t>(slot) * Km1 + srcIdx) * C + c4);
  }
  return *reinterpret_cast<const float4*>(cm.records + (static_cast<size_t>(slot) * cm.R + (srcIdx - Km1)) * C + c4);
}

// Generic kernel for any K <= 16 and F32 or BF16 x/y.
template <typename InOutT, bool SILU>
__global__ void __launch_bounds__(kThreads) CausalConvKernel(
    const InOutT* __restrict__ x, const float* __restrict__ w, const float* __restrict__ pool,
    const int* __restrict__ slots, const int* __restrict__ positions, InOutT* __restrict__ y,
    Shape sh, Commit cm)
{
  __shared__ int s_first;
  const int ch = blockIdx.x * kThreads + threadIdx.x;
  const int t0 = blockIdx.y * kTimeTile;
  const int t1 = min(t0 + kTimeTile, sh.T);
  const int b = blockIdx.z;
  if (threadIdx.x == 0) s_first = FindFirstLive(slots, b, sh.T);
  __syncthreads();
  if (ch >= sh.C) return;

  const int first = s_first;
  const size_t baseBT = static_cast<size_t>(b) * sh.T;
  if (first == sh.T || t1 <= first) {
    for (int t = t0; t < t1; ++t) StoreElem(y + (baseBT + t) * sh.C + ch, 0.f);
    return;
  }

  const int K = sh.K;
  const int Km1 = K - 1;
  float wk[kMaxK];
#pragma unroll
  for (int j = 0; j < kMaxK; ++j) {
    if (j < K) wk[j] = w[static_cast<size_t>(j) * sh.C + ch];
  }

  const int slot = cm.committed ? cm.rows[b * 3] : slots[baseBT + first];
  const bool reset = positions[baseBT + first] == 0;
  const int count = (cm.committed && !reset) ? cm.rows[b * 3 + 2] : 0;

  const int startT = max(t0, first);
  for (int t = t0; t < startT; ++t) StoreElem(y + (baseBT + t) * sh.C + ch, 0.f);

  float win[kMaxK];
  const int startLi = startT - first;
  for (int j = 0; j < Km1; ++j) {
    const int idx = startLi - Km1 + j;
    if (idx < 0) {
      win[j] = reset ? 0.f : LoadHist(pool, cm, slot, count, Km1, sh.C, ch, idx + Km1);
    } else {
      win[j] = LoadElem(x + (baseBT + first + idx) * sh.C + ch);
    }
  }

  for (int t = startT; t < t1; ++t) {
    const float cur = LoadElem(x + (baseBT + t) * sh.C + ch);
    float acc = 0.f;
    for (int j = 0; j < Km1; ++j) acc = fmaf(wk[j], win[j], acc);
    acc = fmaf(wk[Km1], cur, acc);
    if constexpr (SILU) acc = Silu(acc);
    StoreElem(y + (baseBT + t) * sh.C + ch, acc);
    for (int j = 0; j + 1 < Km1; ++j) win[j] = win[j + 1];
    if (Km1 > 0) win[Km1 - 1] = cur;
  }
}

// Specialized K=4 float4 kernel (4 channels/thread, ~28 regs, zero spills).
template <bool SILU>
__global__ void __launch_bounds__(kThreads) CausalConvVec4K4Kernel(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ pool,
    const int* __restrict__ slots, const int* __restrict__ positions, float* __restrict__ y,
    Shape sh, Commit cm)
{
  __shared__ int s_first;
  const int c4 = (blockIdx.x * kThreads + threadIdx.x) * 4;
  const int t0 = blockIdx.y * kTimeTile;
  const int t1 = min(t0 + kTimeTile, sh.T);
  const int b = blockIdx.z;
  if (threadIdx.x == 0) s_first = FindFirstLive(slots, b, sh.T);
  __syncthreads();
  if (c4 >= sh.C) return;

  const int first = s_first;
  const size_t baseBT = static_cast<size_t>(b) * sh.T;
  if (first == sh.T || t1 <= first) {
    for (int t = t0; t < t1; ++t) *reinterpret_cast<float4*>(y + (baseBT + t) * sh.C + c4) = make_float4(0.f, 0.f, 0.f, 0.f);
    return;
  }

  const float4 w0 = *reinterpret_cast<const float4*>(w + static_cast<size_t>(0) * sh.C + c4);
  const float4 w1 = *reinterpret_cast<const float4*>(w + static_cast<size_t>(1) * sh.C + c4);
  const float4 w2 = *reinterpret_cast<const float4*>(w + static_cast<size_t>(2) * sh.C + c4);
  const float4 w3 = *reinterpret_cast<const float4*>(w + static_cast<size_t>(3) * sh.C + c4);

  const int slot = cm.committed ? cm.rows[b * 3] : slots[baseBT + first];
  const bool reset = positions[baseBT + first] == 0;
  const int count = (cm.committed && !reset) ? cm.rows[b * 3 + 2] : 0;

  const int startT = max(t0, first);
  for (int t = t0; t < startT; ++t) *reinterpret_cast<float4*>(y + (baseBT + t) * sh.C + c4) = make_float4(0.f, 0.f, 0.f, 0.f);

  float4 win[3];
  const int startLi = startT - first;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int idx = startLi - 3 + j;
    if (idx < 0) {
      win[j] = reset ? make_float4(0.f, 0.f, 0.f, 0.f) : LoadHist4(pool, cm, slot, count, 3, sh.C, c4, idx + 3);
    } else {
      win[j] = *reinterpret_cast<const float4*>(x + (baseBT + first + idx) * sh.C + c4);
    }
  }

  for (int t = startT; t < t1; ++t) {
    const float4 cur = *reinterpret_cast<const float4*>(x + (baseBT + t) * sh.C + c4);
    float a0 = fmaf(w3.x, cur.x, fmaf(w2.x, win[2].x, fmaf(w1.x, win[1].x, w0.x * win[0].x)));
    float a1 = fmaf(w3.y, cur.y, fmaf(w2.y, win[2].y, fmaf(w1.y, win[1].y, w0.y * win[0].y)));
    float a2 = fmaf(w3.z, cur.z, fmaf(w2.z, win[2].z, fmaf(w1.z, win[1].z, w0.z * win[0].z)));
    float a3 = fmaf(w3.w, cur.w, fmaf(w2.w, win[2].w, fmaf(w1.w, win[1].w, w0.w * win[0].w)));
    if constexpr (SILU) {
      a0 = Silu(a0); a1 = Silu(a1); a2 = Silu(a2); a3 = Silu(a3);
    }
    *reinterpret_cast<float4*>(y + (baseBT + t) * sh.C + c4) = make_float4(a0, a1, a2, a3);
    win[0] = win[1];
    win[1] = win[2];
    win[2] = cur;
  }
}

__device__ __forceinline__ float4 UnpackBf16x4(uint2 u)
{
  const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
  const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
  const float2 fa = __bfloat1622float2(a);
  const float2 fb = __bfloat1622float2(b);
  return make_float4(fa.x, fa.y, fb.x, fb.y);
}

__device__ __forceinline__ uint2 PackBf16x4(float4 f)
{
  const __nv_bfloat162 a = __float22bfloat162_rn(make_float2(f.x, f.y));
  const __nv_bfloat162 b = __float22bfloat162_rn(make_float2(f.z, f.w));
  return make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}

// Specialized K=4 BF16 x/y kernel (4 channels/thread via uint2 = 8B aligned, F32 math + optional SiLU).
template <bool SILU>
__global__ void __launch_bounds__(kThreads) CausalConvBf16Vec4K4Kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ w, const float* __restrict__ pool,
    const int* __restrict__ slots, const int* __restrict__ positions, __nv_bfloat16* __restrict__ y,
    Shape sh, Commit cm)
{
  __shared__ int s_first;
  const int c4 = (blockIdx.x * kThreads + threadIdx.x) * 4;
  const int t0 = blockIdx.y * kTimeTile;
  const int t1 = min(t0 + kTimeTile, sh.T);
  const int b = blockIdx.z;
  if (threadIdx.x == 0) s_first = FindFirstLive(slots, b, sh.T);
  __syncthreads();
  if (c4 >= sh.C) return;

  const int first = s_first;
  const size_t baseBT = static_cast<size_t>(b) * sh.T;
  if (first == sh.T || t1 <= first) {
    for (int t = t0; t < t1; ++t) *reinterpret_cast<uint2*>(y + (baseBT + t) * sh.C + c4) = make_uint2(0u, 0u);
    return;
  }

  const float4 w0 = *reinterpret_cast<const float4*>(w + static_cast<size_t>(0) * sh.C + c4);
  const float4 w1 = *reinterpret_cast<const float4*>(w + static_cast<size_t>(1) * sh.C + c4);
  const float4 w2 = *reinterpret_cast<const float4*>(w + static_cast<size_t>(2) * sh.C + c4);
  const float4 w3 = *reinterpret_cast<const float4*>(w + static_cast<size_t>(3) * sh.C + c4);

  const int slot = cm.committed ? cm.rows[b * 3] : slots[baseBT + first];
  const bool reset = positions[baseBT + first] == 0;
  const int count = (cm.committed && !reset) ? cm.rows[b * 3 + 2] : 0;

  const int startT = max(t0, first);
  for (int t = t0; t < startT; ++t) *reinterpret_cast<uint2*>(y + (baseBT + t) * sh.C + c4) = make_uint2(0u, 0u);

  float4 win[3];
  const int startLi = startT - first;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int idx = startLi - 3 + j;
    if (idx < 0) {
      win[j] = reset ? make_float4(0.f, 0.f, 0.f, 0.f) : LoadHist4(pool, cm, slot, count, 3, sh.C, c4, idx + 3);
    } else {
      win[j] = UnpackBf16x4(*reinterpret_cast<const uint2*>(x + (baseBT + first + idx) * sh.C + c4));
    }
  }

  for (int t = startT; t < t1; ++t) {
    const float4 cur = UnpackBf16x4(*reinterpret_cast<const uint2*>(x + (baseBT + t) * sh.C + c4));
    float a0 = fmaf(w3.x, cur.x, fmaf(w2.x, win[2].x, fmaf(w1.x, win[1].x, w0.x * win[0].x)));
    float a1 = fmaf(w3.y, cur.y, fmaf(w2.y, win[2].y, fmaf(w1.y, win[1].y, w0.y * win[0].y)));
    float a2 = fmaf(w3.z, cur.z, fmaf(w2.z, win[2].z, fmaf(w1.z, win[1].z, w0.z * win[0].z)));
    float a3 = fmaf(w3.w, cur.w, fmaf(w2.w, win[2].w, fmaf(w1.w, win[1].w, w0.w * win[0].w)));
    if constexpr (SILU) {
      a0 = Silu(a0); a1 = Silu(a1); a2 = Silu(a2); a3 = Silu(a3);
    }
    *reinterpret_cast<uint2*>(y + (baseBT + t) * sh.C + c4) = PackBf16x4(make_float4(a0, a1, a2, a3));
    win[0] = win[1];
    win[1] = win[2];
    win[2] = cur;
  }
}

// Grid (ceil(C / 256), B), 256 threads: updates pool[slot] in place after CausalConvKernel reads it.
template <typename InT>
__global__ void __launch_bounds__(kThreads) CausalConvUpdatePoolKernel(
    const InT* __restrict__ x, float* __restrict__ pool,
    const int* __restrict__ slots, const int* __restrict__ positions,
    Shape sh, Commit cm)
{
  __shared__ int s_first;
  const int ch = blockIdx.x * kThreads + threadIdx.x;
  const int b = blockIdx.y;
  if (threadIdx.x == 0) s_first = FindFirstLive(slots, b, sh.T);
  __syncthreads();
  if (ch >= sh.C) return;

  const int first = s_first;
  const int Km1 = sh.K - 1;
  if (first == sh.T || Km1 <= 0) return;

  const size_t baseBT = static_cast<size_t>(b) * sh.T;
  const int nLive = sh.T - first;
  const int slot = cm.committed ? cm.rows[b * 3] : slots[baseBT + first];
  const bool reset = positions[baseBT + first] == 0;
  const int count = (cm.committed && !reset) ? cm.rows[b * 3 + 2] : 0;

  if (cm.writeRecords) {
    // RECORDS mode: copy starting history to pool[target] and live inputs (moved to front)
    // to records[target, 0..T-1], zero-padded for li >= nLive.
    const int target = cm.rows[b * 3 + 1];
    float initH[kMaxK];
    for (int j = 0; j < Km1; ++j) {
      initH[j] = reset ? 0.f : LoadHist(pool, cm, slot, count, Km1, sh.C, ch, j);
    }
    for (int j = 0; j < Km1; ++j) {
      pool[(static_cast<size_t>(target) * Km1 + j) * sh.C + ch] = initH[j];
    }
    float* recDst = cm.records + static_cast<size_t>(target) * cm.R * sh.C + ch;
    for (int li = 0; li < sh.T; ++li) {
      recDst[static_cast<size_t>(li) * sh.C] = li < nLive ? LoadElem(x + (baseBT + first + li) * sh.C + ch) : 0.f;
    }
    return;
  }

  float nextH[kMaxK];
  for (int j = 0; j < Km1; ++j) {
    const int idx = nLive - Km1 + j;
    if (idx < 0) {
      nextH[j] = reset ? 0.f : LoadHist(pool, cm, slot, count, Km1, sh.C, ch, idx + Km1);
    } else {
      nextH[j] = LoadElem(x + (baseBT + first + idx) * sh.C + ch);
    }
  }
  for (int j = 0; j < Km1; ++j) {
    pool[(static_cast<size_t>(slot) * Km1 + j) * sh.C + ch] = nextH[j];
  }
}

inline cudaError_t Launch(
    const void* x, const float* w, float* pool, const int* slots, const int* positions, void* y,
    bool xBf16, bool silu, const Shape& sh, cudaStream_t stream, Commit cm = {})
{
  if (sh.K < 1 || sh.K > kMaxK) return cudaErrorInvalidValue;
  const int cBlocks = (sh.C + kThreads - 1) / kThreads;
  const int tBlocks = (sh.T + kTimeTile - 1) / kTimeTile;
  const int c4Blocks = (sh.C / 4 + kThreads - 1) / kThreads;
  if (xBf16) {
    const auto* xb = static_cast<const __nv_bfloat16*>(x);
    auto* yb = static_cast<__nv_bfloat16*>(y);
    if (sh.K == 4 && (sh.C & 3) == 0) {
      if (silu) CausalConvBf16Vec4K4Kernel<true><<<dim3(c4Blocks, tBlocks, sh.B), kThreads, 0, stream>>>(xb, w, pool, slots, positions, yb, sh, cm);
      else CausalConvBf16Vec4K4Kernel<false><<<dim3(c4Blocks, tBlocks, sh.B), kThreads, 0, stream>>>(xb, w, pool, slots, positions, yb, sh, cm);
    } else {
      if (silu) CausalConvKernel<__nv_bfloat16, true><<<dim3(cBlocks, tBlocks, sh.B), kThreads, 0, stream>>>(xb, w, pool, slots, positions, yb, sh, cm);
      else CausalConvKernel<__nv_bfloat16, false><<<dim3(cBlocks, tBlocks, sh.B), kThreads, 0, stream>>>(xb, w, pool, slots, positions, yb, sh, cm);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    CausalConvUpdatePoolKernel<__nv_bfloat16><<<dim3(cBlocks, sh.B), kThreads, 0, stream>>>(xb, pool, slots, positions, sh, cm);
  } else {
    const auto* xf = static_cast<const float*>(x);
    auto* yf = static_cast<float*>(y);
    if (sh.K == 4 && (sh.C & 3) == 0) {
      if (silu) CausalConvVec4K4Kernel<true><<<dim3(c4Blocks, tBlocks, sh.B), kThreads, 0, stream>>>(xf, w, pool, slots, positions, yf, sh, cm);
      else CausalConvVec4K4Kernel<false><<<dim3(c4Blocks, tBlocks, sh.B), kThreads, 0, stream>>>(xf, w, pool, slots, positions, yf, sh, cm);
    } else {
      if (silu) CausalConvKernel<float, true><<<dim3(cBlocks, tBlocks, sh.B), kThreads, 0, stream>>>(xf, w, pool, slots, positions, yf, sh, cm);
      else CausalConvKernel<float, false><<<dim3(cBlocks, tBlocks, sh.B), kThreads, 0, stream>>>(xf, w, pool, slots, positions, yf, sh, cm);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return e;
    CausalConvUpdatePoolKernel<float><<<dim3(cBlocks, sh.B), kThreads, 0, stream>>>(xf, pool, slots, positions, sh, cm);
  }
  return cudaGetLastError();
}

}  // namespace cconv
