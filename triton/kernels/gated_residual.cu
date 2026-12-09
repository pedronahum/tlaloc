// Fused gated-residual stream kernels for Qwen4-Exp (GatedResidualConfig):
//   - tlaloc_hc_prep: optional residual inject + per-stream RMSNorm + row absmax
//     FP8 e4m3fn quantization + inject-weight projection [N*D, N].
//   - tlaloc_hc_mix:  fused FP8 scale epilogue + sigmoid(up) * sn -> mean over N streams.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "kernel_setup.cuh"

namespace hc {

struct Shape {
  int R, N, D;
  float eps = 1e-6f;
};

constexpr int kThreads = 256;
constexpr int kMaxStreams = 16;

template <typename T>
__device__ __forceinline__ float LoadF(const T* p);
template <>
__device__ __forceinline__ float LoadF<float>(const float* p) { return *p; }
template <>
__device__ __forceinline__ float LoadF<__nv_bfloat16>(const __nv_bfloat16* p) { return __bfloat162float(*p); }

__device__ __forceinline__ void UnpackBf16x8(uint4 u, float out[8])
{
  const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(b2[i]);
    out[2 * i] = f.x;
    out[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ uint4 PackBf16x8(const float in[8])
{
  uint4 u;
  __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    b2[i] = __float22bfloat162_rn(make_float2(in[2 * i], in[2 * i + 1]));
  }
  return u;
}

__device__ __forceinline__ uint2 PackFp8x8(const float in[8], float invScale)
{
  uint8_t bytes[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const __nv_fp8_e4m3 q(in[i] * invScale);
    bytes[i] = *reinterpret_cast<const uint8_t*>(&q);
  }
  uint2 out;
  out.x = static_cast<uint32_t>(bytes[0]) | (static_cast<uint32_t>(bytes[1]) << 8) |
          (static_cast<uint32_t>(bytes[2]) << 16) | (static_cast<uint32_t>(bytes[3]) << 24);
  out.y = static_cast<uint32_t>(bytes[4]) | (static_cast<uint32_t>(bytes[5]) << 8) |
          (static_cast<uint32_t>(bytes[6]) << 16) | (static_cast<uint32_t>(bytes[7]) << 24);
  return out;
}

__device__ __forceinline__ float WarpReduceSum(float v)
{
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float WarpReduceMax(float v)
{
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// Fast path for N == 4 and compile-time D_CONST (e.g., 2048 -> VECS = 4, 32 regs/thread, STACK=0).
// Keeps all stream elements per thread in registers so `streams` is read ONCE and `sn` is never materialized.
// When SCALE_PREV is true, `prevOut` is an unscaled BF16/F32 FP8-GEMM output scaled on the fly by
// prevScaleA[r] * prevScaleB[d].
// When OUT_BF16 is true, writes BF16 sn directly to flatBf16 (skipping row-absmax FP8 quantization).
template <bool FUSE_INJECT, bool SCALE_PREV, typename GainT, typename InjT, typename PrevT, int D_CONST, bool OUT_BF16 = false>
__global__ void __launch_bounds__(kThreads) HcPrepFastN4Kernel(
    const __nv_bfloat16* __restrict__ streams,
    const GainT* __restrict__ normGain,
    const InjT* __restrict__ injectW,
    const PrevT* __restrict__ prevOut,
    const float* __restrict__ prevWts,
    const float* __restrict__ prevScaleA,
    const float* __restrict__ prevScaleB,
    __nv_bfloat16* __restrict__ streamsOut,
    void* __restrict__ flatOut,
    float* __restrict__ aScale,
    float* __restrict__ invRmsOut,
    float* __restrict__ nextWtsOut,
    Shape sh)
{
  constexpr int kVecs = D_CONST / 512;  // 64 threads/stream * 8 elems/vec = 512 elems/iter
  static_assert(D_CONST % 512 == 0 && kVecs >= 1 && kVecs <= 4, "D_CONST must be 512, 1024, 1536, or 2048");
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int s = tid >> 6;         // stream 0..3 (64 threads = 2 warps per stream)
  const int ltid = tid & 63;      // 0..63 within stream

  extern __shared__ float smem[];
  float* s_warpRed = smem;
  float* s_warpDot = smem + 8;
  float* s_prevWts = smem + 40;
  float* s_invRms = smem + 44;
  float* s_prevOut = smem + 48;

  if constexpr (FUSE_INJECT) {
    if (tid < 4) s_prevWts[tid] = prevWts[static_cast<size_t>(r) * 4 + tid];
    const PrevT* pRow = prevOut + static_cast<size_t>(r) * D_CONST;
    const float pSa = SCALE_PREV ? prevScaleA[r] : 1.0f;
#pragma unroll
    for (int d = tid; d < D_CONST; d += kThreads) {
      float pv = LoadF(pRow + d);
      if constexpr (SCALE_PREV) pv *= pSa * prevScaleB[d];
      s_prevOut[d] = pv;
    }
    __syncthreads();
  }

  const size_t rowBase = static_cast<size_t>(r) * 4 * D_CONST;
  const __nv_bfloat16* sIn = streams + rowBase + static_cast<size_t>(s) * D_CONST;
  __nv_bfloat16* sOut = FUSE_INJECT ? (streamsOut + rowBase + static_cast<size_t>(s) * D_CONST) : nullptr;
  const float pw = FUSE_INJECT ? s_prevWts[s] : 0.f;

  // Store stream elements as BF16 uint4 (only 4 uint4 = 16 regs instead of 32 float regs!) -> STACK:0!
  uint4 sPacked[kVecs];
  float sumSq = 0.f;
#pragma unroll
  for (int v = 0; v < kVecs; ++v) {
    const int d0 = (ltid + v * 64) << 3;
    uint4 packed = *reinterpret_cast<const uint4*>(sIn + d0);
    float vals[8];
    UnpackBf16x8(packed, vals);
    if constexpr (FUSE_INJECT) {
#pragma unroll
      for (int j = 0; j < 8; ++j) vals[j] = fmaf(pw, s_prevOut[d0 + j], vals[j]);
      packed = PackBf16x8(vals);
      *reinterpret_cast<uint4*>(sOut + d0) = packed;
      UnpackBf16x8(packed, vals);
    }
    sPacked[v] = packed;
#pragma unroll
    for (int j = 0; j < 8; ++j) sumSq = fmaf(vals[j], vals[j], sumSq);
  }

  sumSq = WarpReduceSum(sumSq);
  if (lane == 0) s_warpRed[warp] = sumSq;
  __syncthreads();
  if (tid < 4) {
    const float tot = s_warpRed[tid * 2] + s_warpRed[tid * 2 + 1];
    const float ir = rsqrtf(tot / static_cast<float>(D_CONST) + sh.eps);
    s_invRms[tid] = ir;
    invRmsOut[static_cast<size_t>(r) * 4 + tid] = ir;
  }
  __syncthreads();

  const float invRms = s_invRms[s];
  const GainT* gStream = normGain + static_cast<size_t>(s) * D_CONST;
  const InjT* injStream = injectW + static_cast<size_t>(s) * D_CONST * 4;
  __nv_bfloat16* bfOut = OUT_BF16 ? (static_cast<__nv_bfloat16*>(flatOut) + rowBase + static_cast<size_t>(s) * D_CONST) : nullptr;

  float reg[kVecs][8];
  float localMax = 0.f;
  float dot0 = 0.f, dot1 = 0.f, dot2 = 0.f, dot3 = 0.f;
#pragma unroll
  for (int v = 0; v < kVecs; ++v) {
    const int d0 = (ltid + v * 64) << 3;
    float sVals[8];
    UnpackBf16x8(sPacked[v], sVals);
    float gVals[8];
    if constexpr (sizeof(GainT) == 2) {
      UnpackBf16x8(*reinterpret_cast<const uint4*>(gStream + d0), gVals);
    } else {
      const float4 g0 = *reinterpret_cast<const float4*>(gStream + d0);
      const float4 g1 = *reinterpret_cast<const float4*>(gStream + d0 + 4);
      gVals[0] = g0.x; gVals[1] = g0.y; gVals[2] = g0.z; gVals[3] = g0.w;
      gVals[4] = g1.x; gVals[5] = g1.y; gVals[6] = g1.z; gVals[7] = g1.w;
    }
    float snVec[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float sn = sVals[j] * invRms * (1.0f + gVals[j]);
      if constexpr (OUT_BF16) {
        snVec[j] = sn;
      } else {
        reg[v][j] = sn;
        localMax = fmaxf(localMax, fabsf(sn));
      }
      const InjT* iw = injStream + static_cast<size_t>(d0 + j) * 4;
      if constexpr (sizeof(InjT) == 2) {
        const uint2 raw = *reinterpret_cast<const uint2*>(iw);
        const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        dot0 = fmaf(sn, f01.x, dot0);
        dot1 = fmaf(sn, f01.y, dot1);
        dot2 = fmaf(sn, f23.x, dot2);
        dot3 = fmaf(sn, f23.y, dot3);
      } else {
        const float4 f = *reinterpret_cast<const float4*>(iw);
        dot0 = fmaf(sn, f.x, dot0);
        dot1 = fmaf(sn, f.y, dot1);
        dot2 = fmaf(sn, f.z, dot2);
        dot3 = fmaf(sn, f.w, dot3);
      }
    }
    if constexpr (OUT_BF16) {
      *reinterpret_cast<uint4*>(bfOut + d0) = PackBf16x8(snVec);
    }
  }

  if constexpr (!OUT_BF16) localMax = WarpReduceMax(localMax);
  dot0 = WarpReduceSum(dot0);
  dot1 = WarpReduceSum(dot1);
  dot2 = WarpReduceSum(dot2);
  dot3 = WarpReduceSum(dot3);
  if (lane == 0) {
    if constexpr (!OUT_BF16) s_warpRed[warp] = localMax;
    s_warpDot[warp * 4 + 0] = dot0;
    s_warpDot[warp * 4 + 1] = dot1;
    s_warpDot[warp * 4 + 2] = dot2;
    s_warpDot[warp * 4 + 3] = dot3;
  }
  __syncthreads();

  if constexpr (!OUT_BF16) {
    if (tid == 0) {
      float rowMax = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) rowMax = fmaxf(rowMax, s_warpRed[w]);
      const float safeMax = fmaxf(rowMax, 1e-12f);
      aScale[r] = safeMax / 447.5f;
      s_warpRed[0] = 447.5f / safeMax;  // broadcast invScale
    }
  }
  if (tid < 4) {
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_warpDot[w * 4 + tid];
    nextWtsOut[static_cast<size_t>(r) * 4 + tid] = 2.0f / (1.0f + __expf(-tot * 0.25f));
  }
  if constexpr (!OUT_BF16) {
    __syncthreads();
    const float invScale = s_warpRed[0];
    uint8_t* fp8Out = static_cast<uint8_t*>(flatOut) + rowBase + static_cast<size_t>(s) * D_CONST;
#pragma unroll
    for (int v = 0; v < kVecs; ++v) {
      const int d0 = (ltid + v * 64) << 3;
      *reinterpret_cast<uint2*>(fp8Out + d0) = PackFp8x8(reg[v], invScale);
    }
  }
}

// Generic fallback for any N <= 16 and arbitrary D.
template <bool FUSE_INJECT, bool SCALE_PREV, typename GainT, typename InjT, typename PrevT, bool OUT_BF16 = false>
__global__ void __launch_bounds__(kThreads) HcPrepGenericKernel(
    const __nv_bfloat16* __restrict__ streams,
    const GainT* __restrict__ normGain,
    const InjT* __restrict__ injectW,
    const PrevT* __restrict__ prevOut,
    const float* __restrict__ prevWts,
    const float* __restrict__ prevScaleA,
    const float* __restrict__ prevScaleB,
    __nv_bfloat16* __restrict__ streamsOut,
    void* __restrict__ flatOut,
    float* __restrict__ aScale,
    float* __restrict__ invRmsOut,
    float* __restrict__ nextWtsOut,
    Shape sh)
{
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int N = sh.N, D = sh.D, ND = N * D;

  __shared__ float s_red[8];
  __shared__ float s_invRms[kMaxStreams];
  __shared__ float s_dot[kMaxStreams];
  __shared__ float s_invScale;

  const size_t rowBase = static_cast<size_t>(r) * ND;
  const __nv_bfloat16* sRow = streams + rowBase;
  __nv_bfloat16* sOutRow = FUSE_INJECT ? (streamsOut + rowBase) : nullptr;
  const PrevT* pRow = FUSE_INJECT ? (prevOut + static_cast<size_t>(r) * D) : nullptr;
  const float pSa = (FUSE_INJECT && SCALE_PREV) ? prevScaleA[r] : 1.0f;

  // Step 1: optional inject + per-stream RMS.
  for (int s = 0; s < N; ++s) {
    const float pw = FUSE_INJECT ? prevWts[static_cast<size_t>(r) * N + s] : 0.f;
    float sumSq = 0.f;
    for (int d = tid; d < D; d += kThreads) {
      float v = __bfloat162float(sRow[s * D + d]);
      if constexpr (FUSE_INJECT) {
        float pv = LoadF(pRow + d);
        if constexpr (SCALE_PREV) pv *= pSa * prevScaleB[d];
        v = fmaf(pw, pv, v);
        const __nv_bfloat16 bv = __float2bfloat16_rn(v);
        sOutRow[s * D + d] = bv;
        v = __bfloat162float(bv);
      }
      sumSq = fmaf(v, v, sumSq);
    }
    sumSq = WarpReduceSum(sumSq);
    if (lane == 0) s_red[warp] = sumSq;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.f;
      for (int w = 0; w < 8; ++w) tot += s_red[w];
      const float ir = rsqrtf(tot / static_cast<float>(D) + sh.eps);
      s_invRms[s] = ir;
      invRmsOut[static_cast<size_t>(r) * N + s] = ir;
    }
    __syncthreads();
  }

  const __nv_bfloat16* src = FUSE_INJECT ? sOutRow : sRow;

  // Step 2: row absmax (if FP8) or BF16 store + injectW dot product.
  float localMax = 0.f;
  float localDot[kMaxStreams];
  for (int j = 0; j < N; ++j) localDot[j] = 0.f;
  __nv_bfloat16* bfOut = OUT_BF16 ? (static_cast<__nv_bfloat16*>(flatOut) + rowBase) : nullptr;
  for (int c = tid; c < ND; c += kThreads) {
    const int s = c / D;
    const float sn = __bfloat162float(src[c]) * s_invRms[s] * (1.0f + LoadF(normGain + c));
    if constexpr (OUT_BF16) {
      bfOut[c] = __float2bfloat16_rn(sn);
    } else {
      localMax = fmaxf(localMax, fabsf(sn));
    }
    const InjT* iw = injectW + static_cast<size_t>(c) * N;
    for (int j = 0; j < N; ++j) localDot[j] = fmaf(sn, LoadF(iw + j), localDot[j]);
  }
  if constexpr (!OUT_BF16) {
    localMax = WarpReduceMax(localMax);
    if (lane == 0) s_red[warp] = localMax;
    __syncthreads();
    if (tid == 0) {
      float rowMax = 0.f;
      for (int w = 0; w < 8; ++w) rowMax = fmaxf(rowMax, s_red[w]);
      const float safeMax = fmaxf(rowMax, 1e-12f);
      aScale[r] = safeMax / 447.5f;
      s_invScale = 447.5f / safeMax;
    }
  }
  for (int j = 0; j < N; ++j) {
    float dj = WarpReduceSum(localDot[j]);
    if (lane == 0) s_red[warp] = dj;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.f;
      for (int w = 0; w < 8; ++w) tot += s_red[w];
      s_dot[j] = tot;
      nextWtsOut[static_cast<size_t>(r) * N + j] = 2.0f / (1.0f + __expf(-tot / static_cast<float>(N)));
    }
    __syncthreads();
  }

  // Step 3: quantize sn to FP8 (when !OUT_BF16).
  if constexpr (!OUT_BF16) {
    const float invScale = s_invScale;
    uint8_t* fp8Out = static_cast<uint8_t*>(flatOut) + rowBase;
    for (int c = tid; c < ND; c += kThreads) {
      const int s = c / D;
      const float sn = __bfloat162float(src[c]) * s_invRms[s] * (1.0f + LoadF(normGain + c));
      const __nv_fp8_e4m3 q(sn * invScale);
      fp8Out[c] = *reinterpret_cast<const uint8_t*>(&q);
    }
  }
}

// Vectorized HcMix kernel (D % 8 == 0, N <= 16): grid (ceil(D/8/256), R), 256 threads/block.
// When EMIT_FP8 is true (requires D <= 2048 so 1 block covers the entire row), also emits
// row-quantized (xFp8, xScale) directly from registers with zero extra memory reads.
template <typename GainT, typename UpT, bool EMIT_FP8 = false, bool UNSCALED = false>
__global__ void __launch_bounds__(kThreads) HcMixVec8Kernel(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ invRms,
    const GainT* __restrict__ normGain,
    const UpT* __restrict__ rawUp,
    const float* __restrict__ upScaleA,
    const float* __restrict__ upScaleB,
    float* __restrict__ xOut,
    uint8_t* __restrict__ xFp8Out,
    float* __restrict__ xScaleOut,
    Shape sh)
{
  const int r = blockIdx.y;
  const int tid = threadIdx.x;
  const int d0 = (blockIdx.x * kThreads + tid) * 8;
  const int N = sh.N, D = sh.D;
  __shared__ float s_invRms[kMaxStreams];
  __shared__ float s_scaleA;
  __shared__ float s_red[8];
  if (tid < N) s_invRms[tid] = invRms[static_cast<size_t>(r) * N + tid];
  if constexpr (!UNSCALED) {
    if (tid == 0) s_scaleA = upScaleA[r];
  }
  __syncthreads();
  const bool inBounds = d0 < D;

  float xVals[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (inBounds) {
    const float scaleA = UNSCALED ? 1.0f : s_scaleA;
    const size_t rowBase = static_cast<size_t>(r) * N * D;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int s = 0; s < N; ++s) {
      const size_t flatOff = static_cast<size_t>(s) * D + d0;
      const float ir = s_invRms[s];
      float sv[8], uv[8], gv[8];
      UnpackBf16x8(*reinterpret_cast<const uint4*>(streams + rowBase + flatOff), sv);
      if constexpr (sizeof(UpT) == 2) {
        UnpackBf16x8(*reinterpret_cast<const uint4*>(rawUp + rowBase + flatOff), uv);
      } else {
        const float4 u0 = *reinterpret_cast<const float4*>(rawUp + rowBase + flatOff);
        const float4 u1 = *reinterpret_cast<const float4*>(rawUp + rowBase + flatOff + 4);
        uv[0] = u0.x; uv[1] = u0.y; uv[2] = u0.z; uv[3] = u0.w;
        uv[4] = u1.x; uv[5] = u1.y; uv[6] = u1.z; uv[7] = u1.w;
      }
      if constexpr (sizeof(GainT) == 2) {
        UnpackBf16x8(*reinterpret_cast<const uint4*>(normGain + flatOff), gv);
      } else {
        const float4 g0 = *reinterpret_cast<const float4*>(normGain + flatOff);
        const float4 g1 = *reinterpret_cast<const float4*>(normGain + flatOff + 4);
        gv[0] = g0.x; gv[1] = g0.y; gv[2] = g0.z; gv[3] = g0.w;
        gv[4] = g1.x; gv[5] = g1.y; gv[6] = g1.z; gv[7] = g1.w;
      }
      float sb[8];
      if constexpr (!UNSCALED) {
        const float4 sb0 = *reinterpret_cast<const float4*>(upScaleB + flatOff);
        const float4 sb1 = *reinterpret_cast<const float4*>(upScaleB + flatOff + 4);
        sb[0] = sb0.x; sb[1] = sb0.y; sb[2] = sb0.z; sb[3] = sb0.w;
        sb[4] = sb1.x; sb[5] = sb1.y; sb[6] = sb1.z; sb[7] = sb1.w;
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float u = UNSCALED ? uv[j] : (uv[j] * scaleA * sb[j]);
        const float g = 1.0f / (1.0f + __expf(-u));
        const float sn = sv[j] * ir * (1.0f + gv[j]);
        acc[j] = fmaf(g, sn, acc[j]);
      }
    }

    const float invN = 1.0f / static_cast<float>(N);
#pragma unroll
    for (int j = 0; j < 8; ++j) xVals[j] = acc[j] * invN;
    float* outPtr = xOut + static_cast<size_t>(r) * D + d0;
    *reinterpret_cast<float4*>(outPtr) = make_float4(xVals[0], xVals[1], xVals[2], xVals[3]);
    *reinterpret_cast<float4*>(outPtr + 4) = make_float4(xVals[4], xVals[5], xVals[6], xVals[7]);
  }

  if constexpr (EMIT_FP8) {
    float localMax = 0.f;
    if (inBounds) {
#pragma unroll
      for (int j = 0; j < 8; ++j) localMax = fmaxf(localMax, fabsf(xVals[j]));
    }
    localMax = WarpReduceMax(localMax);
    const int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) s_red[warp] = localMax;
    __syncthreads();
    if (tid == 0) {
      float rm = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) rm = fmaxf(rm, s_red[w]);
      const float safeMax = fmaxf(rm, 1e-12f);
      xScaleOut[r] = safeMax / 447.5f;
      s_red[0] = 447.5f / safeMax;
    }
    __syncthreads();
    if (inBounds) {
      *reinterpret_cast<uint2*>(xFp8Out + static_cast<size_t>(r) * D + d0) = PackFp8x8(xVals, s_red[0]);
    }
  }
}

// Generic HcMix fallback for unaligned D (or arbitrary D with EMIT_FP8):
// when EMIT_FP8 is true, launches 1 block per row (grid = R) and does a 2-pass quantize.
template <typename GainT, typename UpT, bool EMIT_FP8 = false, bool UNSCALED = false>
__global__ void __launch_bounds__(kThreads) HcMixGenericKernel(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ invRms,
    const GainT* __restrict__ normGain,
    const UpT* __restrict__ rawUp,
    const float* __restrict__ upScaleA,
    const float* __restrict__ upScaleB,
    float* __restrict__ xOut,
    uint8_t* __restrict__ xFp8Out,
    float* __restrict__ xScaleOut,
    Shape sh)
{
  const int N = sh.N, D = sh.D;
  if constexpr (!EMIT_FP8) {
    const int r = blockIdx.y;
    const int d = blockIdx.x * kThreads + threadIdx.x;
    if (d >= D) return;
    const float scaleA = UNSCALED ? 1.0f : upScaleA[r];
    const size_t rowBase = static_cast<size_t>(r) * N * D;
    float acc = 0.f;
    for (int s = 0; s < N; ++s) {
      const size_t flatOff = static_cast<size_t>(s) * D + d;
      const float u = UNSCALED ? LoadF(rawUp + rowBase + flatOff) : (LoadF(rawUp + rowBase + flatOff) * scaleA * upScaleB[flatOff]);
      const float g = 1.0f / (1.0f + __expf(-u));
      const float sn = __bfloat162float(streams[rowBase + flatOff]) * invRms[static_cast<size_t>(r) * N + s] * (1.0f + LoadF(normGain + flatOff));
      acc = fmaf(g, sn, acc);
    }
    xOut[static_cast<size_t>(r) * D + d] = acc / static_cast<float>(N);
  } else {
    __shared__ float s_red[8];
    const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float scaleA = UNSCALED ? 1.0f : upScaleA[r];
    const size_t rowBase = static_cast<size_t>(r) * N * D;
    float* outRow = xOut + static_cast<size_t>(r) * D;
    float localMax = 0.f;
    for (int d = tid; d < D; d += kThreads) {
      float acc = 0.f;
      for (int s = 0; s < N; ++s) {
        const size_t flatOff = static_cast<size_t>(s) * D + d;
        const float u = UNSCALED ? LoadF(rawUp + rowBase + flatOff) : (LoadF(rawUp + rowBase + flatOff) * scaleA * upScaleB[flatOff]);
        const float g = 1.0f / (1.0f + __expf(-u));
        const float sn = __bfloat162float(streams[rowBase + flatOff]) * invRms[static_cast<size_t>(r) * N + s] * (1.0f + LoadF(normGain + flatOff));
        acc = fmaf(g, sn, acc);
      }
      const float xv = acc / static_cast<float>(N);
      outRow[d] = xv;
      localMax = fmaxf(localMax, fabsf(xv));
    }
    localMax = WarpReduceMax(localMax);
    if (lane == 0) s_red[warp] = localMax;
    __syncthreads();
    if (tid == 0) {
      float rm = 0.f;
      for (int w = 0; w < 8; ++w) rm = fmaxf(rm, s_red[w]);
      const float safeMax = fmaxf(rm, 1e-12f);
      xScaleOut[r] = safeMax / 447.5f;
      s_red[0] = 447.5f / safeMax;
    }
    __syncthreads();
    const float invScale = s_red[0];
    uint8_t* fp8Row = xFp8Out + static_cast<size_t>(r) * D;
    for (int d = tid; d < D; d += kThreads) {
      const __nv_fp8_e4m3 q(outRow[d] * invScale);
      fp8Row[d] = *reinterpret_cast<const uint8_t*>(&q);
    }
  }
}

template <bool FUSE_INJECT, bool SCALE_PREV, typename GainT, typename InjT, typename PrevT, bool OUT_BF16 = false>
inline cudaError_t LaunchPrepImpl(
    const __nv_bfloat16* streams, const GainT* normGain, const InjT* injectW,
    const PrevT* prevOut, const float* prevWts, const float* prevScaleA, const float* prevScaleB,
    __nv_bfloat16* streamsOut, void* flatOut, float* aScale, float* invRmsOut, float* nextWtsOut,
    const Shape& sh, cudaStream_t stream)
{
  if (sh.N == 4 && sh.D == 2048) {
    const size_t smemBytes = (48 + (FUSE_INJECT ? 2048 : 0)) * sizeof(float);
    HcPrepFastN4Kernel<FUSE_INJECT, SCALE_PREV, GainT, InjT, PrevT, 2048, OUT_BF16><<<sh.R, kThreads, smemBytes, stream>>>(
        streams, normGain, injectW, prevOut, prevWts, prevScaleA, prevScaleB,
        streamsOut, flatOut, aScale, invRmsOut, nextWtsOut, sh);
  } else {
    HcPrepGenericKernel<FUSE_INJECT, SCALE_PREV, GainT, InjT, PrevT, OUT_BF16><<<sh.R, kThreads, 0, stream>>>(
        streams, normGain, injectW, prevOut, prevWts, prevScaleA, prevScaleB,
        streamsOut, flatOut, aScale, invRmsOut, nextWtsOut, sh);
  }
  return cudaGetLastError();
}

template <bool OUT_BF16 = false>
inline cudaError_t LaunchPrepMode(
    const __nv_bfloat16* streams, const void* normGain, bool gainBf16,
    const void* injectW, bool injBf16,
    const void* prevOut, bool prevBf16, const float* prevWts, bool fuseInject,
    const float* prevScaleA, const float* prevScaleB,
    __nv_bfloat16* streamsOut, void* flatOut, float* aScale, float* invRmsOut, float* nextWtsOut,
    const Shape& sh, cudaStream_t stream)
{
  if (sh.N < 1 || sh.N > kMaxStreams || sh.R < 1 || sh.D < 1) return cudaErrorInvalidValue;
  const bool scalePrev = fuseInject && prevScaleA != nullptr && prevScaleB != nullptr;
  auto dispatchPrev = [&](auto gainTag, auto injTag) -> cudaError_t {
    using GT = decltype(gainTag);
    using IT = decltype(injTag);
    if (!fuseInject) {
      return LaunchPrepImpl<false, false, GT, IT, float, OUT_BF16>(
          streams, static_cast<const GT*>(normGain), static_cast<const IT*>(injectW),
          nullptr, nullptr, nullptr, nullptr, nullptr, flatOut, aScale, invRmsOut, nextWtsOut, sh, stream);
    }
    if (scalePrev) {
      if (prevBf16) {
        return LaunchPrepImpl<true, true, GT, IT, __nv_bfloat16, OUT_BF16>(
            streams, static_cast<const GT*>(normGain), static_cast<const IT*>(injectW),
            static_cast<const __nv_bfloat16*>(prevOut), prevWts, prevScaleA, prevScaleB,
            streamsOut, flatOut, aScale, invRmsOut, nextWtsOut, sh, stream);
      }
      return LaunchPrepImpl<true, true, GT, IT, float, OUT_BF16>(
          streams, static_cast<const GT*>(normGain), static_cast<const IT*>(injectW),
          static_cast<const float*>(prevOut), prevWts, prevScaleA, prevScaleB,
          streamsOut, flatOut, aScale, invRmsOut, nextWtsOut, sh, stream);
    }
    if (prevBf16) {
      return LaunchPrepImpl<true, false, GT, IT, __nv_bfloat16, OUT_BF16>(
          streams, static_cast<const GT*>(normGain), static_cast<const IT*>(injectW),
          static_cast<const __nv_bfloat16*>(prevOut), prevWts, nullptr, nullptr,
          streamsOut, flatOut, aScale, invRmsOut, nextWtsOut, sh, stream);
    }
    return LaunchPrepImpl<true, false, GT, IT, float, OUT_BF16>(
        streams, static_cast<const GT*>(normGain), static_cast<const IT*>(injectW),
        static_cast<const float*>(prevOut), prevWts, nullptr, nullptr,
        streamsOut, flatOut, aScale, invRmsOut, nextWtsOut, sh, stream);
  };
  if (gainBf16 && injBf16) return dispatchPrev(__nv_bfloat16{}, __nv_bfloat16{});
  if (gainBf16 && !injBf16) return dispatchPrev(__nv_bfloat16{}, float{});
  if (!gainBf16 && injBf16) return dispatchPrev(float{}, __nv_bfloat16{});
  return dispatchPrev(float{}, float{});
}

inline cudaError_t LaunchPrep(
    const __nv_bfloat16* streams, const void* normGain, bool gainBf16,
    const void* injectW, bool injBf16,
    const void* prevOut, bool prevBf16, const float* prevWts, bool fuseInject,
    const float* prevScaleA, const float* prevScaleB,
    __nv_bfloat16* streamsOut, uint8_t* flatFp8, float* aScale, float* invRmsOut, float* nextWtsOut,
    const Shape& sh, cudaStream_t stream)
{
  return LaunchPrepMode<false>(
      streams, normGain, gainBf16, injectW, injBf16, prevOut, prevBf16, prevWts, fuseInject,
      prevScaleA, prevScaleB, streamsOut, flatFp8, aScale, invRmsOut, nextWtsOut, sh, stream);
}

inline cudaError_t LaunchPrepBf16(
    const __nv_bfloat16* streams, const void* normGain, bool gainBf16,
    const void* injectW, bool injBf16,
    const void* prevOut, bool prevBf16, const float* prevWts, bool fuseInject,
    const float* prevScaleA, const float* prevScaleB,
    __nv_bfloat16* streamsOut, __nv_bfloat16* flatBf16, float* invRmsOut, float* nextWtsOut,
    const Shape& sh, cudaStream_t stream)
{
  return LaunchPrepMode<true>(
      streams, normGain, gainBf16, injectW, injBf16, prevOut, prevBf16, prevWts, fuseInject,
      prevScaleA, prevScaleB, streamsOut, flatBf16, nullptr, invRmsOut, nextWtsOut, sh, stream);
}

template <typename GainT, typename UpT, bool UNSCALED = false>
inline cudaError_t LaunchMixImpl(
    const __nv_bfloat16* streams, const float* invRms, const GainT* normGain,
    const UpT* rawUp, const float* upScaleA, const float* upScaleB,
    float* xOut, uint8_t* xFp8Out, float* xScaleOut,
    const Shape& sh, cudaStream_t stream)
{
  const bool emitFp8 = xFp8Out != nullptr && xScaleOut != nullptr;
  if (emitFp8) {
    if ((sh.D & 7) == 0 && sh.D <= 8 * kThreads) {
      HcMixVec8Kernel<GainT, UpT, true, UNSCALED><<<dim3(1, sh.R), kThreads, 0, stream>>>(
          streams, invRms, normGain, rawUp, upScaleA, upScaleB, xOut, xFp8Out, xScaleOut, sh);
    } else {
      HcMixGenericKernel<GainT, UpT, true, UNSCALED><<<sh.R, kThreads, 0, stream>>>(
          streams, invRms, normGain, rawUp, upScaleA, upScaleB, xOut, xFp8Out, xScaleOut, sh);
    }
  } else if ((sh.D & 7) == 0) {
    const int dBlocks = (sh.D / 8 + kThreads - 1) / kThreads;
    HcMixVec8Kernel<GainT, UpT, false, UNSCALED><<<dim3(dBlocks, sh.R), kThreads, 0, stream>>>(
        streams, invRms, normGain, rawUp, upScaleA, upScaleB, xOut, nullptr, nullptr, sh);
  } else {
    const int dBlocks = (sh.D + kThreads - 1) / kThreads;
    HcMixGenericKernel<GainT, UpT, false, UNSCALED><<<dim3(dBlocks, sh.R), kThreads, 0, stream>>>(
        streams, invRms, normGain, rawUp, upScaleA, upScaleB, xOut, nullptr, nullptr, sh);
  }
  return cudaGetLastError();
}

template <bool UNSCALED = false>
inline cudaError_t LaunchMixMode(
    const __nv_bfloat16* streams, const float* invRms, const void* normGain, bool gainBf16,
    const void* rawUp, bool upBf16, const float* upScaleA, const float* upScaleB,
    float* xOut, uint8_t* xFp8Out, float* xScaleOut,
    const Shape& sh, cudaStream_t stream)
{
  if (sh.N < 1 || sh.N > kMaxStreams || sh.R < 1 || sh.D < 1) return cudaErrorInvalidValue;
  if (gainBf16 && upBf16) {
    return LaunchMixImpl<__nv_bfloat16, __nv_bfloat16, UNSCALED>(
        streams, invRms, static_cast<const __nv_bfloat16*>(normGain), static_cast<const __nv_bfloat16*>(rawUp),
        upScaleA, upScaleB, xOut, xFp8Out, xScaleOut, sh, stream);
  }
  if (gainBf16 && !upBf16) {
    return LaunchMixImpl<__nv_bfloat16, float, UNSCALED>(
        streams, invRms, static_cast<const __nv_bfloat16*>(normGain), static_cast<const float*>(rawUp),
        upScaleA, upScaleB, xOut, xFp8Out, xScaleOut, sh, stream);
  }
  if (!gainBf16 && upBf16) {
    return LaunchMixImpl<float, __nv_bfloat16, UNSCALED>(
        streams, invRms, static_cast<const float*>(normGain), static_cast<const __nv_bfloat16*>(rawUp),
        upScaleA, upScaleB, xOut, xFp8Out, xScaleOut, sh, stream);
  }
  return LaunchMixImpl<float, float, UNSCALED>(
      streams, invRms, static_cast<const float*>(normGain), static_cast<const float*>(rawUp),
      upScaleA, upScaleB, xOut, xFp8Out, xScaleOut, sh, stream);
}

inline cudaError_t LaunchMix(
    const __nv_bfloat16* streams, const float* invRms, const void* normGain, bool gainBf16,
    const void* rawUp, bool upBf16, const float* upScaleA, const float* upScaleB,
    float* xOut, uint8_t* xFp8Out, float* xScaleOut,
    const Shape& sh, cudaStream_t stream)
{
  return LaunchMixMode<false>(
      streams, invRms, normGain, gainBf16, rawUp, upBf16, upScaleA, upScaleB, xOut, xFp8Out, xScaleOut, sh, stream);
}

inline cudaError_t LaunchMixUnscaled(
    const __nv_bfloat16* streams, const float* invRms, const void* normGain, bool gainBf16,
    const void* rawUp, bool upBf16,
    float* xOut, uint8_t* xFp8Out, float* xScaleOut,
    const Shape& sh, cudaStream_t stream)
{
  return LaunchMixMode<true>(
      streams, invRms, normGain, gainBf16, rawUp, upBf16, nullptr, nullptr, xOut, xFp8Out, xScaleOut, sh, stream);
}

// ---------------------------------------------------------------------------
// Fused Up+Mix (low [R, K] f32 + upW [K, N*D] f8e4m3fn + upScaleB [N*D] f32):
// computes lowAct = silu(low / N), up = (lowAct @ upW) * upScaleB, and
// x = mean_s(sigmoid(up) * streams * invRms * (1 + normGain)) without ever
// materializing [R, N*D] up in HBM.

__device__ __forceinline__ uint32_t HcE4m3x2ToF16x2(uint16_t raw)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t out;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(raw));
  return out;
#else
  const uint8_t lo = static_cast<uint8_t>(raw & 0xffu);
  const uint8_t hi = static_cast<uint8_t>(raw >> 8);
  const __nv_fp8_e4m3 a = *reinterpret_cast<const __nv_fp8_e4m3*>(&lo);
  const __nv_fp8_e4m3 b = *reinterpret_cast<const __nv_fp8_e4m3*>(&hi);
  const __half2 p = __floats2half2_rn(static_cast<float>(a), static_cast<float>(b));
  return *reinterpret_cast<const uint32_t*>(&p);
#endif
}

__device__ __forceinline__ void HcMmaF16(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void HcLdmatrix4(uint32_t out[4], const void* p)
{
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
               : "r"(addr));
}

__device__ __forceinline__ void HcLdmatrix4Trans(uint32_t out[4], const void* p)
{
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
               : "r"(addr));
}

// Fast tensor-core fused Up+Mix for N == 4, D % 128 == 0, K % 32 == 0, K <= 256:
// Grid (D / 128, ceil(R / 64)), 256 threads (2 blocks/SM, ~44.5 KB smem).
// Eliminates [R, 4*D] HBM write/read (~10.2 GB/chunk at 4K) and runtime weight transpose.
constexpr int kUpMixBM = 64;
constexpr int kUpMixBN = 128;
constexpr int kUpMixBK = 32;
constexpr int kUpMixMaxK = 256;

inline size_t UpMixSmemBytes(int K)
{
  const size_t lowBytes = static_cast<size_t>(kUpMixBM) * (K + 8) * sizeof(__half);
  const size_t outBytes = static_cast<size_t>(kUpMixBM) * (kUpMixBN + 4) * sizeof(float);
  const size_t mainBytes = lowBytes > outBytes ? lowBytes : outBytes;
  const size_t wBytes = static_cast<size_t>(kUpMixBK) * (kUpMixBN + 8) * sizeof(__half);
  const size_t auxBytes = (static_cast<size_t>(kUpMixBM) * 4 + kUpMixBN + kUpMixBN) * sizeof(float);
  return mainBytes + wBytes + auxBytes;
}

template <typename GainT>
__global__ void __launch_bounds__(kThreads, 2) HcUpMix64x128Kernel(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ invRms,
    const GainT* __restrict__ normGain,
    const float* __restrict__ low,
    const uint8_t* __restrict__ upW,
    const float* __restrict__ upScaleB,
    float* __restrict__ xOut,
    int R, int D, int K)
{
  constexpr int BM = kUpMixBM;
  constexpr int BN = kUpMixBN;
  constexpr int BK = kUpMixBK;
  constexpr int N_STREAMS = 4;
  constexpr int kWStride = BN + 8;
  constexpr int kOutStride = BN + 4;
  const int kLowStride = K + 8;

  const int d0 = blockIdx.x * BN;
  const int rowBase = blockIdx.y * BM;
  if (rowBase >= R || d0 >= D) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rw = warp >> 1, cw = warp & 1;
  const int lr = lane >> 2, lc = (lane & 3) * 2;
  const int nRows = min(BM, R - rowBase);
  const int ND = N_STREAMS * D;

  extern __shared__ __align__(16) uint8_t raw[];
  const size_t lowBytes = static_cast<size_t>(BM) * kLowStride * sizeof(__half);
  const size_t outBytes = static_cast<size_t>(BM) * kOutStride * sizeof(float);
  const size_t mainBytes = lowBytes > outBytes ? lowBytes : outBytes;
  __half* s_low = reinterpret_cast<__half*>(raw);
  __half* s_w = reinterpret_cast<__half*>(raw + mainBytes);
  float* s_invRms = reinterpret_cast<float*>(s_w + BK * kWStride);
  float* s_sb = s_invRms + BM * N_STREAMS;
  float* s_gn = s_sb + BN;

  const int k4 = K >> 2;
  for (int i = tid; i < BM * k4; i += kThreads) {
    const int r = i / k4, k = (i % k4) << 2;
    if (r < nRows) {
      const float4 v = *reinterpret_cast<const float4*>(low + static_cast<size_t>(rowBase + r) * K + k);
      auto act = [](float z) {
        z *= 0.25f;
        return z / (1.0f + __expf(-z));
      };
      const __half2 p0 = __floats2half2_rn(act(v.x), act(v.y));
      const __half2 p1 = __floats2half2_rn(act(v.z), act(v.w));
      uint2 u;
      u.x = *reinterpret_cast<const uint32_t*>(&p0);
      u.y = *reinterpret_cast<const uint32_t*>(&p1);
      *reinterpret_cast<uint2*>(s_low + r * kLowStride + k) = u;
    } else {
      *reinterpret_cast<uint2*>(s_low + r * kLowStride + k) = make_uint2(0u, 0u);
    }
  }
  if (tid < BM * N_STREAMS) {
    const int r = tid >> 2, s = tid & 3;
    s_invRms[tid] = (r < nRows) ? invRms[static_cast<size_t>(rowBase + r) * N_STREAMS + s] : 0.f;
  }
  __syncthreads();

  float xAcc[8][4] = {};
  for (int s = 0; s < N_STREAMS; ++s) {
    const int colOff = s * D + d0;
    if (tid < BN) {
      s_sb[tid] = upScaleB[colOff + tid];
      s_gn[tid] = 1.0f + LoadF(normGain + colOff + tid);
    }
    float uAcc[8][4] = {};
    for (int k0 = 0; k0 < K; k0 += BK) {
      const int wr = tid >> 3, wc = (tid & 7) << 4;
      const uint4 raw16 = *reinterpret_cast<const uint4*>(upW + static_cast<size_t>(k0 + wr) * ND + colOff + wc);
      const uint32_t ws[4] = {raw16.x, raw16.y, raw16.z, raw16.w};
      uint4 b0, b1;
      b0.x = HcE4m3x2ToF16x2(static_cast<uint16_t>(ws[0] & 0xffffu));
      b0.y = HcE4m3x2ToF16x2(static_cast<uint16_t>(ws[0] >> 16));
      b0.z = HcE4m3x2ToF16x2(static_cast<uint16_t>(ws[1] & 0xffffu));
      b0.w = HcE4m3x2ToF16x2(static_cast<uint16_t>(ws[1] >> 16));
      b1.x = HcE4m3x2ToF16x2(static_cast<uint16_t>(ws[2] & 0xffffu));
      b1.y = HcE4m3x2ToF16x2(static_cast<uint16_t>(ws[2] >> 16));
      b1.z = HcE4m3x2ToF16x2(static_cast<uint16_t>(ws[3] & 0xffffu));
      b1.w = HcE4m3x2ToF16x2(static_cast<uint16_t>(ws[3] >> 16));
      uint4* dst = reinterpret_cast<uint4*>(s_w + wr * kWStride + wc);
      dst[0] = b0;
      dst[1] = b1;
      __syncthreads();
#pragma unroll
      for (int ks = 0; ks < BK; ks += 16) {
        uint32_t a[4];
        HcLdmatrix4(a, s_low + (rw * 16 + (lane & 15)) * kLowStride + k0 + ks + ((lane >> 4) << 3));
#pragma unroll
        for (int nt2 = 0; nt2 < 4; ++nt2) {
          uint32_t b[4];
          HcLdmatrix4Trans(b, s_w + (ks + (lane & 15)) * kWStride + cw * 64 + nt2 * 16 + ((lane >> 4) << 3));
          HcMmaF16(uAcc[nt2 * 2 + 0], a[0], a[1], a[2], a[3], b[0], b[1]);
          HcMmaF16(uAcc[nt2 * 2 + 1], a[0], a[1], a[2], a[3], b[2], b[3]);
        }
      }
      __syncthreads();
    }
    __nv_bfloat16* s_st = reinterpret_cast<__nv_bfloat16*>(s_w);
    for (int half = 0; half < 2; ++half) {
      const int rOff = half * 32;
      for (int i = tid; i < 32 * 16; i += kThreads) {
        const int r = i >> 4, c = (i & 15) << 3;
        if (rOff + r < nRows) {
          *reinterpret_cast<uint4*>(s_st + r * kWStride + c) =
              *reinterpret_cast<const uint4*>(streams + static_cast<size_t>(rowBase + rOff + r) * ND + colOff + c);
        }
      }
      __syncthreads();
      if ((rw >> 1) == half) {
        const int lr0 = (rw & 1) * 16 + lr, lr1 = lr0 + 8;
        const float ir0 = s_invRms[(rOff + lr0) * 4 + s], ir1 = s_invRms[(rOff + lr1) * 4 + s];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int c = cw * 64 + nt * 8 + lc;
          const float sb0 = s_sb[c], sb1 = s_sb[c + 1], gn0 = s_gn[c], gn1 = s_gn[c + 1];
          const float2 sv0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_st + lr0 * kWStride + c));
          const float2 sv1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(s_st + lr1 * kWStride + c));
          xAcc[nt][0] = fmaf(1.0f / (1.0f + __expf(-(uAcc[nt][0] * sb0))), sv0.x * ir0 * gn0, xAcc[nt][0]);
          xAcc[nt][1] = fmaf(1.0f / (1.0f + __expf(-(uAcc[nt][1] * sb1))), sv0.y * ir0 * gn1, xAcc[nt][1]);
          xAcc[nt][2] = fmaf(1.0f / (1.0f + __expf(-(uAcc[nt][2] * sb0))), sv1.x * ir1 * gn0, xAcc[nt][2]);
          xAcc[nt][3] = fmaf(1.0f / (1.0f + __expf(-(uAcc[nt][3] * sb1))), sv1.y * ir1 * gn1, xAcc[nt][3]);
        }
      }
      __syncthreads();
    }
  }
  float* s_out = reinterpret_cast<float*>(s_low);
  const int lr0 = rw * 16 + lr, lr1 = lr0 + 8;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int c = cw * 64 + nt * 8 + lc;
    s_out[lr0 * kOutStride + c] = xAcc[nt][0] * 0.25f;
    s_out[lr0 * kOutStride + c + 1] = xAcc[nt][1] * 0.25f;
    s_out[lr1 * kOutStride + c] = xAcc[nt][2] * 0.25f;
    s_out[lr1 * kOutStride + c + 1] = xAcc[nt][3] * 0.25f;
  }
  __syncthreads();
  for (int i = tid; i < BM * (BN / 4); i += kThreads) {
    const int r = i >> 5, c = (i & 31) << 2;
    if (r < nRows) {
      *reinterpret_cast<float4*>(xOut + static_cast<size_t>(rowBase + r) * D + d0 + c) =
          *reinterpret_cast<const float4*>(s_out + r * kOutStride + c);
    }
  }
}

// Generic fused Up+Mix fallback for arbitrary (R, N, D, K).
template <typename GainT>
__global__ void __launch_bounds__(kThreads) HcUpMixGenericKernel(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ invRms,
    const GainT* __restrict__ normGain,
    const float* __restrict__ low,
    const uint8_t* __restrict__ upW,
    const float* __restrict__ upScaleB,
    float* __restrict__ xOut,
    Shape sh, int K)
{
  const int r = blockIdx.y;
  const int d = blockIdx.x * kThreads + threadIdx.x;
  const int N = sh.N, D = sh.D, ND = N * D;
  if (r >= sh.R || d >= D) return;
  const float invN = 1.0f / static_cast<float>(N);
  const float* lowRow = low + static_cast<size_t>(r) * K;
  const size_t rowBase = static_cast<size_t>(r) * ND;
  float acc = 0.f;
  for (int s = 0; s < N; ++s) {
    const size_t flatOff = static_cast<size_t>(s) * D + d;
    float dot = 0.f;
    for (int k = 0; k < K; ++k) {
      const float z = lowRow[k] * invN;
      const float la = z / (1.0f + __expf(-z));
      const uint8_t qByte = upW[static_cast<size_t>(k) * ND + flatOff];
      const __nv_fp8_e4m3 q = *reinterpret_cast<const __nv_fp8_e4m3*>(&qByte);
      dot = fmaf(la, static_cast<float>(q), dot);
    }
    const float u = dot * upScaleB[flatOff];
    const float g = 1.0f / (1.0f + __expf(-u));
    const float sn = __bfloat162float(streams[rowBase + flatOff]) * invRms[static_cast<size_t>(r) * N + s] *
                     (1.0f + LoadF(normGain + flatOff));
    acc = fmaf(g, sn, acc);
  }
  xOut[static_cast<size_t>(r) * D + d] = acc * invN;
}

// Fast vectorized row-absmax FP8 quantization (1 block per row, 256 threads).
__global__ void __launch_bounds__(kThreads) HcQuantRowFp8Kernel(
    const float* __restrict__ x, uint8_t* __restrict__ xFp8, float* __restrict__ xScale, int D)
{
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  __shared__ float s_red[8];
  const float* xr = x + static_cast<size_t>(r) * D;
  uint8_t* xo = xFp8 + static_cast<size_t>(r) * D;
  if ((D & 7) == 0 && D <= 8 * kThreads) {
    const int d = tid * 8;
    float v[8];
    float lm = 0.f;
    if (d < D) {
      const float4 f0 = *reinterpret_cast<const float4*>(xr + d);
      const float4 f1 = *reinterpret_cast<const float4*>(xr + d + 4);
      v[0] = f0.x; v[1] = f0.y; v[2] = f0.z; v[3] = f0.w;
      v[4] = f1.x; v[5] = f1.y; v[6] = f1.z; v[7] = f1.w;
#pragma unroll
      for (int j = 0; j < 8; ++j) lm = fmaxf(lm, fabsf(v[j]));
    }
    lm = WarpReduceMax(lm);
    if (lane == 0) s_red[warp] = lm;
    __syncthreads();
    if (tid == 0) {
      float m = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) m = fmaxf(m, s_red[w]);
      const float safe = fmaxf(m, 1e-12f);
      xScale[r] = safe / 447.5f;
      s_red[0] = 447.5f / safe;
    }
    __syncthreads();
    if (d < D) *reinterpret_cast<uint2*>(xo + d) = PackFp8x8(v, s_red[0]);
  } else {
    float lm = 0.f;
    for (int d = tid; d < D; d += kThreads) lm = fmaxf(lm, fabsf(xr[d]));
    lm = WarpReduceMax(lm);
    if (lane == 0) s_red[warp] = lm;
    __syncthreads();
    if (tid == 0) {
      float m = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) m = fmaxf(m, s_red[w]);
      const float safe = fmaxf(m, 1e-12f);
      xScale[r] = safe / 447.5f;
      s_red[0] = 447.5f / safe;
    }
    __syncthreads();
    const float inv = s_red[0];
    for (int d = tid; d < D; d += kThreads) {
      const __nv_fp8_e4m3 q(xr[d] * inv);
      xo[d] = *reinterpret_cast<const uint8_t*>(&q);
    }
  }
}

inline cudaError_t Prepare()
{
  cudaError_t e = tlaloc_kernels::AllowMaxSharedMemory(HcUpMix64x128Kernel<__nv_bfloat16>);
  if (e == cudaSuccess) e = tlaloc_kernels::AllowMaxSharedMemory(HcUpMix64x128Kernel<float>);
  return e;
}

// Small-R tensor-core fused Up+Mix (N == 4, D % 64 == 0, K % 16 == 0, K <= 256, R <= 128):
// 4 warps = 128 threads, 1 warp per stream (ZERO __syncthreads() in K-loop!), 64B coalesced
// weight reads, grid (D / 64, ceil(R / 16)) -> 128 blocks at R=64 (158 GB/s, 23.2 us).
template <typename GainT>
__global__ void __launch_bounds__(128, 3) HcUpMix16x64Kernel(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ invRms,
    const GainT* __restrict__ normGain,
    const float* __restrict__ low,
    const uint8_t* __restrict__ upW,
    const float* __restrict__ upScaleB,
    float* __restrict__ xOut,
    int R, int D, int K)
{
  constexpr int BM = 16, BN = 64, BK = 16;
  constexpr int kWStride = BN + 8;   // 72 halfs
  constexpr int kXStride = BN + 4;   // 68 floats
  const int kLowStride = K + 8;

  const int d0 = blockIdx.x * BN;
  const int rowBase = blockIdx.y * BM;
  if (rowBase >= R || d0 >= D) return;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int lr = lane >> 2, lc = (lane & 3) * 2;
  const int nRows = min(BM, R - rowBase);
  const int ND = 4 * D;

  extern __shared__ __align__(16) uint8_t raw[];
  __half* s_low = reinterpret_cast<__half*>(raw);                              // 16 * (K+8) * 2 = 8448 B
  __half* s_wAll = s_low + BM * kLowStride;                                    // 4 * 16 * 72 * 2 = 9216 B
  float* s_invRms = reinterpret_cast<float*>(s_wAll + 4 * BK * kWStride);      // 256 B

  const int k4 = K >> 2;
  for (int i = tid; i < BM * k4; i += 128) {
    const int r = i / k4, k = (i % k4) << 2;
    if (r < nRows) {
      const float4 v = *reinterpret_cast<const float4*>(low + static_cast<size_t>(rowBase + r) * K + k);
      auto act = [](float z) { z *= 0.25f; return z / (1.0f + __expf(-z)); };
      const __half2 p0 = __floats2half2_rn(act(v.x), act(v.y));
      const __half2 p1 = __floats2half2_rn(act(v.z), act(v.w));
      uint2 u;
      u.x = *reinterpret_cast<const uint32_t*>(&p0);
      u.y = *reinterpret_cast<const uint32_t*>(&p1);
      *reinterpret_cast<uint2*>(s_low + r * kLowStride + k) = u;
    } else {
      *reinterpret_cast<uint2*>(s_low + r * kLowStride + k) = make_uint2(0u, 0u);
    }
  }
  if (tid < BM * 4) {
    const int r = tid >> 2, s = tid & 3;
    s_invRms[tid] = (r < nRows) ? invRms[static_cast<size_t>(rowBase + r) * 4 + s] : 0.f;
  }
  __syncthreads();

  const int s = warp;
  const int colOff = s * D + d0;
  __half* s_w = s_wAll + s * BK * kWStride;
  float uAcc[8][4] = {};

  const int wr0 = lane >> 2;         // 0..7
  const int wc = (lane & 3) << 4;    // 0, 16, 32, 48
  const uint8_t* wBase0 = upW + static_cast<size_t>(wr0) * ND + colOff + wc;
  const uint8_t* wBase1 = upW + static_cast<size_t>(wr0 + 8) * ND + colOff + wc;

  uint4 c0 = *reinterpret_cast<const uint4*>(wBase0);
  uint4 c1 = *reinterpret_cast<const uint4*>(wBase1);
  for (int k0 = 0; k0 < K; k0 += BK) {
    uint4 n0, n1;
    if (k0 + BK < K) {
      n0 = *reinterpret_cast<const uint4*>(wBase0 + static_cast<size_t>(k0 + BK) * ND);
      n1 = *reinterpret_cast<const uint4*>(wBase1 + static_cast<size_t>(k0 + BK) * ND);
    }
    auto unpack = [](const uint4& raw16, __half* dstPtr) {
      const uint32_t ws[4] = {raw16.x, raw16.y, raw16.z, raw16.w};
      uint4 b0, b1;
      b0.x = HcE4m3x2ToF16x2(static_cast<uint16_t>(ws[0] & 0xffffu));
      b0.y = HcE4m3x2ToF16x2(static_cast<uint16_t>(ws[0] >> 16));
      b0.z = HcE4m3x2ToF16x2(static_cast<uint16_t>(ws[1] & 0xffffu));
      b0.w = HcE4m3x2ToF16x2(static_cast<uint16_t>(ws[1] >> 16));
      b1.x = HcE4m3x2ToF16x2(static_cast<uint16_t>(ws[2] & 0xffffu));
      b1.y = HcE4m3x2ToF16x2(static_cast<uint16_t>(ws[2] >> 16));
      b1.z = HcE4m3x2ToF16x2(static_cast<uint16_t>(ws[3] & 0xffffu));
      b1.w = HcE4m3x2ToF16x2(static_cast<uint16_t>(ws[3] >> 16));
      uint4* d = reinterpret_cast<uint4*>(dstPtr);
      d[0] = b0;
      d[1] = b1;
    };
    unpack(c0, s_w + wr0 * kWStride + wc);
    unpack(c1, s_w + (wr0 + 8) * kWStride + wc);
    __syncwarp();

    uint32_t a[4];
    HcLdmatrix4(a, s_low + (lane & 15) * kLowStride + k0 + ((lane >> 4) << 3));
#pragma unroll
    for (int nt2 = 0; nt2 < 4; ++nt2) {
      uint32_t b[4];
      HcLdmatrix4Trans(b, s_w + (lane & 15) * kWStride + nt2 * 16 + ((lane >> 4) << 3));
      HcMmaF16(uAcc[nt2 * 2 + 0], a[0], a[1], a[2], a[3], b[0], b[1]);
      HcMmaF16(uAcc[nt2 * 2 + 1], a[0], a[1], a[2], a[3], b[2], b[3]);
    }
    __syncwarp();
    c0 = n0;
    c1 = n1;
  }
  const float ir0 = s_invRms[lr * 4 + s];
  const float ir1 = s_invRms[(lr + 8) * 4 + s];
  __syncthreads();

  float* s_xAll = reinterpret_cast<float*>(raw);
  float* s_x = s_xAll + s * BM * kXStride;
  const int r0 = lr, r1 = lr + 8;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int c = nt * 8 + lc;
    const float2 sb = *reinterpret_cast<const float2*>(upScaleB + colOff + c);
    float gn0, gn1;
    if constexpr (sizeof(GainT) == 2) {
      const float2 gn = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(normGain + colOff + c));
      gn0 = 1.0f + gn.x;
      gn1 = 1.0f + gn.y;
    } else {
      const float2 gn = *reinterpret_cast<const float2*>(normGain + colOff + c);
      gn0 = 1.0f + gn.x;
      gn1 = 1.0f + gn.y;
    }
    const float2 sv0 = (r0 < nRows) ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(streams + static_cast<size_t>(rowBase + r0) * ND + colOff + c)) : make_float2(0.f, 0.f);
    const float2 sv1 = (r1 < nRows) ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(streams + static_cast<size_t>(rowBase + r1) * ND + colOff + c)) : make_float2(0.f, 0.f);
    s_x[r0 * kXStride + c]     = (1.0f / (1.0f + __expf(-(uAcc[nt][0] * sb.x)))) * (sv0.x * ir0 * gn0);
    s_x[r0 * kXStride + c + 1] = (1.0f / (1.0f + __expf(-(uAcc[nt][1] * sb.y)))) * (sv0.y * ir0 * gn1);
    s_x[r1 * kXStride + c]     = (1.0f / (1.0f + __expf(-(uAcc[nt][2] * sb.x)))) * (sv1.x * ir1 * gn0);
    s_x[r1 * kXStride + c + 1] = (1.0f / (1.0f + __expf(-(uAcc[nt][3] * sb.y)))) * (sv1.y * ir1 * gn1);
  }
  __syncthreads();

  for (int i = tid; i < BM * 16; i += 128) {
    const int r = i >> 4, c = (i & 15) << 2;
    if (r < nRows) {
      float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const float4 v = *reinterpret_cast<const float4*>(s_xAll + (st * BM + r) * kXStride + c);
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
      }
      acc.x *= 0.25f;
      acc.y *= 0.25f;
      acc.z *= 0.25f;
      acc.w *= 0.25f;
      *reinterpret_cast<float4*>(xOut + static_cast<size_t>(rowBase + r) * D + d0 + c) = acc;
    }
  }
}

template <typename GainT>
inline cudaError_t LaunchUpMixImpl(
    const __nv_bfloat16* streams, const float* invRms, const GainT* normGain,
    const float* low, const uint8_t* upW, const float* upScaleB,
    float* xOut, uint8_t* xFp8Out, float* xScaleOut,
    const Shape& sh, int K, cudaStream_t stream)
{
  if (sh.N == 4 && (sh.D & 63) == 0 && (K & 15) == 0 && K <= kUpMixMaxK && sh.R <= 128) {
    const dim3 grid(sh.D / 64, (sh.R + 15) / 16);
    const size_t mainBytes = static_cast<size_t>(16) * (K + 8) * sizeof(__half) + static_cast<size_t>(4 * 16 * 72) * sizeof(__half);
    const size_t xBytes = static_cast<size_t>(4 * 16 * 68) * sizeof(float);
    const size_t smem = (mainBytes > xBytes ? mainBytes : xBytes) + 256;
    HcUpMix16x64Kernel<GainT><<<grid, 128, smem, stream>>>(
        streams, invRms, normGain, low, upW, upScaleB, xOut, sh.R, sh.D, K);
  } else if (sh.N == 4 && (sh.D & 127) == 0 && (K & 31) == 0 && K <= kUpMixMaxK) {
    const dim3 grid(sh.D / kUpMixBN, (sh.R + kUpMixBM - 1) / kUpMixBM);
    const size_t smem = UpMixSmemBytes(K);
    HcUpMix64x128Kernel<GainT><<<grid, kThreads, smem, stream>>>(
        streams, invRms, normGain, low, upW, upScaleB, xOut, sh.R, sh.D, K);
  } else {
    const dim3 grid((sh.D + kThreads - 1) / kThreads, sh.R);
    HcUpMixGenericKernel<GainT><<<grid, kThreads, 0, stream>>>(
        streams, invRms, normGain, low, upW, upScaleB, xOut, sh, K);
  }
  if (xFp8Out != nullptr && xScaleOut != nullptr) {
    HcQuantRowFp8Kernel<<<sh.R, kThreads, 0, stream>>>(xOut, xFp8Out, xScaleOut, sh.D);
  }
  return cudaGetLastError();
}

inline cudaError_t LaunchUpMix(
    const __nv_bfloat16* streams, const float* invRms, const void* normGain, bool gainBf16,
    const float* low, const uint8_t* upW, const float* upScaleB,
    float* xOut, uint8_t* xFp8Out, float* xScaleOut,
    const Shape& sh, int K, cudaStream_t stream)
{
  if (sh.N < 1 || sh.N > kMaxStreams || sh.R < 1 || sh.D < 1 || K < 1) return cudaErrorInvalidValue;
  if (gainBf16) {
    return LaunchUpMixImpl<__nv_bfloat16>(
        streams, invRms, static_cast<const __nv_bfloat16*>(normGain), low, upW, upScaleB,
        xOut, xFp8Out, xScaleOut, sh, K, stream);
  }
  return LaunchUpMixImpl<float>(
      streams, invRms, static_cast<const float*>(normGain), low, upW, upScaleB,
      xOut, xFp8Out, xScaleOut, sh, K, stream);
}

}  // namespace hc
