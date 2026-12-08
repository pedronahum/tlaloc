// Fused gated-residual stream kernels for Qwen4-Exp (GatedResidualConfig):
//   - tlaloc_hc_prep: optional residual inject + per-stream RMSNorm + row absmax
//     FP8 e4m3fn quantization + inject-weight projection [N*D, N].
//   - tlaloc_hc_mix:  fused FP8 scale epilogue + sigmoid(up) * sn -> mean over N streams.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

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
template <bool FUSE_INJECT, bool SCALE_PREV, typename GainT, typename InjT, typename PrevT, int D_CONST>
__global__ void __launch_bounds__(kThreads) HcPrepFastN4Kernel(
    const __nv_bfloat16* __restrict__ streams,
    const GainT* __restrict__ normGain,
    const InjT* __restrict__ injectW,
    const PrevT* __restrict__ prevOut,
    const float* __restrict__ prevWts,
    const float* __restrict__ prevScaleA,
    const float* __restrict__ prevScaleB,
    __nv_bfloat16* __restrict__ streamsOut,
    uint8_t* __restrict__ flatFp8,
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
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float sn = sVals[j] * invRms * (1.0f + gVals[j]);
      reg[v][j] = sn;
      localMax = fmaxf(localMax, fabsf(sn));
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
  }

  localMax = WarpReduceMax(localMax);
  dot0 = WarpReduceSum(dot0);
  dot1 = WarpReduceSum(dot1);
  dot2 = WarpReduceSum(dot2);
  dot3 = WarpReduceSum(dot3);
  if (lane == 0) {
    s_warpRed[warp] = localMax;
    s_warpDot[warp * 4 + 0] = dot0;
    s_warpDot[warp * 4 + 1] = dot1;
    s_warpDot[warp * 4 + 2] = dot2;
    s_warpDot[warp * 4 + 3] = dot3;
  }
  __syncthreads();

  if (tid == 0) {
    float rowMax = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) rowMax = fmaxf(rowMax, s_warpRed[w]);
    const float safeMax = fmaxf(rowMax, 1e-12f);
    aScale[r] = safeMax / 447.5f;
    s_warpRed[0] = 447.5f / safeMax;  // broadcast invScale
  }
  if (tid < 4) {
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_warpDot[w * 4 + tid];
    nextWtsOut[static_cast<size_t>(r) * 4 + tid] = 2.0f / (1.0f + __expf(-tot * 0.25f));
  }
  __syncthreads();

  const float invScale = s_warpRed[0];
  uint8_t* fp8Out = flatFp8 + rowBase + static_cast<size_t>(s) * D_CONST;
#pragma unroll
  for (int v = 0; v < kVecs; ++v) {
    const int d0 = (ltid + v * 64) << 3;
    *reinterpret_cast<uint2*>(fp8Out + d0) = PackFp8x8(reg[v], invScale);
  }
}

// Generic fallback for any N <= 16 and arbitrary D.
template <bool FUSE_INJECT, bool SCALE_PREV, typename GainT, typename InjT, typename PrevT>
__global__ void __launch_bounds__(kThreads) HcPrepGenericKernel(
    const __nv_bfloat16* __restrict__ streams,
    const GainT* __restrict__ normGain,
    const InjT* __restrict__ injectW,
    const PrevT* __restrict__ prevOut,
    const float* __restrict__ prevWts,
    const float* __restrict__ prevScaleA,
    const float* __restrict__ prevScaleB,
    __nv_bfloat16* __restrict__ streamsOut,
    uint8_t* __restrict__ flatFp8,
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

  // Step 2: row absmax + injectW dot product.
  float localMax = 0.f;
  float localDot[kMaxStreams];
  for (int j = 0; j < N; ++j) localDot[j] = 0.f;
  for (int c = tid; c < ND; c += kThreads) {
    const int s = c / D;
    const float sn = __bfloat162float(src[c]) * s_invRms[s] * (1.0f + LoadF(normGain + c));
    localMax = fmaxf(localMax, fabsf(sn));
    const InjT* iw = injectW + static_cast<size_t>(c) * N;
    for (int j = 0; j < N; ++j) localDot[j] = fmaf(sn, LoadF(iw + j), localDot[j]);
  }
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

  // Step 3: quantize sn to FP8.
  const float invScale = s_invScale;
  uint8_t* fp8Out = flatFp8 + rowBase;
  for (int c = tid; c < ND; c += kThreads) {
    const int s = c / D;
    const float sn = __bfloat162float(src[c]) * s_invRms[s] * (1.0f + LoadF(normGain + c));
    const __nv_fp8_e4m3 q(sn * invScale);
    fp8Out[c] = *reinterpret_cast<const uint8_t*>(&q);
  }
}

// Vectorized HcMix kernel (D % 8 == 0, N <= 16): grid (ceil(D/8/256), R), 256 threads/block.
// When EMIT_FP8 is true (requires D <= 2048 so 1 block covers the entire row), also emits
// row-quantized (xFp8, xScale) directly from registers with zero extra memory reads.
template <typename GainT, typename UpT, bool EMIT_FP8 = false>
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
  if (tid == 0) s_scaleA = upScaleA[r];
  __syncthreads();
  const bool inBounds = d0 < D;

  float xVals[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (inBounds) {
    const float scaleA = s_scaleA;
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
      const float4 sb0 = *reinterpret_cast<const float4*>(upScaleB + flatOff);
      const float4 sb1 = *reinterpret_cast<const float4*>(upScaleB + flatOff + 4);
      const float sb[8] = {sb0.x, sb0.y, sb0.z, sb0.w, sb1.x, sb1.y, sb1.z, sb1.w};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float u = uv[j] * scaleA * sb[j];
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
template <typename GainT, typename UpT, bool EMIT_FP8 = false>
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
    const float scaleA = upScaleA[r];
    const size_t rowBase = static_cast<size_t>(r) * N * D;
    float acc = 0.f;
    for (int s = 0; s < N; ++s) {
      const size_t flatOff = static_cast<size_t>(s) * D + d;
      const float u = LoadF(rawUp + rowBase + flatOff) * scaleA * upScaleB[flatOff];
      const float g = 1.0f / (1.0f + __expf(-u));
      const float sn = __bfloat162float(streams[rowBase + flatOff]) * invRms[static_cast<size_t>(r) * N + s] * (1.0f + LoadF(normGain + flatOff));
      acc = fmaf(g, sn, acc);
    }
    xOut[static_cast<size_t>(r) * D + d] = acc / static_cast<float>(N);
  } else {
    __shared__ float s_red[8];
    const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float scaleA = upScaleA[r];
    const size_t rowBase = static_cast<size_t>(r) * N * D;
    float* outRow = xOut + static_cast<size_t>(r) * D;
    float localMax = 0.f;
    for (int d = tid; d < D; d += kThreads) {
      float acc = 0.f;
      for (int s = 0; s < N; ++s) {
        const size_t flatOff = static_cast<size_t>(s) * D + d;
        const float u = LoadF(rawUp + rowBase + flatOff) * scaleA * upScaleB[flatOff];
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

template <bool FUSE_INJECT, bool SCALE_PREV, typename GainT, typename InjT, typename PrevT>
inline cudaError_t LaunchPrepImpl(
    const __nv_bfloat16* streams, const GainT* normGain, const InjT* injectW,
    const PrevT* prevOut, const float* prevWts, const float* prevScaleA, const float* prevScaleB,
    __nv_bfloat16* streamsOut, uint8_t* flatFp8, float* aScale, float* invRmsOut, float* nextWtsOut,
    const Shape& sh, cudaStream_t stream)
{
  if (sh.N == 4 && sh.D == 2048) {
    const size_t smemBytes = (48 + (FUSE_INJECT ? 2048 : 0)) * sizeof(float);
    HcPrepFastN4Kernel<FUSE_INJECT, SCALE_PREV, GainT, InjT, PrevT, 2048><<<sh.R, kThreads, smemBytes, stream>>>(
        streams, normGain, injectW, prevOut, prevWts, prevScaleA, prevScaleB,
        streamsOut, flatFp8, aScale, invRmsOut, nextWtsOut, sh);
  } else {
    HcPrepGenericKernel<FUSE_INJECT, SCALE_PREV, GainT, InjT, PrevT><<<sh.R, kThreads, 0, stream>>>(
        streams, normGain, injectW, prevOut, prevWts, prevScaleA, prevScaleB,
        streamsOut, flatFp8, aScale, invRmsOut, nextWtsOut, sh);
  }
  return cudaGetLastError();
}

inline cudaError_t LaunchPrep(
    const __nv_bfloat16* streams, const void* normGain, bool gainBf16,
    const void* injectW, bool injBf16,
    const void* prevOut, bool prevBf16, const float* prevWts, bool fuseInject,
    const float* prevScaleA, const float* prevScaleB,
    __nv_bfloat16* streamsOut, uint8_t* flatFp8, float* aScale, float* invRmsOut, float* nextWtsOut,
    const Shape& sh, cudaStream_t stream)
{
  if (sh.N < 1 || sh.N > kMaxStreams || sh.R < 1 || sh.D < 1) return cudaErrorInvalidValue;
  const bool scalePrev = fuseInject && prevScaleA != nullptr && prevScaleB != nullptr;
  auto dispatchPrev = [&](auto gainTag, auto injTag) -> cudaError_t {
    using GT = decltype(gainTag);
    using IT = decltype(injTag);
    if (!fuseInject) {
      return LaunchPrepImpl<false, false, GT, IT, float>(
          streams, static_cast<const GT*>(normGain), static_cast<const IT*>(injectW),
          nullptr, nullptr, nullptr, nullptr, nullptr, flatFp8, aScale, invRmsOut, nextWtsOut, sh, stream);
    }
    if (scalePrev) {
      if (prevBf16) {
        return LaunchPrepImpl<true, true, GT, IT, __nv_bfloat16>(
            streams, static_cast<const GT*>(normGain), static_cast<const IT*>(injectW),
            static_cast<const __nv_bfloat16*>(prevOut), prevWts, prevScaleA, prevScaleB,
            streamsOut, flatFp8, aScale, invRmsOut, nextWtsOut, sh, stream);
      }
      return LaunchPrepImpl<true, true, GT, IT, float>(
          streams, static_cast<const GT*>(normGain), static_cast<const IT*>(injectW),
          static_cast<const float*>(prevOut), prevWts, prevScaleA, prevScaleB,
          streamsOut, flatFp8, aScale, invRmsOut, nextWtsOut, sh, stream);
    }
    if (prevBf16) {
      return LaunchPrepImpl<true, false, GT, IT, __nv_bfloat16>(
          streams, static_cast<const GT*>(normGain), static_cast<const IT*>(injectW),
          static_cast<const __nv_bfloat16*>(prevOut), prevWts, nullptr, nullptr,
          streamsOut, flatFp8, aScale, invRmsOut, nextWtsOut, sh, stream);
    }
    return LaunchPrepImpl<true, false, GT, IT, float>(
        streams, static_cast<const GT*>(normGain), static_cast<const IT*>(injectW),
        static_cast<const float*>(prevOut), prevWts, nullptr, nullptr,
        streamsOut, flatFp8, aScale, invRmsOut, nextWtsOut, sh, stream);
  };
  if (gainBf16 && injBf16) return dispatchPrev(__nv_bfloat16{}, __nv_bfloat16{});
  if (gainBf16 && !injBf16) return dispatchPrev(__nv_bfloat16{}, float{});
  if (!gainBf16 && injBf16) return dispatchPrev(float{}, __nv_bfloat16{});
  return dispatchPrev(float{}, float{});
}

template <typename GainT, typename UpT>
inline cudaError_t LaunchMixImpl(
    const __nv_bfloat16* streams, const float* invRms, const GainT* normGain,
    const UpT* rawUp, const float* upScaleA, const float* upScaleB,
    float* xOut, uint8_t* xFp8Out, float* xScaleOut,
    const Shape& sh, cudaStream_t stream)
{
  const bool emitFp8 = xFp8Out != nullptr && xScaleOut != nullptr;
  if (emitFp8) {
    if ((sh.D & 7) == 0 && sh.D <= 8 * kThreads) {
      HcMixVec8Kernel<GainT, UpT, true><<<dim3(1, sh.R), kThreads, 0, stream>>>(
          streams, invRms, normGain, rawUp, upScaleA, upScaleB, xOut, xFp8Out, xScaleOut, sh);
    } else {
      HcMixGenericKernel<GainT, UpT, true><<<sh.R, kThreads, 0, stream>>>(
          streams, invRms, normGain, rawUp, upScaleA, upScaleB, xOut, xFp8Out, xScaleOut, sh);
    }
  } else if ((sh.D & 7) == 0) {
    const int dBlocks = (sh.D / 8 + kThreads - 1) / kThreads;
    HcMixVec8Kernel<GainT, UpT, false><<<dim3(dBlocks, sh.R), kThreads, 0, stream>>>(
        streams, invRms, normGain, rawUp, upScaleA, upScaleB, xOut, nullptr, nullptr, sh);
  } else {
    const int dBlocks = (sh.D + kThreads - 1) / kThreads;
    HcMixGenericKernel<GainT, UpT, false><<<dim3(dBlocks, sh.R), kThreads, 0, stream>>>(
        streams, invRms, normGain, rawUp, upScaleA, upScaleB, xOut, nullptr, nullptr, sh);
  }
  return cudaGetLastError();
}

inline cudaError_t LaunchMix(
    const __nv_bfloat16* streams, const float* invRms, const void* normGain, bool gainBf16,
    const void* rawUp, bool upBf16, const float* upScaleA, const float* upScaleB,
    float* xOut, uint8_t* xFp8Out, float* xScaleOut,
    const Shape& sh, cudaStream_t stream)
{
  if (sh.N < 1 || sh.N > kMaxStreams || sh.R < 1 || sh.D < 1) return cudaErrorInvalidValue;
  if (gainBf16 && upBf16) {
    return LaunchMixImpl<__nv_bfloat16, __nv_bfloat16>(
        streams, invRms, static_cast<const __nv_bfloat16*>(normGain), static_cast<const __nv_bfloat16*>(rawUp),
        upScaleA, upScaleB, xOut, xFp8Out, xScaleOut, sh, stream);
  }
  if (gainBf16 && !upBf16) {
    return LaunchMixImpl<__nv_bfloat16, float>(
        streams, invRms, static_cast<const __nv_bfloat16*>(normGain), static_cast<const float*>(rawUp),
        upScaleA, upScaleB, xOut, xFp8Out, xScaleOut, sh, stream);
  }
  if (!gainBf16 && upBf16) {
    return LaunchMixImpl<float, __nv_bfloat16>(
        streams, invRms, static_cast<const float*>(normGain), static_cast<const __nv_bfloat16*>(rawUp),
        upScaleA, upScaleB, xOut, xFp8Out, xScaleOut, sh, stream);
  }
  return LaunchMixImpl<float, float>(
      streams, invRms, static_cast<const float*>(normGain), static_cast<const float*>(rawUp),
      upScaleA, upScaleB, xOut, xFp8Out, xScaleOut, sh, stream);
}

}  // namespace hc
