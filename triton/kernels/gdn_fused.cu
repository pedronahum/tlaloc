// Fused GDN prefill prep & output kernels (Qwen4-35B-A3B linear attention):
//   - tlaloc_gdn_prep: fused FP8 dequant scale (scaleA * scaleB) on raw BF16 [R, C + Vw]
//     + K=4 depthwise causal conv + SiLU + head-wise L2-norm (with 1/sqrt(Dk) on q)
//     + split into BF16 (qn, kn, v, z) + in-place convPool update.
//   - tlaloc_gdn_out_norm_fp8: fused optional per-head RMSNorm(o) * act(z) (SiLU or Sigmoid)
//     + row-absmax FP8 e4m3fn quantization -> (outFp8, aScale).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "causal_conv.cu"

namespace gdn_prep {

struct Shape {
  int B, T, Hk, Dk, Hv, Dv, S;
};

constexpr int kQkTimeTile = 64;
constexpr int kVzTimeTile = 64;
constexpr int kThreads = 256;

__device__ __forceinline__ float Silu(float v) { return v / (1.0f + __expf(-v)); }

// Grid (ceil((2 * Hk) / 4), ceil(T / 64), B), blockDim = 128 (4 warps = 4 heads/block):
// Each warp handles one Dk=128 head (32 lanes x 4 BF16 via uint2 = 256B coalesced load/store),
// computing K=4 conv + SiLU + warp-shuffle L2-norm with ZERO __syncthreads() in the time loop!
__global__ void __launch_bounds__(128) GdnPrepQkKernel(
    const __nv_bfloat16* __restrict__ rawQkvz,
    const float* __restrict__ scaleA,
    const float* __restrict__ scaleB,
    const float* __restrict__ convW,
    const float* __restrict__ pool,
    const int* __restrict__ slots,
    const int* __restrict__ positions,
    __nv_bfloat16* __restrict__ qnOut,
    __nv_bfloat16* __restrict__ knOut,
    Shape sh,
    cconv::Commit cm)
{
  __shared__ int s_first;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int blk = blockIdx.x * 4 + warp;
  const int t0 = blockIdx.y * kQkTimeTile;
  const int t1 = min(t0 + kQkTimeTile, sh.T);
  const int b = blockIdx.z;

  if (tid == 0) s_first = cconv::FindFirstLive(slots, b, sh.T);
  __syncthreads();
  if (blk >= 2 * sh.Hk) return;

  const bool isQ = blk < sh.Hk;
  const int h = isQ ? blk : (blk - sh.Hk);
  const int d4 = lane << 2;  // 0, 4, ..., 124
  const int first = s_first;
  const size_t baseBT = static_cast<size_t>(b) * sh.T;
  const int C = 2 * sh.Hk * sh.Dk + sh.Hv * sh.Dv;
  const int Vw = sh.Hv * sh.Dv;
  const int Wtot = C + Vw;
  const int ch = blk * sh.Dk + d4;
  __nv_bfloat16* dst = isQ ? qnOut : knOut;

  if (first == sh.T || t1 <= first) {
    for (int t = t0; t < t1; ++t) {
      *reinterpret_cast<uint2*>(dst + ((baseBT + t) * sh.Hk + h) * sh.Dk + d4) = make_uint2(0u, 0u);
    }
    return;
  }

  const float4 w0 = *reinterpret_cast<const float4*>(convW + static_cast<size_t>(0) * C + ch);
  const float4 w1 = *reinterpret_cast<const float4*>(convW + static_cast<size_t>(1) * C + ch);
  const float4 w2 = *reinterpret_cast<const float4*>(convW + static_cast<size_t>(2) * C + ch);
  const float4 w3 = *reinterpret_cast<const float4*>(convW + static_cast<size_t>(3) * C + ch);
  const float4 sb = *reinterpret_cast<const float4*>(scaleB + ch);
  const float qFactor = isQ ? rsqrtf(static_cast<float>(sh.Dk)) : 1.0f;

  const int slot = cm.committed ? cm.rows[b * 3] : slots[baseBT + first];
  const bool reset = positions[baseBT + first] == 0;
  const int count = (cm.committed && !reset) ? cm.rows[b * 3 + 2] : 0;

  const int startT = max(t0, first);
  for (int t = t0; t < startT; ++t) {
    *reinterpret_cast<uint2*>(dst + ((baseBT + t) * sh.Hk + h) * sh.Dk + d4) = make_uint2(0u, 0u);
  }

  float4 win[3];
  const int startLi = startT - first;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int idx = startLi - 3 + j;
    if (idx < 0) {
      win[j] = reset ? make_float4(0.f, 0.f, 0.f, 0.f) : cconv::LoadHist4(pool, cm, slot, count, 3, C, ch, idx + 3);
    } else {
      const size_t row = baseBT + first + idx;
      const float sa = scaleA[row];
      const float4 r4 = cconv::UnpackBf16x4(*reinterpret_cast<const uint2*>(rawQkvz + row * Wtot + ch));
      win[j] = make_float4(r4.x * sa * sb.x, r4.y * sa * sb.y, r4.z * sa * sb.z, r4.w * sa * sb.w);
    }
  }

  for (int t = startT; t < t1; ++t) {
    const size_t row = baseBT + t;
    const float sa = scaleA[row];
    const float4 r4 = cconv::UnpackBf16x4(*reinterpret_cast<const uint2*>(rawQkvz + row * Wtot + ch));
    const float4 cur = make_float4(r4.x * sa * sb.x, r4.y * sa * sb.y, r4.z * sa * sb.z, r4.w * sa * sb.w);
    const float a0 = Silu(fmaf(w3.x, cur.x, fmaf(w2.x, win[2].x, fmaf(w1.x, win[1].x, w0.x * win[0].x))));
    const float a1 = Silu(fmaf(w3.y, cur.y, fmaf(w2.y, win[2].y, fmaf(w1.y, win[1].y, w0.y * win[0].y))));
    const float a2 = Silu(fmaf(w3.z, cur.z, fmaf(w2.z, win[2].z, fmaf(w1.z, win[1].z, w0.z * win[0].z))));
    const float a3 = Silu(fmaf(w3.w, cur.w, fmaf(w2.w, win[2].w, fmaf(w1.w, win[1].w, w0.w * win[0].w))));
    win[0] = win[1];
    win[1] = win[2];
    win[2] = cur;

    float sq = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    const float inv = rsqrtf(sq + 1e-6f) * qFactor;
    *reinterpret_cast<uint2*>(dst + (row * sh.Hk + h) * sh.Dk + d4) =
        cconv::PackBf16x4(make_float4(a0 * inv, a1 * inv, a2 * inv, a3 * inv));
  }
}

// Grid (ceil((Vw / 4) / 256), ceil(T / 64), B), blockDim = 256:
// Vectorized 4-channel K=4 conv + SiLU for V only (cols 2*Hk*Dk .. C-1) -> ~36 regs, high occupancy.
__global__ void __launch_bounds__(kThreads) GdnPrepVKernel(
    const __nv_bfloat16* __restrict__ rawQkvz,
    const float* __restrict__ scaleA,
    const float* __restrict__ scaleB,
    const float* __restrict__ convW,
    const float* __restrict__ pool,
    const int* __restrict__ slots,
    const int* __restrict__ positions,
    __nv_bfloat16* __restrict__ vOut,
    Shape sh,
    cconv::Commit cm)
{
  __shared__ int s_first;
  const int v4 = (blockIdx.x * kThreads + threadIdx.x) * 4;
  const int t0 = blockIdx.y * kVzTimeTile;
  const int t1 = min(t0 + kVzTimeTile, sh.T);
  const int b = blockIdx.z;

  if (threadIdx.x == 0) s_first = cconv::FindFirstLive(slots, b, sh.T);
  __syncthreads();

  const int Vw = sh.Hv * sh.Dv;
  if (v4 >= Vw) return;

  const int kw2 = 2 * sh.Hk * sh.Dk;
  const int C = kw2 + Vw;
  const int Wtot = C + Vw;
  const int chV = kw2 + v4;
  const size_t baseBT = static_cast<size_t>(b) * sh.T;

  const int first = s_first;
  if (first == sh.T || t1 <= first) {
    for (int t = t0; t < t1; ++t) {
      *reinterpret_cast<uint2*>(vOut + (baseBT + t) * Vw + v4) = make_uint2(0u, 0u);
    }
    return;
  }

  const float4 w0 = *reinterpret_cast<const float4*>(convW + static_cast<size_t>(0) * C + chV);
  const float4 w1 = *reinterpret_cast<const float4*>(convW + static_cast<size_t>(1) * C + chV);
  const float4 w2 = *reinterpret_cast<const float4*>(convW + static_cast<size_t>(2) * C + chV);
  const float4 w3 = *reinterpret_cast<const float4*>(convW + static_cast<size_t>(3) * C + chV);
  const float4 sbV = *reinterpret_cast<const float4*>(scaleB + chV);

  const int slot = cm.committed ? cm.rows[b * 3] : slots[baseBT + first];
  const bool reset = positions[baseBT + first] == 0;
  const int count = (cm.committed && !reset) ? cm.rows[b * 3 + 2] : 0;

  const int startT = max(t0, first);
  for (int t = t0; t < startT; ++t) {
    *reinterpret_cast<uint2*>(vOut + (baseBT + t) * Vw + v4) = make_uint2(0u, 0u);
  }

  float4 win[3];
  const int startLi = startT - first;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int idx = startLi - 3 + j;
    if (idx < 0) {
      win[j] = reset ? make_float4(0.f, 0.f, 0.f, 0.f) : cconv::LoadHist4(pool, cm, slot, count, 3, C, chV, idx + 3);
    } else {
      const size_t row = baseBT + first + idx;
      const float sa = scaleA[row];
      const float4 rv = cconv::UnpackBf16x4(*reinterpret_cast<const uint2*>(rawQkvz + row * Wtot + chV));
      win[j] = make_float4(rv.x * sa * sbV.x, rv.y * sa * sbV.y, rv.z * sa * sbV.z, rv.w * sa * sbV.w);
    }
  }

  for (int t = startT; t < t1; ++t) {
    const size_t row = baseBT + t;
    const float sa = scaleA[row];
    const float4 rv = cconv::UnpackBf16x4(*reinterpret_cast<const uint2*>(rawQkvz + row * Wtot + chV));
    const float4 cur = make_float4(rv.x * sa * sbV.x, rv.y * sa * sbV.y, rv.z * sa * sbV.z, rv.w * sa * sbV.w);
    const float a0 = Silu(fmaf(w3.x, cur.x, fmaf(w2.x, win[2].x, fmaf(w1.x, win[1].x, w0.x * win[0].x))));
    const float a1 = Silu(fmaf(w3.y, cur.y, fmaf(w2.y, win[2].y, fmaf(w1.y, win[1].y, w0.y * win[0].y))));
    const float a2 = Silu(fmaf(w3.z, cur.z, fmaf(w2.z, win[2].z, fmaf(w1.z, win[1].z, w0.z * win[0].z))));
    const float a3 = Silu(fmaf(w3.w, cur.w, fmaf(w2.w, win[2].w, fmaf(w1.w, win[1].w, w0.w * win[0].w))));
    *reinterpret_cast<uint2*>(vOut + row * Vw + v4) = cconv::PackBf16x4(make_float4(a0, a1, a2, a3));
    win[0] = win[1];
    win[1] = win[2];
    win[2] = cur;
  }
}

// Pure streaming 16B-vectorized scale for Z (cols C .. C+Vw-1): grid (ceil((Vw/8)/256), R), 256 threads.
__global__ void __launch_bounds__(kThreads) GdnPrepZKernel(
    const __nv_bfloat16* __restrict__ rawQkvz,
    const float* __restrict__ scaleA,
    const float* __restrict__ scaleB,
    __nv_bfloat16* __restrict__ zOut,
    int R, int C, int Vw)
{
  const int r = blockIdx.y;
  const int z8 = (blockIdx.x * kThreads + threadIdx.x) * 8;
  if (z8 >= Vw) return;
  const int Wtot = C + Vw;
  const float sa = scaleA[r];
  const uint4 raw = *reinterpret_cast<const uint4*>(rawQkvz + static_cast<size_t>(r) * Wtot + C + z8);
  const float4 sb0 = *reinterpret_cast<const float4*>(scaleB + C + z8);
  const float4 sb1 = *reinterpret_cast<const float4*>(scaleB + C + z8 + 4);
  const float4 f0 = cconv::UnpackBf16x4(make_uint2(raw.x, raw.y));
  const float4 f1 = cconv::UnpackBf16x4(make_uint2(raw.z, raw.w));
  const uint2 p0 = cconv::PackBf16x4(make_float4(f0.x * sa * sb0.x, f0.y * sa * sb0.y, f0.z * sa * sb0.z, f0.w * sa * sb0.w));
  const uint2 p1 = cconv::PackBf16x4(make_float4(f1.x * sa * sb1.x, f1.y * sa * sb1.y, f1.z * sa * sb1.z, f1.w * sa * sb1.w));
  *reinterpret_cast<uint4*>(zOut + static_cast<size_t>(r) * Vw + z8) = make_uint4(p0.x, p0.y, p1.x, p1.y);
}

// Fallback for Vw % 8 != 0 (Vw % 4 == 0).
__global__ void __launch_bounds__(kThreads) GdnPrepZ4Kernel(
    const __nv_bfloat16* __restrict__ rawQkvz,
    const float* __restrict__ scaleA,
    const float* __restrict__ scaleB,
    __nv_bfloat16* __restrict__ zOut,
    int R, int C, int Vw)
{
  const int r = blockIdx.y;
  const int z4 = (blockIdx.x * kThreads + threadIdx.x) * 4;
  if (z4 >= Vw) return;
  const int Wtot = C + Vw;
  const float sa = scaleA[r];
  const float4 sb = *reinterpret_cast<const float4*>(scaleB + C + z4);
  const float4 f = cconv::UnpackBf16x4(*reinterpret_cast<const uint2*>(rawQkvz + static_cast<size_t>(r) * Wtot + C + z4));
  *reinterpret_cast<uint2*>(zOut + static_cast<size_t>(r) * Vw + z4) =
      cconv::PackBf16x4(make_float4(f.x * sa * sb.x, f.y * sa * sb.y, f.z * sa * sb.z, f.w * sa * sb.w));
}

// Grid (ceil(C / 256), B), blockDim = 256: updates pool[slot, 0..2, ch] with scaled rawQkvz.
__global__ void __launch_bounds__(kThreads) GdnPrepUpdatePoolKernel(
    const __nv_bfloat16* __restrict__ rawQkvz,
    const float* __restrict__ scaleA,
    const float* __restrict__ scaleB,
    float* __restrict__ pool,
    const int* __restrict__ slots,
    const int* __restrict__ positions,
    Shape sh,
    cconv::Commit cm)
{
  __shared__ int s_first;
  const int ch = blockIdx.x * kThreads + threadIdx.x;
  const int b = blockIdx.y;
  if (threadIdx.x == 0) s_first = cconv::FindFirstLive(slots, b, sh.T);
  __syncthreads();
  const int C = 2 * sh.Hk * sh.Dk + sh.Hv * sh.Dv;
  if (ch >= C) return;

  const int first = s_first;
  if (first == sh.T) return;

  const int Wtot = C + sh.Hv * sh.Dv;
  const size_t baseBT = static_cast<size_t>(b) * sh.T;
  const int nLive = sh.T - first;
  const int slot = cm.committed ? cm.rows[b * 3] : slots[baseBT + first];
  const bool reset = positions[baseBT + first] == 0;
  const int count = (cm.committed && !reset) ? cm.rows[b * 3 + 2] : 0;
  const float sb = scaleB[ch];

  float nextH[3];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int idx = nLive - 3 + j;
    if (idx < 0) {
      nextH[j] = reset ? 0.f : cconv::LoadHist(pool, cm, slot, count, 3, C, ch, idx + 3);
    } else {
      const size_t row = baseBT + first + idx;
      nextH[j] = __bfloat162float(rawQkvz[row * Wtot + ch]) * scaleA[row] * sb;
    }
  }
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    pool[(static_cast<size_t>(slot) * 3 + j) * C + ch] = nextH[j];
  }
}

inline cudaError_t Launch(
    const __nv_bfloat16* rawQkvz, const float* scaleA, const float* scaleB, const float* convW,
    float* pool, const int* slots, const int* positions,
    __nv_bfloat16* qnOut, __nv_bfloat16* knOut, __nv_bfloat16* vOut, __nv_bfloat16* zOut,
    const Shape& sh, cudaStream_t stream, cconv::Commit cm = {})
{
  const int Vw = sh.Hv * sh.Dv;
  const int C = 2 * sh.Hk * sh.Dk + Vw;
  if (sh.Dk != 128 || (Vw & 3) != 0 || sh.T < 1 || sh.B < 1) return cudaErrorInvalidValue;
  const int qkHeadBlocks = (2 * sh.Hk + 3) / 4;
  const int qkTimeTiles = (sh.T + kQkTimeTile - 1) / kQkTimeTile;
  GdnPrepQkKernel<<<dim3(qkHeadBlocks, qkTimeTiles, sh.B), 128, 0, stream>>>(
      rawQkvz, scaleA, scaleB, convW, pool, slots, positions, qnOut, knOut, sh, cm);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return e;
  const int vBlocks = ((Vw >> 2) + kThreads - 1) / kThreads;
  const int vTimeTiles = (sh.T + kVzTimeTile - 1) / kVzTimeTile;
  GdnPrepVKernel<<<dim3(vBlocks, vTimeTiles, sh.B), kThreads, 0, stream>>>(
      rawQkvz, scaleA, scaleB, convW, pool, slots, positions, vOut, sh, cm);
  e = cudaGetLastError();
  if (e != cudaSuccess) return e;
  const int R = sh.B * sh.T;
  if ((Vw & 7) == 0) {
    const int zBlocks = ((Vw >> 3) + kThreads - 1) / kThreads;
    GdnPrepZKernel<<<dim3(zBlocks, R), kThreads, 0, stream>>>(rawQkvz, scaleA, scaleB, zOut, R, C, Vw);
  } else {
    const int zBlocks = ((Vw >> 2) + kThreads - 1) / kThreads;
    GdnPrepZ4Kernel<<<dim3(zBlocks, R), kThreads, 0, stream>>>(rawQkvz, scaleA, scaleB, zOut, R, C, Vw);
  }
  e = cudaGetLastError();
  if (e != cudaSuccess) return e;
  GdnPrepUpdatePoolKernel<<<dim3((C + kThreads - 1) / kThreads, sh.B), kThreads, 0, stream>>>(
      rawQkvz, scaleA, scaleB, pool, slots, positions, sh, cm);
  return cudaGetLastError();
}

}  // namespace gdn_prep

namespace gdn_out {

struct Shape {
  int R, Hv, Dv;
  float eps = 1e-6f;
  bool doNorm = true;
  bool sigmoidGate = false;
};

constexpr int kThreads = 256;

template <typename T>
__device__ __forceinline__ float4 Load4F(const T* p);
template <>
__device__ __forceinline__ float4 Load4F<float>(const float* p) { return *reinterpret_cast<const float4*>(p); }
template <>
__device__ __forceinline__ float4 Load4F<__nv_bfloat16>(const __nv_bfloat16* p)
{
  return cconv::UnpackBf16x4(*reinterpret_cast<const uint2*>(p));
}

template <typename T>
__device__ __forceinline__ float Load1F(const T* p);
template <>
__device__ __forceinline__ float Load1F<float>(const float* p) { return *p; }
template <>
__device__ __forceinline__ float Load1F<__nv_bfloat16>(const __nv_bfloat16* p) { return __bfloat162float(*p); }

__device__ __forceinline__ float GateAct(float z, bool sig)
{
  const float s = 1.0f / (1.0f + __expf(-z));
  return sig ? s : (z * s);
}

__device__ __forceinline__ uint32_t PackFp8x4(float a, float b, float c, float d, float invScale)
{
  const __nv_fp8_e4m3 q0(a * invScale);
  const __nv_fp8_e4m3 q1(b * invScale);
  const __nv_fp8_e4m3 q2(c * invScale);
  const __nv_fp8_e4m3 q3(d * invScale);
  return static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&q0)) |
         (static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&q1)) << 8) |
         (static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&q2)) << 16) |
         (static_cast<uint32_t>(*reinterpret_cast<const uint8_t*>(&q3)) << 24);
}

// Fast single-pass kernel for Qwen4 GDN output (Hv == 32, Dv == 128, doNorm == true):
// grid = R, 256 threads = 8 warps. Each warp handles 4 heads (1 head = 32 lanes * 4 elems),
// holding all 16 gated values in registers -> 1 __syncthreads(), ~36 regs, STACK:0.
template <typename OT, typename ZT, typename WT, bool SIGMOID>
__global__ void __launch_bounds__(kThreads) GdnOutNormFp8Hv32Dv128Kernel(
    const OT* __restrict__ o,
    const ZT* __restrict__ z,
    const WT* __restrict__ w,
    uint8_t* __restrict__ outFp8,
    float* __restrict__ aScale,
    Shape sh)
{
  __shared__ float s_red[8];
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int d4 = lane << 2;
  const float4 wv = Load4F(w + d4);
  const size_t rowBase = static_cast<size_t>(r) * 32 * 128;

  float reg[4][4];
  float localMax = 0.f;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int h = warp + it * 8;
    const size_t off = rowBase + static_cast<size_t>(h) * 128 + d4;
    const float4 ov = Load4F(o + off);
    const float4 zv = Load4F(z + off);
    float sq = ov.x * ov.x + ov.y * ov.y + ov.z * ov.z + ov.w * ov.w;
#pragma unroll
    for (int offW = 16; offW > 0; offW >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, offW);
    const float ir = rsqrtf(sq * (1.0f / 128.0f) + sh.eps);
    const float g0 = ov.x * ir * wv.x * GateAct(zv.x, SIGMOID);
    const float g1 = ov.y * ir * wv.y * GateAct(zv.y, SIGMOID);
    const float g2 = ov.z * ir * wv.z * GateAct(zv.z, SIGMOID);
    const float g3 = ov.w * ir * wv.w * GateAct(zv.w, SIGMOID);
    reg[it][0] = g0; reg[it][1] = g1; reg[it][2] = g2; reg[it][3] = g3;
    localMax = fmaxf(localMax, fmaxf(fmaxf(fabsf(g0), fabsf(g1)), fmaxf(fabsf(g2), fabsf(g3))));
  }
#pragma unroll
  for (int offW = 16; offW > 0; offW >>= 1) localMax = fmaxf(localMax, __shfl_xor_sync(0xffffffffu, localMax, offW));
  if (lane == 0) s_red[warp] = localMax;
  __syncthreads();
  if (tid == 0) {
    float rm = 0.f;
#pragma unroll
    for (int ww = 0; ww < 8; ++ww) rm = fmaxf(rm, s_red[ww]);
    const float safeMax = fmaxf(rm, 1e-12f);
    aScale[r] = safeMax / 447.5f;
    s_red[0] = 447.5f / safeMax;
  }
  __syncthreads();
  const float invScale = s_red[0];
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int h = warp + it * 8;
    const size_t off = rowBase + static_cast<size_t>(h) * 128 + d4;
    *reinterpret_cast<uint32_t*>(outFp8 + off) =
        PackFp8x4(reg[it][0], reg[it][1], reg[it][2], reg[it][3], invScale);
  }
}

// Fast single-pass kernel for no-norm attention output gate (e.g. W = 4096, sigmoid(z) * o -> FP8):
// grid = R, 256 threads. Handles any W <= 4096 multiple of 4 in registers (<= 16 regs/thread).
template <typename OT, typename ZT, bool SIGMOID>
__global__ void __launch_bounds__(kThreads) GdnOutGateFp8FastKernel(
    const OT* __restrict__ o,
    const ZT* __restrict__ z,
    uint8_t* __restrict__ outFp8,
    float* __restrict__ aScale,
    int W)
{
  __shared__ float s_red[8];
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const size_t rowBase = static_cast<size_t>(r) * W;
  const int chunks4 = W >> 2;  // <= 1024 -> <= 4 iters per thread
  float reg[4][4];
  float localMax = 0.f;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx4 = tid + it * kThreads;
    if (idx4 < chunks4) {
      const size_t off = rowBase + (idx4 << 2);
      const float4 ov = Load4F(o + off);
      const float4 zv = Load4F(z + off);
      const float g0 = ov.x * GateAct(zv.x, SIGMOID);
      const float g1 = ov.y * GateAct(zv.y, SIGMOID);
      const float g2 = ov.z * GateAct(zv.z, SIGMOID);
      const float g3 = ov.w * GateAct(zv.w, SIGMOID);
      reg[it][0] = g0; reg[it][1] = g1; reg[it][2] = g2; reg[it][3] = g3;
      localMax = fmaxf(localMax, fmaxf(fmaxf(fabsf(g0), fabsf(g1)), fmaxf(fabsf(g2), fabsf(g3))));
    }
  }
#pragma unroll
  for (int offW = 16; offW > 0; offW >>= 1) localMax = fmaxf(localMax, __shfl_xor_sync(0xffffffffu, localMax, offW));
  if (lane == 0) s_red[warp] = localMax;
  __syncthreads();
  if (tid == 0) {
    float rm = 0.f;
#pragma unroll
    for (int ww = 0; ww < 8; ++ww) rm = fmaxf(rm, s_red[ww]);
    const float safeMax = fmaxf(rm, 1e-12f);
    aScale[r] = safeMax / 447.5f;
    s_red[0] = 447.5f / safeMax;
  }
  __syncthreads();
  const float invScale = s_red[0];
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx4 = tid + it * kThreads;
    if (idx4 < chunks4) {
      const size_t off = rowBase + (idx4 << 2);
      *reinterpret_cast<uint32_t*>(outFp8 + off) =
          PackFp8x4(reg[it][0], reg[it][1], reg[it][2], reg[it][3], invScale);
    }
  }
}

// Generic 2-pass fallback for any (Hv, Dv, doNorm, sigmoidGate).
template <typename OT, typename ZT, typename WT>
__global__ void __launch_bounds__(kThreads) GdnOutNormFp8GenericKernel(
    const OT* __restrict__ o,
    const ZT* __restrict__ z,
    const WT* __restrict__ w,
    uint8_t* __restrict__ outFp8,
    float* __restrict__ aScale,
    Shape sh)
{
  __shared__ float s_red[8];
  __shared__ float s_invRms[64];
  const int r = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int W = sh.Hv * sh.Dv;
  const size_t rowBase = static_cast<size_t>(r) * W;

  if (sh.doNorm) {
    for (int h = 0; h < sh.Hv; ++h) {
      float sq = 0.f;
      for (int d = tid; d < sh.Dv; d += kThreads) {
        const float ov = Load1F(o + rowBase + static_cast<size_t>(h) * sh.Dv + d);
        sq = fmaf(ov, ov, sq);
      }
#pragma unroll
      for (int offW = 16; offW > 0; offW >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, offW);
      if (lane == 0) s_red[warp] = sq;
      __syncthreads();
      if (tid == 0) {
        float tot = 0.f;
        for (int ww = 0; ww < 8; ++ww) tot += s_red[ww];
        s_invRms[h] = rsqrtf(tot / static_cast<float>(sh.Dv) + sh.eps);
      }
      __syncthreads();
    }
  }

  float localMax = 0.f;
  for (int i = tid; i < W; i += kThreads) {
    const int h = i / sh.Dv, d = i % sh.Dv;
    float v = Load1F(o + rowBase + i);
    if (sh.doNorm) v *= s_invRms[h] * Load1F(w + d);
    v *= GateAct(Load1F(z + rowBase + i), sh.sigmoidGate);
    localMax = fmaxf(localMax, fabsf(v));
  }
#pragma unroll
  for (int offW = 16; offW > 0; offW >>= 1) localMax = fmaxf(localMax, __shfl_xor_sync(0xffffffffu, localMax, offW));
  if (lane == 0) s_red[warp] = localMax;
  __syncthreads();
  if (tid == 0) {
    float rm = 0.f;
    for (int ww = 0; ww < 8; ++ww) rm = fmaxf(rm, s_red[ww]);
    const float safeMax = fmaxf(rm, 1e-12f);
    aScale[r] = safeMax / 447.5f;
    s_red[0] = 447.5f / safeMax;
  }
  __syncthreads();
  const float invScale = s_red[0];
  for (int i = tid; i < W; i += kThreads) {
    const int h = i / sh.Dv, d = i % sh.Dv;
    float v = Load1F(o + rowBase + i);
    if (sh.doNorm) v *= s_invRms[h] * Load1F(w + d);
    v *= GateAct(Load1F(z + rowBase + i), sh.sigmoidGate);
    const __nv_fp8_e4m3 q(v * invScale);
    outFp8[rowBase + i] = *reinterpret_cast<const uint8_t*>(&q);
  }
}

template <typename OT, typename ZT, typename WT>
inline cudaError_t LaunchImpl(
    const OT* o, const ZT* z, const WT* w, uint8_t* outFp8, float* aScale,
    const Shape& sh, cudaStream_t stream)
{
  const int W = sh.Hv * sh.Dv;
  if (sh.doNorm && sh.Hv == 32 && sh.Dv == 128) {
    if (sh.sigmoidGate) {
      GdnOutNormFp8Hv32Dv128Kernel<OT, ZT, WT, true><<<sh.R, kThreads, 0, stream>>>(o, z, w, outFp8, aScale, sh);
    } else {
      GdnOutNormFp8Hv32Dv128Kernel<OT, ZT, WT, false><<<sh.R, kThreads, 0, stream>>>(o, z, w, outFp8, aScale, sh);
    }
  } else if (!sh.doNorm && (W & 3) == 0 && W <= 4096) {
    if (sh.sigmoidGate) {
      GdnOutGateFp8FastKernel<OT, ZT, true><<<sh.R, kThreads, 0, stream>>>(o, z, outFp8, aScale, W);
    } else {
      GdnOutGateFp8FastKernel<OT, ZT, false><<<sh.R, kThreads, 0, stream>>>(o, z, outFp8, aScale, W);
    }
  } else {
    if (sh.doNorm && sh.Hv > 64) return cudaErrorInvalidValue;
    GdnOutNormFp8GenericKernel<OT, ZT, WT><<<sh.R, kThreads, 0, stream>>>(o, z, w, outFp8, aScale, sh);
  }
  return cudaGetLastError();
}

inline cudaError_t Launch(
    const void* o, bool oBf16, const void* z, bool zBf16, const void* w, bool wBf16,
    uint8_t* outFp8, float* aScale, const Shape& sh, cudaStream_t stream)
{
  if (sh.R < 1 || sh.Hv < 1 || sh.Dv < 1) return cudaErrorInvalidValue;
  auto dispatchW = [&](auto oTag, auto zTag) -> cudaError_t {
    using OT = decltype(oTag);
    using ZT = decltype(zTag);
    if (wBf16) {
      return LaunchImpl<OT, ZT, __nv_bfloat16>(
          static_cast<const OT*>(o), static_cast<const ZT*>(z), static_cast<const __nv_bfloat16*>(w),
          outFp8, aScale, sh, stream);
    }
    return LaunchImpl<OT, ZT, float>(
        static_cast<const OT*>(o), static_cast<const ZT*>(z), static_cast<const float*>(w),
        outFp8, aScale, sh, stream);
  };
  if (oBf16 && zBf16) return dispatchW(__nv_bfloat16{}, __nv_bfloat16{});
  if (oBf16 && !zBf16) return dispatchW(__nv_bfloat16{}, float{});
  if (!oBf16 && zBf16) return dispatchW(float{}, __nv_bfloat16{});
  return dispatchW(float{}, float{});
}

}  // namespace gdn_out
