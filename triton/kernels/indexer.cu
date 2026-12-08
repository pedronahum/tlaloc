// tlaloc_indexer_topk: the selection of query-selective sparse attention (INDEXER_TOPK,
// io.tlaloc.ir.IndexerTopkAttrs) in two kernels, in place of XLA's form (the whole page
// window gathered, a [rows, heads, chunks] product and two sorts of every row's scores).
//
//   ScoreKernel   grid (ceil(C / kTile), Tb): a block reads the pooled keys of kTile chunks
//                 of one table (the key at each chunk's last position) into shared memory,
//                 and for each row of the table lane j scores chunk j of the tile:
//                 scale * sum over heads of relu(q[h] . key), f32 products and sums.
//                 Chunks not complete (past seqLens / chunk) score -inf.
//   SelectKernel  a block per row: the top_k largest of the row's complete chunks by a
//                 radix select over the scores' order-preserving 32-bit keys (four passes
//                 of 8 bits), then the chunks above the k-th largest kept, and of those equal
//                 to it the lowest in chunk order (ties keep the lower chunk, as the
//                 reference's stable order does); every complete chunk when there are at
//                 most top_k; and the incomplete chunk at the end.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace indexer {

constexpr int kThreads = 256;
constexpr int kTile = 32;          // chunks per score block: one per lane
constexpr int kRowTile = 64;       // query rows per score block (parallelizes prefill across SMs)
constexpr int kMaxHeads = 8;
constexpr int kMaxDim = 256;
constexpr int kSelectThreads = 1024;

struct Shape {
  int R = 0, H = 0, D = 0, bs = 0, Tb = 0, M = 0, C = 0, chunk = 0, topK = 0;
  float scale = 1.f;
};

// Grid (ceil(C / kTile), ceil(Qr / kRowTile), Tb), kThreads threads. Shared memory: the tile's
// keys transposed [D][kTile + 1] (zero bank conflicts across lanes) and each warp's row of
// queries [H][D]. Blocks past every row's complete chunks, or whose rows all have complete <= topK
// (SelectKernel ignores scores when complete <= topK), exit immediately.
__global__ void __launch_bounds__(kThreads) ScoreKernel(
    const float* __restrict__ q, const float* __restrict__ keys, const int* __restrict__ tables,
    const int* __restrict__ lens, float* __restrict__ scores, Shape sh)
{
  extern __shared__ float smem[];
  __shared__ int s_maxComplete;
  const int tile = blockIdx.x, rowTile = blockIdx.y, t = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int D = sh.D, Qr = sh.R / sh.Tb;
  const int rStart = rowTile * kRowTile;
  const int rEnd = min(rStart + kRowTile, Qr);
  const int c0 = tile * kTile;
  if (tid == 0) s_maxComplete = 0;
  __syncthreads();
  int localMax = 0;
  for (int i = rStart + tid; i < rEnd; i += kThreads) {
    const int comp = lens[t * Qr + i] / sh.chunk;
    if (comp > localMax) localMax = comp;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) localMax = max(localMax, __shfl_xor_sync(0xffffffffu, localMax, o));
  if (lane == 0 && localMax > 0) atomicMax(&s_maxComplete, localMax);
  __syncthreads();
  const int maxComplete = s_maxComplete;
  if (maxComplete <= sh.topK || c0 >= maxComplete) return;

  constexpr int kStride = kTile + 1;
  float* ks = smem;                                       // [D][kTile + 1]
  float* qs = smem + D * kStride + warp * sh.H * D;       // this warp's [H][D]
  for (int e = tid; e < kTile * D; e += kThreads) {
    const int j = e / D, d = e % D, c = c0 + j;
    float v = 0.f;
    if (c < sh.C && c < maxComplete) {
      const int pos = c * sh.chunk + sh.chunk - 1;
      const size_t slot = static_cast<size_t>(tables[t * sh.M + pos / sh.bs]) * sh.bs + pos % sh.bs;
      v = keys[slot * D + d];
    }
    ks[d * kStride + j] = v;
  }
  __syncthreads();
  const int c = c0 + lane;
  const bool vec4 = (D & 3) == 0;
  for (int i = rStart + warp; i < rEnd; i += kThreads / 32) {
    const int row = t * Qr + i;
    const int complete = lens[row] / sh.chunk;
    if (complete <= sh.topK || c0 >= complete) continue;
    for (int e = lane; e < sh.H * D; e += 32) qs[e] = q[static_cast<size_t>(row) * sh.H * D + e];
    __syncwarp();
    if (c < sh.C && c < complete) {
      float total = 0.f;
      if (vec4) {
        const int D4 = D >> 2;
        for (int h = 0; h < sh.H; ++h) {
          float dot = 0.f;
          const float4* q4 = reinterpret_cast<const float4*>(qs + h * D);
          const float* kp = ks + lane;
          for (int d4 = 0; d4 < D4; ++d4) {
            const float4 qv = q4[d4];
            const int base = (d4 << 2) * kStride;
            dot = fmaf(qv.x, kp[base], dot);
            dot = fmaf(qv.y, kp[base + kStride], dot);
            dot = fmaf(qv.z, kp[base + 2 * kStride], dot);
            dot = fmaf(qv.w, kp[base + 3 * kStride], dot);
          }
          total += fmaxf(dot, 0.f);
        }
      } else {
        for (int h = 0; h < sh.H; ++h) {
          float dot = 0.f;
          const float* qh = qs + h * D;
          for (int d = 0; d < D; ++d) dot = fmaf(qh[d], ks[d * kStride + lane], dot);
          total += fmaxf(dot, 0.f);
        }
      }
      scores[static_cast<size_t>(row) * sh.C + c] = total * sh.scale;
    } else if (c < sh.C) {
      scores[static_cast<size_t>(row) * sh.C + c] = -INFINITY;
    }
    __syncwarp();
  }
}

// A float's order as an unsigned integer: larger floats, larger keys.
__device__ __forceinline__ uint32_t OrderKey(float f)
{
  const uint32_t b = __float_as_uint(f);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// A block per row, kSelectThreads threads.
__global__ void __launch_bounds__(kSelectThreads) SelectKernel(
    const float* __restrict__ scores, const int* __restrict__ lens, int* __restrict__ keep, Shape sh)
{
  __shared__ unsigned int hist[256];
  __shared__ uint32_t s_prefix;
  __shared__ int s_need;
  __shared__ int s_warp[kSelectThreads / 32];
  __shared__ int s_base;
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* x = scores + static_cast<size_t>(row) * sh.C;
  int* out = keep + static_cast<size_t>(row) * sh.C;
  const int len = lens[row];
  const int complete = min(len / sh.chunk, sh.C);
  const bool tail = len % sh.chunk != 0 && complete < sh.C;
  if (complete <= sh.topK) {
    for (int c = tid; c < sh.C; c += kSelectThreads) out[c] = c < complete || (tail && c == complete) ? 1 : 0;
    return;
  }
  // The k-th largest key: four passes of 8 bits from the top.
  uint32_t prefix = 0, mask = 0;
  int need = sh.topK;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = tid; i < 256; i += kSelectThreads) hist[i] = 0;
    __syncthreads();
    for (int c = tid; c < complete; c += kSelectThreads) {
      const uint32_t k = OrderKey(x[c]);
      if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 0xFF], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      int above = 0, b = 255;
      for (; b > 0; --b) {
        if (above + static_cast<int>(hist[b]) >= need) break;
        above += hist[b];
      }
      s_prefix = prefix | (static_cast<uint32_t>(b) << shift);
      s_need = need - above;
    }
    __syncthreads();
    prefix = s_prefix;
    need = s_need;
    mask |= 0xFFu << shift;
    __syncthreads();
  }
  // Keys above the threshold kept; of those equal to it, the first `need` in chunk order.
  if (tid == 0) s_base = 0;
  __syncthreads();
  for (int c0 = 0; c0 < sh.C; c0 += kSelectThreads) {
    const int c = c0 + tid;
    uint32_t k = 0;
    bool equal = false;
    if (c < complete) {
      k = OrderKey(x[c]);
      equal = k == prefix;
    }
    const unsigned ballot = __ballot_sync(0xffffffffu, equal);
    if (lane == 0) s_warp[warp] = __popc(ballot);
    __syncthreads();
    int before = s_base;
    for (int w = 0; w < warp; ++w) before += s_warp[w];
    before += __popc(ballot & ((1u << lane) - 1u));
    if (c < sh.C) {
      int v = 0;
      if (c < complete) v = k > prefix || (equal && before < need) ? 1 : 0;
      else if (tail && c == complete) v = 1;
      out[c] = v;
    }
    __syncthreads();
    if (tid == 0) {
      int sum = 0;
      for (int w = 0; w < kSelectThreads / 32; ++w) sum += s_warp[w];
      s_base += sum;
    }
    __syncthreads();
  }
}

// Tensor-core prefill scorer (BF16 m16n8k16 MMA, grid (ceil(C/32), ceil(Qr/64), Tb)):
// loads 32 chunk keys once into smem and scores 64 query rows per block across all H heads.
__device__ __forceinline__ uint32_t IdxFloat2ToBf16x2(float a, float b)
{
  const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ void IdxMmaBf16(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(kThreads) ScoreKernelBf16(
    const float* __restrict__ q, const float* __restrict__ keys, const int* __restrict__ tables,
    const int* __restrict__ lens, float* __restrict__ scores, Shape sh)
{
  extern __shared__ __align__(16) uint8_t raw[];
  __shared__ int s_maxComplete;
  const int tile = blockIdx.x, rowTile = blockIdx.y, t = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int D = sh.D, Qr = sh.R / sh.Tb;
  const int rStart = rowTile * kRowTile;
  const int rEnd = min(rStart + kRowTile, Qr);
  const int c0 = tile * kTile;
  if (tid == 0) s_maxComplete = 0;
  __syncthreads();
  int localMax = 0;
  for (int i = rStart + tid; i < rEnd; i += kThreads) {
    const int comp = lens[t * Qr + i] / sh.chunk;
    if (comp > localMax) localMax = comp;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) localMax = max(localMax, __shfl_xor_sync(0xffffffffu, localMax, o));
  if (lane == 0 && localMax > 0) atomicMax(&s_maxComplete, localMax);
  __syncthreads();
  const int maxComplete = s_maxComplete;
  if (maxComplete <= sh.topK || c0 >= maxComplete) return;

  const int kStride = D + 8;       // bf16 stride (kStride / 2 uint32s; D % 16 == 0 -> stride32 % 32 == 4 mod 8)
  const int s32 = kStride >> 1;
  __nv_bfloat16* ks = reinterpret_cast<__nv_bfloat16*>(raw);                // [32][kStride]
  __nv_bfloat16* qs = ks + kTile * kStride;                                 // [64][kStride]
  const uint32_t* k32 = reinterpret_cast<const uint32_t*>(ks);
  const uint32_t* q32 = reinterpret_cast<const uint32_t*>(qs);

  // Load 32 chunk keys into ks[32][kStride] bf16 (float4 -> uint2).
  const int D4 = D >> 2;
  for (int e = tid; e < kTile * D4; e += kThreads) {
    const int j = e / D4, d4 = (e % D4) << 2, c = c0 + j;
    uint2 packed = make_uint2(0u, 0u);
    if (c < sh.C && c < maxComplete) {
      const int pos = c * sh.chunk + sh.chunk - 1;
      const size_t slot = static_cast<size_t>(tables[t * sh.M + pos / sh.bs]) * sh.bs + pos % sh.bs;
      const float4 kv = *reinterpret_cast<const float4*>(keys + slot * D + d4);
      packed = make_uint2(IdxFloat2ToBf16x2(kv.x, kv.y), IdxFloat2ToBf16x2(kv.z, kv.w));
    }
    *reinterpret_cast<uint2*>(ks + j * kStride + d4) = packed;
  }
  __syncthreads();

  const int wm = warp >> 1, m0 = wm * 16;          // 4 M-tiles (64 rows)
  const int wn0 = (warp & 1) * 2;                  // 2 N-tiles per warp (32 chunks across 2 warps)
  const int r = lane >> 2, lc = lane & 3;
  float total[2][4] = {};

  for (int h = 0; h < sh.H; ++h) {
    for (int e = tid; e < kRowTile * D4; e += kThreads) {
      const int ri = e / D4, d4 = (e % D4) << 2;
      const int i = rStart + ri;
      uint2 packed = make_uint2(0u, 0u);
      if (i < rEnd) {
        const int row = t * Qr + i;
        const float4 qv = *reinterpret_cast<const float4*>(q + (static_cast<size_t>(row) * sh.H + h) * D + d4);
        packed = make_uint2(IdxFloat2ToBf16x2(qv.x, qv.y), IdxFloat2ToBf16x2(qv.z, qv.w));
      }
      *reinterpret_cast<uint2*>(qs + ri * kStride + d4) = packed;
    }
    __syncthreads();
    float dot[2][4] = {};
    for (int k0 = 0; k0 < D; k0 += 16) {
      const int k2 = k0 >> 1;
      const uint32_t a0 = q32[(m0 + r) * s32 + k2 + lc];
      const uint32_t a1 = q32[(m0 + r + 8) * s32 + k2 + lc];
      const uint32_t a2 = q32[(m0 + r) * s32 + k2 + lc + 4];
      const uint32_t a3 = q32[(m0 + r + 8) * s32 + k2 + lc + 4];
#pragma unroll
      for (int tn = 0; tn < 2; ++tn) {
        const int n0 = (wn0 + tn) * 8;
        const uint32_t b0 = k32[(n0 + r) * s32 + k2 + lc];
        const uint32_t b1 = k32[(n0 + r) * s32 + k2 + lc + 4];
        IdxMmaBf16(dot[tn], a0, a1, a2, a3, b0, b1);
      }
    }
#pragma unroll
    for (int tn = 0; tn < 2; ++tn) {
      total[tn][0] += fmaxf(dot[tn][0], 0.f);
      total[tn][1] += fmaxf(dot[tn][1], 0.f);
      total[tn][2] += fmaxf(dot[tn][2], 0.f);
      total[tn][3] += fmaxf(dot[tn][3], 0.f);
    }
    __syncthreads();
  }

  const int i0 = rStart + m0 + r, i1 = i0 + 8;
  const int row0 = t * Qr + i0, row1 = t * Qr + i1;
  const int comp0 = i0 < rEnd ? lens[row0] / sh.chunk : 0;
  const int comp1 = i1 < rEnd ? lens[row1] / sh.chunk : 0;
#pragma unroll
  for (int tn = 0; tn < 2; ++tn) {
    const int j0 = (wn0 + tn) * 8 + 2 * lc, j1 = j0 + 1;
    const int cA = c0 + j0, cB = c0 + j1;
    if (i0 < rEnd && comp0 > sh.topK) {
      if (cA < sh.C) scores[static_cast<size_t>(row0) * sh.C + cA] = cA < comp0 ? total[tn][0] * sh.scale : -INFINITY;
      if (cB < sh.C) scores[static_cast<size_t>(row0) * sh.C + cB] = cB < comp0 ? total[tn][1] * sh.scale : -INFINITY;
    }
    if (i1 < rEnd && comp1 > sh.topK) {
      if (cA < sh.C) scores[static_cast<size_t>(row1) * sh.C + cA] = cA < comp1 ? total[tn][2] * sh.scale : -INFINITY;
      if (cB < sh.C) scores[static_cast<size_t>(row1) * sh.C + cB] = cB < comp1 ? total[tn][3] * sh.scale : -INFINITY;
    }
  }
}

inline size_t ScoreSharedBytes(const Shape& sh)
{
  const size_t f32Bytes = sizeof(float) * (static_cast<size_t>(sh.D) * (kTile + 1) + static_cast<size_t>(kThreads / 32) * sh.H * sh.D);
  const size_t bf16Bytes = sizeof(__nv_bfloat16) * static_cast<size_t>(kTile + kRowTile) * (sh.D + 8);
  return f32Bytes > bf16Bytes ? f32Bytes : bf16Bytes;
}

inline cudaError_t Prepare()
{
  cudaError_t e = cudaFuncSetAttribute(ScoreKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
  if (e == cudaSuccess) e = cudaFuncSetAttribute(ScoreKernelBf16, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
  return e;
}

inline cudaError_t Launch(const float* q, const float* keys, const int* tables, const int* lens, int* keep, float* scores,
                          const Shape& sh, cudaStream_t stream)
{
  const int Qr = sh.R / sh.Tb;
  const int rowTiles = (Qr + kRowTile - 1) / kRowTile;
  if (Qr >= 128 && (sh.D & 15) == 0) {
    ScoreKernelBf16<<<dim3((sh.C + kTile - 1) / kTile, rowTiles, sh.Tb), kThreads, ScoreSharedBytes(sh), stream>>>(
        q, keys, tables, lens, scores, sh);
  } else {
    ScoreKernel<<<dim3((sh.C + kTile - 1) / kTile, rowTiles, sh.Tb), kThreads, ScoreSharedBytes(sh), stream>>>(
        q, keys, tables, lens, scores, sh);
  }
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return e;
  SelectKernel<<<sh.R, kSelectThreads, 0, stream>>>(scores, lens, keep, sh);
  return cudaGetLastError();
}

}  // namespace indexer
