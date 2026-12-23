// tlaloc_indexer_topk: the selection of query-selective sparse attention (INDEXER_TOPK,
// io.tlaloc.ir.IndexerTopkAttrs) in two kernels, in place of XLA's form (the whole page
// window gathered, a [rows, heads, chunks] product and two sorts of every row's scores).
//
//   ScoreKernel   grid (ceil(C / kTile), Tb): a block reads the pooled keys of kTile chunks
//                 of one table (the key at each chunk's last position) into shared memory,
//                 and for each row of the table lane j scores chunk j of the tile:
//                 scale * sum over heads of w[h] * relu(q[h] . key), f32 products and sums
//                 (w = 1 without the optional per-head weights, NemoChonk's DSA).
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
constexpr int kTile = 32;          // chunks per score tile
constexpr int kRowTile = 64;       // query rows per f32 score block
constexpr int kBf16RowTile = 32;   // query rows per bf16 score block (Q pinned in smem across kBf16ChunkTiles)
constexpr int kBf16ChunkTiles = 8; // 8 * 32 = 256 chunks per bf16 block -> 8x fewer Q reloads
constexpr int kMaxHeads = 8;
constexpr int kMaxDim = 256;
constexpr int kSelectThreads = 256;
constexpr int kSelectWarps = kSelectThreads / 32;

struct Shape {
  int R = 0, H = 0, D = 0, bs = 0, Tb = 0, M = 0, C = 0, chunk = 0, topK = 0;
  float scale = 1.f;
  bool bitpacked = false;
  // NemoChonk's DSA: per-head score weights [R, H] f32, applied AFTER the relu
  // (score = scale * sum_h w[r,h] * relu(q[r,h] . key)); null = the uniform Qwen4 sum.
  const float* weights = nullptr;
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
    // The row's per-head weights (DSA), applied after the relu; uniform otherwise.
    float wreg[kMaxHeads];
#pragma unroll
    for (int h = 0; h < kMaxHeads; ++h) wreg[h] = 1.f;
    if (sh.weights != nullptr) {
      for (int h = 0; h < sh.H; ++h) wreg[h] = __ldg(&sh.weights[static_cast<size_t>(row) * sh.H + h]);
    }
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
          total += wreg[h] * fmaxf(dot, 0.f);
        }
      } else {
        for (int h = 0; h < sh.H; ++h) {
          float dot = 0.f;
          const float* qh = qs + h * D;
          for (int d = 0; d < D; ++d) dot = fmaf(qh[d], ks[d * kStride + lane], dot);
          total += wreg[h] * fmaxf(dot, 0.f);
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

// A block per row, kSelectThreads (256 = 8 warps) threads. Each warp accumulates its
// own 256-bin histogram via __match_any_sync (zero shared-memory atomics) and merges
// across warps at the end of each pass. Once matching candidates drop to <= kMaxCand,
// they are compacted into shared memory so remaining radix passes do zero DRAM reads.
constexpr int kMaxCand = 2048;

template <bool BITPACKED = false>
__global__ void __launch_bounds__(kSelectThreads) SelectKernel(
    const float* __restrict__ scores, const int* __restrict__ lens, int* __restrict__ keep, Shape sh)
{
  __shared__ unsigned int hist[kSelectWarps][256];
  __shared__ uint32_t s_cand[kMaxCand];
  __shared__ int s_candCount;
  __shared__ uint32_t s_prefix;
  __shared__ int s_need;
  __shared__ int s_matchCount;
  __shared__ int s_warp[kSelectWarps];
  __shared__ int s_base;
  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* x = scores + static_cast<size_t>(row) * sh.C;
  const int keepWords = sh.C >> 5;
  int* out = BITPACKED ? nullptr : (keep + static_cast<size_t>(row) * sh.C);
  uint32_t* outBits = BITPACKED ? (reinterpret_cast<uint32_t*>(keep) + static_cast<size_t>(row) * keepWords) : nullptr;
  const int len = lens[row];
  const int complete = min(len / sh.chunk, sh.C);
  const bool tail = len % sh.chunk != 0 && complete < sh.C;
  if (complete <= sh.topK) {
    const int keepEnd = tail ? complete + 1 : complete;
    if constexpr (BITPACKED) {
      for (int w = tid; w < keepWords; w += kSelectThreads) {
        const int base = w << 5;
        uint32_t m = 0u;
        if (base + 32 <= keepEnd) m = 0xffffffffu;
        else if (base < keepEnd) m = (1u << (keepEnd - base)) - 1u;
        outBits[w] = m;
      }
    } else if ((sh.C & 3) == 0) {
      int4* out4 = reinterpret_cast<int4*>(out);
      const int c4Max = sh.C >> 2;
      for (int c4 = tid; c4 < c4Max; c4 += kSelectThreads) {
        const int b = c4 << 2;
        out4[c4] = make_int4(b < keepEnd ? 1 : 0, b + 1 < keepEnd ? 1 : 0, b + 2 < keepEnd ? 1 : 0, b + 3 < keepEnd ? 1 : 0);
      }
    } else {
      for (int c = tid; c < sh.C; c += kSelectThreads) out[c] = c < keepEnd ? 1 : 0;
    }
    return;
  }
  // The k-th largest key: four passes of 8 bits from the top, compacting into s_cand
  // as soon as <= kMaxCand keys survive so subsequent passes never touch global memory.
  uint32_t prefix = 0, mask = 0;
  int need = sh.topK;
  bool compacted = false;
  bool compactNow = false;
  int candCount = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
    for (int w = 0; w < kSelectWarps; ++w) hist[w][tid] = 0u;
    if (compactNow && tid == 0) s_candCount = 0;
    __syncthreads();
    if (compacted) {
      for (int idx0 = 0; idx0 < candCount; idx0 += kSelectThreads) {
        const int idx = idx0 + tid;
        bool active = false;
        int bin = -1;
        if (idx < candCount) {
          const uint32_t k = s_cand[idx];
          if ((k & mask) == prefix) {
            active = true;
            bin = static_cast<int>((k >> shift) & 0xFFu);
          }
        }
        const unsigned activeMask = __ballot_sync(0xffffffffu, active);
        if (active) {
          const unsigned eq = __match_any_sync(activeMask, bin);
          if (lane == (__ffs(eq) - 1)) hist[warp][bin] += static_cast<unsigned int>(__popc(eq));
        }
      }
    } else {
      for (int c0 = 0; c0 < complete; c0 += kSelectThreads) {
        const int c = c0 + tid;
        bool active = false;
        int bin = -1;
        uint32_t k = 0;
        if (c < complete) {
          k = OrderKey(__ldg(x + c));
          if ((k & mask) == prefix) {
            active = true;
            bin = static_cast<int>((k >> shift) & 0xFFu);
          }
        }
        const unsigned activeMask = __ballot_sync(0xffffffffu, active);
        if (active) {
          const unsigned eq = __match_any_sync(activeMask, bin);
          if (lane == (__ffs(eq) - 1)) hist[warp][bin] += static_cast<unsigned int>(__popc(eq));
        }
        if (compactNow && activeMask != 0u) {
          int wBase = 0;
          if (lane == (__ffs(activeMask) - 1)) {
            wBase = atomicAdd(&s_candCount, __popc(activeMask));
          }
          wBase = __shfl_sync(0xffffffffu, wBase, __ffs(activeMask) - 1);
          if (active) {
            const int dst = wBase + __popc(activeMask & ((1u << lane) - 1u));
            if (dst < kMaxCand) s_cand[dst] = k;
          }
        }
      }
    }
    __syncthreads();
    if (compactNow) {
      candCount = s_candCount;
      compacted = candCount <= kMaxCand;
      compactNow = false;
    }
    unsigned int total = hist[0][tid];
#pragma unroll
    for (int w = 1; w < kSelectWarps; ++w) total += hist[w][tid];
    hist[0][tid] = total;
    __syncthreads();
    if (tid == 0) {
      int above = 0, b = 255;
      for (; b > 0; --b) {
        if (above + static_cast<int>(hist[0][b]) >= need) break;
        above += hist[0][b];
      }
      s_prefix = prefix | (static_cast<uint32_t>(b) << shift);
      s_need = need - above;
      s_matchCount = static_cast<int>(hist[0][b]);
    }
    __syncthreads();
    prefix = s_prefix;
    need = s_need;
    mask |= 0xFFu << shift;
    if (!compacted && shift > 0 && s_matchCount <= kMaxCand) compactNow = true;
    __syncthreads();
  }
  // Keys above the threshold kept; of those equal to it, the first `need` in chunk order.
  // Only scan up to `complete` with tie-breaking; zero-fill [complete..C) with no barriers.
  if (tid == 0) s_base = 0;
  __syncthreads();
  if constexpr (BITPACKED) {
    for (int c0 = 0; c0 < sh.C; c0 += kSelectThreads) {
      const int c = c0 + tid;
      uint32_t k = 0;
      bool equal = false;
      if (c < complete) {
        k = OrderKey(__ldg(x + c));
        equal = k == prefix;
      }
      const unsigned ballot = __ballot_sync(0xffffffffu, equal);
      if (lane == 0) s_warp[warp] = __popc(ballot);
      __syncthreads();
      int before = s_base;
#pragma unroll
      for (int w = 0; w < kSelectWarps; ++w) {
        if (w < warp) before += s_warp[w];
      }
      before += __popc(ballot & ((1u << lane) - 1u));
      const bool kept = c < complete ? (k > prefix || (equal && before < need)) : (tail && c == complete);
      const uint32_t word = __ballot_sync(0xffffffffu, kept);
      const int wIdx = (c0 >> 5) + warp;
      if (lane == 0 && wIdx < keepWords) outBits[wIdx] = word;
      __syncthreads();
      if (tid == 0) {
        int sum = 0;
#pragma unroll
        for (int w = 0; w < kSelectWarps; ++w) sum += s_warp[w];
        s_base += sum;
      }
      __syncthreads();
    }
  } else {
    for (int c0 = 0; c0 < complete; c0 += kSelectThreads) {
      const int c = c0 + tid;
      uint32_t k = 0;
      bool equal = false;
      if (c < complete) {
        k = OrderKey(__ldg(x + c));
        equal = k == prefix;
      }
      const unsigned ballot = __ballot_sync(0xffffffffu, equal);
      if (lane == 0) s_warp[warp] = __popc(ballot);
      __syncthreads();
      int before = s_base;
#pragma unroll
      for (int w = 0; w < kSelectWarps; ++w) {
        if (w < warp) before += s_warp[w];
      }
      before += __popc(ballot & ((1u << lane) - 1u));
      if (c < complete) {
        out[c] = (k > prefix || (equal && before < need)) ? 1 : 0;
      }
      __syncthreads();
      if (tid == 0) {
        int sum = 0;
#pragma unroll
        for (int w = 0; w < kSelectWarps; ++w) sum += s_warp[w];
        s_base += sum;
      }
      __syncthreads();
    }
    // Zero-fill trailing chunks [complete .. sh.C), setting out[complete] = 1 if tail.
    if (complete < sh.C) {
      if (tid == 0) out[complete] = tail ? 1 : 0;
      int zStart = complete + 1;
      while (zStart < sh.C && (zStart & 3) != 0) {
        if (tid == 0) out[zStart] = 0;
        ++zStart;
      }
      const int zEnd4 = sh.C & ~3;
      if (zStart < zEnd4) {
        int4* out4 = reinterpret_cast<int4*>(out + zStart);
        const int n4 = (zEnd4 - zStart) >> 2;
        for (int i = tid; i < n4; i += kSelectThreads) out4[i] = make_int4(0, 0, 0, 0);
      }
      for (int c = zEnd4 + tid; c < sh.C; c += kSelectThreads) out[c] = 0;
    }
  }
}

// 2-pass 12-bit histogram SelectKernel for long contexts (sh.C >= 4096):
// Pass 1 (1 vectorized float4 DRAM read): 12-bit top histogram (4096 bins = 16 KiB smem) locates
// the exact 12-bit threshold bucket b12.
// Pass 2 (when hist[b12] <= 2048, ~99.9% of rows; 1 float4 read + 1 int4/bitpacked write): writes
// >b12 as 1 and <b12 as 0 directly, compacts ==b12 into smem, and resolves the remaining 20 bits
// completely in shared memory with zero extra DRAM traffic.
constexpr int kBins12 = 4096;
constexpr int kCand2Max = 2048;

template <bool BITPACKED = false>
__global__ void __launch_bounds__(kSelectThreads) SelectKernelFast(
    const float* __restrict__ scores, const int* __restrict__ lens, int* __restrict__ keep, Shape sh)
{
  __shared__ unsigned int hist12[kBins12];
  __shared__ uint32_t s_candKey[kCand2Max];
  __shared__ int s_candIdx[kCand2Max];
  __shared__ int s_candCount;
  __shared__ uint32_t s_b12;
  __shared__ int s_needRem;
  __shared__ int s_matchCount;
  __shared__ uint32_t s_prefix;
  __shared__ int s_need;
  __shared__ int s_warp[kSelectWarps];
  __shared__ int s_base;

  const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float* x = scores + static_cast<size_t>(row) * sh.C;
  const int keepWords = sh.C >> 5;
  int* out = BITPACKED ? nullptr : (keep + static_cast<size_t>(row) * sh.C);
  uint32_t* outBits = BITPACKED ? (reinterpret_cast<uint32_t*>(keep) + static_cast<size_t>(row) * keepWords) : nullptr;
  const int len = lens[row];
  const int complete = min(len / sh.chunk, sh.C);
  const bool tail = len % sh.chunk != 0 && complete < sh.C;

  if (complete <= sh.topK) {
    const int keepEnd = tail ? complete + 1 : complete;
    if constexpr (BITPACKED) {
      for (int w = tid; w < keepWords; w += kSelectThreads) {
        const int base = w << 5;
        uint32_t m = 0u;
        if (base + 32 <= keepEnd) m = 0xffffffffu;
        else if (base < keepEnd) m = (1u << (keepEnd - base)) - 1u;
        outBits[w] = m;
      }
    } else if ((sh.C & 3) == 0) {
      int4* out4 = reinterpret_cast<int4*>(out);
      const int c4Max = sh.C >> 2;
      for (int c4 = tid; c4 < c4Max; c4 += kSelectThreads) {
        const int b = c4 << 2;
        out4[c4] = make_int4(b < keepEnd ? 1 : 0, b + 1 < keepEnd ? 1 : 0, b + 2 < keepEnd ? 1 : 0, b + 3 < keepEnd ? 1 : 0);
      }
    } else {
      for (int c = tid; c < sh.C; c += kSelectThreads) out[c] = c < keepEnd ? 1 : 0;
    }
    return;
  }

  for (int i = tid; i < kBins12; i += kSelectThreads) hist12[i] = 0u;
  __syncthreads();

  const int comp4 = complete >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  for (int i = tid; i < comp4; i += kSelectThreads) {
    const float4 v = __ldg(x4 + i);
    atomicAdd(&hist12[OrderKey(v.x) >> 20], 1u);
    atomicAdd(&hist12[OrderKey(v.y) >> 20], 1u);
    atomicAdd(&hist12[OrderKey(v.z) >> 20], 1u);
    atomicAdd(&hist12[OrderKey(v.w) >> 20], 1u);
  }
  for (int c = (comp4 << 2) + tid; c < complete; c += kSelectThreads) {
    atomicAdd(&hist12[OrderKey(__ldg(x + c)) >> 20], 1u);
  }
  __syncthreads();

  {
    const int g = tid;
    unsigned int gSum = 0u;
    const int bStart = g << 4;
#pragma unroll
    for (int j = 0; j < 16; ++j) gSum += hist12[bStart + j];
    s_candIdx[g] = static_cast<int>(gSum);
    __syncthreads();
    if (tid == 0) {
      int above = 0, grp = 255;
      for (; grp > 0; --grp) {
        if (above + s_candIdx[grp] >= sh.topK) break;
        above += s_candIdx[grp];
      }
      int b = (grp << 4) + 15;
      for (; b > (grp << 4); --b) {
        if (above + static_cast<int>(hist12[b]) >= sh.topK) break;
        above += static_cast<int>(hist12[b]);
      }
      s_b12 = static_cast<uint32_t>(b);
      s_needRem = sh.topK - above;
      s_matchCount = static_cast<int>(hist12[b]);
      s_candCount = 0;
    }
  }
  __syncthreads();

  const uint32_t b12 = s_b12;
  const int needRem = s_needRem;
  const int match12 = s_matchCount;

  auto setKeptBit = [&](int idx) {
    if constexpr (BITPACKED) {
      atomicOr(outBits + (idx >> 5), 1u << (idx & 31));
    } else {
      out[idx] = 1;
    }
  };

  if (match12 <= kCand2Max) {
    if constexpr (BITPACKED) {
      const int compWords = (complete + 31) >> 5;
      for (int w0 = 0; w0 < compWords; w0 += kSelectWarps) {
        const int w = w0 + warp;
        const int c = (w << 5) + lane;
        bool kept = false;
        if (c < complete) {
          const uint32_t k = OrderKey(__ldg(x + c));
          const uint32_t t = k >> 20;
          kept = t > b12;
          if (t == b12) {
            const int p = atomicAdd(&s_candCount, 1);
            if (p < kCand2Max) { s_candKey[p] = k; s_candIdx[p] = c; }
          }
        } else if (tail && c == complete) {
          kept = true;
        }
        const uint32_t word = __ballot_sync(0xffffffffu, kept);
        if (lane == 0 && w < keepWords) outBits[w] = word;
      }
      // Zero trailing words past compWords (and handle tail if complete was 32-aligned).
      for (int w = compWords + tid; w < keepWords; w += kSelectThreads) {
        outBits[w] = (tail && (w << 5) == complete) ? 1u : 0u;
      }
    } else {
      int4* out4 = reinterpret_cast<int4*>(out);
      for (int i = tid; i < comp4; i += kSelectThreads) {
        const float4 v = __ldg(x4 + i);
        const uint32_t k0 = OrderKey(v.x), k1 = OrderKey(v.y), k2 = OrderKey(v.z), k3 = OrderKey(v.w);
        const uint32_t t0 = k0 >> 20, t1 = k1 >> 20, t2 = k2 >> 20, t3 = k3 >> 20;
        out4[i] = make_int4(t0 > b12 ? 1 : 0, t1 > b12 ? 1 : 0, t2 > b12 ? 1 : 0, t3 > b12 ? 1 : 0);
        const int cBase = i << 2;
        if (t0 == b12) { const int p = atomicAdd(&s_candCount, 1); if (p < kCand2Max) { s_candKey[p] = k0; s_candIdx[p] = cBase; } }
        if (t1 == b12) { const int p = atomicAdd(&s_candCount, 1); if (p < kCand2Max) { s_candKey[p] = k1; s_candIdx[p] = cBase + 1; } }
        if (t2 == b12) { const int p = atomicAdd(&s_candCount, 1); if (p < kCand2Max) { s_candKey[p] = k2; s_candIdx[p] = cBase + 2; } }
        if (t3 == b12) { const int p = atomicAdd(&s_candCount, 1); if (p < kCand2Max) { s_candKey[p] = k3; s_candIdx[p] = cBase + 3; } }
      }
      for (int c = (comp4 << 2) + tid; c < complete; c += kSelectThreads) {
        const uint32_t k = OrderKey(__ldg(x + c));
        const uint32_t t = k >> 20;
        out[c] = t > b12 ? 1 : 0;
        if (t == b12) { const int p = atomicAdd(&s_candCount, 1); if (p < kCand2Max) { s_candKey[p] = k; s_candIdx[p] = c; } }
      }
      if (complete < sh.C) {
        if (tid == 0) out[complete] = tail ? 1 : 0;
        int zStart = complete + 1;
        while (zStart < sh.C && (zStart & 3) != 0) {
          if (tid == 0) out[zStart] = 0;
          ++zStart;
        }
        const int zEnd4 = sh.C & ~3;
        if (zStart < zEnd4) {
          int4* z4 = reinterpret_cast<int4*>(out + zStart);
          const int n4 = (zEnd4 - zStart) >> 2;
          for (int i = tid; i < n4; i += kSelectThreads) z4[i] = make_int4(0, 0, 0, 0);
        }
        for (int c = zEnd4 + tid; c < sh.C; c += kSelectThreads) out[c] = 0;
      }
    }
    __syncthreads();

    const int candCount = s_candCount;
    if (needRem >= candCount) {
      for (int i = tid; i < candCount; i += kSelectThreads) setKeptBit(s_candIdx[i]);
      return;
    }
    uint32_t prefix = b12 << 20;
    uint32_t mask = 0xFFF00000u;
    int need = needRem;
    for (int pass = 0; pass < 2; ++pass) {
      const int shift = (pass == 0) ? 10 : 0;
      for (int i = tid; i < 1024; i += kSelectThreads) hist12[i] = 0u;
      __syncthreads();
      for (int i = tid; i < candCount; i += kSelectThreads) {
        const uint32_t k = s_candKey[i];
        if ((k & mask) == prefix) atomicAdd(&hist12[(k >> shift) & 0x3FFu], 1u);
      }
      __syncthreads();
      if (tid == 0) {
        int above = 0, b = 1023;
        for (; b > 0; --b) {
          if (above + static_cast<int>(hist12[b]) >= need) break;
          above += static_cast<int>(hist12[b]);
        }
        s_prefix = prefix | (static_cast<uint32_t>(b) << shift);
        s_need = need - above;
        s_matchCount = static_cast<int>(hist12[b]);
      }
      __syncthreads();
      prefix = s_prefix;
      need = s_need;
      mask |= 0x3FFu << shift;
    }
    if (s_matchCount <= need) {
      for (int i = tid; i < candCount; i += kSelectThreads) {
        if (s_candKey[i] >= prefix) setKeptBit(s_candIdx[i]);
      }
    } else {
      if (tid == 0) s_base = 0;
      __syncthreads();
      for (int i = tid; i < candCount; i += kSelectThreads) {
        if (s_candKey[i] > prefix) {
          setKeptBit(s_candIdx[i]);
        } else if (s_candKey[i] == prefix) {
          const int pos = atomicAdd(&s_base, 1);
          hist12[pos] = static_cast<unsigned int>(s_candIdx[i]);
        }
      }
      __syncthreads();
      const int nTies = s_base;
      for (int i = tid; i < nTies; i += kSelectThreads) {
        const unsigned int myC = hist12[i];
        int smaller = 0;
        for (int j = 0; j < nTies; ++j) if (hist12[j] < myC) ++smaller;
        if (smaller < need) setKeptBit(static_cast<int>(myC));
      }
    }
    return;
  }

  // Fallback when > 2048 scores fall into the exact same 12-bit bucket (e.g. uniform scores).
  uint32_t prefix = b12 << 20;
  uint32_t mask = 0xFFF00000u;
  int need = needRem;
  for (int pass = 0; pass < 2; ++pass) {
    const int shift = (pass == 0) ? 10 : 0;
    for (int i = tid; i < 1024; i += kSelectThreads) hist12[i] = 0u;
    __syncthreads();
    for (int c = tid; c < complete; c += kSelectThreads) {
      const uint32_t k = OrderKey(__ldg(x + c));
      if ((k & mask) == prefix) atomicAdd(&hist12[(k >> shift) & 0x3FFu], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      int above = 0, b = 1023;
      for (; b > 0; --b) {
        if (above + static_cast<int>(hist12[b]) >= need) break;
        above += static_cast<int>(hist12[b]);
      }
      s_prefix = prefix | (static_cast<uint32_t>(b) << shift);
      s_need = need - above;
    }
    __syncthreads();
    prefix = s_prefix;
    need = s_need;
    mask |= 0x3FFu << shift;
  }
  if (tid == 0) s_base = 0;
  __syncthreads();
  if constexpr (BITPACKED) {
    for (int c0 = 0; c0 < sh.C; c0 += kSelectThreads) {
      const int c = c0 + tid;
      uint32_t k = 0;
      bool equal = false;
      if (c < complete) { k = OrderKey(__ldg(x + c)); equal = (k == prefix); }
      const unsigned ballot = __ballot_sync(0xffffffffu, equal);
      if (lane == 0) s_warp[warp] = __popc(ballot);
      __syncthreads();
      int before = s_base;
#pragma unroll
      for (int w = 0; w < kSelectWarps; ++w) if (w < warp) before += s_warp[w];
      before += __popc(ballot & ((1u << lane) - 1u));
      const bool kept = c < complete ? (k > prefix || (equal && before < need)) : (tail && c == complete);
      const uint32_t word = __ballot_sync(0xffffffffu, kept);
      const int wIdx = (c0 >> 5) + warp;
      if (lane == 0 && wIdx < keepWords) outBits[wIdx] = word;
      __syncthreads();
      if (tid == 0) {
        int sum = 0;
#pragma unroll
        for (int w = 0; w < kSelectWarps; ++w) sum += s_warp[w];
        s_base += sum;
      }
      __syncthreads();
    }
  } else {
    for (int c0 = 0; c0 < complete; c0 += kSelectThreads) {
      const int c = c0 + tid;
      uint32_t k = 0;
      bool equal = false;
      if (c < complete) { k = OrderKey(__ldg(x + c)); equal = (k == prefix); }
      const unsigned ballot = __ballot_sync(0xffffffffu, equal);
      if (lane == 0) s_warp[warp] = __popc(ballot);
      __syncthreads();
      int before = s_base;
#pragma unroll
      for (int w = 0; w < kSelectWarps; ++w) if (w < warp) before += s_warp[w];
      before += __popc(ballot & ((1u << lane) - 1u));
      if (c < complete) out[c] = (k > prefix || (equal && before < need)) ? 1 : 0;
      __syncthreads();
      if (tid == 0) {
        int sum = 0;
#pragma unroll
        for (int w = 0; w < kSelectWarps; ++w) sum += s_warp[w];
        s_base += sum;
      }
      __syncthreads();
    }
    if (complete < sh.C) {
      if (tid == 0) out[complete] = tail ? 1 : 0;
      for (int c = complete + 1 + tid; c < sh.C; c += kSelectThreads) out[c] = 0;
    }
  }
}

// Tensor-core prefill scorer (BF16 m16n8k16 MMA, grid (ceil(C/256), ceil(Qr/32), Tb)):
// pins 32 query rows across all H heads in shared memory (43.5 KB for H=4, D=128 -> 2 blocks/SM)
// and streams kBf16ChunkTiles (8) tiles of 32 chunk keys through smem, cutting Q reloads 8x.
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
  // Grid (rowTiles, chunkGroups, Tb): all SMs process rowTiles of the SAME 256-chunk group
  // concurrently so chunkKeys (128 KiB/group) stays L2-hot instead of re-reading 32 MiB 128x!
  const int rowTile = blockIdx.x, groupTile = blockIdx.y, t = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int D = sh.D, Qr = sh.R / sh.Tb;
  const int rStart = rowTile * kBf16RowTile;
  const int rEnd = min(rStart + kBf16RowTile, Qr);
  const int groupC0 = groupTile * (kBf16ChunkTiles * kTile);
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
  if (maxComplete <= sh.topK || groupC0 >= maxComplete) return;

  const int kStride = D + 8;  // bf16 stride (kStride / 2 uint32s; D % 16 == 0 -> stride32 % 8 == 4)
  const int s32 = kStride >> 1;
  __nv_bfloat16* ks = reinterpret_cast<__nv_bfloat16*>(raw);        // [32][kStride]
  __nv_bfloat16* qs = ks + kTile * kStride;                         // [H][32][kStride]
  const uint32_t* k32 = reinterpret_cast<const uint32_t*>(ks);
  const uint32_t* q32 = reinterpret_cast<const uint32_t*>(qs);

  // Load all H heads of the 32 query rows once into qs[H][32][kStride] bf16.
  const int D4 = D >> 2;
  const int totalQ4 = sh.H * kBf16RowTile * D4;
  for (int e = tid; e < totalQ4; e += kThreads) {
    const int d4 = (e % D4) << 2;
    const int rem = e / D4;
    const int ri = rem % kBf16RowTile;
    const int h = rem / kBf16RowTile;
    const int i = rStart + ri;
    uint2 packed = make_uint2(0u, 0u);
    if (i < rEnd) {
      const int row = t * Qr + i;
      const float4 qv = *reinterpret_cast<const float4*>(q + (static_cast<size_t>(row) * sh.H + h) * D + d4);
      packed = make_uint2(IdxFloat2ToBf16x2(qv.x, qv.y), IdxFloat2ToBf16x2(qv.z, qv.w));
    }
    *reinterpret_cast<uint2*>(qs + (h * kBf16RowTile + ri) * kStride + d4) = packed;
  }

  // 8 warps cover 2 M-tiles (32 rows) x 4 N-tiles (32 chunks): 1 M-tile x 1 N-tile per warp.
  const int wm = warp >> 2, m0 = wm * 16;
  const int wn = warp & 3, n0 = wn * 8;
  const int r = lane >> 2, lc = lane & 3;
  const int i0 = rStart + m0 + r, i1 = i0 + 8;
  const int row0 = t * Qr + i0, row1 = t * Qr + i1;
  const int comp0 = i0 < rEnd ? lens[row0] / sh.chunk : 0;
  const int comp1 = i1 < rEnd ? lens[row1] / sh.chunk : 0;
  // The two rows' per-head weights (DSA), applied after the relu; uniform otherwise.
  float w0[kMaxHeads], w1[kMaxHeads];
#pragma unroll
  for (int h = 0; h < kMaxHeads; ++h) { w0[h] = 1.f; w1[h] = 1.f; }
  if (sh.weights != nullptr) {
    for (int h = 0; h < sh.H; ++h) {
      w0[h] = i0 < rEnd ? __ldg(&sh.weights[static_cast<size_t>(row0) * sh.H + h]) : 0.f;
      w1[h] = i1 < rEnd ? __ldg(&sh.weights[static_cast<size_t>(row1) * sh.H + h]) : 0.f;
    }
  }

  for (int cb = 0; cb < kBf16ChunkTiles; ++cb) {
    const int c0 = groupC0 + cb * kTile;
    if (c0 >= maxComplete) break;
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

    float total[4] = {};
    for (int h = 0; h < sh.H; ++h) {
      const uint32_t* qh = q32 + static_cast<size_t>(h * kBf16RowTile) * s32;
      float dot[4] = {};
      for (int k0 = 0; k0 < D; k0 += 16) {
        const int k2 = k0 >> 1;
        const uint32_t a0 = qh[(m0 + r) * s32 + k2 + lc];
        const uint32_t a1 = qh[(m0 + r + 8) * s32 + k2 + lc];
        const uint32_t a2 = qh[(m0 + r) * s32 + k2 + lc + 4];
        const uint32_t a3 = qh[(m0 + r + 8) * s32 + k2 + lc + 4];
        const uint32_t b0 = k32[(n0 + r) * s32 + k2 + lc];
        const uint32_t b1 = k32[(n0 + r) * s32 + k2 + lc + 4];
        IdxMmaBf16(dot, a0, a1, a2, a3, b0, b1);
      }
      total[0] += w0[h] * fmaxf(dot[0], 0.f);
      total[1] += w0[h] * fmaxf(dot[1], 0.f);
      total[2] += w1[h] * fmaxf(dot[2], 0.f);
      total[3] += w1[h] * fmaxf(dot[3], 0.f);
    }

    const int j0 = n0 + 2 * lc, j1 = j0 + 1;
    const int cA = c0 + j0, cB = c0 + j1;
    if (i0 < rEnd && comp0 > sh.topK) {
      if (cA < sh.C) scores[static_cast<size_t>(row0) * sh.C + cA] = cA < comp0 ? total[0] * sh.scale : -INFINITY;
      if (cB < sh.C) scores[static_cast<size_t>(row0) * sh.C + cB] = cB < comp0 ? total[1] * sh.scale : -INFINITY;
    }
    if (i1 < rEnd && comp1 > sh.topK) {
      if (cA < sh.C) scores[static_cast<size_t>(row1) * sh.C + cA] = cA < comp1 ? total[2] * sh.scale : -INFINITY;
      if (cB < sh.C) scores[static_cast<size_t>(row1) * sh.C + cB] = cB < comp1 ? total[3] * sh.scale : -INFINITY;
    }
    __syncthreads();
  }
}

inline size_t ScoreBf16SharedBytes(const Shape& sh)
{
  return sizeof(__nv_bfloat16) * static_cast<size_t>(kTile + sh.H * kBf16RowTile) * (sh.D + 8);
}

inline size_t ScoreSharedBytes(const Shape& sh)
{
  return sizeof(float) * (static_cast<size_t>(sh.D) * (kTile + 1) + static_cast<size_t>(kThreads / 32) * sh.H * sh.D);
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
  const size_t bf16Bytes = ScoreBf16SharedBytes(sh);
  if (Qr >= 128 && (sh.D & 15) == 0 && bf16Bytes <= 96 * 1024) {
    const int rowTiles = (Qr + kBf16RowTile - 1) / kBf16RowTile;
    const int chunkGroups = (sh.C + kBf16ChunkTiles * kTile - 1) / (kBf16ChunkTiles * kTile);
    ScoreKernelBf16<<<dim3(rowTiles, chunkGroups, sh.Tb), kThreads, bf16Bytes, stream>>>(
        q, keys, tables, lens, scores, sh);
  } else {
    const int rowTiles = (Qr + kRowTile - 1) / kRowTile;
    ScoreKernel<<<dim3((sh.C + kTile - 1) / kTile, rowTiles, sh.Tb), kThreads, ScoreSharedBytes(sh), stream>>>(
        q, keys, tables, lens, scores, sh);
  }
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return e;
  if (sh.bitpacked) {
    if (sh.C >= 4096) SelectKernelFast<true><<<sh.R, kSelectThreads, 0, stream>>>(scores, lens, keep, sh);
    else SelectKernel<true><<<sh.R, kSelectThreads, 0, stream>>>(scores, lens, keep, sh);
  } else if (sh.C >= 4096 && (sh.C & 3) == 0) {
    SelectKernelFast<false><<<sh.R, kSelectThreads, 0, stream>>>(scores, lens, keep, sh);
  } else {
    SelectKernel<false><<<sh.R, kSelectThreads, 0, stream>>>(scores, lens, keep, sh);
  }
  return cudaGetLastError();
}

}  // namespace indexer
