// GATED_DELTA_RULE (io.tlaloc.ir.GatedDeltaRuleAttrs) for a few tokens per
// sequence, the state held in registers across a row's tokens and written to
// the pool in place: once at the end, or after every token at writeSlots (a
// speculative step's per-token states).
//
// Per live token and value head h (key head h / (Hv / Hk)), with S [Dk, Dv]:
//   S = S * exp(g);  kv = (v - k^T S) * beta;  S = S + k kv^T;  out = q^T S
// A row reads its slot's state, or zero when its first live token is at
// position 0; padding tokens (slot < 0) come first and output zero. The pool
// is f32 or bf16; a bf16 state is widened when read, carried in f32 and
// rounded to nearest even when written.
//
// Committed (io.tlaloc.ir.GatedDeltaRuleAttrs.Commit, commit != null): a row's
// state is read from its base slot commit[row][0] instead, with the first
// commit[row][2] records of that slot applied (S = S * exp(g); S = S + k kv^T,
// the same operations as a token's, so the state is bit for bit the one a
// per-token write would have kept). kFinal then writes the state after the
// last token at the base; kRecords writes the starting state at the target
// commit[row][1] and, per token, its record (k, kv, g) at the target, and no
// state after any token. The records pool may hold more records per slot than
// the call's T (a wider verify step's): records T .. R-1 are left as they are.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "kernel_setup.cuh"

namespace gdr {

struct Shape {
  int B, T, Hk, Hv, Dk, Dv, S;
};

enum Mode { kPlain = 0, kFinal = 1, kRecords = 2 };

// The committed form's operands: per row (base, target, count), and the records
// pool [S, R, Hv, Dk + Dv + 4] (k, kv, g, padding).
struct Commit {
  const int* rows = nullptr;
  float* records = nullptr;
  int R = 0;
  Mode mode = kPlain;
};

constexpr int kCols = 32;  // value columns per block

// Four state values from or to a pool row.
__device__ inline float4 Load4(const float* p) { return *reinterpret_cast<const float4*>(p); }
__device__ inline float4 Load4(const __nv_bfloat16* p)
{
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ inline void Store4(float* p, float4 x) { *reinterpret_cast<float4*>(p) = x; }
__device__ inline void Store4(__nv_bfloat16* p, float4 x)
{
  const __nv_bfloat162 a = __floats2bfloat162_rn(x.x, x.y), b = __floats2bfloat162_rn(x.z, x.w);
  uint2 u;
  u.x = *reinterpret_cast<const uint32_t*>(&a);
  u.y = *reinterpret_cast<const uint32_t*>(&b);
  *reinterpret_cast<uint2*>(p) = u;
}

// Grid (Dv / kCols, Hv, B), Dk threads (Dk <= 128): thread i holds row i of
// the head's state for the block's kCols columns.
template <typename State>
__global__ void __launch_bounds__(128) GatedDeltaKernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v, const float* __restrict__ g,
    const float* __restrict__ beta, State* pool, const int* __restrict__ slots, const int* __restrict__ positions,
    const int* __restrict__ writes, float* __restrict__ out, Shape sh, Commit cm)
{
  const int c0 = blockIdx.x * kCols, h = blockIdx.y, row = blockIdx.z, i = threadIdx.x;
  const int warp = i >> 5, lane = i & 31;
  const int kh = h / (sh.Hv / sh.Hk);
  __shared__ float red[128][kCols + 1];
  __shared__ float psum[4][kCols + 1];
  __shared__ float kvs[kCols];
  // The row's first live token, its slot and whether it starts from zero.
  int first = sh.T;
  for (int t = 0; t < sh.T; ++t) {
    if (slots[row * sh.T + t] >= 0) {
      first = t;
      break;
    }
  }
  for (int t = 0; t < first; ++t) {
    if (i < kCols) out[((static_cast<size_t>(row) * sh.T + t) * sh.Hv + h) * sh.Dv + c0 + i] = 0.f;
  }
  if (first == sh.T) return;
  const bool committed = cm.mode != kPlain;
  const int slot = committed ? cm.rows[row * 3] : slots[row * sh.T + first];
  const int target = committed ? cm.rows[row * 3 + 1] : -1;
  const bool reset = positions[row * sh.T + first] == 0;
  const size_t headState = static_cast<size_t>(sh.Dk) * sh.Dv;
  const int W = sh.Dk + sh.Dv + 4;
  float s[kCols];
  {
    const State* src = pool + (static_cast<size_t>(slot) * sh.Hv + h) * headState + static_cast<size_t>(i) * sh.Dv + c0;
#pragma unroll
    for (int j = 0; j < kCols; j += 4) {
      const float4 x = reset ? make_float4(0.f, 0.f, 0.f, 0.f) : Load4(src + j);
      s[j] = x.x;
      s[j + 1] = x.y;
      s[j + 2] = x.z;
      s[j + 3] = x.w;
    }
  }
  if (committed && !reset) {
    // The base slot's pending records, in order.
    const int count = cm.rows[row * 3 + 2];
    for (int r = 0; r < count; ++r) {
      const float* rec = cm.records + ((static_cast<size_t>(slot) * cm.R + r) * sh.Hv + h) * W;
      const float decay = __expf(rec[sh.Dk + sh.Dv]);
      const float ki = rec[i];
      const float* kv = rec + sh.Dk + c0;
#pragma unroll
      for (int j = 0; j < kCols; ++j) {
        s[j] *= decay;
        s[j] = fmaf(ki, kv[j], s[j]);
      }
    }
  }
  float* recOut = nullptr;
  if (cm.mode == kRecords) {
    State* dst = pool + (static_cast<size_t>(target) * sh.Hv + h) * headState + static_cast<size_t>(i) * sh.Dv + c0;
#pragma unroll
    for (int j = 0; j < kCols; j += 4) Store4(dst + j, make_float4(s[j], s[j + 1], s[j + 2], s[j + 3]));
    recOut = cm.records + (static_cast<size_t>(target) * cm.R * sh.Hv + h) * W;
    // A dead token's record is zero (the identity).
    for (int t = 0; t < first; ++t) {
      float* r = recOut + static_cast<size_t>(t) * sh.Hv * W;
      if (blockIdx.x == 0) {
        r[i] = 0.f;
        if (i < 4) r[sh.Dk + sh.Dv + i] = 0.f;
      }
      if (i < kCols) r[sh.Dk + c0 + i] = 0.f;
    }
  }
  // A block reads and writes only its own head and columns of the row's slots,
  // and has read its part of the state before writing any.
  const bool fast4Warp = (sh.Dk == 128);
  const int rStart = warp * 32;
  for (int t = first; t < sh.T; ++t) {
    const size_t bt = static_cast<size_t>(row) * sh.T + t;
    const float decay = __expf(g[bt * sh.Hv + h]);
    const float ki = k[(bt * sh.Hk + kh) * sh.Dk + i];
    const float qi = q[(bt * sh.Hk + kh) * sh.Dk + i];
    // kv = (v - k^T S) * beta, S decayed first.
#pragma unroll
    for (int j = 0; j < kCols; ++j) {
      s[j] *= decay;
      red[i][j] = s[j] * ki;
    }
    __syncthreads();
    if (fast4Warp) {
      float acc = 0.f;
#pragma unroll
      for (int r = 0; r < 32; ++r) acc += red[rStart + r][lane];
      psum[warp][lane] = acc;
      __syncthreads();
      if (warp == 0) {
        const float tot = psum[0][lane] + psum[1][lane] + psum[2][lane] + psum[3][lane];
        kvs[lane] = (v[(bt * sh.Hv + h) * sh.Dv + c0 + lane] - tot) * beta[bt * sh.Hv + h];
      }
    } else if (i < kCols) {
      float acc = 0.f;
      for (int r = 0; r < sh.Dk; ++r) acc += red[r][i];
      kvs[i] = (v[(bt * sh.Hv + h) * sh.Dv + c0 + i] - acc) * beta[bt * sh.Hv + h];
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < kCols; ++j) {
      s[j] = fmaf(ki, kvs[j], s[j]);
      red[i][j] = s[j] * qi;
    }
    __syncthreads();
    if (fast4Warp) {
      float acc = 0.f;
#pragma unroll
      for (int r = 0; r < 32; ++r) acc += red[rStart + r][lane];
      psum[warp][lane] = acc;
      __syncthreads();
      if (warp == 0) {
        out[(bt * sh.Hv + h) * sh.Dv + c0 + lane] = psum[0][lane] + psum[1][lane] + psum[2][lane] + psum[3][lane];
      }
    } else if (i < kCols) {
      float acc = 0.f;
      for (int r = 0; r < sh.Dk; ++r) acc += red[r][i];
      out[(bt * sh.Hv + h) * sh.Dv + c0 + i] = acc;
    }
    if (recOut != nullptr) {
      float* r = recOut + static_cast<size_t>(t) * sh.Hv * W;
      if (blockIdx.x == 0) {
        r[i] = ki;
        if (i == 0) r[sh.Dk + sh.Dv] = g[bt * sh.Hv + h];
        if (i > 0 && i < 4) r[sh.Dk + sh.Dv + i] = 0.f;
      }
      if (i < kCols) r[sh.Dk + c0 + i] = kvs[i];
    }
    const int w = recOut != nullptr ? -1 : writes != nullptr ? writes[bt] : (t == sh.T - 1 ? slot : -1);
    if (w >= 0) {
      State* dst = pool + (static_cast<size_t>(w) * sh.Hv + h) * headState + static_cast<size_t>(i) * sh.Dv + c0;
#pragma unroll
      for (int j = 0; j < kCols; j += 4) Store4(dst + j, make_float4(s[j], s[j + 1], s[j + 2], s[j + 3]));
    }
    __syncthreads();  // red is reused
  }
}

// pool (float or __nv_bfloat16) is updated in place. writes may be null (the
// state goes back to the row's slot).
template <typename State>
inline cudaError_t Launch(
    const float* q, const float* k, const float* v, const float* g, const float* beta, State* pool, const int* slots,
    const int* positions, const int* writes, float* out, const Shape& sh, cudaStream_t stream, Commit cm = {})
{
  if (sh.Dk > 128 || sh.Dv % kCols != 0) return cudaErrorInvalidValue;
  if (cm.mode == kRecords && (writes != nullptr || cm.R < sh.T)) return cudaErrorInvalidValue;
  GatedDeltaKernel<State><<<dim3(sh.Dv / kCols, sh.Hv, sh.B), sh.Dk, 0, stream>>>(q, k, v, g, beta, pool, slots, positions, writes, out, sh, cm);
  return cudaGetLastError();
}

// ---------------------------------------------------------------------------
// Chunked WY Tensor-Core GDN prefill (C = 64, Dk = 128, Dv % 64 == 0, BF16 MMA):
//   GdnChunkPrepKernel       grid (N, Hv, B), 256 threads (2 blocks/SM):
//                            per-chunk cumsum, A = strict_lower(beta * P * (k k^T)),
//                            4-warp parallel Block-16 exact F32 inversion L_inv = (I+A)^-1,
//                            w = L_inv ke, u = L_inv vb, intra = lower(P * (q k^T)) -> bf16.
//   GdnChunkRecurrenceKernel grid (Dv / 64, Hv, B), 256 threads (2 blocks/SM = 1 wave):
//                            keeps S [128, 64] in F32 registers across all N chunks,
//                            computing vNew, out, and S update via BF16 m16n8k16 MMA.

constexpr int kChunk = 64;
constexpr int kChunkThreads = 256;
constexpr int kDvBlock = 64;

__device__ __forceinline__ uint32_t PackBf16x2(__nv_bfloat16 a, __nv_bfloat16 b)
{
  const __nv_bfloat162 p = __halves2bfloat162(a, b);
  return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ uint32_t Float2ToBf16x2(float a, float b)
{
  const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ void MmaBf16(float d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1)
{
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

inline size_t Align16(size_t n) { return (n + 15) / 16 * 16; }

inline size_t ChunkedScratchBytes(const Shape& sh)
{
  const size_t N = static_cast<size_t>((sh.T + kChunk - 1) / kChunk);
  const size_t M = static_cast<size_t>(sh.B) * sh.Hv * N;
  return Align16(M * kChunk * sh.Dv * sizeof(__nv_bfloat16)) +
         Align16(M * kChunk * 128 * sizeof(__nv_bfloat16)) +
         Align16(M * kChunk * kChunk * sizeof(__nv_bfloat16)) +
         Align16(M * kChunk * sizeof(float)) +
         Align16(M * kChunk * sizeof(float)) +
         Align16(M * sizeof(float));
}

// Prep smem: sm_k [64][136] bf16 (17408 B) + sm_a [64][68] f32 (17408 B)
//          + sm_v [64][72] bf16 (9216 B) + 4*64 floats (1024 B) = 45056 B (~44 KB, 2 blocks/SM).
constexpr size_t kPrepSmemBytes = 64 * 136 * 2 + 64 * 68 * 4 + 64 * 72 * 2 + 4 * 64 * 4;
// Rec smem: sm_s [128][72] bf16 (18432 B) + sm_wq [128][72] bf16 (18432 B)
//         + sm_vn [64][72] bf16 (9216 B) + 3*64 floats (768 B) = 46848 B (~45.8 KB, 2 blocks/SM).
constexpr size_t kRecSmemBytes = 128 * 72 * 2 + 128 * 72 * 2 + 64 * 72 * 2 + 3 * 64 * 4;

template <typename QkvT>
__device__ __forceinline__ float4 LoadQkv4(const QkvT* p);
template <>
__device__ __forceinline__ float4 LoadQkv4<float>(const float* p) { return *reinterpret_cast<const float4*>(p); }
template <>
__device__ __forceinline__ float4 LoadQkv4<__nv_bfloat16>(const __nv_bfloat16* p)
{
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  return make_float4(a.x, a.y, b.x, b.y);
}

template <typename QkvT>
__device__ __forceinline__ uint2 LoadQkv4AsBf16(const QkvT* p);
template <>
__device__ __forceinline__ uint2 LoadQkv4AsBf16<float>(const float* p)
{
  const float4 v = *reinterpret_cast<const float4*>(p);
  return make_uint2(Float2ToBf16x2(v.x, v.y), Float2ToBf16x2(v.z, v.w));
}
template <>
__device__ __forceinline__ uint2 LoadQkv4AsBf16<__nv_bfloat16>(const __nv_bfloat16* p)
{
  return *reinterpret_cast<const uint2*>(p);
}

template <typename OutT>
__device__ __forceinline__ void StoreOut2(OutT* p, float a, float b);
template <>
__device__ __forceinline__ void StoreOut2<float>(float* p, float a, float b)
{
  *reinterpret_cast<float2*>(p) = make_float2(a, b);
}
template <>
__device__ __forceinline__ void StoreOut2<__nv_bfloat16>(__nv_bfloat16* p, float a, float b)
{
  *reinterpret_cast<uint32_t*>(p) = Float2ToBf16x2(a, b);
}

template <typename OutT>
__device__ __forceinline__ void StoreOut4Zero(OutT* p);
template <>
__device__ __forceinline__ void StoreOut4Zero<float>(float* p)
{
  *reinterpret_cast<float4*>(p) = make_float4(0.f, 0.f, 0.f, 0.f);
}
template <>
__device__ __forceinline__ void StoreOut4Zero<__nv_bfloat16>(__nv_bfloat16* p)
{
  *reinterpret_cast<uint2*>(p) = make_uint2(0u, 0u);
}

template <typename QkvT>
__global__ void __launch_bounds__(kChunkThreads, 2) GdnChunkPrepKernel(
    const QkvT* __restrict__ q, const QkvT* __restrict__ k, const QkvT* __restrict__ v,
    const float* __restrict__ g, const float* __restrict__ beta, const int* __restrict__ slots,
    __nv_bfloat16* __restrict__ uOut, __nv_bfloat16* __restrict__ wOut, __nv_bfloat16* __restrict__ intraOut,
    float* __restrict__ expCumOut, float* __restrict__ toEndOut, float* __restrict__ chunkDecayOut, Shape sh)
{
  extern __shared__ __align__(16) uint8_t raw[];
  __nv_bfloat16* sm_k = reinterpret_cast<__nv_bfloat16*>(raw);             // [64][136] bf16
  float* sm_a = reinterpret_cast<float*>(raw + 64 * 136 * 2);              // [64][68] f32 (reused as [64][72] bf16)
  __nv_bfloat16* sm_v = reinterpret_cast<__nv_bfloat16*>(raw + 64 * 136 * 2 + 64 * 68 * 4);  // [64][72] bf16
  float* sm_beta = reinterpret_cast<float*>(raw + 64 * 136 * 2 + 64 * 68 * 4 + 64 * 72 * 2);
  float* sm_cum = sm_beta + 64;
  float* sm_exp = sm_cum + 64;
  float* sm_liveF = sm_exp + 64;

  const int n = blockIdx.x, h = blockIdx.y, b = blockIdx.z;
  const int kh = h / (sh.Hv / sh.Hk);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r = lane >> 2, c = lane & 3;
  const int N = (sh.T + kChunk - 1) / kChunk;
  const size_t chunkBase = (static_cast<size_t>(b) * sh.Hv + h) * N + n;
  const int wm = warp >> 1, m0 = wm * 16, wn0 = (warp & 1) * 4;

  // 1. Live mask, g, beta, and 64-element inclusive prefix sum cum[0..63].
  if (tid < kChunk) {
    const int t = n * kChunk + tid;
    const bool live = t < sh.T && slots[b * sh.T + t] >= 0;
    const size_t bt = static_cast<size_t>(b) * sh.T + t;
    sm_liveF[tid] = live ? 1.f : 0.f;
    sm_beta[tid] = live ? beta[bt * sh.Hv + h] : 0.f;
    float gv = live ? g[bt * sh.Hv + h] : 0.f;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float x = __shfl_up_sync(0xffffffffu, gv, off);
      if (lane >= off) gv += x;
    }
    sm_cum[tid] = gv;
  }
  __syncthreads();
  if (tid >= 32 && tid < kChunk) sm_cum[tid] += sm_cum[31];
  __syncthreads();
  if (tid < kChunk) {
    const float ci = sm_cum[tid], cLast = sm_cum[63];
    const float ec = expf(ci);
    sm_exp[tid] = ec;
    expCumOut[chunkBase * kChunk + tid] = ec;
    toEndOut[chunkBase * kChunk + tid] = expf(cLast - ci);
    if (tid == 63) chunkDecayOut[chunkBase] = expf(cLast);
  }

  // 2. Load k[64, 128] -> sm_k[64][136] bf16 (zero for dead/padding).
  for (int e = tid; e < 64 * 32; e += kChunkThreads) {
    const int i = e >> 5, d4 = (e & 31) << 2;
    const int t = n * kChunk + i;
    uint2 packed = make_uint2(0u, 0u);
    if (sm_liveF[i] != 0.f) {
      const size_t off = ((static_cast<size_t>(b) * sh.T + t) * sh.Hk + kh) * 128 + d4;
      packed = LoadQkv4AsBf16(k + off);
    }
    *reinterpret_cast<uint2*>(sm_k + i * 136 + d4) = packed;
  }
  __syncthreads();

  // 3. A = strict_lower((k @ k^T) * beta_i * exp(cum_i - cum_j)) + I in sm_a[64][68] f32.
  {
    float acc[4][4] = {};
    const uint32_t* k32 = reinterpret_cast<const uint32_t*>(sm_k);  // stride 68 uint32
    for (int k0 = 0; k0 < 128; k0 += 16) {
      const int k2 = k0 >> 1;
      const uint32_t a0 = k32[(m0 + r) * 68 + k2 + c];
      const uint32_t a1 = k32[(m0 + r + 8) * 68 + k2 + c];
      const uint32_t a2 = k32[(m0 + r) * 68 + k2 + c + 4];
      const uint32_t a3 = k32[(m0 + r + 8) * 68 + k2 + c + 4];
#pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int n0 = (wn0 + tn) * 8;
        const uint32_t b0 = k32[(n0 + r) * 68 + k2 + c];
        const uint32_t b1 = k32[(n0 + r) * 68 + k2 + c + 4];
        MmaBf16(acc[tn], a0, a1, a2, a3, b0, b1);
      }
    }
    const int i0 = m0 + r, i1 = m0 + r + 8;
    const float bi0 = sm_beta[i0], bi1 = sm_beta[i1];
    const float ci0 = sm_cum[i0], ci1 = sm_cum[i1];
#pragma unroll
    for (int tn = 0; tn < 4; ++tn) {
      const int j0 = (wn0 + tn) * 8 + 2 * c, j1 = j0 + 1;
      const float cj0 = sm_cum[j0], cj1 = sm_cum[j1];
      sm_a[i0 * 68 + j0] = i0 > j0 ? acc[tn][0] * bi0 * expf(ci0 - cj0) : (i0 == j0 ? 1.f : 0.f);
      sm_a[i0 * 68 + j1] = i0 > j1 ? acc[tn][1] * bi0 * expf(ci0 - cj1) : (i0 == j1 ? 1.f : 0.f);
      sm_a[i1 * 68 + j0] = i1 > j0 ? acc[tn][2] * bi1 * expf(ci1 - cj0) : (i1 == j0 ? 1.f : 0.f);
      sm_a[i1 * 68 + j1] = i1 > j1 ? acc[tn][3] * bi1 * expf(ci1 - cj1) : (i1 == j1 ? 1.f : 0.f);
    }
  }
  __syncthreads();

  // 4. 4-warp parallel Block-16 exact F32 inversion: sm_a = (I + A)^-1.
  // Phase A: warps 0..3 invert the four diagonal 16x16 blocks in parallel (15 steps).
  if (warp < 4) {
    const int base = warp * 16;
    for (int rr = 1; rr < 16; ++rr) {
      float s = 0.f;
      if (lane < rr) {
        s = -sm_a[(base + rr) * 68 + (base + lane)];
        for (int m = lane + 1; m < rr; ++m) {
          s = fmaf(-sm_a[(base + rr) * 68 + (base + m)], sm_a[(base + m) * 68 + (base + lane)], s);
        }
      }
      __syncwarp();
      if (lane < rr) sm_a[(base + rr) * 68 + (base + lane)] = s;
      __syncwarp();
    }
  }
  __syncthreads();
  // Phase B: merge (0,1) and (2,3) -> two 32x32 inverses using all 256 threads (sm_v as f32 scratch).
  float* sm_tmp = reinterpret_cast<float*>(sm_v);
  for (int idx = tid; idx < 512; idx += kChunkThreads) {
    const int blk = idx >> 8, ri = (idx >> 4) & 15, ci = idx & 15;
    const int rowOff = blk == 0 ? 16 : 48, colOff = blk == 0 ? 0 : 32;
    float s = 0.f;
    for (int m = 0; m <= ri; ++m) s = fmaf(-sm_a[(rowOff + ri) * 68 + (rowOff + m)], sm_a[(rowOff + m) * 68 + (colOff + ci)], s);
    sm_tmp[idx] = s;
  }
  __syncthreads();
  for (int idx = tid; idx < 512; idx += kChunkThreads) {
    const int blk = idx >> 8, ri = (idx >> 4) & 15, ci = idx & 15;
    const int rowOff = blk == 0 ? 16 : 48, colOff = blk == 0 ? 0 : 32;
    float s = 0.f;
    for (int m = ci; m < 16; ++m) s = fmaf(sm_tmp[(blk << 8) + (ri << 4) + m], sm_a[(colOff + m) * 68 + (colOff + ci)], s);
    sm_a[(rowOff + ri) * 68 + (colOff + ci)] = s;
  }
  __syncthreads();
  // Phase C: merge top 32x32 and bottom 32x32 -> full 64x64 inverse using all 256 threads.
  for (int idx = tid; idx < 1024; idx += kChunkThreads) {
    const int ri = idx >> 5, ci = idx & 31;
    float s = 0.f;
    for (int m = 0; m <= ri; ++m) s = fmaf(-sm_a[(32 + ri) * 68 + (32 + m)], sm_a[(32 + m) * 68 + ci], s);
    sm_tmp[idx] = s;
  }
  __syncthreads();
  for (int idx = tid; idx < 1024; idx += kChunkThreads) {
    const int ri = idx >> 5, ci = idx & 31;
    float s = 0.f;
    for (int m = ci; m < 32; ++m) s = fmaf(sm_tmp[(ri << 5) + m], sm_a[m * 68 + ci], s);
    sm_a[(32 + ri) * 68 + ci] = s;
  }
  __syncthreads();

  // Convert sm_a [64][68] f32 -> sm_ab [64][72] bf16 in-place (via registers, zero extra smem).
  uint32_t abReg[8];
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const int e = tid + p * kChunkThreads;  // 0..2047 (64 * 32 pairs)
    const int i = e >> 5, j2 = (e & 31) << 1;
    abReg[p] = Float2ToBf16x2(sm_a[i * 68 + j2], sm_a[i * 68 + j2 + 1]);
  }
  __syncthreads();
  uint32_t* sm_ab32 = reinterpret_cast<uint32_t*>(sm_a);  // [64][36] uint32 (stride 72 bf16)
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const int e = tid + p * kChunkThreads;
    const int i = e >> 5, j = e & 31;
    sm_ab32[i * 36 + j] = abReg[p];
  }
  __syncthreads();

  // 5. w = L_inv @ (beta * expCum * k) -> wOut[chunkBase, 64, 128] bf16.
  for (int c0 = 0; c0 < 128; c0 += 64) {
    for (int e = tid; e < 64 * 16; e += kChunkThreads) {
      const int i = e >> 4, j4 = (e & 15) << 2;
      const float sc = sm_beta[i] * sm_exp[i];
      const uint2 kv = *reinterpret_cast<const uint2*>(sm_k + i * 136 + c0 + j4);
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kv.y));
      *reinterpret_cast<uint2*>(sm_v + i * 72 + j4) = make_uint2(Float2ToBf16x2(f0.x * sc, f0.y * sc), Float2ToBf16x2(f1.x * sc, f1.y * sc));
    }
    __syncthreads();
    float acc[4][4] = {};
    for (int k0 = 0; k0 <= m0 + 15; k0 += 16) {
      const int k2 = k0 >> 1;
      const uint32_t a0 = sm_ab32[(m0 + r) * 36 + k2 + c];
      const uint32_t a1 = sm_ab32[(m0 + r + 8) * 36 + k2 + c];
      const uint32_t a2 = sm_ab32[(m0 + r) * 36 + k2 + c + 4];
      const uint32_t a3 = sm_ab32[(m0 + r + 8) * 36 + k2 + c + 4];
#pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int col = (wn0 + tn) * 8 + r;
        const uint32_t b0 = PackBf16x2(sm_v[(k0 + 2 * c) * 72 + col], sm_v[(k0 + 2 * c + 1) * 72 + col]);
        const uint32_t b1 = PackBf16x2(sm_v[(k0 + 2 * c + 8) * 72 + col], sm_v[(k0 + 2 * c + 9) * 72 + col]);
        MmaBf16(acc[tn], a0, a1, a2, a3, b0, b1);
      }
    }
    __nv_bfloat16* wDst = wOut + chunkBase * 64 * 128 + c0;
#pragma unroll
    for (int tn = 0; tn < 4; ++tn) {
      const int j0 = (wn0 + tn) * 8 + 2 * c;
      *reinterpret_cast<uint32_t*>(wDst + (m0 + r) * 128 + j0) = Float2ToBf16x2(acc[tn][0], acc[tn][1]);
      *reinterpret_cast<uint32_t*>(wDst + (m0 + r + 8) * 128 + j0) = Float2ToBf16x2(acc[tn][2], acc[tn][3]);
    }
    __syncthreads();
  }

  // 6. u = L_inv @ (beta * v) -> uOut[chunkBase, 64, Dv] bf16.
  for (int c0 = 0; c0 < sh.Dv; c0 += 64) {
    for (int e = tid; e < 64 * 16; e += kChunkThreads) {
      const int i = e >> 4, j4 = (e & 15) << 2;
      const int t = n * kChunk + i;
      uint2 packed = make_uint2(0u, 0u);
      if (sm_liveF[i] != 0.f) {
        const float sc = sm_beta[i];
        const size_t off = ((static_cast<size_t>(b) * sh.T + t) * sh.Hv + h) * sh.Dv + c0 + j4;
        const float4 vv = LoadQkv4(v + off);
        packed = make_uint2(Float2ToBf16x2(vv.x * sc, vv.y * sc), Float2ToBf16x2(vv.z * sc, vv.w * sc));
      }
      *reinterpret_cast<uint2*>(sm_v + i * 72 + j4) = packed;
    }
    __syncthreads();
    float acc[4][4] = {};
    for (int k0 = 0; k0 <= m0 + 15; k0 += 16) {
      const int k2 = k0 >> 1;
      const uint32_t a0 = sm_ab32[(m0 + r) * 36 + k2 + c];
      const uint32_t a1 = sm_ab32[(m0 + r + 8) * 36 + k2 + c];
      const uint32_t a2 = sm_ab32[(m0 + r) * 36 + k2 + c + 4];
      const uint32_t a3 = sm_ab32[(m0 + r + 8) * 36 + k2 + c + 4];
#pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int col = (wn0 + tn) * 8 + r;
        const uint32_t b0 = PackBf16x2(sm_v[(k0 + 2 * c) * 72 + col], sm_v[(k0 + 2 * c + 1) * 72 + col]);
        const uint32_t b1 = PackBf16x2(sm_v[(k0 + 2 * c + 8) * 72 + col], sm_v[(k0 + 2 * c + 9) * 72 + col]);
        MmaBf16(acc[tn], a0, a1, a2, a3, b0, b1);
      }
    }
    __nv_bfloat16* uDst = uOut + chunkBase * 64 * sh.Dv + c0;
#pragma unroll
    for (int tn = 0; tn < 4; ++tn) {
      const int j0 = (wn0 + tn) * 8 + 2 * c;
      *reinterpret_cast<uint32_t*>(uDst + (m0 + r) * sh.Dv + j0) = Float2ToBf16x2(acc[tn][0], acc[tn][1]);
      *reinterpret_cast<uint32_t*>(uDst + (m0 + r + 8) * sh.Dv + j0) = Float2ToBf16x2(acc[tn][2], acc[tn][3]);
    }
    __syncthreads();
  }

  // 7. intra = lower_incl((q @ k^T) * exp(cum_i - cum_j)) -> intraOut[chunkBase, 64, 64] bf16.
  {
    float acc[4][4] = {};
    const uint32_t* k32 = reinterpret_cast<const uint32_t*>(sm_k);
    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(sm_v);  // [64][36] uint32
    for (int c0 = 0; c0 < 128; c0 += 64) {
      for (int e = tid; e < 64 * 16; e += kChunkThreads) {
        const int i = e >> 4, j4 = (e & 15) << 2;
        const int t = n * kChunk + i;
        uint2 packed = make_uint2(0u, 0u);
        if (t < sh.T) {
          const size_t off = ((static_cast<size_t>(b) * sh.T + t) * sh.Hk + kh) * 128 + c0 + j4;
          packed = LoadQkv4AsBf16(q + off);
        }
        *reinterpret_cast<uint2*>(sm_v + i * 72 + j4) = packed;
      }
      __syncthreads();
      const int c2 = c0 >> 1;
      for (int k0 = 0; k0 < 64; k0 += 16) {
        const int k2 = k0 >> 1;
        const uint32_t a0 = q32[(m0 + r) * 36 + k2 + c];
        const uint32_t a1 = q32[(m0 + r + 8) * 36 + k2 + c];
        const uint32_t a2 = q32[(m0 + r) * 36 + k2 + c + 4];
        const uint32_t a3 = q32[(m0 + r + 8) * 36 + k2 + c + 4];
#pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
          const int n0 = (wn0 + tn) * 8;
          const uint32_t b0 = k32[(n0 + r) * 68 + c2 + k2 + c];
          const uint32_t b1 = k32[(n0 + r) * 68 + c2 + k2 + c + 4];
          MmaBf16(acc[tn], a0, a1, a2, a3, b0, b1);
        }
      }
      __syncthreads();
    }
    const int i0 = m0 + r, i1 = m0 + r + 8;
    const float ci0 = sm_cum[i0], ci1 = sm_cum[i1];
    __nv_bfloat16* inDst = intraOut + chunkBase * 64 * 64;
#pragma unroll
    for (int tn = 0; tn < 4; ++tn) {
      const int j0 = (wn0 + tn) * 8 + 2 * c, j1 = j0 + 1;
      const float cj0 = sm_cum[j0], cj1 = sm_cum[j1];
      const float v00 = i0 >= j0 ? acc[tn][0] * expf(ci0 - cj0) : 0.f;
      const float v01 = i0 >= j1 ? acc[tn][1] * expf(ci0 - cj1) : 0.f;
      const float v10 = i1 >= j0 ? acc[tn][2] * expf(ci1 - cj0) : 0.f;
      const float v11 = i1 >= j1 ? acc[tn][3] * expf(ci1 - cj1) : 0.f;
      *reinterpret_cast<uint32_t*>(inDst + i0 * 64 + j0) = Float2ToBf16x2(v00, v01);
      *reinterpret_cast<uint32_t*>(inDst + i1 * 64 + j0) = Float2ToBf16x2(v10, v11);
    }
  }
}

template <typename State, typename QkvT, typename OutT>
__global__ void __launch_bounds__(kChunkThreads, 2) GdnChunkRecurrenceKernel(
    const QkvT* __restrict__ q, const QkvT* __restrict__ k,
    const __nv_bfloat16* __restrict__ uAll, const __nv_bfloat16* __restrict__ wAll, const __nv_bfloat16* __restrict__ intraAll,
    const float* __restrict__ expCumAll, const float* __restrict__ toEndAll, const float* __restrict__ chunkDecayAll,
    State* pool, const int* __restrict__ slots, const int* __restrict__ positions,
    OutT* __restrict__ out, Shape sh, Commit cm)
{
  extern __shared__ __align__(16) uint8_t raw[];
  __nv_bfloat16* sm_s = reinterpret_cast<__nv_bfloat16*>(raw);             // [128][72] bf16
  __nv_bfloat16* sm_wq = sm_s + 128 * 72;                                  // [64][136] or [128][72] or [64][72] bf16
  __nv_bfloat16* sm_vn = sm_wq + 128 * 72;                                 // [64][72] bf16
  float* sm_exp = reinterpret_cast<float*>(sm_vn + 64 * 72);               // [64]
  float* sm_toEnd = sm_exp + 64;                                           // [64]
  float* sm_liveF = sm_toEnd + 64;                                         // [64]

  const int c0 = blockIdx.x * kDvBlock, h = blockIdx.y, b = blockIdx.z;
  const int kh = h / (sh.Hv / sh.Hk);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r = lane >> 2, c = lane & 3;
  const int wm = warp >> 1, m0 = wm * 16, wn0 = (warp & 1) * 4;

  int first = sh.T;
  for (int t = 0; t < sh.T; ++t) {
    if (slots[b * sh.T + t] >= 0) {
      first = t;
      break;
    }
  }
  if (first == sh.T) {
    for (int e = tid; e < sh.T * 16; e += kChunkThreads) {
      const int t = e >> 4, j4 = (e & 15) << 2;
      const size_t off = ((static_cast<size_t>(b) * sh.T + t) * sh.Hv + h) * sh.Dv + c0 + j4;
      StoreOut4Zero(out + off);
    }
    return;
  }

  const bool committed = cm.mode != kPlain;
  const int slot = committed ? cm.rows[b * 3] : slots[b * sh.T + first];
  const bool reset = positions[b * sh.T + first] == 0;
  const size_t headState = static_cast<size_t>(sh.Dk) * sh.Dv;
  const State* srcPool = pool + (static_cast<size_t>(slot) * sh.Hv + h) * headState;

  // Load initial S directly into warp's F32 registers sReg[8][4] (preserving full F32 state!).
  const int sRow0 = warp * 16 + r, sRow1 = sRow0 + 8;
  float sReg[8][4];
#pragma unroll
  for (int tn = 0; tn < 8; ++tn) {
    const int j0 = tn * 8 + 2 * c;
    if (reset) {
      sReg[tn][0] = sReg[tn][1] = sReg[tn][2] = sReg[tn][3] = 0.f;
    } else {
      const State* p0 = srcPool + static_cast<size_t>(sRow0) * sh.Dv + c0 + j0;
      const State* p1 = srcPool + static_cast<size_t>(sRow1) * sh.Dv + c0 + j0;
      if constexpr (sizeof(State) == 4) {
        const float2 a = *reinterpret_cast<const float2*>(p0);
        const float2 d = *reinterpret_cast<const float2*>(p1);
        sReg[tn][0] = a.x; sReg[tn][1] = a.y; sReg[tn][2] = d.x; sReg[tn][3] = d.y;
      } else {
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p0));
        const float2 d = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p1));
        sReg[tn][0] = a.x; sReg[tn][1] = a.y; sReg[tn][2] = d.x; sReg[tn][3] = d.y;
      }
    }
  }

  if (committed && !reset) {
    const int count = cm.rows[b * 3 + 2];
    const int W = sh.Dk + sh.Dv + 4;
    for (int recIdx = 0; recIdx < count; ++recIdx) {
      const float* rec = cm.records + ((static_cast<size_t>(slot) * cm.R + recIdx) * sh.Hv + h) * W;
      const float decay = expf(rec[sh.Dk + sh.Dv]);
      const float k0 = rec[sRow0], k1 = rec[sRow1];
#pragma unroll
      for (int tn = 0; tn < 8; ++tn) {
        const int j0 = tn * 8 + 2 * c;
        const float kv0 = rec[sh.Dk + c0 + j0], kv1 = rec[sh.Dk + c0 + j0 + 1];
        sReg[tn][0] = fmaf(k0, kv0, sReg[tn][0] * decay);
        sReg[tn][1] = fmaf(k0, kv1, sReg[tn][1] * decay);
        sReg[tn][2] = fmaf(k1, kv0, sReg[tn][2] * decay);
        sReg[tn][3] = fmaf(k1, kv1, sReg[tn][3] * decay);
      }
    }
  }

  // Stage S into sm_s[128][72] bf16 for the first chunk's w @ S and qd @ S.
#pragma unroll
  for (int tn = 0; tn < 8; ++tn) {
    const int j0 = tn * 8 + 2 * c;
    *reinterpret_cast<uint32_t*>(sm_s + sRow0 * 72 + j0) = Float2ToBf16x2(sReg[tn][0], sReg[tn][1]);
    *reinterpret_cast<uint32_t*>(sm_s + sRow1 * 72 + j0) = Float2ToBf16x2(sReg[tn][2], sReg[tn][3]);
  }
  __syncthreads();

  const int N = (sh.T + kChunk - 1) / kChunk;
  const size_t baseHead = (static_cast<size_t>(b) * sh.Hv + h) * N;
  const uint32_t* wq32 = reinterpret_cast<const uint32_t*>(sm_wq);

  for (int n = 0; n < N; ++n) {
    const size_t chunkBase = baseHead + n;
    if (tid < kChunk) {
      const int t = n * kChunk + tid;
      sm_liveF[tid] = (t < sh.T && slots[b * sh.T + t] >= 0) ? 1.f : 0.f;
      sm_exp[tid] = expCumAll[chunkBase * kChunk + tid];
      sm_toEnd[tid] = toEndAll[chunkBase * kChunk + tid];
    }

    // A. Load w[n] [64, 128] bf16 -> sm_wq[64][136], compute vNew = u[n] - w[n] @ S -> sm_vn[64][72] bf16.
    const __nv_bfloat16* wSrc = wAll + chunkBase * 64 * 128;
    for (int e = tid; e < 64 * 16; e += kChunkThreads) {
      const int i = e >> 4, d8 = (e & 15) << 3;
      *reinterpret_cast<uint4*>(sm_wq + i * 136 + d8) = *reinterpret_cast<const uint4*>(wSrc + i * 128 + d8);
    }
    __syncthreads();
    {
      float ws[4][4] = {};
      for (int k0 = 0; k0 < 128; k0 += 16) {
        const int k2 = k0 >> 1;
        const uint32_t a0 = wq32[(m0 + r) * 68 + k2 + c];
        const uint32_t a1 = wq32[(m0 + r + 8) * 68 + k2 + c];
        const uint32_t a2 = wq32[(m0 + r) * 68 + k2 + c + 4];
        const uint32_t a3 = wq32[(m0 + r + 8) * 68 + k2 + c + 4];
#pragma unroll
        for (int tn = 0; tn < 4; ++tn) {
          const int col = (wn0 + tn) * 8 + r;
          const uint32_t b0 = PackBf16x2(sm_s[(k0 + 2 * c) * 72 + col], sm_s[(k0 + 2 * c + 1) * 72 + col]);
          const uint32_t b1 = PackBf16x2(sm_s[(k0 + 2 * c + 8) * 72 + col], sm_s[(k0 + 2 * c + 9) * 72 + col]);
          MmaBf16(ws[tn], a0, a1, a2, a3, b0, b1);
        }
      }
      const __nv_bfloat16* uSrc = uAll + chunkBase * 64 * sh.Dv + c0;
#pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int j0 = (wn0 + tn) * 8 + 2 * c;
        const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(uSrc + (m0 + r) * sh.Dv + j0));
        const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(uSrc + (m0 + r + 8) * sh.Dv + j0));
        *reinterpret_cast<uint32_t*>(sm_vn + (m0 + r) * 72 + j0) = Float2ToBf16x2(u0.x - ws[tn][0], u0.y - ws[tn][1]);
        *reinterpret_cast<uint32_t*>(sm_vn + (m0 + r + 8) * 72 + j0) = Float2ToBf16x2(u1.x - ws[tn][2], u1.y - ws[tn][3]);
      }
    }
    __syncthreads();

    // B. Load qd[n] = q[n] * expCum[n] -> sm_wq[64][136] bf16, compute outAcc = qd[n] @ S.
    for (int e = tid; e < 64 * 32; e += kChunkThreads) {
      const int i = e >> 5, d4 = (e & 31) << 2;
      const int t = n * kChunk + i;
      uint2 packed = make_uint2(0u, 0u);
      if (t < sh.T) {
        const float ec = sm_exp[i];
        const size_t off = ((static_cast<size_t>(b) * sh.T + t) * sh.Hk + kh) * 128 + d4;
        const float4 qv = LoadQkv4(q + off);
        packed = make_uint2(Float2ToBf16x2(qv.x * ec, qv.y * ec), Float2ToBf16x2(qv.z * ec, qv.w * ec));
      }
      *reinterpret_cast<uint2*>(sm_wq + i * 136 + d4) = packed;
    }
    __syncthreads();
    float outAcc[4][4] = {};
    for (int k0 = 0; k0 < 128; k0 += 16) {
      const int k2 = k0 >> 1;
      const uint32_t a0 = wq32[(m0 + r) * 68 + k2 + c];
      const uint32_t a1 = wq32[(m0 + r + 8) * 68 + k2 + c];
      const uint32_t a2 = wq32[(m0 + r) * 68 + k2 + c + 4];
      const uint32_t a3 = wq32[(m0 + r + 8) * 68 + k2 + c + 4];
#pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int col = (wn0 + tn) * 8 + r;
        const uint32_t b0 = PackBf16x2(sm_s[(k0 + 2 * c) * 72 + col], sm_s[(k0 + 2 * c + 1) * 72 + col]);
        const uint32_t b1 = PackBf16x2(sm_s[(k0 + 2 * c + 8) * 72 + col], sm_s[(k0 + 2 * c + 9) * 72 + col]);
        MmaBf16(outAcc[tn], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();

    // C. Load intra[n] [64, 64] bf16 -> sm_wq (stride 72), accumulate outAcc += intra[n] @ vNew, write out.
    const __nv_bfloat16* inSrc = intraAll + chunkBase * 64 * 64;
    for (int e = tid; e < 64 * 8; e += kChunkThreads) {
      const int i = e >> 3, j8 = (e & 7) << 3;
      *reinterpret_cast<uint4*>(sm_wq + i * 72 + j8) = *reinterpret_cast<const uint4*>(inSrc + i * 64 + j8);
    }
    __syncthreads();
    for (int k0 = 0; k0 <= m0 + 15; k0 += 16) {
      const int k2 = k0 >> 1;
      const uint32_t a0 = wq32[(m0 + r) * 36 + k2 + c];
      const uint32_t a1 = wq32[(m0 + r + 8) * 36 + k2 + c];
      const uint32_t a2 = wq32[(m0 + r) * 36 + k2 + c + 4];
      const uint32_t a3 = wq32[(m0 + r + 8) * 36 + k2 + c + 4];
#pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int col = (wn0 + tn) * 8 + r;
        const uint32_t b0 = PackBf16x2(sm_vn[(k0 + 2 * c) * 72 + col], sm_vn[(k0 + 2 * c + 1) * 72 + col]);
        const uint32_t b1 = PackBf16x2(sm_vn[(k0 + 2 * c + 8) * 72 + col], sm_vn[(k0 + 2 * c + 9) * 72 + col]);
        MmaBf16(outAcc[tn], a0, a1, a2, a3, b0, b1);
      }
    }
    const int t0 = n * kChunk + m0 + r, t1 = t0 + 8;
    const float l0 = sm_liveF[m0 + r], l1 = sm_liveF[m0 + r + 8];
#pragma unroll
    for (int tn = 0; tn < 4; ++tn) {
      const int j0 = (wn0 + tn) * 8 + 2 * c;
      if (t0 < sh.T) {
        const size_t o0 = ((static_cast<size_t>(b) * sh.T + t0) * sh.Hv + h) * sh.Dv + c0 + j0;
        StoreOut2(out + o0, outAcc[tn][0] * l0, outAcc[tn][1] * l0);
      }
      if (t1 < sh.T) {
        const size_t o1 = ((static_cast<size_t>(b) * sh.T + t1) * sh.Hv + h) * sh.Dv + c0 + j0;
        StoreOut2(out + o1, outAcc[tn][2] * l1, outAcc[tn][3] * l1);
      }
    }
    __syncthreads();

    // D. Load kd[n]^T = (k[n] * toEnd[n])^T -> sm_wq as [128][72] bf16, update F32 sReg = chunkDecay * sReg + kd^T @ vNew.
    for (int e = tid; e < 64 * 32; e += kChunkThreads) {
      const int i = e >> 5, d4 = (e & 31) << 2;
      const int t = n * kChunk + i;
      float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
      if (sm_liveF[i] != 0.f) {
        const float te = sm_toEnd[i];
        const size_t off = ((static_cast<size_t>(b) * sh.T + t) * sh.Hk + kh) * 128 + d4;
        kv = LoadQkv4(k + off);
        kv = make_float4(kv.x * te, kv.y * te, kv.z * te, kv.w * te);
      }
      sm_wq[(d4 + 0) * 72 + i] = __float2bfloat16_rn(kv.x);
      sm_wq[(d4 + 1) * 72 + i] = __float2bfloat16_rn(kv.y);
      sm_wq[(d4 + 2) * 72 + i] = __float2bfloat16_rn(kv.z);
      sm_wq[(d4 + 3) * 72 + i] = __float2bfloat16_rn(kv.w);
    }
    __syncthreads();
    const float decay = chunkDecayAll[chunkBase];
#pragma unroll
    for (int tn = 0; tn < 8; ++tn) {
      sReg[tn][0] *= decay;
      sReg[tn][1] *= decay;
      sReg[tn][2] *= decay;
      sReg[tn][3] *= decay;
    }
    const int sm0 = warp * 16;
    for (int k0 = 0; k0 < kChunk; k0 += 16) {
      const int k2 = k0 >> 1;
      const uint32_t a0 = wq32[(sm0 + r) * 36 + k2 + c];
      const uint32_t a1 = wq32[(sm0 + r + 8) * 36 + k2 + c];
      const uint32_t a2 = wq32[(sm0 + r) * 36 + k2 + c + 4];
      const uint32_t a3 = wq32[(sm0 + r + 8) * 36 + k2 + c + 4];
#pragma unroll
      for (int tn = 0; tn < 8; ++tn) {
        const int col = tn * 8 + r;
        const uint32_t b0 = PackBf16x2(sm_vn[(k0 + 2 * c) * 72 + col], sm_vn[(k0 + 2 * c + 1) * 72 + col]);
        const uint32_t b1 = PackBf16x2(sm_vn[(k0 + 2 * c + 8) * 72 + col], sm_vn[(k0 + 2 * c + 9) * 72 + col]);
        MmaBf16(sReg[tn], a0, a1, a2, a3, b0, b1);
      }
    }
    if (n + 1 < N) {
#pragma unroll
      for (int tn = 0; tn < 8; ++tn) {
        const int j0 = tn * 8 + 2 * c;
        *reinterpret_cast<uint32_t*>(sm_s + sRow0 * 72 + j0) = Float2ToBf16x2(sReg[tn][0], sReg[tn][1]);
        *reinterpret_cast<uint32_t*>(sm_s + sRow1 * 72 + j0) = Float2ToBf16x2(sReg[tn][2], sReg[tn][3]);
      }
      __syncthreads();
    }
  }

  // Write final F32 sReg directly back to pool[slot, h, :, c0..c0+63].
  State* dstPool = pool + (static_cast<size_t>(slot) * sh.Hv + h) * headState;
#pragma unroll
  for (int tn = 0; tn < 8; ++tn) {
    const int j0 = tn * 8 + 2 * c;
    State* p0 = dstPool + static_cast<size_t>(sRow0) * sh.Dv + c0 + j0;
    State* p1 = dstPool + static_cast<size_t>(sRow1) * sh.Dv + c0 + j0;
    if constexpr (sizeof(State) == 4) {
      *reinterpret_cast<float2*>(p0) = make_float2(sReg[tn][0], sReg[tn][1]);
      *reinterpret_cast<float2*>(p1) = make_float2(sReg[tn][2], sReg[tn][3]);
    } else {
      *reinterpret_cast<uint32_t*>(p0) = Float2ToBf16x2(sReg[tn][0], sReg[tn][1]);
      *reinterpret_cast<uint32_t*>(p1) = Float2ToBf16x2(sReg[tn][2], sReg[tn][3]);
    }
  }
}

// Rec32 smem (kDvBlock32 = 32, 128 blocks across 48 SMs -> 3 blocks/SM = 1 wave!):
// sm_s [128][36] bf16 (9216 B) + sm_wq 17408 B + sm_vn [64][36] bf16 (4608 B) + 3*64 floats (768 B) = 32000 B.
constexpr int kDvBlock32 = 32;
constexpr size_t kRec32SmemBytes = 128 * 36 * 2 + 128 * 68 * 2 + 64 * 36 * 2 + 3 * 64 * 4;

template <typename State, typename QkvT, typename OutT>
__global__ void __launch_bounds__(kChunkThreads, 3) GdnChunkRecurrence32Kernel(
    const QkvT* __restrict__ q, const QkvT* __restrict__ k,
    const __nv_bfloat16* __restrict__ uAll, const __nv_bfloat16* __restrict__ wAll, const __nv_bfloat16* __restrict__ intraAll,
    const float* __restrict__ expCumAll, const float* __restrict__ toEndAll, const float* __restrict__ chunkDecayAll,
    State* pool, const int* __restrict__ slots, const int* __restrict__ positions,
    OutT* __restrict__ out, Shape sh, Commit cm)
{
  extern __shared__ __align__(16) uint8_t raw[];
  __nv_bfloat16* sm_s = reinterpret_cast<__nv_bfloat16*>(raw);             // [128][36] bf16
  __nv_bfloat16* sm_wq = sm_s + 128 * 36;                                  // [64][136] or [64][72] or [128][68] bf16
  __nv_bfloat16* sm_vn = sm_wq + 128 * 68;                                 // [64][36] bf16
  float* sm_exp = reinterpret_cast<float*>(sm_vn + 64 * 36);               // [64]
  float* sm_toEnd = sm_exp + 64;                                           // [64]
  float* sm_liveF = sm_toEnd + 64;                                         // [64]

  const int c0 = blockIdx.x * kDvBlock32, h = blockIdx.y, b = blockIdx.z;
  const int kh = h / (sh.Hv / sh.Hk);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r = lane >> 2, c = lane & 3;
  const int wm = warp >> 1, m0 = wm * 16, wn0 = (warp & 1) * 2;

  int first = sh.T;
  for (int t = 0; t < sh.T; ++t) {
    if (slots[b * sh.T + t] >= 0) {
      first = t;
      break;
    }
  }
  if (first == sh.T) {
    for (int e = tid; e < sh.T * 8; e += kChunkThreads) {
      const int t = e >> 3, j4 = (e & 7) << 2;
      const size_t off = ((static_cast<size_t>(b) * sh.T + t) * sh.Hv + h) * sh.Dv + c0 + j4;
      StoreOut4Zero(out + off);
    }
    return;
  }

  const bool committed = cm.mode != kPlain;
  const int slot = committed ? cm.rows[b * 3] : slots[b * sh.T + first];
  const bool reset = positions[b * sh.T + first] == 0;
  const size_t headState = static_cast<size_t>(sh.Dk) * sh.Dv;
  const State* srcPool = pool + (static_cast<size_t>(slot) * sh.Hv + h) * headState;

  const int sRow0 = warp * 16 + r, sRow1 = sRow0 + 8;
  float sReg[4][4];
#pragma unroll
  for (int tn = 0; tn < 4; ++tn) {
    const int j0 = tn * 8 + 2 * c;
    if (reset) {
      sReg[tn][0] = sReg[tn][1] = sReg[tn][2] = sReg[tn][3] = 0.f;
    } else {
      const State* p0 = srcPool + static_cast<size_t>(sRow0) * sh.Dv + c0 + j0;
      const State* p1 = srcPool + static_cast<size_t>(sRow1) * sh.Dv + c0 + j0;
      if constexpr (sizeof(State) == 4) {
        const float2 a = *reinterpret_cast<const float2*>(p0);
        const float2 d = *reinterpret_cast<const float2*>(p1);
        sReg[tn][0] = a.x; sReg[tn][1] = a.y; sReg[tn][2] = d.x; sReg[tn][3] = d.y;
      } else {
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p0));
        const float2 d = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p1));
        sReg[tn][0] = a.x; sReg[tn][1] = a.y; sReg[tn][2] = d.x; sReg[tn][3] = d.y;
      }
    }
  }

  if (committed && !reset) {
    const int count = cm.rows[b * 3 + 2];
    const int W = sh.Dk + sh.Dv + 4;
    for (int recIdx = 0; recIdx < count; ++recIdx) {
      const float* rec = cm.records + ((static_cast<size_t>(slot) * cm.R + recIdx) * sh.Hv + h) * W;
      const float decay = expf(rec[sh.Dk + sh.Dv]);
      const float k0 = rec[sRow0], k1 = rec[sRow1];
#pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int j0 = tn * 8 + 2 * c;
        const float kv0 = rec[sh.Dk + c0 + j0], kv1 = rec[sh.Dk + c0 + j0 + 1];
        sReg[tn][0] = fmaf(k0, kv0, sReg[tn][0] * decay);
        sReg[tn][1] = fmaf(k0, kv1, sReg[tn][1] * decay);
        sReg[tn][2] = fmaf(k1, kv0, sReg[tn][2] * decay);
        sReg[tn][3] = fmaf(k1, kv1, sReg[tn][3] * decay);
      }
    }
  }

#pragma unroll
  for (int tn = 0; tn < 4; ++tn) {
    const int j0 = tn * 8 + 2 * c;
    *reinterpret_cast<uint32_t*>(sm_s + sRow0 * 36 + j0) = Float2ToBf16x2(sReg[tn][0], sReg[tn][1]);
    *reinterpret_cast<uint32_t*>(sm_s + sRow1 * 36 + j0) = Float2ToBf16x2(sReg[tn][2], sReg[tn][3]);
  }
  __syncthreads();

  const int N = (sh.T + kChunk - 1) / kChunk;
  const size_t baseHead = (static_cast<size_t>(b) * sh.Hv + h) * N;
  const uint32_t* wq32 = reinterpret_cast<const uint32_t*>(sm_wq);

  for (int n = 0; n < N; ++n) {
    const size_t chunkBase = baseHead + n;
    if (tid < kChunk) {
      const int t = n * kChunk + tid;
      sm_liveF[tid] = (t < sh.T && slots[b * sh.T + t] >= 0) ? 1.f : 0.f;
      sm_exp[tid] = expCumAll[chunkBase * kChunk + tid];
      sm_toEnd[tid] = toEndAll[chunkBase * kChunk + tid];
    }

    // A. Load w[n] [64, 128] bf16 -> sm_wq[64][136], compute vNew = u[n] - w[n] @ S -> sm_vn[64][36] bf16.
    const __nv_bfloat16* wSrc = wAll + chunkBase * 64 * 128;
    for (int e = tid; e < 64 * 16; e += kChunkThreads) {
      const int i = e >> 4, d8 = (e & 15) << 3;
      *reinterpret_cast<uint4*>(sm_wq + i * 136 + d8) = *reinterpret_cast<const uint4*>(wSrc + i * 128 + d8);
    }
    __syncthreads();
    {
      float ws[2][4] = {};
      for (int k0 = 0; k0 < 128; k0 += 16) {
        const int k2 = k0 >> 1;
        const uint32_t a0 = wq32[(m0 + r) * 68 + k2 + c];
        const uint32_t a1 = wq32[(m0 + r + 8) * 68 + k2 + c];
        const uint32_t a2 = wq32[(m0 + r) * 68 + k2 + c + 4];
        const uint32_t a3 = wq32[(m0 + r + 8) * 68 + k2 + c + 4];
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
          const int col = (wn0 + tn) * 8 + r;
          const uint32_t b0 = PackBf16x2(sm_s[(k0 + 2 * c) * 36 + col], sm_s[(k0 + 2 * c + 1) * 36 + col]);
          const uint32_t b1 = PackBf16x2(sm_s[(k0 + 2 * c + 8) * 36 + col], sm_s[(k0 + 2 * c + 9) * 36 + col]);
          MmaBf16(ws[tn], a0, a1, a2, a3, b0, b1);
        }
      }
      const __nv_bfloat16* uSrc = uAll + chunkBase * 64 * sh.Dv + c0;
#pragma unroll
      for (int tn = 0; tn < 2; ++tn) {
        const int j0 = (wn0 + tn) * 8 + 2 * c;
        const float2 u0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(uSrc + (m0 + r) * sh.Dv + j0));
        const float2 u1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(uSrc + (m0 + r + 8) * sh.Dv + j0));
        *reinterpret_cast<uint32_t*>(sm_vn + (m0 + r) * 36 + j0) = Float2ToBf16x2(u0.x - ws[tn][0], u0.y - ws[tn][1]);
        *reinterpret_cast<uint32_t*>(sm_vn + (m0 + r + 8) * 36 + j0) = Float2ToBf16x2(u1.x - ws[tn][2], u1.y - ws[tn][3]);
      }
    }
    __syncthreads();

    // B. Load qd[n] = q[n] * expCum[n] -> sm_wq[64][136] bf16, compute outAcc = qd[n] @ S.
    for (int e = tid; e < 64 * 32; e += kChunkThreads) {
      const int i = e >> 5, d4 = (e & 31) << 2;
      const int t = n * kChunk + i;
      uint2 packed = make_uint2(0u, 0u);
      if (t < sh.T) {
        const float ec = sm_exp[i];
        const size_t off = ((static_cast<size_t>(b) * sh.T + t) * sh.Hk + kh) * 128 + d4;
        const float4 qv = LoadQkv4(q + off);
        packed = make_uint2(Float2ToBf16x2(qv.x * ec, qv.y * ec), Float2ToBf16x2(qv.z * ec, qv.w * ec));
      }
      *reinterpret_cast<uint2*>(sm_wq + i * 136 + d4) = packed;
    }
    __syncthreads();
    float outAcc[2][4] = {};
    for (int k0 = 0; k0 < 128; k0 += 16) {
      const int k2 = k0 >> 1;
      const uint32_t a0 = wq32[(m0 + r) * 68 + k2 + c];
      const uint32_t a1 = wq32[(m0 + r + 8) * 68 + k2 + c];
      const uint32_t a2 = wq32[(m0 + r) * 68 + k2 + c + 4];
      const uint32_t a3 = wq32[(m0 + r + 8) * 68 + k2 + c + 4];
#pragma unroll
      for (int tn = 0; tn < 2; ++tn) {
        const int col = (wn0 + tn) * 8 + r;
        const uint32_t b0 = PackBf16x2(sm_s[(k0 + 2 * c) * 36 + col], sm_s[(k0 + 2 * c + 1) * 36 + col]);
        const uint32_t b1 = PackBf16x2(sm_s[(k0 + 2 * c + 8) * 36 + col], sm_s[(k0 + 2 * c + 9) * 36 + col]);
        MmaBf16(outAcc[tn], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();

    // C. Load intra[n] [64, 64] bf16 -> sm_wq (stride 72), accumulate outAcc += intra[n] @ vNew, write out.
    const __nv_bfloat16* inSrc = intraAll + chunkBase * 64 * 64;
    for (int e = tid; e < 64 * 8; e += kChunkThreads) {
      const int i = e >> 3, j8 = (e & 7) << 3;
      *reinterpret_cast<uint4*>(sm_wq + i * 72 + j8) = *reinterpret_cast<const uint4*>(inSrc + i * 64 + j8);
    }
    __syncthreads();
    for (int k0 = 0; k0 <= m0 + 15; k0 += 16) {
      const int k2 = k0 >> 1;
      const uint32_t a0 = wq32[(m0 + r) * 36 + k2 + c];
      const uint32_t a1 = wq32[(m0 + r + 8) * 36 + k2 + c];
      const uint32_t a2 = wq32[(m0 + r) * 36 + k2 + c + 4];
      const uint32_t a3 = wq32[(m0 + r + 8) * 36 + k2 + c + 4];
#pragma unroll
      for (int tn = 0; tn < 2; ++tn) {
        const int col = (wn0 + tn) * 8 + r;
        const uint32_t b0 = PackBf16x2(sm_vn[(k0 + 2 * c) * 36 + col], sm_vn[(k0 + 2 * c + 1) * 36 + col]);
        const uint32_t b1 = PackBf16x2(sm_vn[(k0 + 2 * c + 8) * 36 + col], sm_vn[(k0 + 2 * c + 9) * 36 + col]);
        MmaBf16(outAcc[tn], a0, a1, a2, a3, b0, b1);
      }
    }
    const int t0 = n * kChunk + m0 + r, t1 = t0 + 8;
    const float l0 = sm_liveF[m0 + r], l1 = sm_liveF[m0 + r + 8];
#pragma unroll
    for (int tn = 0; tn < 2; ++tn) {
      const int j0 = (wn0 + tn) * 8 + 2 * c;
      if (t0 < sh.T) {
        const size_t o0 = ((static_cast<size_t>(b) * sh.T + t0) * sh.Hv + h) * sh.Dv + c0 + j0;
        StoreOut2(out + o0, outAcc[tn][0] * l0, outAcc[tn][1] * l0);
      }
      if (t1 < sh.T) {
        const size_t o1 = ((static_cast<size_t>(b) * sh.T + t1) * sh.Hv + h) * sh.Dv + c0 + j0;
        StoreOut2(out + o1, outAcc[tn][2] * l1, outAcc[tn][3] * l1);
      }
    }
    __syncthreads();

    // D. Load kd[n]^T = (k[n] * toEnd[n])^T -> sm_wq as [128][68] bf16, update F32 sReg.
    for (int e = tid; e < 64 * 32; e += kChunkThreads) {
      const int i = e >> 5, d4 = (e & 31) << 2;
      const int t = n * kChunk + i;
      float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
      if (sm_liveF[i] != 0.f) {
        const float te = sm_toEnd[i];
        const size_t off = ((static_cast<size_t>(b) * sh.T + t) * sh.Hk + kh) * 128 + d4;
        kv = LoadQkv4(k + off);
        kv = make_float4(kv.x * te, kv.y * te, kv.z * te, kv.w * te);
      }
      sm_wq[(d4 + 0) * 68 + i] = __float2bfloat16_rn(kv.x);
      sm_wq[(d4 + 1) * 68 + i] = __float2bfloat16_rn(kv.y);
      sm_wq[(d4 + 2) * 68 + i] = __float2bfloat16_rn(kv.z);
      sm_wq[(d4 + 3) * 68 + i] = __float2bfloat16_rn(kv.w);
    }
    __syncthreads();
    const float decay = chunkDecayAll[chunkBase];
#pragma unroll
    for (int tn = 0; tn < 4; ++tn) {
      sReg[tn][0] *= decay;
      sReg[tn][1] *= decay;
      sReg[tn][2] *= decay;
      sReg[tn][3] *= decay;
    }
    const int sm0 = warp * 16;
    for (int k0 = 0; k0 < kChunk; k0 += 16) {
      const int k2 = k0 >> 1;
      const uint32_t a0 = wq32[(sm0 + r) * 34 + k2 + c];
      const uint32_t a1 = wq32[(sm0 + r + 8) * 34 + k2 + c];
      const uint32_t a2 = wq32[(sm0 + r) * 34 + k2 + c + 4];
      const uint32_t a3 = wq32[(sm0 + r + 8) * 34 + k2 + c + 4];
#pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int col = tn * 8 + r;
        const uint32_t b0 = PackBf16x2(sm_vn[(k0 + 2 * c) * 36 + col], sm_vn[(k0 + 2 * c + 1) * 36 + col]);
        const uint32_t b1 = PackBf16x2(sm_vn[(k0 + 2 * c + 8) * 36 + col], sm_vn[(k0 + 2 * c + 9) * 36 + col]);
        MmaBf16(sReg[tn], a0, a1, a2, a3, b0, b1);
      }
    }
    if (n + 1 < N) {
#pragma unroll
      for (int tn = 0; tn < 4; ++tn) {
        const int j0 = tn * 8 + 2 * c;
        *reinterpret_cast<uint32_t*>(sm_s + sRow0 * 36 + j0) = Float2ToBf16x2(sReg[tn][0], sReg[tn][1]);
        *reinterpret_cast<uint32_t*>(sm_s + sRow1 * 36 + j0) = Float2ToBf16x2(sReg[tn][2], sReg[tn][3]);
      }
      __syncthreads();
    }
  }

  State* dstPool = pool + (static_cast<size_t>(slot) * sh.Hv + h) * headState;
#pragma unroll
  for (int tn = 0; tn < 4; ++tn) {
    const int j0 = tn * 8 + 2 * c;
    State* p0 = dstPool + static_cast<size_t>(sRow0) * sh.Dv + c0 + j0;
    State* p1 = dstPool + static_cast<size_t>(sRow1) * sh.Dv + c0 + j0;
    if constexpr (sizeof(State) == 4) {
      *reinterpret_cast<float2*>(p0) = make_float2(sReg[tn][0], sReg[tn][1]);
      *reinterpret_cast<float2*>(p1) = make_float2(sReg[tn][2], sReg[tn][3]);
    } else {
      *reinterpret_cast<uint32_t*>(p0) = Float2ToBf16x2(sReg[tn][0], sReg[tn][1]);
      *reinterpret_cast<uint32_t*>(p1) = Float2ToBf16x2(sReg[tn][2], sReg[tn][3]);
    }
  }
}

inline cudaError_t PrepareChunked()
{
  cudaError_t e = tlaloc_kernels::AllowMaxSharedMemory(GdnChunkPrepKernel<float>);
  if (e == cudaSuccess) e = tlaloc_kernels::AllowMaxSharedMemory(GdnChunkPrepKernel<__nv_bfloat16>);
  if (e == cudaSuccess) e = tlaloc_kernels::AllowMaxSharedMemory(GdnChunkRecurrenceKernel<float, float, float>);
  if (e == cudaSuccess) e = tlaloc_kernels::AllowMaxSharedMemory(GdnChunkRecurrenceKernel<__nv_bfloat16, float, float>);
  if (e == cudaSuccess) e = tlaloc_kernels::AllowMaxSharedMemory(GdnChunkRecurrenceKernel<float, __nv_bfloat16, float>);
  if (e == cudaSuccess) e = tlaloc_kernels::AllowMaxSharedMemory(GdnChunkRecurrenceKernel<__nv_bfloat16, __nv_bfloat16, float>);
  if (e == cudaSuccess) e = tlaloc_kernels::AllowMaxSharedMemory(GdnChunkRecurrenceKernel<float, __nv_bfloat16, __nv_bfloat16>);
  if (e == cudaSuccess) e = tlaloc_kernels::AllowMaxSharedMemory(GdnChunkRecurrenceKernel<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16>);
  if (e == cudaSuccess) e = tlaloc_kernels::AllowMaxSharedMemory(GdnChunkRecurrenceKernel<float, float, __nv_bfloat16>);
  if (e == cudaSuccess) e = tlaloc_kernels::AllowMaxSharedMemory(GdnChunkRecurrenceKernel<__nv_bfloat16, float, __nv_bfloat16>);
  if (e == cudaSuccess) e = tlaloc_kernels::AllowMaxSharedMemory(GdnChunkRecurrence32Kernel<float, float, float>);
  if (e == cudaSuccess) e = tlaloc_kernels::AllowMaxSharedMemory(GdnChunkRecurrence32Kernel<__nv_bfloat16, float, float>);
  if (e == cudaSuccess) e = tlaloc_kernels::AllowMaxSharedMemory(GdnChunkRecurrence32Kernel<float, __nv_bfloat16, float>);
  if (e == cudaSuccess) e = tlaloc_kernels::AllowMaxSharedMemory(GdnChunkRecurrence32Kernel<__nv_bfloat16, __nv_bfloat16, float>);
  if (e == cudaSuccess) e = tlaloc_kernels::AllowMaxSharedMemory(GdnChunkRecurrence32Kernel<float, __nv_bfloat16, __nv_bfloat16>);
  if (e == cudaSuccess) e = tlaloc_kernels::AllowMaxSharedMemory(GdnChunkRecurrence32Kernel<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16>);
  if (e == cudaSuccess) e = tlaloc_kernels::AllowMaxSharedMemory(GdnChunkRecurrence32Kernel<float, float, __nv_bfloat16>);
  if (e == cudaSuccess) e = tlaloc_kernels::AllowMaxSharedMemory(GdnChunkRecurrence32Kernel<__nv_bfloat16, float, __nv_bfloat16>);
  return e;
}

template <typename State, typename QkvT, typename OutT>
inline cudaError_t LaunchChunked(
    const QkvT* q, const QkvT* k, const QkvT* v, const float* g, const float* beta, State* pool, const int* slots,
    const int* positions, OutT* out, void* scratch, const Shape& sh, cudaStream_t stream, Commit cm = {})
{
  if (sh.Dk != 128 || sh.Dv % kDvBlock != 0 || sh.Hv % sh.Hk != 0 || cm.mode == kRecords) return cudaErrorInvalidValue;
  const int N = (sh.T + kChunk - 1) / kChunk;
  const size_t M = static_cast<size_t>(sh.B) * sh.Hv * N;
  char* s = static_cast<char*>(scratch);
  __nv_bfloat16* uAll = reinterpret_cast<__nv_bfloat16*>(s);
  s += Align16(M * kChunk * sh.Dv * sizeof(__nv_bfloat16));
  __nv_bfloat16* wAll = reinterpret_cast<__nv_bfloat16*>(s);
  s += Align16(M * kChunk * 128 * sizeof(__nv_bfloat16));
  __nv_bfloat16* intraAll = reinterpret_cast<__nv_bfloat16*>(s);
  s += Align16(M * kChunk * kChunk * sizeof(__nv_bfloat16));
  float* expCumAll = reinterpret_cast<float*>(s);
  s += Align16(M * kChunk * sizeof(float));
  float* toEndAll = reinterpret_cast<float*>(s);
  s += Align16(M * kChunk * sizeof(float));
  float* chunkDecayAll = reinterpret_cast<float*>(s);

  GdnChunkPrepKernel<QkvT><<<dim3(N, sh.Hv, sh.B), kChunkThreads, kPrepSmemBytes, stream>>>(
      q, k, v, g, beta, slots, uAll, wAll, intraAll, expCumAll, toEndAll, chunkDecayAll, sh);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return e;
  if (sh.B * sh.Hv * (sh.Dv / kDvBlock) <= 64) {
    GdnChunkRecurrence32Kernel<State, QkvT, OutT><<<dim3(sh.Dv / kDvBlock32, sh.Hv, sh.B), kChunkThreads, kRec32SmemBytes, stream>>>(
        q, k, uAll, wAll, intraAll, expCumAll, toEndAll, chunkDecayAll, pool, slots, positions, out, sh, cm);
  } else {
    GdnChunkRecurrenceKernel<State, QkvT, OutT><<<dim3(sh.Dv / kDvBlock, sh.Hv, sh.B), kChunkThreads, kRecSmemBytes, stream>>>(
        q, k, uAll, wAll, intraAll, expCumAll, toEndAll, chunkDecayAll, pool, slots, positions, out, sh, cm);
  }
  return cudaGetLastError();
}

}  // namespace gdr
