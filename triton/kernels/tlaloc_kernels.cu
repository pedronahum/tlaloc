// libtlaloc_kernels.so: the CUDA kernels Tlaloc's graphs call as XLA typed-FFI
// custom calls, and TlalocRegisterKernels, which registers them with a PJRT GPU
// plugin:
//   tlaloc_paged_attention  paged_attention.cu
//   tlaloc_fp4_gemm         fp4_gemm.cu
//   tlaloc_fp4_gemm_a4      moe_fp4.cu (W4A4, a dense product on the expert kernel)
//   tlaloc_moe_fp4          moe_fp4.cu
//   tlaloc_gated_delta      gated_delta.cu
//   tlaloc_moe_route        moe_route.cu
//   tlaloc_sample           sample.cu
//   tlaloc_indexer_topk     indexer.cu
#include "paged_attention.cu"
#include "moe_fp4.cu"
#include "gated_delta.cu"
#include "causal_conv.cu"
#include "gdn_fused.cu"
#include "gated_residual.cu"
#include "moe_route.cu"
#include "sample.cu"
#include "indexer.cu"

namespace {

// tlaloc_fp4_gemm
//   operands  x f32 [M, K] (M <= 16), codes u8 [ceil(N / 16), K / 64, 512],
//             scales u8 [ceil(N / 16), K / 64, 64] (fp4::PackFp4's layout), scale2 f32 [N]
//   results   y f32 [M, N], partial sums f32 [fp4::Splits(K, M), M, N]: K in chunks of 2048
//             for up to 8 rows, 1024 for more
XLA_FFI_Error* Fp4GemmHandler(XLA_FFI_CallFrame* frame)
{
  for (XLA_FFI_InternalExtension* ext = frame->extension_start; ext != nullptr; ext = ext->next) {
    if (ext->type == XLA_FFI_Extension_Metadata) {
      XLA_FFI_Metadata* md = reinterpret_cast<XLA_FFI_Metadata_Extension*>(ext)->metadata;
      md->api_version.major_version = XLA_FFI_API_MAJOR;
      md->api_version.minor_version = XLA_FFI_API_MINOR;
      md->traits = XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE;
      return nullptr;
    }
  }
  const XLA_FFI_Api* api = frame->api;
  if (frame->stage == XLA_FFI_ExecutionStage_INITIALIZE) {
    const cudaError_t e = fp4::Prepare();
    return e == cudaSuccess ? nullptr : Fail(api, XLA_FFI_Error_Code_INTERNAL, std::string("tlaloc_fp4_gemm: ") + cudaGetErrorString(e));
  }
  if (frame->stage != XLA_FFI_ExecutionStage_EXECUTE) return nullptr;
  auto invalid = [&](const std::string& m) {
    return Fail(api, XLA_FFI_Error_Code_INVALID_ARGUMENT, "tlaloc_fp4_gemm: " + m);
  };
  if (frame->args.size != 4 || frame->rets.size != 2) return invalid("takes 4 operands and returns 2 results");
  auto arg = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->args.args[i]); };
  auto ret = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->rets.rets[i]); };
  const XLA_FFI_Buffer *x = arg(0), *codes = arg(1), *scales = arg(2), *s2 = arg(3), *y = ret(0), *part = ret(1);
  if (x->rank != 2 || x->dtype != XLA_FFI_DataType_F32 || codes->rank != 3 || codes->dtype != XLA_FFI_DataType_U8 ||
      scales->rank != 3 || scales->dtype != XLA_FFI_DataType_U8 || s2->dtype != XLA_FFI_DataType_F32 || y->rank != 2 ||
      part->rank != 3) {
    return invalid("unexpected operand ranks or dtypes");
  }
  const int M = static_cast<int>(x->dims[0]), K = static_cast<int>(x->dims[1]), N = static_cast<int>(y->dims[1]);
  const bool partOk = M > 16 ? (part->dims[0] >= 1)
                             : (part->dims[0] == fp4::Splits(K, M) && part->dims[1] == M && part->dims[2] == N);
  if (M < 1 || M > 128 || K % 64 != 0 || codes->dims[0] != (N + 15) / 16 || codes->dims[1] != K / 64 ||
      codes->dims[2] != 512 || scales->dims[0] != codes->dims[0] || scales->dims[1] != K / 64 || scales->dims[2] != 64 ||
      s2->rank != 1 || s2->dims[0] != N || y->dims[0] != M || !partOk) {
    return invalid("unsupported shape");
  }
  XLA_FFI_Stream_Get_Args sa;
  std::memset(&sa, 0, sizeof(sa));
  sa.struct_size = XLA_FFI_Stream_Get_Args_STRUCT_SIZE;
  sa.ctx = frame->ctx;
  if (XLA_FFI_Error* err = api->XLA_FFI_Stream_Get(&sa)) return err;
  cudaStream_t stream = static_cast<cudaStream_t>(sa.stream);
  const cudaError_t e = fp4::Launch(static_cast<const float*>(x->data), codes->data, scales->data,
                                    static_cast<const float*>(s2->data), static_cast<float*>(y->data),
                                    static_cast<float*>(part->data), M, N, K, stream);
  if (e != cudaSuccess) return Fail(api, XLA_FFI_Error_Code_INTERNAL, std::string("tlaloc_fp4_gemm: ") + cudaGetErrorString(e));
  return nullptr;
}

// tlaloc_fp4_gemm_a4 (NVFP4_MATMUL with act_quant nvfp4)
//   operands  x f32 [M, K], codes u8 [N / 16, K / 64, 512], scales u8 [N / 16, K / 64, 64]
//             (fp4::PackFp4's layout), scale2 f32 [N]; N a multiple of 256, K of 128
//   results   y f32 [M, N], scratch u8 [moe::DenseFp4ScratchBytes(M, K)]
XLA_FFI_Error* Fp4GemmA4Handler(XLA_FFI_CallFrame* frame)
{
  for (XLA_FFI_InternalExtension* ext = frame->extension_start; ext != nullptr; ext = ext->next) {
    if (ext->type == XLA_FFI_Extension_Metadata) {
      XLA_FFI_Metadata* md = reinterpret_cast<XLA_FFI_Metadata_Extension*>(ext)->metadata;
      md->api_version.major_version = XLA_FFI_API_MAJOR;
      md->api_version.minor_version = XLA_FFI_API_MINOR;
      md->traits = XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE;
      return nullptr;
    }
  }
  const XLA_FFI_Api* api = frame->api;
  if (frame->stage == XLA_FFI_ExecutionStage_INITIALIZE) {
    const cudaError_t e = moe::Prepare();
    return e == cudaSuccess ? nullptr : Fail(api, XLA_FFI_Error_Code_INTERNAL, std::string("tlaloc_fp4_gemm_a4: ") + cudaGetErrorString(e));
  }
  if (frame->stage != XLA_FFI_ExecutionStage_EXECUTE) return nullptr;
  auto invalid = [&](const std::string& m) { return Fail(api, XLA_FFI_Error_Code_INVALID_ARGUMENT, "tlaloc_fp4_gemm_a4: " + m); };
  if (frame->args.size != 4 || frame->rets.size != 2) return invalid("takes 4 operands and returns 2 results");
  auto arg = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->args.args[i]); };
  auto ret = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->rets.rets[i]); };
  const XLA_FFI_Buffer *x = arg(0), *codes = arg(1), *scales = arg(2), *s2 = arg(3), *y = ret(0), *scratch = ret(1);
  if (x->rank != 2 || x->dtype != XLA_FFI_DataType_F32 || codes->rank != 3 || codes->dtype != XLA_FFI_DataType_U8 ||
      scales->rank != 3 || scales->dtype != XLA_FFI_DataType_U8 || s2->rank != 1 || s2->dtype != XLA_FFI_DataType_F32 ||
      y->rank != 2 || scratch->rank != 1) {
    return invalid("unexpected operand ranks or dtypes");
  }
  const int M = static_cast<int>(x->dims[0]), K = static_cast<int>(x->dims[1]), N = static_cast<int>(y->dims[1]);
  if (N % 256 != 0 || K % 128 != 0 || codes->dims[0] != N / 16 || codes->dims[1] != K / 64 || codes->dims[2] != 512 ||
      scales->dims[0] != N / 16 || scales->dims[1] != K / 64 || scales->dims[2] != 64 || s2->dims[0] != N || y->dims[0] != M ||
      scratch->dims[0] < static_cast<int64_t>(moe::DenseFp4ScratchBytes(M, K))) {
    return invalid("unsupported shape");
  }
  XLA_FFI_Stream_Get_Args sa;
  std::memset(&sa, 0, sizeof(sa));
  sa.struct_size = XLA_FFI_Stream_Get_Args_STRUCT_SIZE;
  sa.ctx = frame->ctx;
  if (XLA_FFI_Error* err = api->XLA_FFI_Stream_Get(&sa)) return err;
  const cudaError_t e = moe::LaunchDenseFp4(static_cast<const float*>(x->data), codes->data, scales->data,
                                            static_cast<const float*>(s2->data), static_cast<float*>(y->data), scratch->data,
                                            M, N, K, static_cast<cudaStream_t>(sa.stream));
  if (e != cudaSuccess) return Fail(api, XLA_FFI_Error_Code_INTERNAL, std::string("tlaloc_fp4_gemm_a4: ") + cudaGetErrorString(e));
  return nullptr;
}

// tlaloc_moe_fp4
//   operands  x f32 [R, H], top i32 [R, K] (expert ids), weights f32 [R, K],
//             gate/up codes u8 [E, 2I / 16, H / 64, 512], scales u8 [E, 2I / 16, H / 64, 64], row scales f32 [E, 2I],
//             down codes u8 [E, H / 16, I / 64, 512], scales u8 [E, H / 16, I / 64, 64], row scales f32 [E, H]
//             then, with a shared expert (16 operands): its gate/up codes u8 [2I / 16, H / 64, 512],
//             scales u8 [2I / 16, H / 64, 64], row scales f32 [2I], its down codes, scales and row
//             scales [H], and each row's weight for it f32 [R] (y = routed + weight * shared)
//   results   y f32 [R, H], scratch u8 [moe::ScratchBytes]
//   attrs     act_fp4 s32 (optional): 1 quantizes the activations to NVFP4 (W4A4, moe_fp4.cu)
XLA_FFI_Error* MoeFp4Handler(XLA_FFI_CallFrame* frame)
{
  for (XLA_FFI_InternalExtension* ext = frame->extension_start; ext != nullptr; ext = ext->next) {
    if (ext->type == XLA_FFI_Extension_Metadata) {
      XLA_FFI_Metadata* md = reinterpret_cast<XLA_FFI_Metadata_Extension*>(ext)->metadata;
      md->api_version.major_version = XLA_FFI_API_MAJOR;
      md->api_version.minor_version = XLA_FFI_API_MINOR;
      md->traits = XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE;
      return nullptr;
    }
  }
  const XLA_FFI_Api* api = frame->api;
  if (frame->stage == XLA_FFI_ExecutionStage_INITIALIZE) {
    const cudaError_t e = moe::Prepare();
    return e == cudaSuccess ? nullptr : Fail(api, XLA_FFI_Error_Code_INTERNAL, std::string("tlaloc_moe_fp4: ") + cudaGetErrorString(e));
  }
  if (frame->stage != XLA_FFI_ExecutionStage_EXECUTE) return nullptr;
  auto invalid = [&](const std::string& m) { return Fail(api, XLA_FFI_Error_Code_INVALID_ARGUMENT, "tlaloc_moe_fp4: " + m); };
  if ((frame->args.size != 9 && frame->args.size != 16) || frame->rets.size != 2) {
    return invalid("takes 9 operands (16 with a shared expert) and returns 2 results");
  }
  const bool withShared = frame->args.size == 16;
  auto arg = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->args.args[i]); };
  auto ret = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->rets.rets[i]); };
  const XLA_FFI_Buffer *x = arg(0), *top = arg(1), *w = arg(2), *guC = arg(3), *guS2 = arg(5), *dnC = arg(6), *y = ret(0),
                       *scratch = ret(1);
  if (x->rank != 2 || top->rank != 2 || guC->rank != 4 || dnC->rank != 4 || guS2->rank != 2 ||
      x->dtype != XLA_FFI_DataType_F32 || top->dtype != XLA_FFI_DataType_S32 || w->dtype != XLA_FFI_DataType_F32) {
    return invalid("unexpected operand ranks or dtypes");
  }
  moe::Shape sh;
  for (int64_t i = 0; i < frame->attrs.size; ++i) {
    const XLA_FFI_ByteSpan* name = frame->attrs.names[i];
    if (frame->attrs.types[i] != XLA_FFI_AttrType_SCALAR) continue;
    const XLA_FFI_Scalar* sc = static_cast<XLA_FFI_Scalar*>(frame->attrs.attrs[i]);
    if (name->len == 7 && std::memcmp(name->ptr, "act_fp4", 7) == 0 && sc->dtype == XLA_FFI_DataType_S32) {
      sh.actFp4 = *static_cast<const int32_t*>(sc->value) != 0;
    }
  }
  sh.R = static_cast<int>(x->dims[0]);
  sh.H = static_cast<int>(x->dims[1]);
  sh.K = static_cast<int>(top->dims[1]);
  sh.E = static_cast<int>(guC->dims[0]);
  sh.I = static_cast<int>(guS2->dims[1]) / 2;
  if (sh.H % 64 != 0 || sh.I % 64 != 0 || top->dims[0] != sh.R || guC->dims[1] != (2 * sh.I + 15) / 16 ||
      guC->dims[2] != sh.H / 64 || dnC->dims[1] != (sh.H + 15) / 16 || dnC->dims[2] != sh.I / 64 ||
      scratch->dims[0] < static_cast<int64_t>(moe::ScratchBytes(sh, withShared))) {
    return invalid("unsupported shape");
  }
  moe::SharedExpert sGu, sDn;
  const float* sharedW = nullptr;
  if (withShared) {
    const XLA_FFI_Buffer *c1 = arg(9), *s1 = arg(10), *r1 = arg(11), *c2 = arg(12), *s2b = arg(13), *r2 = arg(14), *wv = arg(15);
    if (c1->rank != 3 || c1->dims[0] != (2 * sh.I + 15) / 16 || c1->dims[1] != sh.H / 64 || s1->rank != 3 ||
        r1->rank != 1 || r1->dims[0] != 2 * sh.I || c2->rank != 3 || c2->dims[0] != (sh.H + 15) / 16 ||
        c2->dims[1] != sh.I / 64 || s2b->rank != 3 || r2->rank != 1 || r2->dims[0] != sh.H || wv->rank != 1 ||
        wv->dims[0] != sh.R || wv->dtype != XLA_FFI_DataType_F32) {
      return invalid("the shared expert's operands do not match the experts' shapes");
    }
    sGu.codes = c1->data; sGu.scales = s1->data; sGu.s2 = static_cast<const float*>(r1->data);
    sDn.codes = c2->data; sDn.scales = s2b->data; sDn.s2 = static_cast<const float*>(r2->data);
    sharedW = static_cast<const float*>(wv->data);
  }
  if (sh.actFp4 && !moe::Fp4Shape(sh)) return invalid("act_fp4 needs top-k >= 2 and H and I in multiples of 256 (and at most 4096)");
  XLA_FFI_Stream_Get_Args sa;
  std::memset(&sa, 0, sizeof(sa));
  sa.struct_size = XLA_FFI_Stream_Get_Args_STRUCT_SIZE;
  sa.ctx = frame->ctx;
  if (XLA_FFI_Error* err = api->XLA_FFI_Stream_Get(&sa)) return err;
  const cudaError_t e = moe::Launch(
      static_cast<const float*>(x->data), static_cast<const int*>(top->data), static_cast<const float*>(w->data),
      guC->data, arg(4)->data, static_cast<const float*>(guS2->data), dnC->data, arg(7)->data,
      static_cast<const float*>(arg(8)->data), static_cast<float*>(y->data), scratch->data, sh,
      static_cast<cudaStream_t>(sa.stream), sharedW, sGu, sDn);
  if (e != cudaSuccess) return Fail(api, XLA_FFI_Error_Code_INTERNAL, std::string("tlaloc_moe_fp4: ") + cudaGetErrorString(e));
  return nullptr;
}

// tlaloc_gated_delta (GATED_DELTA_RULE)
//   operands  q, k f32 [B, T, Hk, Dk], v f32 [B, T, Hv, Dv], g, beta f32 [B, T, Hv],
//             state pool f32 or bf16 [S, Hv, Dk, Dv], tokenSlots, positions i32 [B, T], writeSlots i32 [B, T] (optional)
//   results   out f32 [B, T, Hv, Dv], the pool (aliasing operand 5, updated in place)
//   committed (attribute mode: 1 final, 2 records): operands 8 commit i32 [B, 3] and 9 records
//             f32 [S, R, Hv, Dk + Dv + 4]; a third result, the records (aliasing operand 9)
XLA_FFI_Error* GatedDeltaHandler(XLA_FFI_CallFrame* frame)
{
  for (XLA_FFI_InternalExtension* ext = frame->extension_start; ext != nullptr; ext = ext->next) {
    if (ext->type == XLA_FFI_Extension_Metadata) {
      XLA_FFI_Metadata* md = reinterpret_cast<XLA_FFI_Metadata_Extension*>(ext)->metadata;
      md->api_version.major_version = XLA_FFI_API_MAJOR;
      md->api_version.minor_version = XLA_FFI_API_MINOR;
      md->traits = XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE;
      return nullptr;
    }
  }
  const XLA_FFI_Api* api = frame->api;
  if (frame->stage != XLA_FFI_ExecutionStage_EXECUTE) return nullptr;
  auto invalid = [&](const std::string& m) { return Fail(api, XLA_FFI_Error_Code_INVALID_ARGUMENT, "tlaloc_gated_delta: " + m); };
  const bool committed = frame->args.size == 10;
  if (committed ? frame->rets.size != 3 : ((frame->args.size != 8 && frame->args.size != 9) || frame->rets.size != 2)) {
    return invalid("takes 8 or 9 operands and returns 2 results, or 10 and 3 when committed");
  }
  auto arg = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->args.args[i]); };
  auto ret = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->rets.rets[i]); };
  const XLA_FFI_Buffer *q = arg(0), *v = arg(2), *pool = arg(5), *slots = arg(6), *outPool = ret(1);
  const bool bf16 = pool->dtype == XLA_FFI_DataType_BF16;
  if (q->rank != 4 || v->rank != 4 || pool->rank != 4 || q->dtype != XLA_FFI_DataType_F32 ||
      (pool->dtype != XLA_FFI_DataType_F32 && !bf16) || slots->dtype != XLA_FFI_DataType_S32) {
    return invalid("unexpected operand ranks or dtypes");
  }
  if (outPool->data != pool->data) return invalid("the pool result must alias operand 5");
  gdr::Commit cm;
  if (committed) {
    const XLA_FFI_Buffer *rows = arg(8), *records = arg(9);
    if (rows->dtype != XLA_FFI_DataType_S32 || records->dtype != XLA_FFI_DataType_F32 || records->rank != 4) {
      return invalid("unexpected commit or records operand");
    }
    if (ret(2)->data != records->data) return invalid("the records result must alias operand 9");
    int64_t mode = 0;
    for (int64_t a = 0; a < frame->attrs.size; ++a) {
      const XLA_FFI_ByteSpan* n = frame->attrs.names[a];
      if (std::string(n->ptr, n->len) == "mode" && frame->attrs.types[a] == XLA_FFI_AttrType_SCALAR) {
        const XLA_FFI_Scalar* sc = static_cast<const XLA_FFI_Scalar*>(frame->attrs.attrs[a]);
        if (sc->dtype == XLA_FFI_DataType_S32) mode = *static_cast<const int32_t*>(sc->value);
      }
    }
    if (mode != gdr::kFinal && mode != gdr::kRecords) return invalid("a committed call takes mode 1 (final) or 2 (records)");
    cm.rows = static_cast<const int*>(rows->data);
    cm.records = static_cast<float*>(records->data);
    cm.R = static_cast<int>(records->dims[1]);
    cm.mode = static_cast<gdr::Mode>(mode);
  }
  gdr::Shape sh;
  sh.B = static_cast<int>(q->dims[0]);
  sh.T = static_cast<int>(q->dims[1]);
  sh.Hk = static_cast<int>(q->dims[2]);
  sh.Dk = static_cast<int>(q->dims[3]);
  sh.Hv = static_cast<int>(v->dims[2]);
  sh.Dv = static_cast<int>(v->dims[3]);
  sh.S = static_cast<int>(pool->dims[0]);
  if (sh.Dk > 128 || sh.Dv % gdr::kCols != 0 || sh.Hv % sh.Hk != 0) return invalid("unsupported shape");
  XLA_FFI_Stream_Get_Args sa;
  std::memset(&sa, 0, sizeof(sa));
  sa.struct_size = XLA_FFI_Stream_Get_Args_STRUCT_SIZE;
  sa.ctx = frame->ctx;
  if (XLA_FFI_Error* err = api->XLA_FFI_Stream_Get(&sa)) return err;
  auto launch = [&](auto* statePool) {
    return gdr::Launch(
        static_cast<const float*>(q->data), static_cast<const float*>(arg(1)->data), static_cast<const float*>(v->data),
        static_cast<const float*>(arg(3)->data), static_cast<const float*>(arg(4)->data), statePool,
        static_cast<const int*>(slots->data), static_cast<const int*>(arg(7)->data),
        frame->args.size == 9 ? static_cast<const int*>(arg(8)->data) : nullptr, static_cast<float*>(ret(0)->data), sh,
        static_cast<cudaStream_t>(sa.stream), cm);
  };
  const cudaError_t e = bf16 ? launch(static_cast<__nv_bfloat16*>(pool->data)) : launch(static_cast<float*>(pool->data));
  if (e != cudaSuccess) return Fail(api, XLA_FFI_Error_Code_INTERNAL, std::string("tlaloc_gated_delta: ") + cudaGetErrorString(e));
  return nullptr;
}

// tlaloc_gated_delta_chunked (GATED_DELTA_RULE prefill, Dk == 128, Dv % 64 == 0)
//   operands  q, k f32 [B, T, Hk, Dk], v f32 [B, T, Hv, Dv], g, beta f32 [B, T, Hv],
//             state pool f32 or bf16 [S, Hv, Dk, Dv], tokenSlots, positions i32 [B, T]
//             committed (mode = 1 final): operands 8 commit i32 [B, 3] and 9 records f32 [S, R, Hv, Dk + Dv + 4]
//   results   out f32 [B, T, Hv, Dv], pool (aliasing operand 5), [records (aliasing operand 9)], scratch ui8 [bytes]
XLA_FFI_Error* GatedDeltaChunkedHandler(XLA_FFI_CallFrame* frame)
{
  for (XLA_FFI_InternalExtension* ext = frame->extension_start; ext != nullptr; ext = ext->next) {
    if (ext->type == XLA_FFI_Extension_Metadata) {
      XLA_FFI_Metadata* md = reinterpret_cast<XLA_FFI_Metadata_Extension*>(ext)->metadata;
      md->api_version.major_version = XLA_FFI_API_MAJOR;
      md->api_version.minor_version = XLA_FFI_API_MINOR;
      md->traits = XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE;
      return nullptr;
    }
  }
  const XLA_FFI_Api* api = frame->api;
  if (frame->stage == XLA_FFI_ExecutionStage_INITIALIZE) {
    const cudaError_t e = gdr::PrepareChunked();
    if (e != cudaSuccess) return Fail(api, XLA_FFI_Error_Code_INTERNAL, std::string("tlaloc_gated_delta_chunked init: ") + cudaGetErrorString(e));
    return nullptr;
  }
  if (frame->stage != XLA_FFI_ExecutionStage_EXECUTE) return nullptr;
  auto invalid = [&](const std::string& m) { return Fail(api, XLA_FFI_Error_Code_INVALID_ARGUMENT, "tlaloc_gated_delta_chunked: " + m); };
  const bool committed = frame->args.size == 10;
  if (committed ? frame->rets.size != 4 : (frame->args.size != 8 || frame->rets.size != 3)) {
    return invalid("takes 8 operands and 3 results, or 10 and 4 when committed");
  }
  auto arg = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->args.args[i]); };
  auto ret = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->rets.rets[i]); };
  const XLA_FFI_Buffer *q = arg(0), *k = arg(1), *v = arg(2), *pool = arg(5), *slots = arg(6), *outBuf = ret(0), *outPool = ret(1);
  const XLA_FFI_Buffer* scratch = ret(committed ? 3 : 2);
  const bool stateBf16 = pool->dtype == XLA_FFI_DataType_BF16;
  const bool qkvBf16 = q->dtype == XLA_FFI_DataType_BF16;
  const bool outBf16 = outBuf->dtype == XLA_FFI_DataType_BF16;
  if (q->rank != 4 || k->rank != 4 || v->rank != 4 || pool->rank != 4 ||
      (!qkvBf16 && q->dtype != XLA_FFI_DataType_F32) || k->dtype != q->dtype || v->dtype != q->dtype ||
      (!outBf16 && outBuf->dtype != XLA_FFI_DataType_F32) ||
      (pool->dtype != XLA_FFI_DataType_F32 && !stateBf16) || slots->dtype != XLA_FFI_DataType_S32) {
    return invalid("unexpected operand ranks or dtypes");
  }
  if (outPool->data != pool->data) return invalid("the pool result must alias operand 5");
  gdr::Commit cm;
  if (committed) {
    const XLA_FFI_Buffer *rows = arg(8), *records = arg(9);
    if (rows->dtype != XLA_FFI_DataType_S32 || records->dtype != XLA_FFI_DataType_F32 || records->rank != 4) {
      return invalid("unexpected commit or records operand");
    }
    if (ret(2)->data != records->data) return invalid("the records result must alias operand 9");
    cm.rows = static_cast<const int*>(rows->data);
    cm.records = static_cast<float*>(records->data);
    cm.R = static_cast<int>(records->dims[1]);
    cm.mode = gdr::kFinal;
  }
  gdr::Shape sh;
  sh.B = static_cast<int>(q->dims[0]);
  sh.T = static_cast<int>(q->dims[1]);
  sh.Hk = static_cast<int>(q->dims[2]);
  sh.Dk = static_cast<int>(q->dims[3]);
  sh.Hv = static_cast<int>(v->dims[2]);
  sh.Dv = static_cast<int>(v->dims[3]);
  sh.S = static_cast<int>(pool->dims[0]);
  if (sh.Dk != 128 || sh.Dv % gdr::kDvBlock != 0 || sh.Hv % sh.Hk != 0) return invalid("unsupported shape");
  if (scratch->rank != 1 || static_cast<size_t>(scratch->dims[0]) < gdr::ChunkedScratchBytes(sh)) {
    return invalid("scratch buffer too small");
  }
  XLA_FFI_Stream_Get_Args sa;
  std::memset(&sa, 0, sizeof(sa));
  sa.struct_size = XLA_FFI_Stream_Get_Args_STRUCT_SIZE;
  sa.ctx = frame->ctx;
  if (XLA_FFI_Error* err = api->XLA_FFI_Stream_Get(&sa)) return err;
  auto launch = [&](auto* statePool, auto* qPtr, auto* outPtr) {
    using QkvT = std::remove_const_t<std::remove_pointer_t<decltype(qPtr)>>;
    return gdr::LaunchChunked(
        qPtr, static_cast<const QkvT*>(k->data), static_cast<const QkvT*>(v->data),
        static_cast<const float*>(arg(3)->data), static_cast<const float*>(arg(4)->data), statePool,
        static_cast<const int*>(slots->data), static_cast<const int*>(arg(7)->data),
        outPtr, scratch->data, sh, static_cast<cudaStream_t>(sa.stream), cm);
  };
  auto dispatchOut = [&](auto* statePool, auto* qPtr) {
    return outBf16 ? launch(statePool, qPtr, static_cast<__nv_bfloat16*>(outBuf->data))
                   : launch(statePool, qPtr, static_cast<float*>(outBuf->data));
  };
  auto dispatchQkv = [&](auto* statePool) {
    return qkvBf16 ? dispatchOut(statePool, static_cast<const __nv_bfloat16*>(q->data))
                   : dispatchOut(statePool, static_cast<const float*>(q->data));
  };
  const cudaError_t e = stateBf16 ? dispatchQkv(static_cast<__nv_bfloat16*>(pool->data))
                                  : dispatchQkv(static_cast<float*>(pool->data));
  if (e != cudaSuccess) return Fail(api, XLA_FFI_Error_Code_INTERNAL, std::string("tlaloc_gated_delta_chunked: ") + cudaGetErrorString(e));
  return nullptr;
}

// tlaloc_causal_conv1d (CAUSAL_CONV1D prefill, K <= 16, F32, non-records)
//   operands  x f32 [B, T, C], w f32 [K, C], pool f32 [S, K-1, C], slots, positions i32 [B, T]
//             committed (FINAL): operands 5 commit i32 [B, 3] and 6 records f32 [S, R, C]
//   results   y f32 [B, T, C], pool (aliasing operand 2), [records (aliasing operand 6)]
XLA_FFI_Error* CausalConv1dHandler(XLA_FFI_CallFrame* frame)
{
  for (XLA_FFI_InternalExtension* ext = frame->extension_start; ext != nullptr; ext = ext->next) {
    if (ext->type == XLA_FFI_Extension_Metadata) {
      XLA_FFI_Metadata* md = reinterpret_cast<XLA_FFI_Metadata_Extension*>(ext)->metadata;
      md->api_version.major_version = XLA_FFI_API_MAJOR;
      md->api_version.minor_version = XLA_FFI_API_MINOR;
      md->traits = XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE;
      return nullptr;
    }
  }
  const XLA_FFI_Api* api = frame->api;
  if (frame->stage != XLA_FFI_ExecutionStage_EXECUTE) return nullptr;
  auto invalid = [&](const std::string& m) { return Fail(api, XLA_FFI_Error_Code_INVALID_ARGUMENT, "tlaloc_causal_conv1d: " + m); };
  const bool committed = frame->args.size == 7;
  if (committed ? frame->rets.size != 3 : (frame->args.size != 5 || frame->rets.size != 2)) {
    return invalid("takes 5 operands and 2 results, or 7 and 3 when committed");
  }
  auto arg = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->args.args[i]); };
  auto ret = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->rets.rets[i]); };
  const XLA_FFI_Buffer *x = arg(0), *w = arg(1), *pool = arg(2), *slots = arg(3), *pos = arg(4);
  const bool xBf16 = x->dtype == XLA_FFI_DataType_BF16;
  if (x->rank != 3 || w->rank != 2 || pool->rank != 3 ||
      (!xBf16 && x->dtype != XLA_FFI_DataType_F32) || ret(0)->dtype != x->dtype ||
      w->dtype != XLA_FFI_DataType_F32 || pool->dtype != XLA_FFI_DataType_F32 || slots->dtype != XLA_FFI_DataType_S32) {
    return invalid("unexpected operand ranks or dtypes");
  }
  bool silu = false;
  int32_t commitMode = 0;
  for (int64_t i = 0; i < frame->attrs.size; ++i) {
    const XLA_FFI_ByteSpan* name = frame->attrs.names[i];
    if (frame->attrs.types[i] != XLA_FFI_AttrType_SCALAR) continue;
    const XLA_FFI_Scalar* sc = static_cast<XLA_FFI_Scalar*>(frame->attrs.attrs[i]);
    if (name->len == 4 && std::memcmp(name->ptr, "silu", 4) == 0 && sc->dtype == XLA_FFI_DataType_S32) {
      silu = *static_cast<const int32_t*>(sc->value) != 0;
    } else if (name->len == 4 && std::memcmp(name->ptr, "mode", 4) == 0 && sc->dtype == XLA_FFI_DataType_S32) {
      commitMode = *static_cast<const int32_t*>(sc->value);
    }
  }
  if (ret(1)->data != pool->data) return invalid("pool result must alias operand 2");
  cconv::Commit cm;
  if (committed) {
    const XLA_FFI_Buffer *rows = arg(5), *records = arg(6);
    if (rows->dtype != XLA_FFI_DataType_S32 || records->dtype != XLA_FFI_DataType_F32 || records->rank != 3) {
      return invalid("unexpected commit or records operand");
    }
    if (ret(2)->data != records->data) return invalid("records result must alias operand 6");
    cm.rows = static_cast<const int*>(rows->data);
    cm.records = static_cast<float*>(records->data);
    cm.R = static_cast<int>(records->dims[1]);
    cm.committed = true;
    cm.writeRecords = (commitMode == 2);
  }
  cconv::Shape sh;
  sh.B = static_cast<int>(x->dims[0]);
  sh.T = static_cast<int>(x->dims[1]);
  sh.C = static_cast<int>(x->dims[2]);
  sh.K = static_cast<int>(w->dims[0]);
  sh.S = static_cast<int>(pool->dims[0]);
  XLA_FFI_Stream_Get_Args sa;
  std::memset(&sa, 0, sizeof(sa));
  sa.struct_size = XLA_FFI_Stream_Get_Args_STRUCT_SIZE;
  sa.ctx = frame->ctx;
  if (XLA_FFI_Error* err = api->XLA_FFI_Stream_Get(&sa)) return err;
  const cudaError_t e = cconv::Launch(
      x->data, static_cast<const float*>(w->data), static_cast<float*>(pool->data),
      static_cast<const int*>(slots->data), static_cast<const int*>(pos->data), ret(0)->data,
      xBf16, silu, sh, static_cast<cudaStream_t>(sa.stream), cm);
  if (e != cudaSuccess) return Fail(api, XLA_FFI_Error_Code_INTERNAL, std::string("tlaloc_causal_conv1d: ") + cudaGetErrorString(e));
  return nullptr;
}

// tlaloc_moe_route (a MOE_EXPERTS router's top-k)
//   operands  logits f32 [R, E], bias f32 [E] (sigmoid routing only)
//   results   top i32 [R, K], weights f32 [R, K]
//   attrs     sigmoid s32 (0: softmax), routed_scale f32 (sigmoid routing)
XLA_FFI_Error* MoeRouteHandler(XLA_FFI_CallFrame* frame)
{
  for (XLA_FFI_InternalExtension* ext = frame->extension_start; ext != nullptr; ext = ext->next) {
    if (ext->type == XLA_FFI_Extension_Metadata) {
      XLA_FFI_Metadata* md = reinterpret_cast<XLA_FFI_Metadata_Extension*>(ext)->metadata;
      md->api_version.major_version = XLA_FFI_API_MAJOR;
      md->api_version.minor_version = XLA_FFI_API_MINOR;
      md->traits = XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE;
      return nullptr;
    }
  }
  const XLA_FFI_Api* api = frame->api;
  if (frame->stage != XLA_FFI_ExecutionStage_EXECUTE) return nullptr;
  auto invalid = [&](const std::string& m) { return Fail(api, XLA_FFI_Error_Code_INVALID_ARGUMENT, "tlaloc_moe_route: " + m); };
  route::Shape sh;
  for (int64_t i = 0; i < frame->attrs.size; ++i) {
    const XLA_FFI_ByteSpan* name = frame->attrs.names[i];
    if (frame->attrs.types[i] != XLA_FFI_AttrType_SCALAR) continue;
    const XLA_FFI_Scalar* sc = static_cast<XLA_FFI_Scalar*>(frame->attrs.attrs[i]);
    if (name->len == 7 && std::memcmp(name->ptr, "sigmoid", 7) == 0 && sc->dtype == XLA_FFI_DataType_S32) {
      sh.sigmoid = *static_cast<const int32_t*>(sc->value) != 0;
    }
    if (name->len == 12 && std::memcmp(name->ptr, "routed_scale", 12) == 0 && sc->dtype == XLA_FFI_DataType_F32) {
      sh.scale = *static_cast<const float*>(sc->value);
    }
  }
  if (frame->args.size != (sh.sigmoid ? 2 : 1) || frame->rets.size != 2) {
    return invalid("takes the logits (and a bias for sigmoid routing) and returns 2 results");
  }
  auto arg = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->args.args[i]); };
  auto ret = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->rets.rets[i]); };
  const XLA_FFI_Buffer *x = arg(0), *top = ret(0), *w = ret(1);
  if (x->rank != 2 || x->dtype != XLA_FFI_DataType_F32 || top->rank != 2 || top->dtype != XLA_FFI_DataType_S32 ||
      w->rank != 2 || w->dtype != XLA_FFI_DataType_F32) {
    return invalid("unexpected operand ranks or dtypes");
  }
  sh.R = static_cast<int>(x->dims[0]);
  sh.E = static_cast<int>(x->dims[1]);
  sh.K = static_cast<int>(top->dims[1]);
  const XLA_FFI_Buffer* bias = sh.sigmoid ? arg(1) : nullptr;
  if (top->dims[0] != sh.R || w->dims[0] != sh.R || w->dims[1] != sh.K || sh.K < 1 || sh.K > route::kMaxTopK ||
      sh.K > sh.E || sh.E > 32 * route::kMaxPer ||
      (bias != nullptr && (bias->rank != 1 || bias->dims[0] != sh.E || bias->dtype != XLA_FFI_DataType_F32))) {
    return invalid("unsupported shape");
  }
  XLA_FFI_Stream_Get_Args sa;
  std::memset(&sa, 0, sizeof(sa));
  sa.struct_size = XLA_FFI_Stream_Get_Args_STRUCT_SIZE;
  sa.ctx = frame->ctx;
  if (XLA_FFI_Error* err = api->XLA_FFI_Stream_Get(&sa)) return err;
  const cudaError_t e = route::Launch(
      static_cast<const float*>(x->data), bias != nullptr ? static_cast<const float*>(bias->data) : nullptr,
      static_cast<int*>(top->data), static_cast<float*>(w->data), sh, static_cast<cudaStream_t>(sa.stream));
  if (e != cudaSuccess) return Fail(api, XLA_FFI_Error_Code_INTERNAL, std::string("tlaloc_moe_route: ") + cudaGetErrorString(e));
  return nullptr;
}

// tlaloc_sample (SAMPLE_TOKENS)
//   operands  logits f32 [N, V], draft i32 [N], temperature f32 [N], topP f32 [N], topK i32 [N],
//             seed i32 [N], position i32 [N]
//   results   token i32 [N]
XLA_FFI_Error* SampleHandler(XLA_FFI_CallFrame* frame)
{
  for (XLA_FFI_InternalExtension* ext = frame->extension_start; ext != nullptr; ext = ext->next) {
    if (ext->type == XLA_FFI_Extension_Metadata) {
      XLA_FFI_Metadata* md = reinterpret_cast<XLA_FFI_Metadata_Extension*>(ext)->metadata;
      md->api_version.major_version = XLA_FFI_API_MAJOR;
      md->api_version.minor_version = XLA_FFI_API_MINOR;
      md->traits = XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE;
      return nullptr;
    }
  }
  const XLA_FFI_Api* api = frame->api;
  if (frame->stage == XLA_FFI_ExecutionStage_INITIALIZE) {
    const cudaError_t e = sample::Prepare();
    return e == cudaSuccess ? nullptr : Fail(api, XLA_FFI_Error_Code_INTERNAL, std::string("tlaloc_sample: ") + cudaGetErrorString(e));
  }
  if (frame->stage != XLA_FFI_ExecutionStage_EXECUTE) return nullptr;
  auto invalid = [&](const std::string& m) { return Fail(api, XLA_FFI_Error_Code_INVALID_ARGUMENT, "tlaloc_sample: " + m); };
  if (frame->args.size != 7 || frame->rets.size != 1) return invalid("takes 7 operands and returns 1 result");
  auto arg = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->args.args[i]); };
  const XLA_FFI_Buffer *x = arg(0), *out = static_cast<XLA_FFI_Buffer*>(frame->rets.rets[0]);
  if (x->rank != 2 || x->dtype != XLA_FFI_DataType_F32 || out->rank != 1 || out->dtype != XLA_FFI_DataType_S32) {
    return invalid("unexpected operand ranks or dtypes");
  }
  const int N = static_cast<int>(x->dims[0]), V = static_cast<int>(x->dims[1]);
  const XLA_FFI_DataType want[7] = {XLA_FFI_DataType_F32, XLA_FFI_DataType_S32, XLA_FFI_DataType_F32, XLA_FFI_DataType_F32,
                                    XLA_FFI_DataType_S32, XLA_FFI_DataType_S32, XLA_FFI_DataType_S32};
  for (int i = 1; i < 7; ++i) {
    if (arg(i)->rank != 1 || arg(i)->dims[0] != N || arg(i)->dtype != want[i]) return invalid("unexpected operand shapes or dtypes");
  }
  if (out->dims[0] != N) return invalid("unsupported shape");
  XLA_FFI_Stream_Get_Args sa;
  std::memset(&sa, 0, sizeof(sa));
  sa.struct_size = XLA_FFI_Stream_Get_Args_STRUCT_SIZE;
  sa.ctx = frame->ctx;
  if (XLA_FFI_Error* err = api->XLA_FFI_Stream_Get(&sa)) return err;
  const cudaError_t e = sample::Launch(
      static_cast<const float*>(x->data), N, V, static_cast<const int*>(arg(1)->data), static_cast<const float*>(arg(2)->data),
      static_cast<const float*>(arg(3)->data), static_cast<const int*>(arg(4)->data), static_cast<const int*>(arg(5)->data),
      static_cast<const int*>(arg(6)->data), static_cast<int*>(out->data), static_cast<cudaStream_t>(sa.stream));
  if (e != cudaSuccess) return Fail(api, XLA_FFI_Error_Code_INTERNAL, std::string("tlaloc_sample: ") + cudaGetErrorString(e));
  return nullptr;
}

// tlaloc_indexer_topk (INDEXER_TOPK)
//   operands  query f32 [R, H, D], chunkKeys f32 [P, bs, 1, D], blockTables i32 [Tb, M], seqLens i32 [R],
//             weights f32 [R, H] (optional, NemoChonk's DSA: per-head, applied after the relu)
//   results   keep i32 [R, C], scores f32 [R, C] (scratch)
//   attrs     chunk s32, top_k s32, scale f32
XLA_FFI_Error* IndexerTopkHandler(XLA_FFI_CallFrame* frame)
{
  for (XLA_FFI_InternalExtension* ext = frame->extension_start; ext != nullptr; ext = ext->next) {
    if (ext->type == XLA_FFI_Extension_Metadata) {
      XLA_FFI_Metadata* md = reinterpret_cast<XLA_FFI_Metadata_Extension*>(ext)->metadata;
      md->api_version.major_version = XLA_FFI_API_MAJOR;
      md->api_version.minor_version = XLA_FFI_API_MINOR;
      md->traits = XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE;
      return nullptr;
    }
  }
  const XLA_FFI_Api* api = frame->api;
  if (frame->stage == XLA_FFI_ExecutionStage_INITIALIZE) {
    const cudaError_t e = indexer::Prepare();
    return e == cudaSuccess ? nullptr : Fail(api, XLA_FFI_Error_Code_INTERNAL, std::string("tlaloc_indexer_topk: ") + cudaGetErrorString(e));
  }
  if (frame->stage != XLA_FFI_ExecutionStage_EXECUTE) return nullptr;
  auto invalid = [&](const std::string& m) { return Fail(api, XLA_FFI_Error_Code_INVALID_ARGUMENT, "tlaloc_indexer_topk: " + m); };
  if ((frame->args.size != 4 && frame->args.size != 5) || frame->rets.size != 2) {
    return invalid("takes 4 operands (or 5 with the per-head weights) and returns 2 results");
  }
  indexer::Shape sh;
  bool hasChunk = false, hasTopK = false, hasScale = false;
  for (int64_t i = 0; i < frame->attrs.size; ++i) {
    const XLA_FFI_ByteSpan* name = frame->attrs.names[i];
    if (frame->attrs.types[i] != XLA_FFI_AttrType_SCALAR) continue;
    const XLA_FFI_Scalar* sc = static_cast<XLA_FFI_Scalar*>(frame->attrs.attrs[i]);
    if (name->len == 5 && std::memcmp(name->ptr, "chunk", 5) == 0 && sc->dtype == XLA_FFI_DataType_S32) {
      sh.chunk = *static_cast<const int32_t*>(sc->value);
      hasChunk = true;
    }
    if (name->len == 5 && std::memcmp(name->ptr, "top_k", 5) == 0 && sc->dtype == XLA_FFI_DataType_S32) {
      sh.topK = *static_cast<const int32_t*>(sc->value);
      hasTopK = true;
    }
    if (name->len == 5 && std::memcmp(name->ptr, "scale", 5) == 0 && sc->dtype == XLA_FFI_DataType_F32) {
      sh.scale = *static_cast<const float*>(sc->value);
      hasScale = true;
    }
    if (name->len == 9 && std::memcmp(name->ptr, "bitpacked", 9) == 0 && sc->dtype == XLA_FFI_DataType_S32) {
      sh.bitpacked = *static_cast<const int32_t*>(sc->value) != 0;
    }
  }
  if (!hasChunk || !hasTopK || !hasScale) return invalid("needs s32 'chunk' and 'top_k' and an f32 'scale'");
  auto arg = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->args.args[i]); };
  auto ret = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->rets.rets[i]); };
  const XLA_FFI_Buffer *q = arg(0), *k = arg(1), *t = arg(2), *l = arg(3), *keep = ret(0), *scores = ret(1);
  if (q->rank != 3 || q->dtype != XLA_FFI_DataType_F32 || k->rank != 4 || k->dtype != XLA_FFI_DataType_F32 ||
      t->rank != 2 || t->dtype != XLA_FFI_DataType_S32 || l->rank != 1 || l->dtype != XLA_FFI_DataType_S32 ||
      keep->rank != 2 || keep->dtype != XLA_FFI_DataType_S32 || scores->rank != 2 || scores->dtype != XLA_FFI_DataType_F32) {
    return invalid("unexpected operand ranks or dtypes");
  }
  sh.R = static_cast<int>(q->dims[0]);
  sh.H = static_cast<int>(q->dims[1]);
  sh.D = static_cast<int>(q->dims[2]);
  sh.bs = static_cast<int>(k->dims[1]);
  sh.Tb = static_cast<int>(t->dims[0]);
  sh.M = static_cast<int>(t->dims[1]);
  sh.C = static_cast<int>(scores->dims[1]);
  const int64_t wantKeepCols = sh.bitpacked ? (sh.C / 32) : sh.C;
  if (k->dims[2] != 1 || k->dims[3] != sh.D || l->dims[0] != sh.R || keep->dims[0] != sh.R || scores->dims[0] != sh.R ||
      (sh.bitpacked && (sh.C % 32 != 0)) || keep->dims[1] != wantKeepCols ||
      sh.Tb < 1 || sh.R % sh.Tb != 0 || sh.chunk < 1 || sh.bs % sh.chunk != 0 ||
      static_cast<int64_t>(sh.C) * sh.chunk != static_cast<int64_t>(sh.M) * sh.bs || sh.topK < 1 ||
      sh.H > indexer::kMaxHeads || sh.D > indexer::kMaxDim || indexer::ScoreSharedBytes(sh) > 96 * 1024) {
    return invalid("unsupported shape");
  }
  if (frame->args.size == 5) {
    const XLA_FFI_Buffer* w = arg(4);
    if (w->rank != 2 || w->dtype != XLA_FFI_DataType_F32 || w->dims[0] != sh.R || w->dims[1] != sh.H) {
      return invalid("weights must be f32 [R, H]");
    }
    sh.weights = static_cast<const float*>(w->data);
  }
  XLA_FFI_Stream_Get_Args sa;
  std::memset(&sa, 0, sizeof(sa));
  sa.struct_size = XLA_FFI_Stream_Get_Args_STRUCT_SIZE;
  sa.ctx = frame->ctx;
  if (XLA_FFI_Error* err = api->XLA_FFI_Stream_Get(&sa)) return err;
  const cudaError_t e = indexer::Launch(
      static_cast<const float*>(q->data), static_cast<const float*>(k->data), static_cast<const int*>(t->data),
      static_cast<const int*>(l->data), static_cast<int*>(keep->data), static_cast<float*>(scores->data), sh,
      static_cast<cudaStream_t>(sa.stream));
  if (e != cudaSuccess) return Fail(api, XLA_FFI_Error_Code_INTERNAL, std::string("tlaloc_indexer_topk: ") + cudaGetErrorString(e));
  return nullptr;
}

// tlaloc_hc_prep: optional residual inject + per-stream RMSNorm + row FP8 quant + injectW dot.
//   operands (3): streams bf16 [R,N,D], normGain bf16/f32 [N*D], injectW bf16/f32 [N*D,N]
//   results  (4): flatFp8 f8e4m3fn [R,N*D], aScale f32 [R], invRms f32 [R,N], nextWts f32 [R,N]
//   operands (5): + prevOut f32/bf16 [R,D], prevWts f32 [R,N]
//   operands (7): + prevOut f32/bf16 [R,D], prevWts f32 [R,N], prevScaleA f32 [R], prevScaleB f32 [D]
//   results  (5): streamsOut bf16 [R,N,D], flatFp8, aScale, invRms, nextWts
//   attrs       : eps f32 (default 1e-6)
XLA_FFI_Error* HcPrepHandler(XLA_FFI_CallFrame* frame)
{
  for (XLA_FFI_InternalExtension* ext = frame->extension_start; ext != nullptr; ext = ext->next) {
    if (ext->type == XLA_FFI_Extension_Metadata) {
      XLA_FFI_Metadata* md = reinterpret_cast<XLA_FFI_Metadata_Extension*>(ext)->metadata;
      md->api_version.major_version = XLA_FFI_API_MAJOR;
      md->api_version.minor_version = XLA_FFI_API_MINOR;
      md->traits = XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE;
      return nullptr;
    }
  }
  const XLA_FFI_Api* api = frame->api;
  if (frame->stage != XLA_FFI_ExecutionStage_EXECUTE) return nullptr;
  auto invalid = [&](const std::string& m) { return Fail(api, XLA_FFI_Error_Code_INVALID_ARGUMENT, "tlaloc_hc_prep: " + m); };
  const bool fuseInject = frame->args.size == 5 || frame->args.size == 7;
  const bool scalePrev = frame->args.size == 7;
  if (!fuseInject && frame->args.size != 3) {
    return invalid("takes 3, 5, or 7 operands");
  }
  const int ro0 = fuseInject ? 1 : 0;
  if (frame->rets.size < ro0 + 3) return invalid("too few results");
  const bool outBf16 = static_cast<XLA_FFI_Buffer*>(frame->rets.rets[ro0])->dtype == XLA_FFI_DataType_BF16;
  const int64_t wantRets = outBf16 ? (ro0 + 3) : (ro0 + 4);
  if (frame->rets.size != wantRets) {
    return invalid("unexpected result count for FP8 or BF16 flat output");
  }
  auto arg = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->args.args[i]); };
  auto ret = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->rets.rets[i]); };
  const XLA_FFI_Buffer *streams = arg(0), *gain = arg(1), *injW = arg(2);
  const bool gainBf16 = gain->dtype == XLA_FFI_DataType_BF16;
  const bool injBf16 = injW->dtype == XLA_FFI_DataType_BF16;
  if (streams->rank != 3 || streams->dtype != XLA_FFI_DataType_BF16 ||
      gain->rank != 1 || (!gainBf16 && gain->dtype != XLA_FFI_DataType_F32) ||
      injW->rank != 2 || (!injBf16 && injW->dtype != XLA_FFI_DataType_F32)) {
    return invalid("unexpected operand ranks or dtypes");
  }
  hc::Shape sh;
  sh.R = static_cast<int>(streams->dims[0]);
  sh.N = static_cast<int>(streams->dims[1]);
  sh.D = static_cast<int>(streams->dims[2]);
  for (int64_t i = 0; i < frame->attrs.size; ++i) {
    const XLA_FFI_ByteSpan* name = frame->attrs.names[i];
    if (frame->attrs.types[i] != XLA_FFI_AttrType_SCALAR) continue;
    const XLA_FFI_Scalar* sc = static_cast<XLA_FFI_Scalar*>(frame->attrs.attrs[i]);
    if (name->len == 3 && std::memcmp(name->ptr, "eps", 3) == 0 && sc->dtype == XLA_FFI_DataType_F32) {
      sh.eps = *static_cast<const float*>(sc->value);
    }
  }
  const void* prevOut = nullptr;
  bool prevBf16 = false;
  const float* prevWts = nullptr;
  const float* prevScaleA = nullptr;
  const float* prevScaleB = nullptr;
  __nv_bfloat16* streamsOut = nullptr;
  int ro = 0;
  if (fuseInject) {
    const XLA_FFI_Buffer *po = arg(3), *pw = arg(4), *so = ret(0);
    prevBf16 = po->dtype == XLA_FFI_DataType_BF16;
    if (po->rank != 2 || (!prevBf16 && po->dtype != XLA_FFI_DataType_F32) ||
        pw->rank != 2 || pw->dtype != XLA_FFI_DataType_F32 ||
        so->rank != 3 || so->dtype != XLA_FFI_DataType_BF16) {
      return invalid("unexpected inject operands or streamsOut result");
    }
    prevOut = po->data;
    prevWts = static_cast<const float*>(pw->data);
    streamsOut = static_cast<__nv_bfloat16*>(so->data);
    if (scalePrev) {
      const XLA_FFI_Buffer *psa = arg(5), *psb = arg(6);
      if (psa->dtype != XLA_FFI_DataType_F32 || psb->dtype != XLA_FFI_DataType_F32) {
        return invalid("prevScaleA and prevScaleB must be f32");
      }
      prevScaleA = static_cast<const float*>(psa->data);
      prevScaleB = static_cast<const float*>(psb->data);
    }
    ro = 1;
  }
  XLA_FFI_Stream_Get_Args sa;
  std::memset(&sa, 0, sizeof(sa));
  sa.struct_size = XLA_FFI_Stream_Get_Args_STRUCT_SIZE;
  sa.ctx = frame->ctx;
  if (XLA_FFI_Error* err = api->XLA_FFI_Stream_Get(&sa)) return err;
  cudaError_t e;
  if (outBf16) {
    const XLA_FFI_Buffer *flat = ret(ro), *invRms = ret(ro + 1), *nextWts = ret(ro + 2);
    if (flat->dtype != XLA_FFI_DataType_BF16 || invRms->dtype != XLA_FFI_DataType_F32 ||
        nextWts->dtype != XLA_FFI_DataType_F32) {
      return invalid("unexpected result dtypes for BF16 mode");
    }
    e = hc::LaunchPrepBf16(
        static_cast<const __nv_bfloat16*>(streams->data), gain->data, gainBf16, injW->data, injBf16,
        prevOut, prevBf16, prevWts, fuseInject, prevScaleA, prevScaleB, streamsOut,
        static_cast<__nv_bfloat16*>(flat->data),
        static_cast<float*>(invRms->data), static_cast<float*>(nextWts->data),
        sh, static_cast<cudaStream_t>(sa.stream));
  } else {
    const XLA_FFI_Buffer *fp8 = ret(ro), *aScale = ret(ro + 1), *invRms = ret(ro + 2), *nextWts = ret(ro + 3);
    if (fp8->dtype != XLA_FFI_DataType_F8E4M3FN || aScale->dtype != XLA_FFI_DataType_F32 ||
        invRms->dtype != XLA_FFI_DataType_F32 || nextWts->dtype != XLA_FFI_DataType_F32) {
      return invalid("unexpected result dtypes");
    }
    e = hc::LaunchPrep(
        static_cast<const __nv_bfloat16*>(streams->data), gain->data, gainBf16, injW->data, injBf16,
        prevOut, prevBf16, prevWts, fuseInject, prevScaleA, prevScaleB, streamsOut,
        static_cast<uint8_t*>(fp8->data), static_cast<float*>(aScale->data),
        static_cast<float*>(invRms->data), static_cast<float*>(nextWts->data),
        sh, static_cast<cudaStream_t>(sa.stream));
  }
  if (e != cudaSuccess) return Fail(api, XLA_FFI_Error_Code_INTERNAL, std::string("tlaloc_hc_prep: ") + cudaGetErrorString(e));
  return nullptr;
}

// tlaloc_hc_mix: fused FP8 scale + sigmoid(up) * sn -> mean over N streams.
//   operands (6): streams bf16 [R,N,D], invRms f32 [R,N], normGain bf16/f32 [N*D],
//                 rawUp bf16/f32 [R,N*D], upScaleA f32 [R], upScaleB f32 [N*D]
//   results  (1): x f32 [R,D]
//   results  (3): x f32 [R,D], xFp8 f8e4m3fn [R,D], xScale f32 [R]
XLA_FFI_Error* HcMixHandler(XLA_FFI_CallFrame* frame)
{
  for (XLA_FFI_InternalExtension* ext = frame->extension_start; ext != nullptr; ext = ext->next) {
    if (ext->type == XLA_FFI_Extension_Metadata) {
      XLA_FFI_Metadata* md = reinterpret_cast<XLA_FFI_Metadata_Extension*>(ext)->metadata;
      md->api_version.major_version = XLA_FFI_API_MAJOR;
      md->api_version.minor_version = XLA_FFI_API_MINOR;
      md->traits = XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE;
      return nullptr;
    }
  }
  const XLA_FFI_Api* api = frame->api;
  if (frame->stage == XLA_FFI_ExecutionStage_INITIALIZE) {
    const cudaError_t e = hc::Prepare();
    return e == cudaSuccess ? nullptr : Fail(api, XLA_FFI_Error_Code_INTERNAL, std::string("tlaloc_hc_mix: ") + cudaGetErrorString(e));
  }
  if (frame->stage != XLA_FFI_ExecutionStage_EXECUTE) return nullptr;
  auto invalid = [&](const std::string& m) { return Fail(api, XLA_FFI_Error_Code_INVALID_ARGUMENT, "tlaloc_hc_mix: " + m); };
  const bool emitFp8 = frame->rets.size == 3;
  const bool unscaled = frame->args.size == 4;
  if ((!unscaled && frame->args.size != 6) || (frame->rets.size != 1 && !emitFp8)) {
    return invalid("takes 4 or 6 operands and 1 or 3 results");
  }
  auto arg = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->args.args[i]); };
  auto ret = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->rets.rets[i]); };
  const XLA_FFI_Buffer *streams = arg(0), *invRms = arg(1), *gain = arg(2), *op3 = arg(3), *xOut = ret(0);
  const bool gainBf16 = gain->dtype == XLA_FFI_DataType_BF16;
  const XLA_FFI_Buffer* op4 = unscaled ? nullptr : arg(4);
  const XLA_FFI_Buffer* sbBuf = unscaled ? nullptr : arg(5);
  const bool fusedUp = !unscaled && op4->dtype == XLA_FFI_DataType_F8E4M3FN;
  if (streams->rank != 3 || streams->dtype != XLA_FFI_DataType_BF16 ||
      invRms->rank != 2 || invRms->dtype != XLA_FFI_DataType_F32 ||
      gain->rank != 1 || (!gainBf16 && gain->dtype != XLA_FFI_DataType_F32) ||
      (!unscaled && sbBuf->dtype != XLA_FFI_DataType_F32) || xOut->dtype != XLA_FFI_DataType_F32) {
    return invalid("unexpected operand or result ranks/dtypes");
  }
  uint8_t* xFp8 = nullptr;
  float* xScale = nullptr;
  if (emitFp8) {
    const XLA_FFI_Buffer *fp8Buf = ret(1), *scBuf = ret(2);
    if (fp8Buf->dtype != XLA_FFI_DataType_F8E4M3FN || scBuf->dtype != XLA_FFI_DataType_F32) {
      return invalid("xFp8 must be f8e4m3fn and xScale must be f32");
    }
    xFp8 = static_cast<uint8_t*>(fp8Buf->data);
    xScale = static_cast<float*>(scBuf->data);
  }
  hc::Shape sh;
  sh.R = static_cast<int>(streams->dims[0]);
  sh.N = static_cast<int>(streams->dims[1]);
  sh.D = static_cast<int>(streams->dims[2]);
  XLA_FFI_Stream_Get_Args sa;
  std::memset(&sa, 0, sizeof(sa));
  sa.struct_size = XLA_FFI_Stream_Get_Args_STRUCT_SIZE;
  sa.ctx = frame->ctx;
  if (XLA_FFI_Error* err = api->XLA_FFI_Stream_Get(&sa)) return err;
  cudaError_t e;
  if (unscaled) {
    const bool upBf16 = op3->dtype == XLA_FFI_DataType_BF16;
    if (op3->rank != 2 || (!upBf16 && op3->dtype != XLA_FFI_DataType_F32)) {
      return invalid("rawUp must be bf16/f32 [R,N*D]");
    }
    e = hc::LaunchMixUnscaled(
        static_cast<const __nv_bfloat16*>(streams->data), static_cast<const float*>(invRms->data),
        gain->data, gainBf16, op3->data, upBf16,
        static_cast<float*>(xOut->data), xFp8, xScale, sh, static_cast<cudaStream_t>(sa.stream));
  } else if (fusedUp) {
    if (op3->rank != 2 || op3->dtype != XLA_FFI_DataType_F32 || op4->rank != 2) {
      return invalid("fused Up+Mix requires low f32 [R,K] and upW f8e4m3fn [K,N*D]");
    }
    const int K = static_cast<int>(op3->dims[1]);
    e = hc::LaunchUpMix(
        static_cast<const __nv_bfloat16*>(streams->data), static_cast<const float*>(invRms->data),
        gain->data, gainBf16, static_cast<const float*>(op3->data), static_cast<const uint8_t*>(op4->data),
        static_cast<const float*>(sbBuf->data), static_cast<float*>(xOut->data), xFp8, xScale,
        sh, K, static_cast<cudaStream_t>(sa.stream));
  } else {
    const bool upBf16 = op3->dtype == XLA_FFI_DataType_BF16;
    if (op3->rank != 2 || (!upBf16 && op3->dtype != XLA_FFI_DataType_F32) || op4->dtype != XLA_FFI_DataType_F32) {
      return invalid("rawUp must be bf16/f32 [R,N*D] and upScaleA must be f32 [R]");
    }
    e = hc::LaunchMix(
        static_cast<const __nv_bfloat16*>(streams->data), static_cast<const float*>(invRms->data),
        gain->data, gainBf16, op3->data, upBf16,
        static_cast<const float*>(op4->data), static_cast<const float*>(sbBuf->data),
        static_cast<float*>(xOut->data), xFp8, xScale, sh, static_cast<cudaStream_t>(sa.stream));
  }
  if (e != cudaSuccess) return Fail(api, XLA_FFI_Error_Code_INTERNAL, std::string("tlaloc_hc_mix: ") + cudaGetErrorString(e));
  return nullptr;
}

// tlaloc_gdn_prep (GDN_PREP): fused FP8 scale + K=4 causal conv + SiLU + L2-norm + split.
//   operands (7): rawQkvz bf16 [R, C+Vw], scaleA f32 [R], scaleB f32 [C+Vw], convW f32 [4, C],
//                 pool f32 [S, 3, C], slots i32 [B, T], positions i32 [B, T]
//            (9): + commitRows i32 [B, 3], convRecords f32 [S, Rrec, C]
//   results  (5): qn bf16 [B,T,Hk,Dk], kn bf16 [B,T,Hk,Dk], v bf16 [B,T,Hv,Dv], z bf16 [R,Vw],
//                 poolOut (aliases operand 4)
//            (6): + convRecordsOut (aliases operand 8)
XLA_FFI_Error* GdnPrepHandler(XLA_FFI_CallFrame* frame)
{
  for (XLA_FFI_InternalExtension* ext = frame->extension_start; ext != nullptr; ext = ext->next) {
    if (ext->type == XLA_FFI_Extension_Metadata) {
      XLA_FFI_Metadata* md = reinterpret_cast<XLA_FFI_Metadata_Extension*>(ext)->metadata;
      md->api_version.major_version = XLA_FFI_API_MAJOR;
      md->api_version.minor_version = XLA_FFI_API_MINOR;
      md->traits = XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE;
      return nullptr;
    }
  }
  const XLA_FFI_Api* api = frame->api;
  if (frame->stage != XLA_FFI_ExecutionStage_EXECUTE) return nullptr;
  auto invalid = [&](const std::string& m) { return Fail(api, XLA_FFI_Error_Code_INVALID_ARGUMENT, "tlaloc_gdn_prep: " + m); };
  const bool committed = frame->args.size == 9;
  if (committed ? frame->rets.size != 6 : (frame->args.size != 7 || frame->rets.size != 5)) {
    return invalid("takes 7 operands / 5 results, or 9 / 6 when committed");
  }
  auto arg = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->args.args[i]); };
  auto ret = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->rets.rets[i]); };
  const XLA_FFI_Buffer *raw = arg(0), *sA = arg(1), *sB = arg(2), *w = arg(3), *pool = arg(4), *slots = arg(5), *pos = arg(6);
  const XLA_FFI_Buffer *qn = ret(0), *kn = ret(1), *v = ret(2), *z = ret(3), *poolOut = ret(4);
  if (raw->rank != 2 || raw->dtype != XLA_FFI_DataType_BF16 ||
      sA->dtype != XLA_FFI_DataType_F32 || sB->dtype != XLA_FFI_DataType_F32 ||
      w->rank != 2 || w->dtype != XLA_FFI_DataType_F32 || w->dims[0] != 4 ||
      pool->rank != 3 || pool->dtype != XLA_FFI_DataType_F32 || pool->dims[1] != 3 ||
      slots->rank != 2 || slots->dtype != XLA_FFI_DataType_S32 ||
      pos->rank != 2 || pos->dtype != XLA_FFI_DataType_S32 ||
      qn->rank != 4 || qn->dtype != XLA_FFI_DataType_BF16 ||
      kn->rank != 4 || kn->dtype != XLA_FFI_DataType_BF16 ||
      v->rank != 4 || v->dtype != XLA_FFI_DataType_BF16 ||
      z->rank != 2 || z->dtype != XLA_FFI_DataType_BF16) {
    return invalid("unexpected operand or result ranks/dtypes");
  }
  if (poolOut->data != pool->data) return invalid("pool result must alias operand 4");
  cconv::Commit cm;
  if (committed) {
    const XLA_FFI_Buffer *rows = arg(7), *rec = arg(8);
    if (rows->dtype != XLA_FFI_DataType_S32 || rec->dtype != XLA_FFI_DataType_F32 || rec->rank != 3) {
      return invalid("unexpected commit or records operand");
    }
    if (ret(5)->data != rec->data) return invalid("records result must alias operand 8");
    cm.rows = static_cast<const int*>(rows->data);
    cm.records = static_cast<float*>(rec->data);
    cm.R = static_cast<int>(rec->dims[1]);
    cm.committed = true;
  }
  gdn_prep::Shape sh;
  sh.B = static_cast<int>(qn->dims[0]);
  sh.T = static_cast<int>(qn->dims[1]);
  sh.Hk = static_cast<int>(qn->dims[2]);
  sh.Dk = static_cast<int>(qn->dims[3]);
  sh.Hv = static_cast<int>(v->dims[2]);
  sh.Dv = static_cast<int>(v->dims[3]);
  sh.S = static_cast<int>(pool->dims[0]);
  XLA_FFI_Stream_Get_Args sa;
  std::memset(&sa, 0, sizeof(sa));
  sa.struct_size = XLA_FFI_Stream_Get_Args_STRUCT_SIZE;
  sa.ctx = frame->ctx;
  if (XLA_FFI_Error* err = api->XLA_FFI_Stream_Get(&sa)) return err;
  const cudaError_t e = gdn_prep::Launch(
      static_cast<const __nv_bfloat16*>(raw->data), static_cast<const float*>(sA->data),
      static_cast<const float*>(sB->data), static_cast<const float*>(w->data),
      static_cast<float*>(pool->data), static_cast<const int*>(slots->data),
      static_cast<const int*>(pos->data), static_cast<__nv_bfloat16*>(qn->data),
      static_cast<__nv_bfloat16*>(kn->data), static_cast<__nv_bfloat16*>(v->data),
      static_cast<__nv_bfloat16*>(z->data), sh, static_cast<cudaStream_t>(sa.stream), cm);
  if (e != cudaSuccess) return Fail(api, XLA_FFI_Error_Code_INTERNAL, std::string("tlaloc_gdn_prep: ") + cudaGetErrorString(e));
  return nullptr;
}

// tlaloc_gdn_out_norm_fp8 (GDN_OUT_NORM_FP8): fused optional per-head RMSNorm(o) * act(z) + FP8 quant.
//   operands (2 or 3): o bf16/f32 [R, W], z bf16/f32 [R, W], [w bf16/f32 [Dv] when do_norm=1]
//   results  (2): outFp8 f8e4m3fn [R, W], aScale f32 [R]
//   attrs       : hv s32, dv s32, eps f32, sigmoid_gate s32
XLA_FFI_Error* GdnOutNormFp8Handler(XLA_FFI_CallFrame* frame)
{
  for (XLA_FFI_InternalExtension* ext = frame->extension_start; ext != nullptr; ext = ext->next) {
    if (ext->type == XLA_FFI_Extension_Metadata) {
      XLA_FFI_Metadata* md = reinterpret_cast<XLA_FFI_Metadata_Extension*>(ext)->metadata;
      md->api_version.major_version = XLA_FFI_API_MAJOR;
      md->api_version.minor_version = XLA_FFI_API_MINOR;
      md->traits = XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE;
      return nullptr;
    }
  }
  const XLA_FFI_Api* api = frame->api;
  if (frame->stage != XLA_FFI_ExecutionStage_EXECUTE) return nullptr;
  auto invalid = [&](const std::string& m) { return Fail(api, XLA_FFI_Error_Code_INVALID_ARGUMENT, "tlaloc_gdn_out_norm_fp8: " + m); };
  const bool doNorm = frame->args.size == 3;
  if ((!doNorm && frame->args.size != 2) || frame->rets.size != 2) {
    return invalid("takes 2 or 3 operands and returns 2 results");
  }
  auto arg = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->args.args[i]); };
  auto ret = [&](int i) { return static_cast<XLA_FFI_Buffer*>(frame->rets.rets[i]); };
  const XLA_FFI_Buffer *o = arg(0), *z = arg(1), *fp8 = ret(0), *aScale = ret(1);
  const bool oBf16 = o->dtype == XLA_FFI_DataType_BF16;
  const bool zBf16 = z->dtype == XLA_FFI_DataType_BF16;
  if (o->rank != 2 || (!oBf16 && o->dtype != XLA_FFI_DataType_F32) ||
      z->rank != 2 || (!zBf16 && z->dtype != XLA_FFI_DataType_F32) ||
      fp8->rank != 2 || fp8->dtype != XLA_FFI_DataType_F8E4M3FN ||
      aScale->rank != 1 || aScale->dtype != XLA_FFI_DataType_F32) {
    return invalid("unexpected operand or result ranks/dtypes");
  }
  const void* wData = nullptr;
  bool wBf16 = false;
  if (doNorm) {
    const XLA_FFI_Buffer* w = arg(2);
    wBf16 = w->dtype == XLA_FFI_DataType_BF16;
    if (w->rank != 1 || (!wBf16 && w->dtype != XLA_FFI_DataType_F32)) return invalid("w must be 1D bf16 or f32");
    wData = w->data;
  }
  gdn_out::Shape sh;
  sh.R = static_cast<int>(o->dims[0]);
  sh.Hv = 1;
  sh.Dv = static_cast<int>(o->dims[1]);
  sh.doNorm = doNorm;
  for (int64_t i = 0; i < frame->attrs.size; ++i) {
    const XLA_FFI_ByteSpan* name = frame->attrs.names[i];
    if (frame->attrs.types[i] != XLA_FFI_AttrType_SCALAR) continue;
    const XLA_FFI_Scalar* sc = static_cast<XLA_FFI_Scalar*>(frame->attrs.attrs[i]);
    if (name->len == 2 && std::memcmp(name->ptr, "hv", 2) == 0 && sc->dtype == XLA_FFI_DataType_S32) {
      sh.Hv = *static_cast<const int32_t*>(sc->value);
    } else if (name->len == 2 && std::memcmp(name->ptr, "dv", 2) == 0 && sc->dtype == XLA_FFI_DataType_S32) {
      sh.Dv = *static_cast<const int32_t*>(sc->value);
    } else if (name->len == 3 && std::memcmp(name->ptr, "eps", 3) == 0 && sc->dtype == XLA_FFI_DataType_F32) {
      sh.eps = *static_cast<const float*>(sc->value);
    } else if (name->len == 12 && std::memcmp(name->ptr, "sigmoid_gate", 12) == 0 && sc->dtype == XLA_FFI_DataType_S32) {
      sh.sigmoidGate = *static_cast<const int32_t*>(sc->value) != 0;
    }
  }
  if (static_cast<int64_t>(sh.Hv) * sh.Dv != o->dims[1]) return invalid("hv * dv must equal o width");
  XLA_FFI_Stream_Get_Args sa;
  std::memset(&sa, 0, sizeof(sa));
  sa.struct_size = XLA_FFI_Stream_Get_Args_STRUCT_SIZE;
  sa.ctx = frame->ctx;
  if (XLA_FFI_Error* err = api->XLA_FFI_Stream_Get(&sa)) return err;
  const cudaError_t e = gdn_out::Launch(
      o->data, oBf16, z->data, zBf16, wData, wBf16,
      static_cast<uint8_t*>(fp8->data), static_cast<float*>(aScale->data), sh,
      static_cast<cudaStream_t>(sa.stream));
  if (e != cudaSuccess) return Fail(api, XLA_FFI_Error_Code_INTERNAL, std::string("tlaloc_gdn_out_norm_fp8: ") + cudaGetErrorString(e));
  return nullptr;
}

}  // namespace

// Registers the kernels with the PJRT GPU plugin `api`. Returns null on success,
// else a message (static storage). Call before compiling a program that names them.
extern "C" __attribute__((visibility("default"))) const char* TlalocRegisterKernels(const PJRT_Api* api)
{
  static std::string error;
  PJRT_Gpu_Custom_Call* ext = nullptr;
  for (PJRT_Extension_Base* e = api->extension_start; e != nullptr; e = e->next) {
    if (e->type == PJRT_Extension_Type_Gpu_Custom_Call) ext = reinterpret_cast<PJRT_Gpu_Custom_Call*>(e);
  }
  if (ext == nullptr) {
    error = "the PJRT plugin has no GPU custom-call extension";
    return error.c_str();
  }
  const struct {
    const char* name;
    XLA_FFI_Error* (*handler)(XLA_FFI_CallFrame*);
  } kernels[] = {{"tlaloc_paged_attention", &PagedAttentionHandler}, {"tlaloc_fp4_gemm", &Fp4GemmHandler},
                 {"tlaloc_fp4_gemm_a4", &Fp4GemmA4Handler},
                 {"tlaloc_moe_fp4", &MoeFp4Handler},
                 {"tlaloc_gated_delta", &GatedDeltaHandler}, {"tlaloc_gated_delta_chunked", &GatedDeltaChunkedHandler},
                 {"tlaloc_causal_conv1d", &CausalConv1dHandler},
                 {"tlaloc_gdn_prep", &GdnPrepHandler}, {"tlaloc_gdn_out_norm_fp8", &GdnOutNormFp8Handler},
                 {"tlaloc_hc_prep", &HcPrepHandler}, {"tlaloc_hc_mix", &HcMixHandler},
                 {"tlaloc_moe_route", &MoeRouteHandler}, {"tlaloc_sample", &SampleHandler},
                 {"tlaloc_indexer_topk", &IndexerTopkHandler}};
  for (const auto& k : kernels) {
    PJRT_Gpu_Register_Custom_Call_Args a;
    std::memset(&a, 0, sizeof(a));
    a.struct_size = PJRT_Gpu_Register_Custom_Call_Args_STRUCT_SIZE;
    a.function_name = k.name;
    a.function_name_size = std::strlen(k.name);
    a.api_version = 1;  // typed FFI
    // Also at INITIALIZE: the handlers set up their kernels there, outside any CUDA graph capture.
    a.handler_initialize = reinterpret_cast<void*>(k.handler);
    a.handler_execute = reinterpret_cast<void*>(k.handler);
    PJRT_Error* err = ext->custom_call(&a);
    if (err == nullptr) continue;
    PJRT_Error_Message_Args m;
    std::memset(&m, 0, sizeof(m));
    m.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE;
    m.error = err;
    api->PJRT_Error_Message(&m);
    error = std::string("registering ") + k.name + ": " + std::string(m.message, m.message_size);
    PJRT_Error_Destroy_Args d;
    std::memset(&d, 0, sizeof(d));
    d.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE;
    d.error = err;
    api->PJRT_Error_Destroy(&d);
    return error.c_str();
  }
  return nullptr;
}
