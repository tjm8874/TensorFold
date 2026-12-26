// Clean-room 0-ULP Cauchy-Schwarz Certified 4-bit Shadow Proxy LM Head + exact min_p cutoff for NemoChonk CUDA.
// Portable SM80-SM121, fixed-shape CUDA-graph-safe with fail-closed full-LM-head fallback.
#include "nc_dense_common.cuh"

namespace {

constexpr uint32_t kHsBlk = 32u;          // vocab rows per screening block
constexpr uint32_t kHsMaxRows = 16u;      // max decode/verify rows per screened pass

struct HsPartOut {
  float val;
  uint32_t idx;
};

__device__ __forceinline__ bool hs_better(float v, uint32_t i, float bv, uint32_t bi) {
  return (v > bv) || (v == bv && i < bi);
}

// Strictly order-preserving u64 key for finite float (higher val, lower idx wins atomicMax).
__device__ __forceinline__ unsigned long long hs_pack_best(float v, uint32_t id) {
  if (v == 0.0f) v = 0.0f;
  const uint32_t u = __float_as_uint(v);
  const uint32_t ord = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
  return (static_cast<unsigned long long>(ord) << 32) | static_cast<unsigned long long>(~id);
}

__device__ __forceinline__ float hs_unpack_val(unsigned long long key) {
  const uint32_t ord = static_cast<uint32_t>(key >> 32);
  const uint32_t u = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
  return __uint_as_float(u);
}

__device__ __forceinline__ uint32_t hs_unpack_id(unsigned long long key) {
  return ~static_cast<uint32_t>(key & 0xFFFFFFFFULL);
}

// Exact LBF11 8-weight warp decode — bit-identical to nc_lbf11_gemv.cu / nc_lbf11_sk.cu.
__device__ __forceinline__ void hs_lbf11_decode8(
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off,
    const uint8_t* __restrict__ esc,
    uint64_t blk,
    uint32_t lane,
    uint32_t lane_mask,
    uint32_t e_base,
    float (&w)[8]) {
  const uint2 sm2 = __ldg(reinterpret_cast<const uint2*>(sm + blk * 256u + lane * 8u));
  const uint32_t my_bp = (lane < 24u) ? __ldg(bp + blk * 24u + lane) : 0u;
  const uint8_t* ep = esc + __ldg(esc_off + blk);
#pragma unroll
  for (uint32_t e = 0u; e < 8u; ++e) {
    const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, my_bp, e * 3u + 0u);
    const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, my_bp, e * 3u + 1u);
    const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, my_bp, e * 3u + 2u);
    const uint32_t esc_mask = b0 & b1 & b2;
    const uint32_t ec = ((b0 >> lane) & 1u) | (((b1 >> lane) & 1u) << 1) | (((b2 >> lane) & 1u) << 2);
    const uint32_t exp = (ec == 7u)
        ? static_cast<uint32_t>(__ldg(ep + __popc(esc_mask & lane_mask)))
        : (e_base + ec);
    ep += __popc(esc_mask);
    const uint32_t word = (e < 4u) ? sm2.x : sm2.y;
    const uint32_t smb = (word >> ((e & 3u) * 8u)) & 0xFFu;
    const uint32_t f_bits = ((smb & 0x80u) << 24) | (exp << 23) | ((smb & 0x7Fu) << 16);
    w[e] = __uint_as_float(f_bits);
  }
}

__device__ __forceinline__ float hs_dot8_f(float4 x0, float4 x1, const float (&w)[8], float acc) {
  acc = fmaf(x0.x, w[0], acc);
  acc = fmaf(x0.y, w[1], acc);
  acc = fmaf(x0.z, w[2], acc);
  acc = fmaf(x0.w, w[3], acc);
  acc = fmaf(x1.x, w[4], acc);
  acc = fmaf(x1.y, w[5], acc);
  acc = fmaf(x1.z, w[6], acc);
  acc = fmaf(x1.w, w[7], acc);
  return acc;
}

__device__ __forceinline__ float hs_exact_lbf11_row(
    const __nv_bfloat16* __restrict__ xr,
    const uint8_t* __restrict__ sm_lo, const uint32_t* __restrict__ bp_lo,
    const uint32_t* __restrict__ eo_lo, const uint8_t* __restrict__ es_lo, uint32_t eb_lo, uint32_t lo_N,
    const uint8_t* __restrict__ sm_hi, const uint32_t* __restrict__ bp_hi,
    const uint32_t* __restrict__ eo_hi, const uint8_t* __restrict__ es_hi, uint32_t eb_hi,
    uint32_t n, uint32_t G, uint32_t lane, uint32_t lane_mask) {
  const bool in_lo = (n < lo_N);
  const uint8_t* sm = in_lo ? sm_lo : sm_hi;
  const uint32_t* bp = in_lo ? bp_lo : bp_hi;
  const uint32_t* eo = in_lo ? eo_lo : eo_hi;
  const uint8_t* es = in_lo ? es_lo : es_hi;
  const uint32_t eb = in_lo ? eb_lo : eb_hi;
  const uint64_t b_base = static_cast<uint64_t>(in_lo ? n : (n - lo_N)) * G;
  const uint4* xq = reinterpret_cast<const uint4*>(xr);
  float acc = 0.0f;
  for (uint32_t g = 0u; g < G; ++g) {
    float w[8];
    hs_lbf11_decode8(sm, bp, eo, es, b_base + g, lane, lane_mask, eb, w);
    const uint4 xv = __ldg(xq + g * 32u + lane);
    const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
    const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
    acc = hs_dot8_f(x0, x1, w, acc);
  }
  return nc_warp_sum(acc);
}

__device__ __forceinline__ float hs_exact_bf16_row(
    const __nv_bfloat16* __restrict__ xr,
    const __nv_bfloat16* __restrict__ w_lo, uint32_t lo_N,
    const __nv_bfloat16* __restrict__ w_hi,
    uint32_t n, uint32_t K, uint32_t lane) {
  const bool in_lo = (n < lo_N);
  const __nv_bfloat16* wr = (in_lo ? w_lo : w_hi) + static_cast<uint64_t>(in_lo ? n : (n - lo_N)) * K;
  const uint4* xq = reinterpret_cast<const uint4*>(xr);
  const uint4* wq = reinterpret_cast<const uint4*>(wr);
  const uint32_t G = K >> 8;
  float acc = 0.0f;
  for (uint32_t g = 0u; g < G; ++g) {
    const uint32_t b = g * 32u + lane;
    const uint4 xv = __ldg(xq + b);
    const uint4 wv = __ldg(wq + b);
    const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
    const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
    const float4 w0 = nc_bf16x4(make_uint2(wv.x, wv.y));
    const float4 w1 = nc_bf16x4(make_uint2(wv.z, wv.w));
    acc = fmaf(x0.x, w0.x, acc);
    acc = fmaf(x0.y, w0.y, acc);
    acc = fmaf(x0.z, w0.z, acc);
    acc = fmaf(x0.w, w0.w, acc);
    acc = fmaf(x1.x, w1.x, acc);
    acc = fmaf(x1.y, w1.y, acc);
    acc = fmaf(x1.z, w1.z, acc);
    acc = fmaf(x1.w, w1.w, acc);
  }
  return nc_warp_sum(acc);
}

__device__ __forceinline__ double hs_warp_sum_d(double v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ void hs_pack_block_w8(
    const float (&w)[8], uint32_t lane, uint32_t sub_g,
    uint32_t* __restrict__ q4_dst, __half2* __restrict__ sb_dst,
    double& err_sq, double& w_sq, double& sq_sq, double& b_sq, bool& bad) {
  float lo = w[0], hi = w[0];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    if (!isfinite(w[e])) bad = true;
    lo = fminf(lo, w[e]);
    hi = fmaxf(hi, w[e]);
  }
  // Reduce min/max within the 8-lane (64-element) subgroup.
  lo = fminf(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, 1));
  lo = fminf(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, 2));
  lo = fminf(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, 4));
  hi = fmaxf(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, 1));
  hi = fmaxf(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, 2));
  hi = fmaxf(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, 4));

  const float sc_f = (hi > lo) ? ((hi - lo) * (1.0f / 15.0f)) : 0.0f;
  const __half2 sb = __floats2half2_rn(sc_f, lo);
  const float sc = __low2float(sb);
  const float bi = __high2float(sb);
  if (!isfinite(sc) || !isfinite(bi)) bad = true;

  uint32_t packed = 0u;
#pragma unroll
  for (uint32_t e = 0u; e < 8u; ++e) {
    uint32_t q = 0u;
    if (sc > 0.0f) {
      const float r = rintf((w[e] - bi) / sc);
      const float c = fminf(fmaxf(r, 0.0f), 15.0f);
      q = static_cast<uint32_t>(c);
    }
    packed |= (q << (e * 4u));
    const double wd = static_cast<double>(w[e]);
    const double sqd = static_cast<double>(sc) * static_cast<double>(q);
    const double bid = static_cast<double>(bi);
    const double diff = wd - (sqd + bid);
    err_sq += diff * diff;
    w_sq += wd * wd;
    sq_sq += sqd * sqd;
    b_sq += bid * bid;
  }
  *q4_dst = packed;
  if ((lane & 7u) == 0u) sb_dst[sub_g] = sb;
}

__device__ __forceinline__ float hs_finalize_err_norm(
    double err_sq, double w_sq, double sq_sq, double b_sq, bool bad, uint32_t K, float bound_scale) {
  const bool any_bad = (__ballot_sync(0xFFFFFFFFu, bad) != 0u);
  err_sq = hs_warp_sum_d(err_sq);
  w_sq = hs_warp_sum_d(w_sq);
  sq_sq = hs_warp_sum_d(sq_sq);
  b_sq = hs_warp_sum_d(b_sq);
  if (any_bad) return INFINITY;
  const double kd = static_cast<double>(K);
  const double u = 5.9604644775390625e-8; // 2^-24 (binary32 unit roundoff)
  const double g_k = (kd * u) / (1.0 - kd * u);
  const double g_exact = fmax(2.0 * g_k, 1e-3);
  const double n_q4 = 64.0 + 2.0 * (kd / 64.0) + 16.0;
  const double g_q4 = 2.0 * (n_q4 * u) / (1.0 - n_q4 * u);
  const double norm_inflate = 1.002;
  const double bound_floor = 1e-4;
  const double wn = sqrt(w_sq);
  if (!isfinite(wn) || wn > 1e9) return INFINITY;
  const double e = sqrt(err_sq) + g_exact * wn + g_q4 * (sqrt(sq_sq) + sqrt(b_sq));
  const double scaled = (norm_inflate * e + bound_floor) * static_cast<double>(bound_scale);
  float en = static_cast<float>(scaled);
  if (bound_scale >= 1.0f) en = nextafterf(en, INFINITY);
  return isfinite(en) ? en : INFINITY;
}

__device__ __forceinline__ float hs_q4_dot8_f(float4 x0, float4 x1, uint32_t qw) {
  float dq = 0.0f;
  dq = fmaf(x0.x, static_cast<float>(qw & 0xFu), dq);
  dq = fmaf(x0.y, static_cast<float>((qw >> 4) & 0xFu), dq);
  dq = fmaf(x0.z, static_cast<float>((qw >> 8) & 0xFu), dq);
  dq = fmaf(x0.w, static_cast<float>((qw >> 12) & 0xFu), dq);
  dq = fmaf(x1.x, static_cast<float>((qw >> 16) & 0xFu), dq);
  dq = fmaf(x1.y, static_cast<float>((qw >> 20) & 0xFu), dq);
  dq = fmaf(x1.z, static_cast<float>((qw >> 24) & 0xFu), dq);
  dq = fmaf(x1.w, static_cast<float>((qw >> 28) & 0xFu), dq);
  return dq;
}

__device__ __forceinline__ float hs_sum8_f(float4 x0, float4 x1) {
  return ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w));
}

} // namespace

// 1a. Pack LBF11 weight half [N, K] into 4-bit group-64 shadow proxy + FP64 Cauchy-Schwarz err_norm.
// Grid: (N + 3) / 4, Block: 128 (1 warp per vocab row).
extern "C" __global__ void __launch_bounds__(128) nc_hs_pack_lbf11(
    const uint8_t* __restrict__ sm,
    const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off,
    const uint8_t* __restrict__ esc,
    uint32_t e_base,
    uint32_t N,
    uint32_t K,
    uint32_t dst_row_off,
    float bound_scale,
    uint32_t* __restrict__ q4_out,
    __half2* __restrict__ sb_out,
    float* __restrict__ err_norm_out) {
  const uint32_t sg = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t lane_mask = (1u << lane) - 1u;
  const uint32_t sub_g = lane >> 3;
  const uint32_t n = blockIdx.x * 4u + sg;
  if (n >= N) return;
  const uint32_t G = K >> 8;
  const uint64_t b_base = static_cast<uint64_t>(n) * G;
  const uint64_t dst_row = static_cast<uint64_t>(dst_row_off + n);

  double err_sq = 0.0, w_sq = 0.0, sq_sq = 0.0, b_sq = 0.0;
  bool bad = false;
  for (uint32_t g = 0u; g < G; ++g) {
    float w[8];
    hs_lbf11_decode8(sm, bp, esc_off, esc, b_base + g, lane, lane_mask, e_base, w);
    hs_pack_block_w8(
        w, lane, sub_g,
        q4_out + (dst_row * G + g) * 32u + lane,
        sb_out + (dst_row * G + g) * 4u,
        err_sq, w_sq, sq_sq, b_sq, bad);
  }
  const float en = hs_finalize_err_norm(err_sq, w_sq, sq_sq, b_sq, bad, K, bound_scale);
  if (lane == 0u) err_norm_out[dst_row] = en;
}

// 1b. Pack BF16 weight half [N, K] into 4-bit group-64 shadow proxy + FP64 Cauchy-Schwarz err_norm.
extern "C" __global__ void __launch_bounds__(128) nc_hs_pack_bf16(
    const __nv_bfloat16* __restrict__ W,
    uint32_t N,
    uint32_t K,
    uint32_t dst_row_off,
    float bound_scale,
    uint32_t* __restrict__ q4_out,
    __half2* __restrict__ sb_out,
    float* __restrict__ err_norm_out) {
  const uint32_t sg = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t sub_g = lane >> 3;
  const uint32_t n = blockIdx.x * 4u + sg;
  if (n >= N) return;
  const uint32_t G = K >> 8;
  const uint4* wq = reinterpret_cast<const uint4*>(W + static_cast<uint64_t>(n) * K);
  const uint64_t dst_row = static_cast<uint64_t>(dst_row_off + n);

  double err_sq = 0.0, w_sq = 0.0, sq_sq = 0.0, b_sq = 0.0;
  bool bad = false;
  for (uint32_t g = 0u; g < G; ++g) {
    const uint4 wv = __ldg(wq + g * 32u + lane);
    const float4 w0 = nc_bf16x4(make_uint2(wv.x, wv.y));
    const float4 w1 = nc_bf16x4(make_uint2(wv.z, wv.w));
    float w[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
    hs_pack_block_w8(
        w, lane, sub_g,
        q4_out + (dst_row * G + g) * 32u + lane,
        sb_out + (dst_row * G + g) * 4u,
        err_sq, w_sq, sq_sq, b_sq, bad);
  }
  const float en = hs_finalize_err_norm(err_sq, w_sq, sq_sq, b_sq, bad, K, bound_scale);
  if (lane == 0u) err_norm_out[dst_row] = en;
}

// 2. Compute outward-rounded row L2 norm x_norm[r] = sqrt_ru(sum x_k^2) and reset step metadata.
// Grid: (rows), Block: 256.
extern "C" __global__ void __launch_bounds__(256) nc_hs_xnorm(
    const __nv_bfloat16* __restrict__ X,
    uint32_t K,
    uint32_t x_stride,
    uint32_t rows,
    float* __restrict__ x_norm,
    uint32_t* __restrict__ row_fallback,
    uint32_t* __restrict__ fallback_any,
    uint32_t* __restrict__ ucount,
    unsigned long long* __restrict__ best_u64,
    uint32_t* __restrict__ sample_cnt) {
  __shared__ float s_sq[8];
  __shared__ uint32_t s_bad;
  const uint32_t r = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  if (r == 0u && tid == 0u) {
    *fallback_any = 0u;
    *ucount = 0u;
  }
  if (r >= rows) return;
  if (tid == 0u) {
    s_bad = 0u;
    best_u64[r] = 0ULL;
    if (sample_cnt != nullptr) sample_cnt[r] = 0u;
  }
  __syncthreads();

  const uint4* xq = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(r) * x_stride);
  const uint32_t vecs = K >> 3;
  float sq = 0.0f;
  uint32_t bad = 0u;
  for (uint32_t i = tid; i < vecs; i += 256u) {
    const uint4 xv = __ldg(xq + i);
    const float4 a = nc_bf16x4(make_uint2(xv.x, xv.y));
    const float4 b = nc_bf16x4(make_uint2(xv.z, xv.w));
    if (!isfinite(a.x) || !isfinite(a.y) || !isfinite(a.z) || !isfinite(a.w) ||
        !isfinite(b.x) || !isfinite(b.y) || !isfinite(b.z) || !isfinite(b.w)) {
      bad = 1u;
    }
    sq = fmaf(a.x, a.x, sq);
    sq = fmaf(a.y, a.y, sq);
    sq = fmaf(a.z, a.z, sq);
    sq = fmaf(a.w, a.w, sq);
    sq = fmaf(b.x, b.x, sq);
    sq = fmaf(b.y, b.y, sq);
    sq = fmaf(b.z, b.z, sq);
    sq = fmaf(b.w, b.w, sq);
  }
  if (bad) atomicOr(&s_bad, 1u);
  sq = nc_warp_sum(sq);
  if ((tid & 31u) == 0u) s_sq[tid >> 5] = sq;
  __syncthreads();
  if (tid == 0u) {
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_sq[w];
    const float xn = __fsqrt_ru(tot);
    const uint32_t fb = (s_bad != 0u || !isfinite(xn)) ? 1u : 0u;
    x_norm[r] = fb ? INFINITY : xn;
    row_fallback[r] = fb;
    if (fb) atomicOr(fallback_any, 1u);
  }
}

// 3a. Single-row (r=1) 4-bit proxy scan (2 rows/warp = 2x X reuse), block-32 max proxy + certified UB.
// Grid: min(NB, 2048), Block: 128.
extern "C" __global__ void __launch_bounds__(128) nc_hs_scan_r1(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ q4,
    const __half2* __restrict__ sb,
    const float* __restrict__ err_norm,
    const float* __restrict__ x_norm,
    uint32_t V,
    uint32_t K,
    float* __restrict__ b_proxy_max,
    uint32_t* __restrict__ b_seed_row,
    float* __restrict__ b_ub_max) {
  __shared__ float s_bp[4];
  __shared__ uint32_t s_sn[4];
  __shared__ float s_bu[4];

  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t sub_g = lane >> 3;
  const uint32_t G = K >> 8;
  const uint32_t NB = (V + kHsBlk - 1u) / kHsBlk;
  const uint4* xq = reinterpret_cast<const uint4*>(X);
  const float xn = x_norm[0];

  for (uint32_t blk = blockIdx.x; blk < NB; blk += gridDim.x) {
    const uint32_t row_beg = blk * kHsBlk;
    const uint32_t row_end = (row_beg + kHsBlk < V) ? (row_beg + kHsBlk) : V;

    float bp = -INFINITY;
    uint32_t sn = row_beg;
    float bu = -INFINITY;

    for (uint32_t n0 = row_beg + sg * 2u; n0 < row_end; n0 += 8u) {
      const uint32_t n1 = n0 + 1u;
      const bool h1 = (n1 < row_end);
      const uint64_t r0 = static_cast<uint64_t>(n0) * G;
      const uint64_t r1 = static_cast<uint64_t>(h1 ? n1 : n0) * G;
      float a0 = 0.0f, a1 = 0.0f;
      for (uint32_t g = 0u; g < G; ++g) {
        const uint4 xv = __ldg(xq + g * 32u + lane);
        const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
        const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
        const float sx = hs_sum8_f(x0, x1);

        const uint32_t qw0 = __ldg(q4 + (r0 + g) * 32u + lane);
        const uint32_t my_sb0 = (lane < 4u) ? __ldg(reinterpret_cast<const uint32_t*>(sb + (r0 + g) * 4u + lane)) : 0u;
        const uint32_t sb0_u = __shfl_sync(0xFFFFFFFFu, my_sb0, sub_g);
        const __half2 sb0 = *reinterpret_cast<const __half2*>(&sb0_u);
        a0 = fmaf(__low2float(sb0), hs_q4_dot8_f(x0, x1, qw0), fmaf(__high2float(sb0), sx, a0));

        if (h1) {
          const uint32_t qw1 = __ldg(q4 + (r1 + g) * 32u + lane);
          const uint32_t my_sb1 = (lane < 4u) ? __ldg(reinterpret_cast<const uint32_t*>(sb + (r1 + g) * 4u + lane)) : 0u;
          const uint32_t sb1_u = __shfl_sync(0xFFFFFFFFu, my_sb1, sub_g);
          const __half2 sb1 = *reinterpret_cast<const __half2*>(&sb1_u);
          a1 = fmaf(__low2float(sb1), hs_q4_dot8_f(x0, x1, qw1), fmaf(__high2float(sb1), sx, a1));
        }
      }
      const float p0 = nc_warp_sum(a0);
      const float p1 = h1 ? nc_warp_sum(a1) : -INFINITY;
      if (lane == 0u) {
        const float en0 = __ldg(err_norm + n0);
        const float ub0 = (!isfinite(p0) || !isfinite(en0) || !isfinite(xn)) ? INFINITY : __fmaf_ru(en0, xn, p0);
        if (hs_better(p0, n0, bp, sn)) { bp = p0; sn = n0; }
        if (isnan(ub0) || ub0 > bu) bu = isnan(ub0) ? INFINITY : ub0;
        if (h1) {
          const float en1 = __ldg(err_norm + n1);
          const float ub1 = (!isfinite(p1) || !isfinite(en1) || !isfinite(xn)) ? INFINITY : __fmaf_ru(en1, xn, p1);
          if (hs_better(p1, n1, bp, sn)) { bp = p1; sn = n1; }
          if (isnan(ub1) || ub1 > bu) bu = isnan(ub1) ? INFINITY : ub1;
        }
      }
    }

    if (lane == 0u) { s_bp[sg] = bp; s_sn[sg] = sn; s_bu[sg] = bu; }
    __syncthreads();
    if (tid == 0u) {
      float rp = s_bp[0];
      uint32_t rn = s_sn[0];
      float ru = s_bu[0];
#pragma unroll
      for (int w = 1; w < 4; ++w) {
        if (hs_better(s_bp[w], s_sn[w], rp, rn)) { rp = s_bp[w]; rn = s_sn[w]; }
        if (isnan(s_bu[w]) || s_bu[w] > ru) ru = isnan(s_bu[w]) ? INFINITY : s_bu[w];
      }
      b_proxy_max[blk] = rp;
      b_seed_row[blk] = rn;
      b_ub_max[blk] = ru;
    }
    __syncthreads();
  }
}

// 3b. Multi-row (r=2..16) 4-bit proxy scan, templated for single-pass RB=4 (r=2..4) and RB=8 (r=5..16).
template <int RB>
__device__ __forceinline__ void nc_hs_scan_mr_impl(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ q4,
    const __half2* __restrict__ sb,
    const float* __restrict__ err_norm,
    const float* __restrict__ x_norm,
    uint32_t V,
    uint32_t K,
    uint32_t x_stride,
    uint32_t rows,
    float* __restrict__ b_proxy_max,
    uint32_t* __restrict__ b_seed_row,
    float* __restrict__ b_ub_max) {
  __shared__ float s_bp[4][RB];
  __shared__ uint32_t s_sn[4][RB];
  __shared__ float s_bu[4][RB];

  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t sub_g = lane >> 3;
  const uint32_t G = K >> 8;
  const uint32_t NB = (V + kHsBlk - 1u) / kHsBlk;

  __shared__ const uint4* s_xp[RB];
  __shared__ float s_xn[RB];
  for (uint32_t r0 = 0u; r0 < rows; r0 += static_cast<uint32_t>(RB)) {
    const uint32_t rem = rows - r0;
    const uint32_t rn = (rem < static_cast<uint32_t>(RB)) ? rem : static_cast<uint32_t>(RB);
    if (tid < static_cast<uint32_t>(RB)) {
      const uint32_t rr = (tid < rn) ? (r0 + tid) : (rows - 1u);
      s_xp[tid] = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(rr) * x_stride);
      s_xn[tid] = x_norm[rr];
    }
    __syncthreads();

    for (uint32_t blk = blockIdx.x; blk < NB; blk += gridDim.x) {
      const uint32_t row_beg = blk * kHsBlk;
      const uint32_t row_end = (row_beg + kHsBlk < V) ? (row_beg + kHsBlk) : V;

      float bp[RB], bu[RB];
      uint32_t sn[RB];
#pragma unroll
      for (int r = 0; r < RB; ++r) { bp[r] = -INFINITY; bu[r] = -INFINITY; sn[r] = row_beg; }

      for (uint32_t n = row_beg + sg; n < row_end; n += 4u) {
        const uint64_t rbase = static_cast<uint64_t>(n) * G;
        float acc[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) acc[r] = 0.0f;

        for (uint32_t g = 0u; g < G; ++g) {
          const uint32_t qw = __ldg(q4 + (rbase + g) * 32u + lane);
          const uint32_t my_sb = (lane < 4u) ? __ldg(reinterpret_cast<const uint32_t*>(sb + (rbase + g) * 4u + lane)) : 0u;
          const uint32_t sb_u = __shfl_sync(0xFFFFFFFFu, my_sb, sub_g);
          const __half2 sbv = *reinterpret_cast<const __half2*>(&sb_u);
          const float sc = __low2float(sbv);
          const float bi = __high2float(sbv);
#pragma unroll
          for (int r = 0; r < RB; ++r) {
            const uint4 xv = __ldg(s_xp[r] + g * 32u + lane);
            const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
            const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
            acc[r] = fmaf(sc, hs_q4_dot8_f(x0, x1, qw), fmaf(bi, hs_sum8_f(x0, x1), acc[r]));
          }
        }
        const float en = (lane == 0u) ? __ldg(err_norm + n) : 0.0f;
#pragma unroll
        for (int r = 0; r < RB; ++r) {
          const float p = nc_warp_sum(acc[r]);
          if (lane == 0u) {
            const float ub = (!isfinite(p) || !isfinite(en) || !isfinite(s_xn[r])) ? INFINITY : __fmaf_ru(en, s_xn[r], p);
            if (hs_better(p, n, bp[r], sn[r])) { bp[r] = p; sn[r] = n; }
            if (isnan(ub) || ub > bu[r]) bu[r] = isnan(ub) ? INFINITY : ub;
          }
        }
      }

      if (lane == 0u) {
#pragma unroll
        for (int r = 0; r < RB; ++r) { s_bp[sg][r] = bp[r]; s_sn[sg][r] = sn[r]; s_bu[sg][r] = bu[r]; }
      }
      __syncthreads();
      if (tid < rn) {
        float rp = s_bp[0][tid];
        uint32_t rsn = s_sn[0][tid];
        float ru = s_bu[0][tid];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
          if (hs_better(s_bp[w][tid], s_sn[w][tid], rp, rsn)) { rp = s_bp[w][tid]; rsn = s_sn[w][tid]; }
          if (isnan(s_bu[w][tid]) || s_bu[w][tid] > ru) ru = isnan(s_bu[w][tid]) ? INFINITY : s_bu[w][tid];
        }
        const uint64_t off = static_cast<uint64_t>(r0 + tid) * NB + blk;
        b_proxy_max[off] = rp;
        b_seed_row[off] = rsn;
        b_ub_max[off] = ru;
      }
      __syncthreads();
    }
  }
}

extern "C" __global__ void __launch_bounds__(128) nc_hs_scan_mr(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ q4,
    const __half2* __restrict__ sb,
    const float* __restrict__ err_norm,
    const float* __restrict__ x_norm,
    uint32_t V, uint32_t K, uint32_t x_stride, uint32_t rows,
    float* __restrict__ b_proxy_max, uint32_t* __restrict__ b_seed_row, float* __restrict__ b_ub_max) {
  nc_hs_scan_mr_impl<4>(X, q4, sb, err_norm, x_norm, V, K, x_stride, rows, b_proxy_max, b_seed_row, b_ub_max);
}

extern "C" __global__ void __launch_bounds__(128) nc_hs_scan_r8(
    const __nv_bfloat16* __restrict__ X,
    const uint32_t* __restrict__ q4,
    const __half2* __restrict__ sb,
    const float* __restrict__ err_norm,
    const float* __restrict__ x_norm,
    uint32_t V, uint32_t K, uint32_t x_stride, uint32_t rows,
    float* __restrict__ b_proxy_max, uint32_t* __restrict__ b_seed_row, float* __restrict__ b_ub_max) {
  nc_hs_scan_mr_impl<8>(X, q4, sb, err_norm, x_norm, V, K, x_stride, rows, b_proxy_max, b_seed_row, b_ub_max);
}

// 4a. Fused Seed Select + Exact LBF11 Seed Eval. Grid: (rows), Block: 256.
extern "C" __global__ void __launch_bounds__(256) nc_hs_seed_lbf11(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ sm_lo, const uint32_t* __restrict__ bp_lo,
    const uint32_t* __restrict__ eo_lo, const uint8_t* __restrict__ es_lo, uint32_t eb_lo, uint32_t lo_N,
    const uint8_t* __restrict__ sm_hi, const uint32_t* __restrict__ bp_hi,
    const uint32_t* __restrict__ eo_hi, const uint8_t* __restrict__ es_hi, uint32_t eb_hi,
    const float* __restrict__ b_proxy_max,
    const uint32_t* __restrict__ b_seed_row,
    uint32_t NB,
    uint32_t K,
    uint32_t x_stride,
    uint32_t rows,
    float* __restrict__ seed_val,
    unsigned long long* __restrict__ best_u64,
    uint32_t* __restrict__ row_fallback,
    uint32_t* __restrict__ fallback_any) {
  __shared__ float s_v[8];
  __shared__ uint32_t s_i[8];
  __shared__ uint32_t s_pick;
  const uint32_t r = blockIdx.x;
  if (r >= rows) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint64_t base = static_cast<uint64_t>(r) * NB;

  float bv = -INFINITY;
  uint32_t bi = 0xFFFFFFFFu;
  for (uint32_t b = tid; b < NB; b += 256u) {
    const float v = __ldg(b_proxy_max + base + b);
    const uint32_t id = __ldg(b_seed_row + base + b);
    if (hs_better(v, id, bv, bi)) { bv = v; bi = id; }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
    const uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
    if (hs_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0u) { s_v[sg] = bv; s_i[sg] = bi; }
  __syncthreads();
  if (tid == 0u) {
    float rv = s_v[0];
    uint32_t ri = s_i[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      if (hs_better(s_v[w], s_i[w], rv, ri)) { rv = s_v[w]; ri = s_i[w]; }
    }
    s_pick = (ri == 0xFFFFFFFFu) ? 0u : ri;
  }
  __syncthreads();

  if (sg == 0u) {
    const uint32_t pick = s_pick;
    const uint32_t lane_mask = (1u << lane) - 1u;
    const float exact = hs_exact_lbf11_row(
        X + static_cast<uint64_t>(r) * x_stride,
        sm_lo, bp_lo, eo_lo, es_lo, eb_lo, lo_N,
        sm_hi, bp_hi, eo_hi, es_hi, eb_hi,
        pick, K >> 8, lane, lane_mask);
    if (lane == 0u) {
      if (!isfinite(exact) || row_fallback[r] != 0u) {
        seed_val[r] = -INFINITY;
        row_fallback[r] = 1u;
        atomicOr(fallback_any, 1u);
      } else {
        seed_val[r] = exact;
        best_u64[r] = hs_pack_best(exact, pick);
      }
    }
  }
}

// 4b. Fused Seed Select + Exact BF16 Seed Eval. Grid: (rows), Block: 256.
extern "C" __global__ void __launch_bounds__(256) nc_hs_seed_bf16(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ w_lo, uint32_t lo_N,
    const __nv_bfloat16* __restrict__ w_hi,
    const float* __restrict__ b_proxy_max,
    const uint32_t* __restrict__ b_seed_row,
    uint32_t NB,
    uint32_t K,
    uint32_t x_stride,
    uint32_t rows,
    float* __restrict__ seed_val,
    unsigned long long* __restrict__ best_u64,
    uint32_t* __restrict__ row_fallback,
    uint32_t* __restrict__ fallback_any) {
  __shared__ float s_v[8];
  __shared__ uint32_t s_i[8];
  __shared__ uint32_t s_pick;
  const uint32_t r = blockIdx.x;
  if (r >= rows) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint64_t base = static_cast<uint64_t>(r) * NB;

  float bv = -INFINITY;
  uint32_t bi = 0xFFFFFFFFu;
  for (uint32_t b = tid; b < NB; b += 256u) {
    const float v = __ldg(b_proxy_max + base + b);
    const uint32_t id = __ldg(b_seed_row + base + b);
    if (hs_better(v, id, bv, bi)) { bv = v; bi = id; }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
    const uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
    if (hs_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0u) { s_v[sg] = bv; s_i[sg] = bi; }
  __syncthreads();
  if (tid == 0u) {
    float rv = s_v[0];
    uint32_t ri = s_i[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      if (hs_better(s_v[w], s_i[w], rv, ri)) { rv = s_v[w]; ri = s_i[w]; }
    }
    s_pick = (ri == 0xFFFFFFFFu) ? 0u : ri;
  }
  __syncthreads();

  if (sg == 0u) {
    const uint32_t pick = s_pick;
    const float exact = hs_exact_bf16_row(X + static_cast<uint64_t>(r) * x_stride, w_lo, lo_N, w_hi, pick, K, lane);
    if (lane == 0u) {
      if (!isfinite(exact) || row_fallback[r] != 0u) {
        seed_val[r] = -INFINITY;
        row_fallback[r] = 1u;
        atomicOr(fallback_any, 1u);
      } else {
        seed_val[r] = exact;
        best_u64[r] = hs_pack_best(exact, pick);
      }
    }
  }
}

// 5. Certified filter + ascending block compaction + fail-closed cap check.
// Grid: (1), Block: 1024.
// For greedy: inv_t = 1.0, min_log = 0.0 -> lo_scaled = seed_val[r], check ub >= seed_val[r].
// For min_p:  inv_t = 1/T, min_log = ln(min_p) -> lo_scaled = max(seed_val*inv_t + min_log, seed_val*inv_t - 24.0),
//             check __fmul_ru(ub, inv_t) >= lo_scaled.
extern "C" __global__ void __launch_bounds__(1024) nc_hs_filter_compact(
    const float* __restrict__ b_ub_max,
    const float* __restrict__ seed_val,
    const float* __restrict__ inv_t_arr,   // nullable -> 1.0f
    const float* __restrict__ min_log_arr, // nullable -> 0.0f
    uint32_t NB,
    uint32_t rows,
    uint32_t cap_blocks,
    float never_span,                      // 24.0f matching lanes.gpu_full.never
    uint32_t* __restrict__ row_fallback,
    uint32_t* __restrict__ fallback_any,
    float* __restrict__ lo_scaled_out,
    uint32_t* __restrict__ uni,
    uint32_t* __restrict__ umask,
    uint32_t* __restrict__ ucount) {
  __shared__ float s_inv_t[kHsMaxRows];
  __shared__ float s_lo[kHsMaxRows];
  __shared__ uint32_t s_fb[kHsMaxRows];
  __shared__ uint32_t s_warp_sums[32];

  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31u;
  const uint32_t warp = tid >> 5;

  if (tid < rows) {
    const uint32_t fb = row_fallback[tid];
    const float it = (inv_t_arr != nullptr) ? inv_t_arr[tid] : 1.0f;
    const float ml = (min_log_arr != nullptr) ? min_log_arr[tid] : 0.0f;
    const float sv = seed_val[tid];
    float lo = -INFINITY;
    uint32_t row_bad = fb;
    if (!row_bad) {
      if (!isfinite(it) || it <= 0.0f || !isfinite(sv)) {
        row_bad = 1u;
      } else if (ml == 0.0f && it == 1.0f) {
        lo = sv;
      } else {
        const float ms = sv * it;
        lo = fmaxf(ms + ml, ms - never_span);
        if (!isfinite(lo)) row_bad = 1u;
      }
    }
    s_inv_t[tid] = it;
    s_lo[tid] = lo;
    s_fb[tid] = row_bad;
    row_fallback[tid] = row_bad;
    lo_scaled_out[tid] = lo;
    if (row_bad) atomicOr(fallback_any, 1u);
  }
  __syncthreads();

  const uint32_t per = (NB + 1023u) / 1024u;
  const uint32_t b_beg = tid * per;
  const uint32_t b_end = (b_beg + per < NB) ? (b_beg + per) : NB;

  uint32_t count = 0u;
  for (uint32_t b = b_beg; b < b_end; ++b) {
    uint32_t m = 0u;
    for (uint32_t r = 0u; r < rows; ++r) {
      if (s_fb[r]) continue;
      const float ub = __ldg(b_ub_max + static_cast<uint64_t>(r) * NB + b);
      const float ubs = (!isfinite(ub)) ? INFINITY : ((s_inv_t[r] == 1.0f) ? ub : __fmul_ru(ub, s_inv_t[r]));
      if (!(ubs < s_lo[r])) m |= (1u << r);
    }
    if (m != 0u) count += 1u;
  }

  uint32_t inc = count;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const uint32_t t = __shfl_up_sync(0xFFFFFFFFu, inc, o);
    if (lane >= static_cast<uint32_t>(o)) inc += t;
  }
  if (lane == 31u) s_warp_sums[warp] = inc;
  __syncthreads();
  if (warp == 0u) {
    uint32_t s = s_warp_sums[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const uint32_t t = __shfl_up_sync(0xFFFFFFFFu, s, o);
      if (lane >= static_cast<uint32_t>(o)) s += t;
    }
    s_warp_sums[lane] = s;
  }
  __syncthreads();

  const uint32_t total = s_warp_sums[31];
  if (total > cap_blocks) {
    if (tid < rows) row_fallback[tid] = 1u;
    if (tid == 0u) {
      *fallback_any = 1u;
      *ucount = 0u;
    }
    return;
  }

  uint32_t at = (inc - count) + ((warp > 0u) ? s_warp_sums[warp - 1u] : 0u);
  for (uint32_t b = b_beg; b < b_end; ++b) {
    uint32_t m = 0u;
    for (uint32_t r = 0u; r < rows; ++r) {
      if (s_fb[r]) continue;
      const float ub = __ldg(b_ub_max + static_cast<uint64_t>(r) * NB + b);
      const float ubs = (!isfinite(ub)) ? INFINITY : ((s_inv_t[r] == 1.0f) ? ub : __fmul_ru(ub, s_inv_t[r]));
      if (!(ubs < s_lo[r])) m |= (1u << r);
    }
    if (m != 0u) {
      uni[at] = b;
      umask[at] = m;
      at += 1u;
    }
  }
  if (tid == 0u) *ucount = total;
}

// 6a. Exact LBF11 Rescore over compacted unique 32-row blocks.
// Grid: fixed (e.g. 256), Block: 128 (4 warps x 8 rows/warp = 32 rows/block).
// sample_mode == 0: greedy atomicMax into best_u64[r].
// sample_mode == 1: emit (id, exact_val) into sample_ids/sample_vals when exact_val * inv_t[r] >= lo_scaled[r].
extern "C" __global__ void __launch_bounds__(128) nc_hs_rescore_lbf11(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ sm_lo, const uint32_t* __restrict__ bp_lo,
    const uint32_t* __restrict__ eo_lo, const uint8_t* __restrict__ es_lo, uint32_t eb_lo, uint32_t lo_N,
    const uint8_t* __restrict__ sm_hi, const uint32_t* __restrict__ bp_hi,
    const uint32_t* __restrict__ eo_hi, const uint8_t* __restrict__ es_hi, uint32_t eb_hi,
    const uint32_t* __restrict__ uni,
    const uint32_t* __restrict__ umask,
    const uint32_t* __restrict__ ucount_ptr,
    const float* __restrict__ inv_t_arr,
    const float* __restrict__ lo_scaled,
    uint32_t V,
    uint32_t K,
    uint32_t x_stride,
    uint32_t sample_mode,
    uint32_t sample_cap,
    unsigned long long* __restrict__ best_u64,
    uint32_t* __restrict__ sample_ids,
    float* __restrict__ sample_vals,
    uint32_t* __restrict__ sample_cnt,
    uint32_t* __restrict__ row_fallback,
    uint32_t* __restrict__ fallback_any) {
  const uint32_t ucount = *ucount_ptr;
  if (blockIdx.x >= ucount) return;

  const uint32_t sg = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t lane_mask = (1u << lane) - 1u;
  const uint32_t G = K >> 8;

  for (uint32_t idx = blockIdx.x; idx < ucount; idx += gridDim.x) {
    const uint32_t blk = uni[idx];
    const uint32_t mask = umask[idx];
    const uint32_t row_beg = blk * kHsBlk;
    const uint32_t row_end = (row_beg + kHsBlk < V) ? (row_beg + kHsBlk) : V;

    // Process active rows in static chunks of up to 4 (zero local-memory stack frame).
    uint32_t rem_mask = mask;
    while (rem_mask != 0u) {
      uint32_t r_id[4];
      uint32_t cnt = 0u;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        if (rem_mask != 0u) {
          const uint32_t r = __ffs(rem_mask) - 1u;
          r_id[c] = r;
          rem_mask &= (rem_mask - 1u);
          cnt += 1u;
        } else {
          r_id[c] = r_id[0];
        }
      }

      float bv[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
      uint32_t bi[4] = { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu };

      for (uint32_t n = row_beg + sg; n < row_end; n += 4u) {
        const bool in_lo = (n < lo_N);
        const uint8_t* sm = in_lo ? sm_lo : sm_hi;
        const uint32_t* bp = in_lo ? bp_lo : bp_hi;
        const uint32_t* eo = in_lo ? eo_lo : eo_hi;
        const uint8_t* es = in_lo ? es_lo : es_hi;
        const uint32_t eb = in_lo ? eb_lo : eb_hi;
        const uint64_t b_base = static_cast<uint64_t>(in_lo ? n : (n - lo_N)) * G;

        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint32_t g = 0u; g < G; ++g) {
          float w[8];
          hs_lbf11_decode8(sm, bp, eo, es, b_base + g, lane, lane_mask, eb, w);
#pragma unroll
          for (uint32_t c = 0u; c < 4u; ++c) {
            if (c < cnt) {
              const uint4* xq = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(r_id[c]) * x_stride);
              const uint4 xv = __ldg(xq + g * 32u + lane);
              acc[c] = hs_dot8_f(nc_bf16x4(make_uint2(xv.x, xv.y)), nc_bf16x4(make_uint2(xv.z, xv.w)), w, acc[c]);
            }
          }
        }

#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
          if (c < cnt) {
            const float v = nc_warp_sum(acc[c]);
            if (lane == 0u) {
              const uint32_t r = r_id[c];
              if (!isfinite(v)) {
                atomicOr(&row_fallback[r], 1u);
                atomicOr(fallback_any, 1u);
              } else if (sample_mode == 0u) {
                if (hs_better(v, n, bv[c], bi[c])) { bv[c] = v; bi[c] = n; }
              } else {
                const float it = (inv_t_arr != nullptr) ? inv_t_arr[r] : 1.0f;
                if (v * it >= lo_scaled[r]) {
                  const uint32_t pos = atomicAdd(&sample_cnt[r], 1u);
                  if (pos < sample_cap) {
                    const uint64_t dst = static_cast<uint64_t>(r) * sample_cap + pos;
                    sample_ids[dst] = n;
                    sample_vals[dst] = v;
                  } else {
                    atomicOr(&row_fallback[r], 1u);
                    atomicOr(fallback_any, 1u);
                  }
                }
              }
            }
          }
        }
      }

      if (sample_mode == 0u && lane == 0u) {
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
          if (c < cnt && bi[c] != 0xFFFFFFFFu) {
            atomicMax(&best_u64[r_id[c]], hs_pack_best(bv[c], bi[c]));
          }
        }
      }
    }
  }
}

// 6b. Exact BF16 Rescore over compacted unique 32-row blocks.
extern "C" __global__ void __launch_bounds__(128) nc_hs_rescore_bf16(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ w_lo, uint32_t lo_N,
    const __nv_bfloat16* __restrict__ w_hi,
    const uint32_t* __restrict__ uni,
    const uint32_t* __restrict__ umask,
    const uint32_t* __restrict__ ucount_ptr,
    const float* __restrict__ inv_t_arr,
    const float* __restrict__ lo_scaled,
    uint32_t V,
    uint32_t K,
    uint32_t x_stride,
    uint32_t sample_mode,
    uint32_t sample_cap,
    unsigned long long* __restrict__ best_u64,
    uint32_t* __restrict__ sample_ids,
    float* __restrict__ sample_vals,
    uint32_t* __restrict__ sample_cnt,
    uint32_t* __restrict__ row_fallback,
    uint32_t* __restrict__ fallback_any) {
  const uint32_t ucount = *ucount_ptr;
  if (blockIdx.x >= ucount) return;

  const uint32_t sg = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t G = K >> 8;

  for (uint32_t idx = blockIdx.x; idx < ucount; idx += gridDim.x) {
    const uint32_t blk = uni[idx];
    const uint32_t mask = umask[idx];
    const uint32_t row_beg = blk * kHsBlk;
    const uint32_t row_end = (row_beg + kHsBlk < V) ? (row_beg + kHsBlk) : V;

    uint32_t rem_mask = mask;
    while (rem_mask != 0u) {
      uint32_t r_id[4];
      uint32_t cnt = 0u;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        if (rem_mask != 0u) {
          const uint32_t r = __ffs(rem_mask) - 1u;
          r_id[c] = r;
          rem_mask &= (rem_mask - 1u);
          cnt += 1u;
        } else {
          r_id[c] = r_id[0];
        }
      }

      float bv[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
      uint32_t bi[4] = { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu };

      for (uint32_t n = row_beg + sg; n < row_end; n += 4u) {
        const bool in_lo = (n < lo_N);
        const __nv_bfloat16* wr = (in_lo ? w_lo : w_hi) + static_cast<uint64_t>(in_lo ? n : (n - lo_N)) * K;
        const uint4* wq = reinterpret_cast<const uint4*>(wr);

        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint32_t g = 0u; g < G; ++g) {
          const uint32_t b = g * 32u + lane;
          const uint4 wv = __ldg(wq + b);
          const float4 w0 = nc_bf16x4(make_uint2(wv.x, wv.y));
          const float4 w1 = nc_bf16x4(make_uint2(wv.z, wv.w));
#pragma unroll
          for (uint32_t c = 0u; c < 4u; ++c) {
            if (c < cnt) {
              const uint4* xq = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(r_id[c]) * x_stride);
              const uint4 xv = __ldg(xq + b);
              const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
              const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
              acc[c] = fmaf(x0.x, w0.x, acc[c]);
              acc[c] = fmaf(x0.y, w0.y, acc[c]);
              acc[c] = fmaf(x0.z, w0.z, acc[c]);
              acc[c] = fmaf(x0.w, w0.w, acc[c]);
              acc[c] = fmaf(x1.x, w1.x, acc[c]);
              acc[c] = fmaf(x1.y, w1.y, acc[c]);
              acc[c] = fmaf(x1.z, w1.z, acc[c]);
              acc[c] = fmaf(x1.w, w1.w, acc[c]);
            }
          }
        }

#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
          if (c < cnt) {
            const float v = nc_warp_sum(acc[c]);
            if (lane == 0u) {
              const uint32_t r = r_id[c];
              if (!isfinite(v)) {
                atomicOr(&row_fallback[r], 1u);
                atomicOr(fallback_any, 1u);
              } else if (sample_mode == 0u) {
                if (hs_better(v, n, bv[c], bi[c])) { bv[c] = v; bi[c] = n; }
              } else {
                const float it = (inv_t_arr != nullptr) ? inv_t_arr[r] : 1.0f;
                if (v * it >= lo_scaled[r]) {
                  const uint32_t pos = atomicAdd(&sample_cnt[r], 1u);
                  if (pos < sample_cap) {
                    const uint64_t dst = static_cast<uint64_t>(r) * sample_cap + pos;
                    sample_ids[dst] = n;
                    sample_vals[dst] = v;
                  } else {
                    atomicOr(&row_fallback[r], 1u);
                    atomicOr(fallback_any, 1u);
                  }
                }
              }
            }
          }
        }
      }

      if (sample_mode == 0u && lane == 0u) {
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
          if (c < cnt && bi[c] != 0xFFFFFFFFu) {
            atomicMax(&best_u64[r_id[c]], hs_pack_best(bv[c], bi[c]));
          }
        }
      }
    }
  }
}

// 7a. Fixed-shape CUDA-graph-safe fail-closed LBF11 greedy fallback (no-op in ~1.5 us when *fallback_any == 0).
// Grid: (1024), Block: 128.
extern "C" __global__ void __launch_bounds__(128) nc_hs_fallback_lbf11(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ sm_lo, const uint32_t* __restrict__ bp_lo,
    const uint32_t* __restrict__ eo_lo, const uint8_t* __restrict__ es_lo, uint32_t eb_lo, uint32_t lo_N,
    const uint8_t* __restrict__ sm_hi, const uint32_t* __restrict__ bp_hi,
    const uint32_t* __restrict__ eo_hi, const uint8_t* __restrict__ es_hi, uint32_t eb_hi,
    const uint32_t* __restrict__ fallback_any,
    const uint32_t* __restrict__ row_fallback,
    uint32_t V,
    uint32_t K,
    uint32_t x_stride,
    uint32_t rows,
    HsPartOut* __restrict__ parts) {
  if (*fallback_any == 0u) return;
  __shared__ float s_bv[4];
  __shared__ uint32_t s_bi[4];

  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t lane_mask = (1u << lane) - 1u;
  const uint32_t G = K >> 8;

  const uint32_t blk_rows = (V + gridDim.x - 1u) / gridDim.x;
  const uint32_t row_beg = blockIdx.x * blk_rows;
  const uint32_t row_end = (row_beg + blk_rows < V) ? (row_beg + blk_rows) : V;

  for (uint32_t r = 0u; r < rows; ++r) {
    if (row_fallback[r] == 0u) continue;
    const __nv_bfloat16* xr = X + static_cast<uint64_t>(r) * x_stride;
    float bv = -INFINITY;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t n = row_beg + sg; n < row_end; n += 4u) {
      const float v = hs_exact_lbf11_row(
          xr, sm_lo, bp_lo, eo_lo, es_lo, eb_lo, lo_N,
          sm_hi, bp_hi, eo_hi, es_hi, eb_hi, n, G, lane, lane_mask);
      if (lane == 0u && hs_better(v, n, bv, bi)) { bv = v; bi = n; }
    }
    if (lane == 0u) { s_bv[sg] = bv; s_bi[sg] = bi; }
    __syncthreads();
    if (tid == 0u) {
      float rv = s_bv[0];
      uint32_t ri = s_bi[0];
#pragma unroll
      for (int w = 1; w < 4; ++w) {
        if (hs_better(s_bv[w], s_bi[w], rv, ri)) { rv = s_bv[w]; ri = s_bi[w]; }
      }
      parts[static_cast<uint64_t>(r) * gridDim.x + blockIdx.x] = { rv, ri };
    }
    __syncthreads();
  }
}

// 7b. Fixed-shape CUDA-graph-safe fail-closed BF16 greedy fallback (no-op when *fallback_any == 0).
extern "C" __global__ void __launch_bounds__(128) nc_hs_fallback_bf16(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ w_lo, uint32_t lo_N,
    const __nv_bfloat16* __restrict__ w_hi,
    const uint32_t* __restrict__ fallback_any,
    const uint32_t* __restrict__ row_fallback,
    uint32_t V,
    uint32_t K,
    uint32_t x_stride,
    uint32_t rows,
    HsPartOut* __restrict__ parts) {
  if (*fallback_any == 0u) return;
  __shared__ float s_bv[4];
  __shared__ uint32_t s_bi[4];

  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;

  const uint32_t blk_rows = (V + gridDim.x - 1u) / gridDim.x;
  const uint32_t row_beg = blockIdx.x * blk_rows;
  const uint32_t row_end = (row_beg + blk_rows < V) ? (row_beg + blk_rows) : V;

  for (uint32_t r = 0u; r < rows; ++r) {
    if (row_fallback[r] == 0u) continue;
    const __nv_bfloat16* xr = X + static_cast<uint64_t>(r) * x_stride;
    float bv = -INFINITY;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t n = row_beg + sg; n < row_end; n += 4u) {
      const float v = hs_exact_bf16_row(xr, w_lo, lo_N, w_hi, n, K, lane);
      if (lane == 0u && hs_better(v, n, bv, bi)) { bv = v; bi = n; }
    }
    if (lane == 0u) { s_bv[sg] = bv; s_bi[sg] = bi; }
    __syncthreads();
    if (tid == 0u) {
      float rv = s_bv[0];
      uint32_t ri = s_bi[0];
#pragma unroll
      for (int w = 1; w < 4; ++w) {
        if (hs_better(s_bv[w], s_bi[w], rv, ri)) { rv = s_bv[w]; ri = s_bi[w]; }
      }
      parts[static_cast<uint64_t>(r) * gridDim.x + blockIdx.x] = { rv, ri };
    }
    __syncthreads();
  }
}

// 8. Finalize greedy winning token (and optional winning logit) from screened best_u64 or fallback parts.
// Grid: (rows), Block: 256.
extern "C" __global__ void __launch_bounds__(256) nc_hs_finalize(
    const unsigned long long* __restrict__ best_u64,
    const uint32_t* __restrict__ row_fallback,
    const HsPartOut* __restrict__ parts,
    uint32_t n_parts,
    uint32_t rows,
    uint32_t* __restrict__ out_tok,
    float* __restrict__ out_val) {
  __shared__ float s_v[8];
  __shared__ uint32_t s_i[8];
  const uint32_t r = blockIdx.x;
  if (r >= rows) return;
  const uint32_t tid = threadIdx.x;

  if (row_fallback[r] == 0u) {
    if (tid == 0u) {
      const unsigned long long key = best_u64[r];
      out_tok[r] = hs_unpack_id(key);
      if (out_val != nullptr) out_val[r] = hs_unpack_val(key);
    }
    return;
  }

  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const HsPartOut* rp = parts + static_cast<uint64_t>(r) * n_parts;
  float bv = -INFINITY;
  uint32_t bi = 0xFFFFFFFFu;
  for (uint32_t i = tid; i < n_parts; i += 256u) {
    const HsPartOut p = rp[i];
    if (hs_better(p.val, p.idx, bv, bi)) { bv = p.val; bi = p.idx; }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
    const uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
    if (hs_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0u) { s_v[sg] = bv; s_i[sg] = bi; }
  __syncthreads();
  if (tid == 0u) {
    float rv = s_v[0];
    uint32_t ri = s_i[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      if (hs_better(s_v[w], s_i[w], rv, ri)) { rv = s_v[w]; ri = s_i[w]; }
    }
    out_tok[r] = (ri == 0xFFFFFFFFu) ? 0u : ri;
    if (out_val != nullptr) out_val[r] = rv;
  }
}
