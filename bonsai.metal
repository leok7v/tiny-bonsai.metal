#include <metal_stdlib>
#ifndef TENSOR
#define TENSOR 0
#endif
#if TENSOR
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

enum KernelId : uint {
    K_EMBED = 0,
    K_GEMV,
    K_GEMM,
    K_F32_GEMM,
    K_HAD512,
    K_HAD512_INV,
    K_HAD_GROUP,
    K_NORM_HAD,
    K_ADD_NORM_HAD,
    K_RMS_ROWS,
    K_RMS_ROWS_SILU,
    K_L2_ROWS,
    K_GDN_GATE,
    K_GDN_CONV,
    K_GDN_SCAN,
    K_SPLIT_QGATE,
    K_ROPE,
    K_KV_APPEND,
    K_ATTN_DEC,
    K_ATTN_PRE,
    K_SILU_MUL,
    K_QUANT,
    K_COUNT
};

struct Op {
    ulong woff;
    ulong a;
    ulong b;
    ulong c;
    ulong d;
    ulong e;
    uint  p0;
    uint  p1;
    uint  p2;
    uint  p3;
    float f0;
    float f1;
    uint  kid;
    uint  gx;
    uint  gy;
    uint  tx;
    uint  shmem;
    uint  barrier;
};

struct RunState {
    uint pos;
    uint rows;
    uint gap;
    uint pad1;
};

struct LayerDesc {
    ulong attn_norm;
    ulong post_norm;
    ulong up;
    ulong gate;
    ulong down;
    ulong qkv;
    ulong z;
    ulong out;
    ulong beta;
    ulong alpha;
    ulong conv_w;
    ulong dt;
    ulong a;
    ulong scan_norm;
    ulong q;
    ulong k;
    ulong v;
    ulong q_norm;
    ulong k_norm;
    ulong conv_s;
    ulong state_s;
    ulong keys_s;
    ulong vals_s;
    uint  recurrent;
    uint  pad;
};

struct ModelDesc {
    uint  layers;
    uint  dim;
    uint  ffn;
    uint  heads;
    uint  groups;
    uint  head;
    uint  rot;
    uint  dstate;
    uint  scans;
    uint  vheads;
    uint  kernel_sz;
    uint  grouped;
    uint  key;
    uint  value;
    uint  conv;
    uint  wide;
    uint  kv;
    uint  vocab;
    uint  had;
    uint  pad;
    float rope_base;
    float eps;
    ulong embed;
    ulong output_norm;
    ulong signs_dim;
    ulong signs_ffn;
    ulong signs_val;
    ulong signs_wide;
    ulong ids;
    ulong logits;
    ulong x;
    ulong normed;
    ulong contrib;
    ulong rotated;
    ulong mixed;
    ulong conv_out;
    ulong z;
    ulong o;
    ulong beta;
    ulong alpha;
    ulong gate;
    ulong up;
    ulong qfull;
    ulong q;
    ulong qgate;
    ulong mix;
    ulong ks;
    ulong vs;
    ulong xq;
    ulong xs;
    ulong unembed;
};

struct Plan {
    command_buffer icb [[id(0)]];
    array<compute_pipeline_state, K_COUNT> pso [[id(1)]];
};

struct block_ptq1_0 {
    uchar qs[24];
    uchar qh[2];
    half  d;
};

inline float siluf(float x) {
    return x / (1.0f + exp(-x));
}

inline float sigmoidf(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float softplusf(float x) {
    return max(x, 0.0f) + log(1.0f + exp(-fabs(x)));
}

inline ushort ptq1_pow3(ushort n) {
    return n == 0 ? 1 : n == 1 ? 3 : n == 2 ? 9 : n == 3 ? 27 : 81;
}

inline float ptq1_trit(uchar b, ushort n) {
    const uchar q = (uchar)(b * ptq1_pow3(n));
    return (float)(((ushort)q * 3) >> 8);
}

inline float ptq1_elem(device const block_ptq1_0 * xb, int e) {
    uchar b;
    ushort n;
    if (e < 80) {
        b = xb->qs[e & 15];
        n = (ushort)(e >> 4);
    } else if (e < 120) {
        b = xb->qs[16 + ((e - 80) & 7)];
        n = (ushort)((e - 80) >> 3);
    } else {
        b = xb->qh[(e - 120) & 1];
        n = (ushort)((e - 120) >> 1);
    }
    return ptq1_trit(b, n) - 1.0f;
}

inline float4 ptq1_trit4(float4 u, float pw) {
    return floor(3.0f * pw * u) - 3.0f * floor(pw * u);
}

inline float4 ptq1_u4(device const uchar * q) {
    return float4(*(device const uchar4 *)q) * (1.0f / 256.0f);
}

inline void dq_ptq1_0_h(device const block_ptq1_0 * xb, short il,
                        thread half4x4 & reg) {
    device const uchar * p = (device const uchar *)xb;
    const float d = (float)xb->d;
    float4 t[4];
    if (il < 5) {
        const float pw = (float)ptq1_pow3(il);
        #pragma clang loop unroll(full)
        for (short i = 0; i < 4; i++) {
            t[i] = ptq1_trit4(ptq1_u4(p + 4 * i), pw);
        }
    } else if (il < 7) {
        const float p0 = (float)ptq1_pow3(2 * (il - 5));
        const float4 u0 = ptq1_u4(p + 16);
        const float4 u1 = ptq1_u4(p + 20);
        t[0] = ptq1_trit4(u0, p0);
        t[1] = ptq1_trit4(u1, p0);
        t[2] = ptq1_trit4(u0, 3.0f * p0);
        t[3] = ptq1_trit4(u1, 3.0f * p0);
    } else {
        const float4 u0 = ptq1_u4(p + 16);
        const float4 u1 = ptq1_u4(p + 20);
        const float h0 = (float)p[24] * (1.0f / 256.0f);
        const float h1 = (float)p[25] * (1.0f / 256.0f);
        const float4 h = float4(h0, h1, h0, h1);
        t[0] = ptq1_trit4(u0, 81.0f);
        t[1] = ptq1_trit4(u1, 81.0f);
        t[2] = floor(float4(3.0f, 3.0f, 9.0f, 9.0f) * h)
             - 3.0f * floor(float4(1.0f, 1.0f, 3.0f, 3.0f) * h);
        t[3] = floor(float4(27.0f, 27.0f, 81.0f, 81.0f) * h)
             - 3.0f * floor(float4(9.0f, 9.0f, 27.0f, 27.0f) * h);
    }
    #pragma clang loop unroll(full)
    for (short i = 0; i < 4; i++) {
        reg[i] = half4((t[i] - 1.0f) * d);
    }
}

#define OP_ARGS                                                             \
    device const uchar    * weights [[buffer(0)]],                          \
    device       uchar    * mem     [[buffer(1)]],                          \
    device const Op       & op      [[buffer(2)]],                          \
    device const RunState & run     [[buffer(3)]]

kernel void k_embed(OP_ARGS, uint gid [[thread_position_in_grid]]) {
    const uint K = op.p0;
    const uint rowBytes = op.p1;
    if (gid < run.rows * K) {
        device const int * ids = (device const int *)(mem + op.a);
        device float * out = (device float *)(mem + op.b);
        const uint n = gid / K;
        const uint k = gid % K;
        device const block_ptq1_0 * xb = (device const block_ptq1_0 *)
            (weights + op.woff + (ulong)ids[n] * rowBytes) + k / 128;
        out[gid] = ptq1_elem(xb, (int)(k % 128)) * (float)xb->d;
    }
}

__attribute__((always_inline))
inline float ptq1_dot_reg(device const uchar * bp, thread const float * yl,
                          float sumy, ushort l) {
    float acc = 0.0f;
    #pragma clang loop unroll(full)
    for (ushort k = 0; k < 2; k++) {
        const float u = (float)bp[2 * l + k] * (1.0f / 256.0f);
        thread const float * c = yl + 5 * k;
        acc += floor(3.0f * u) * c[0];
        acc += floor(9.0f * u) * c[1];
        acc += floor(27.0f * u) * c[2];
        acc += floor(81.0f * u) * c[3];
        acc += floor(243.0f * u) * c[4];
    }
    const float u = (float)bp[16 + l] * (1.0f / 256.0f);
    acc += floor(3.0f * u) * yl[10];
    acc += floor(9.0f * u) * yl[11];
    acc += floor(27.0f * u) * yl[12];
    acc += floor(81.0f * u) * yl[13];
    acc += floor(243.0f * u) * yl[14];
    const float h = (float)bp[24 + (l & 1)] * (1.0f / 256.0f);
    const float p0 = yl[16];
    acc += (floor(3.0f * p0 * h) - 3.0f * floor(p0 * h)) * yl[15];
    return (acc - sumy) * (float)(*(device const half *)(bp + 26));
}

kernel void k_gemv(OP_ARGS,
                   uint3 tgpig [[threadgroup_position_in_grid]],
                   ushort tiisg [[thread_index_in_simdgroup]]) {
    const ushort NR0 = 4;
    const uint K = op.p0;
    const uint M = op.p1;
    const uint row0 = tgpig.x * NR0;
    const uint nblk = K / 128;
    const ulong rowBytes = (ulong)nblk * 28;
    const ushort l = tiisg % 8;
    const ushort grp = tiisg / 8;
    device const float * x = (device const float *)(mem + op.a);
    device float * out = (device float *)(mem + op.b);
    device const uchar * ax[NR0];
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < NR0; r++) {
        ax[r] = weights + op.woff + (ulong)min(row0 + r, M - 1) * rowBytes
              + (ulong)grp * 28;
    }
    float yl[17];
    float acc[NR0];
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < NR0; r++) {
        acc[r] = 0.0f;
    }
    yl[16] = (float)ptq1_pow3(l >> 1);
    device const float * yb = x + (ulong)grp * 128;
    for (uint ib = grp; ib < nblk; ib += 4) {
        float sumy = 0.0f;
        #pragma clang loop unroll(full)
        for (ushort k = 0; k < 2; k++) {
            float y[5];
            #pragma clang loop unroll(full)
            for (ushort n = 0; n < 5; n++) {
                y[n] = yb[n * 16 + 2 * l + k];
                sumy += y[n];
            }
            #pragma clang loop unroll(full)
            for (ushort n = 0; n < 4; n++) {
                yl[5 * k + n] = y[n] - 3.0f * y[n + 1];
            }
            yl[5 * k + 4] = y[4];
        }
        float y[5];
        #pragma clang loop unroll(full)
        for (ushort n = 0; n < 5; n++) {
            y[n] = yb[80 + n * 8 + l];
            sumy += y[n];
        }
        #pragma clang loop unroll(full)
        for (ushort n = 0; n < 4; n++) {
            yl[10 + n] = y[n] - 3.0f * y[n + 1];
        }
        yl[14] = y[4];
        yl[15] = yb[120 + l];
        sumy += yl[15];
        #pragma clang loop unroll(full)
        for (ushort r = 0; r < NR0; r++) {
            acc[r] += ptq1_dot_reg(ax[r], yl, sumy, l);
            ax[r] += 4 * 28;
        }
        yb += 4 * 128;
    }
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < NR0; r++) {
        const float s = simd_sum(acc[r]);
        if (tiisg == 0 && row0 + r < M) {
            out[row0 + r] = s;
        }
    }
}

inline void simd_mm_slice64(threadgroup const half * sa,
                            threadgroup const half * sb,
                            thread simdgroup_float8x8 (&mc)[16],
                            ushort sgitg) {
    simdgroup_half8x8 ma[4], mb[4];
    threadgroup const half * lsma = sa + 4 * 64 * (sgitg % 2);
    threadgroup const half * lsmb = sb + 4 * 64 * (sgitg / 2);
    #pragma clang loop unroll(full)
    for (short ik = 0; ik < 4; ik++) {
        simdgroup_barrier(mem_flags::mem_none);
        #pragma clang loop unroll(full)
        for (short i = 0; i < 4; i++) {
            simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
        }
        simdgroup_barrier(mem_flags::mem_none);
        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; i++) {
            simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
        }
        lsma += 8 * 64;
        lsmb += 8 * 64;
    }
}

#if TENSOR

inline short trit_pos(short b, short n) {
    return b < 16 ? b + 16 * n : b < 24 ? 80 + (b - 16) + 8 * n :
           120 + (b - 24) + 2 * n;
}

inline void i8_quad(device const uchar * p, threadgroup int8_t * out,
                    short stride, short count) {
    ushort4 q = ushort4(*(device const uchar4 *)p);
    for (short n = 0; n < count; n++) {
        const ushort4 w = q * 3;
        *(threadgroup char4 *)(out + n * stride) =
            char4(short4(w >> 8) - 1);
        q = w & 0xff;
    }
}

inline void i8_weights(device const uchar * row, threadgroup int8_t * sw,
                       threadgroup float * wsc, short r, short half_) {
    threadgroup int8_t * out = sw + r * 128;
    if (half_ == 0) {
        for (short g = 0; g < 4; g++) {
            i8_quad(row + 4 * g, out + 4 * g, 16, 5);
        }
        wsc[r] = (float)(*(device const half *)(row + 26));
    } else {
        i8_quad(row + 16, out + 80, 8, 5);
        i8_quad(row + 20, out + 84, 8, 5);
        ushort2 q = ushort2(row[24], row[25]);
        for (short n = 0; n < 4; n++) {
            const ushort2 w = q * 3;
            *(threadgroup char2 *)(out + 120 + 2 * n) =
                char2(short2(w >> 8) - 1);
            q = w & 0xff;
        }
    }
}

inline void i8_tokens(device const int8_t * q, device const float * s,
                      threadgroup int8_t * sx, threadgroup float * xsc,
                      short t, short half_, bool live) {
    device const char4 * q4 = (device const char4 *)(q + half_ * 64);
    threadgroup char4 * out = (threadgroup char4 *)(sx + t * 128 + half_ * 64);
    for (short i = 0; i < 16; i++) {
        out[i] = q4[i];
    }
    if (half_ == 0) {
        xsc[t] = live ? *s : 0.0f;
    }
}

kernel void k_gemm(OP_ARGS,
                   threadgroup uchar * shmem [[threadgroup(0)]],
                   uint3 tgpig [[threadgroup_position_in_grid]],
                   ushort tiitg [[thread_index_in_threadgroup]]) {
    const int K = (int)op.p0;
    const int M = (int)op.p1;
    const int N = (int)run.rows;
    const int r0 = (int)tgpig.y * 64;
    const int r1 = (int)tgpig.x * 128;
    threadgroup int8_t * sw = (threadgroup int8_t *)shmem;
    threadgroup int8_t * sx = sw + 64 * 128;
    threadgroup float * wsc = (threadgroup float *)(sx + 128 * 128);
    threadgroup float * xsc = wsc + 64;
    const short r = (tiitg / 2) % 64;
    const short tok = tiitg / 2;
    const short half_ = tiitg % 2;
    const bool unpacks = tiitg < 128;
    const ulong rowBytes = (ulong)(K / 128) * 28;
    device const uchar * wrow = weights + op.woff +
                                rowBytes * (ulong)min(r0 + r, M - 1);
    const int row = min(r1 + tok, N - 1);
    device const int8_t * qrow = (device const int8_t *)(mem + op.c) +
                                 (ulong)row * K;
    device const float * srow = (device const float *)(mem + op.d) +
                                (ulong)row * (K / 128);
    const bool live = r1 + tok < N;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        128, 64, 128, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<8>> mm;
    auto tA = tensor<threadgroup int8_t, extents<int32_t, 128, 128>,
                     tensor_inline>(sx, extents<int32_t, 128, 128>());
    auto tB = tensor<threadgroup int8_t, extents<int32_t, 128, 64>,
                     tensor_inline>(sw, extents<int32_t, 128, 64>());
    auto cT = mm.get_destination_cooperative_tensor<decltype(tA),
                                                    decltype(tB), int>();
    float acc[32];
    ushort wi[32];
    ushort xi[32];
    for (ushort i = 0; i < 32; i++) {
        acc[i] = 0.0f;
        const auto at = cT.get_multidimensional_index(i);
        wi[i] = (ushort)at[0];
        xi[i] = (ushort)at[1];
    }
    for (int kb = 0; kb < K / 128; kb++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (unpacks) {
            i8_weights(wrow + (ulong)kb * 28, sw, wsc, r, half_);
        }
        i8_tokens(qrow + kb * 128, srow + kb, sx, xsc, tok, half_, live);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tA, tB, cT);
        for (ushort i = 0; i < 32; i++) {
            acc[i] += (float)cT[i] * wsc[wi[i]] * xsc[xi[i]];
        }
    }
    device float * dst = (device float *)(mem + op.b);
    for (ushort i = 0; i < cT.get_capacity(); i++) {
        if (cT.is_valid_element(i)) {
            const auto at = cT.get_multidimensional_index(i);
            const int o = r0 + at[0];
            const int t = r1 + at[1];
            if (o < M && t < N) {
                dst[(ulong)t * M + o] = acc[i];
            }
        }
    }
}

#else

kernel void k_gemm(OP_ARGS,
                   threadgroup uchar * shmem [[threadgroup(0)]],
                   uint3 tgpig [[threadgroup_position_in_grid]],
                   ushort tiitg [[thread_index_in_threadgroup]],
                   ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const int K = (int)op.p0;
    const int M = (int)op.p1;
    const int N = (int)run.rows;
    const int NR0 = 64, NR1 = 64, NK = 32, NL0 = 2, NL1 = 2;
    device const float * X = (device const float *)(mem + op.a);
    device float * dst = (device float *)(mem + op.b);
    threadgroup half * sa = (threadgroup half *)shmem;
    threadgroup half * sb = (threadgroup half *)(shmem + 4096);
    const int r0 = (int)tgpig.y * NR0;
    const int r1 = (int)tgpig.x * NR1;
    const short nr0 = (M - r0 < NR0) ? (short)(M - r0) : NR0;
    const short nr1 = (N - r1 < NR1) ? (short)(N - r1) : NR1;
    const short lr0 = min((short)(tiitg / NL0), (short)(nr0 - 1));
    const short lr1 = min((short)(tiitg / NL1), (short)(nr1 - 1));
    const short il0 = tiitg % NL0;
    short il = il0;
    const ulong rowBytes = (ulong)(K / 128) * sizeof(block_ptq1_0);
    device const block_ptq1_0 * x = (device const block_ptq1_0 *)
        (weights + op.woff + rowBytes * (r0 + lr0));
    const short iy = 16 * (tiitg % NL1);
    device const float * y = X + (ulong)(r1 + lr1) * K + iy;
    simdgroup_float8x8 mc[16];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 16; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }
    for (int loop_k = 0; loop_k < K; loop_k += NK) {
        half4x4 temp_a;
        dq_ptq1_0_h(x, il, temp_a);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; i++) {
            const short ib = 8 * (2 * il0 + i / 8) + (tiitg / NL0) / 8;
            const short lx = (tiitg / NL0) % 8;
            sa[64 * ib + 8 * (i % 8) + lx] = temp_a[i / 4][i % 4];
        }
        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; i++) {
            const short kk = iy + i;
            const short col = tiitg / NL1;
            const short ib = 8 * (kk / 8) + col / 8;
            sb[64 * ib + 8 * (col % 8) + kk % 8] = (half)y[i];
        }
        il = (il + 2 < 8) ? il + 2 : il % 2;
        x = (il < 2) ? x + 1 : x;
        y += NK;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simd_mm_slice64(sa, sb, mc, sgitg);
    }
    if (r0 + NR0 <= M && r1 + NR1 <= N) {
        device float * C = dst + (r0 + 32 * (sgitg & 1))
            + (ulong)(r1 + 32 * (sgitg >> 1)) * M;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; i++) {
            simdgroup_store(mc[i], C + 8 * (i % 4) + 8 * (ulong)M * (i / 4),
                            M, 0, false);
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float * temp = (threadgroup float *)shmem
            + 32 * (sgitg & 1) + 32 * (sgitg >> 1) * NR0;
        #pragma clang loop unroll(full)
        for (short i = 0; i < 16; i++) {
            simdgroup_store(mc[i], temp + 8 * (i % 4) + 8 * NR0 * (i / 4),
                            NR0, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = tiitg; j < nr1; j += 128) {
            device float * D = dst + r0 + (ulong)(r1 + j) * M;
            threadgroup float * C = (threadgroup float *)shmem + j * NR0;
            for (int i = 0; i < nr0; i++) {
                D[i] = C[i];
            }
        }
    }
}

#endif

kernel void k_f32_gemm(OP_ARGS,
                       uint3 tgpig [[threadgroup_position_in_grid]],
                       ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint K = op.p0;
    const uint M = op.p1;
    const uint o = tgpig.x;
    const uint r = tgpig.y;
    if (o < M && r < run.rows) {
        device const float4 * w4 = (device const float4 *)
            ((device const float *)(weights + op.woff) + (ulong)o * K);
        device const float4 * x4 = (device const float4 *)
            ((device const float *)(mem + op.a) + (ulong)r * K);
        float4 acc = 0.0f;
        for (uint k = tiisg; k < K / 4; k += 32) {
            acc += w4[k] * x4[k];
        }
        const float s = simd_sum(acc.x + acc.y + acc.z + acc.w);
        if (tiisg == 0) {
            ((device float *)(mem + op.b))[(ulong)r * M + o] = s;
        }
    }
}

inline float tg_reduce_sum(float v, threadgroup float * shmem,
                           uint ntg, uint sgi, uint tii) {
    float s = simd_sum(v);
    if (tii == 0) {
        shmem[sgi] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0) {
        float t = (tii < (ntg + 31) / 32) ? shmem[tii] : 0.0f;
        t = simd_sum(t);
        if (tii == 0) {
            shmem[0] = t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return shmem[0];
}

template <int NE>
inline void had_regs(thread float (&reg)[NE]) {
    #pragma clang loop unroll(full)
    for (int b = 0; b < 4; b++) {
        const int m = 1 << b;
        #pragma clang loop unroll(full)
        for (int j = 0; j < NE; j++) {
            if ((j & m) == 0) {
                const float x = reg[j];
                const float y = reg[j | m];
                reg[j] = x + y;
                reg[j | m] = x - y;
            }
        }
    }
}

template <int NE>
inline void had_lanes(thread float (&reg)[NE], ushort lane) {
    #pragma clang loop unroll(full)
    for (int b = 0; b < 5; b++) {
        const int m = 1 << b;
        #pragma clang loop unroll(full)
        for (int j = 0; j < NE; j++) {
            const float x = reg[j];
            const float y = simd_shuffle_xor(x, m);
            reg[j] = (lane & m) == 0 ? x + y : y - x;
        }
    }
}

inline void had_cross(thread float (&reg)[16], threadgroup float * x,
                      uint chunk, ushort lane, uint group) {
    if (group > 1) {
        for (short i = 0; i < 16; i++) {
            x[chunk * 512 + i * 32 + lane] = reg[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint base = chunk / group * group;
        const uint c = chunk % group;
        for (short i = 0; i < 16; i++) {
            float s = 0.0f;
            for (uint d = 0; d < group; d++) {
                const float v = x[(base + d) * 512 + i * 32 + lane];
                s += (popcount(c & d) & 1) != 0 ? -v : v;
            }
            reg[i] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

template <bool INV>
inline void had512_impl(OP_ARGS, threadgroup float * shmem, uint tgid,
                        ushort sgitg, ushort tiisg) {
    const uint g = tgid * 8 + sgitg;
    const bool live = g < op.p1;
    const uint K = op.p0;
    const uint nb = K / 512;
    const uint at_g = live ? g : 0;
    const ulong at = (ulong)(at_g / nb) * K + (ulong)(at_g % nb) * 512;
    device const float * src = (device const float *)(mem + op.a) + at;
    device float * dst = (device float *)(mem + op.b) + at;
    device const float * s = (device const float *)(mem + op.c)
                           + (at_g % nb) * 512;
    float reg[16];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; i++) {
        const uint e = i * 32 + tiisg;
        reg[i] = INV ? src[e] * op.f0 : src[e] * op.f0 * s[e];
    }
    had_lanes<16>(reg, tiisg);
    had_regs<16>(reg);
    had_cross(reg, shmem, sgitg, tiisg, op.p2);
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16 && live; i++) {
        const uint e = i * 32 + tiisg;
        dst[e] = INV ? reg[i] * s[e] : reg[i];
    }
}

kernel void k_had512(OP_ARGS,
                     threadgroup float * shmem [[threadgroup(0)]],
                     uint tgid [[threadgroup_position_in_grid]],
                     ushort sgitg [[simdgroup_index_in_threadgroup]],
                     ushort tiisg [[thread_index_in_simdgroup]]) {
    had512_impl<false>(weights, mem, op, run, shmem, tgid, sgitg, tiisg);
}

kernel void k_had512_inv(OP_ARGS,
                         threadgroup float * shmem [[threadgroup(0)]],
                         uint tgid [[threadgroup_position_in_grid]],
                         ushort sgitg [[simdgroup_index_in_threadgroup]],
                         ushort tiisg [[thread_index_in_simdgroup]]) {
    had512_impl<true>(weights, mem, op, run, shmem, tgid, sgitg, tiisg);
}

kernel void k_had_group(OP_ARGS, uint gid [[thread_position_in_grid]]) {
    const uint hd = op.p0;
    const uint nk = op.p1;
    const uint rep = op.p2;
    const uint width = hd * nk * rep;
    if (gid < run.rows * width) {
        device const float * src = (device const float *)(mem + op.a);
        device float * dst = (device float *)(mem + op.b);
        const uint row = gid / width;
        const uint i = gid % width;
        const uint d = i % hd;
        const uint r = (i / hd) % rep;
        const uint k = i / (hd * rep);
        dst[gid] = src[row * width + d + hd * (k + nk * r)];
    }
}

template <bool ADD>
inline void norm_had_impl(OP_ARGS, threadgroup float * shmem,
                          uint row, uint ntg, uint sgi, uint tii) {
    const uint n = op.p0;
    device float * xr = (device float *)(mem + op.a) + (ulong)row * n;
    device const float * rr = (device const float *)(mem + op.b)
                            + (ulong)row * n;
    device float * yr = (device float *)(mem + op.c) + (ulong)row * n;
    device float * hr = (device float *)(mem + op.d) + (ulong)row * n;
    device const float * signs = (device const float *)(mem + op.e);
    device const float * w = (device const float *)(weights + op.woff);
    const uint base = sgi * 512;
    float reg[16];
    float ss = 0.0f;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; i++) {
        const uint e = base + i * 32 + tii;
        float v = xr[e];
        if (ADD) {
            v += rr[e];
            xr[e] = v;
        }
        reg[i] = v;
        ss += v * v;
    }
    const float sumsq = tg_reduce_sum(ss, shmem, ntg, sgi, tii);
    const float scale = 1.0f / sqrt(sumsq / (float)n + op.f0);
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; i++) {
        const uint e = base + i * 32 + tii;
        const float v = reg[i] * scale * w[e];
        yr[e] = v;
        reg[i] = v * op.f1 * signs[e];
    }
    had_lanes<16>(reg, (ushort)tii);
    had_regs<16>(reg);
    had_cross(reg, shmem + 32, sgi, (ushort)tii, op.p1);
    #pragma clang loop unroll(full)
    for (int i = 0; i < 16; i++) {
        hr[base + i * 32 + tii] = reg[i];
    }
}

kernel void k_norm_had(OP_ARGS,
                       threadgroup float * shmem [[threadgroup(0)]],
                       uint row [[threadgroup_position_in_grid]],
                       uint ntg [[threads_per_threadgroup]],
                       uint sgi [[simdgroup_index_in_threadgroup]],
                       uint tii [[thread_index_in_simdgroup]]) {
    norm_had_impl<false>(weights, mem, op, run, shmem, row, ntg, sgi, tii);
}

kernel void k_add_norm_had(OP_ARGS,
                           threadgroup float * shmem [[threadgroup(0)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint ntg [[threads_per_threadgroup]],
                           uint sgi [[simdgroup_index_in_threadgroup]],
                           uint tii [[thread_index_in_simdgroup]]) {
    norm_had_impl<true>(weights, mem, op, run, shmem, row, ntg, sgi, tii);
}

inline float row_sumsq(device const float * r, uint d,
                       threadgroup float * shmem, uint tid, uint ntg,
                       uint sgi, uint tii) {
    float ss = 0.0f;
    for (uint i = tid; i < d; i += ntg) {
        ss += r[i] * r[i];
    }
    return tg_reduce_sum(ss, shmem, ntg, sgi, tii);
}

kernel void k_rms_rows(OP_ARGS,
                       threadgroup float * shmem [[threadgroup(0)]],
                       uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_position_in_threadgroup]],
                       uint ntg [[threads_per_threadgroup]],
                       uint sgi [[simdgroup_index_in_threadgroup]],
                       uint tii [[thread_index_in_simdgroup]]) {
    const uint d = op.p0;
    device float * r = (device float *)(mem + op.a) + (ulong)row * d;
    device const float * w = (device const float *)(weights + op.woff);
    const float sumsq = row_sumsq(r, d, shmem, tid, ntg, sgi, tii);
    const float scale = 1.0f / sqrt(sumsq / (float)d + op.f0);
    for (uint i = tid; i < d; i += ntg) {
        r[i] = r[i] * scale * w[i];
    }
}

kernel void k_rms_rows_silu(OP_ARGS,
                            threadgroup float * shmem [[threadgroup(0)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_position_in_threadgroup]],
                            uint ntg [[threads_per_threadgroup]],
                            uint sgi [[simdgroup_index_in_threadgroup]],
                            uint tii [[thread_index_in_simdgroup]]) {
    const uint d = op.p0;
    device float * r = (device float *)(mem + op.a) + (ulong)row * d;
    device const float * zr = (device const float *)(mem + op.b)
                            + (ulong)row * d;
    device const float * w = (device const float *)(weights + op.woff);
    const float sumsq = row_sumsq(r, d, shmem, tid, ntg, sgi, tii);
    const float scale = 1.0f / sqrt(sumsq / (float)d + op.f0);
    for (uint i = tid; i < d; i += ntg) {
        r[i] = r[i] * scale * w[i] * siluf(zr[i]);
    }
}

kernel void k_l2_rows(OP_ARGS,
                      threadgroup float * shmem [[threadgroup(0)]],
                      uint gr [[threadgroup_position_in_grid]],
                      uint tid [[thread_position_in_threadgroup]],
                      uint ntg [[threads_per_threadgroup]],
                      uint sgi [[simdgroup_index_in_threadgroup]],
                      uint tii [[thread_index_in_simdgroup]]) {
    const uint d = op.p0;
    const uint rowsPerTok = op.p1;
    const uint tokStride = op.p2;
    const uint n = gr / rowsPerTok;
    const uint local = gr % rowsPerTok;
    device float * r = (device float *)(mem + op.a)
                     + (ulong)n * tokStride + (ulong)local * d;
    const float sumsq = row_sumsq(r, d, shmem, tid, ntg, sgi, tii);
    const float scale = 1.0f / sqrt(sumsq + op.f0);
    for (uint i = tid; i < d; i += ntg) {
        r[i] *= scale;
    }
}

kernel void k_gdn_gate(OP_ARGS, uint gid [[thread_position_in_grid]]) {
    const uint nV = op.p0;
    if (gid < run.rows * nV) {
        device float * beta = (device float *)(mem + op.a);
        device float * alpha = (device float *)(mem + op.b);
        device const float * dt = (device const float *)(weights + op.woff);
        device const float * aNeg = (device const float *)(weights + op.e);
        const uint h = gid % nV;
        beta[gid] = sigmoidf(beta[gid]);
        alpha[gid] = softplusf(alpha[gid] + dt[h]) * aNeg[h];
    }
}

kernel void k_gdn_conv(OP_ARGS, uint c [[thread_position_in_grid]]) {
    const uint convDim = op.p0;
    const uint kc = op.p1;
    if (c < convDim) {
        device const float * qkv = (device const float *)(mem + op.a);
        device float * state = (device float *)(mem + op.b);
        device float * out = (device float *)(mem + op.c);
        device const float * cw = (device const float *)(weights + op.woff)
                                + c * kc;
        float ring[3];
        for (uint j = 0; j + 1 < kc; j++) {
            ring[j] = state[j * convDim + c];
        }
        for (uint n = 0; n < run.rows; n++) {
            const float cur = qkv[n * convDim + c];
            float acc = 0.0f;
            for (uint j = 0; j + 1 < kc; j++) {
                acc += ring[j] * cw[j];
            }
            acc += cur * cw[kc - 1];
            out[n * convDim + c] = siluf(acc);
            for (uint j = 0; j + 2 < kc; j++) {
                ring[j] = ring[j + 1];
            }
            ring[kc - 2] = cur;
        }
        for (uint j = 0; j + 1 < kc; j++) {
            state[j * convDim + c] = ring[j];
        }
    }
}

kernel void k_gdn_scan(OP_ARGS,
                       uint3 tgpig [[threadgroup_position_in_grid]],
                       ushort sgitg [[simdgroup_index_in_threadgroup]],
                       ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint dS = 128;
    const ushort KS = 4;
    const uint nV = op.p0;
    const uint nK = op.p1;
    const uint convDim = op.p2;
    const uint keyDim = op.p3;
    const uint valueDim = nV * dS;
    const uint hv = tgpig.y;
    const uint j = (tgpig.x * 4 + sgitg) * 4;
    const uint hk = hv % nK;
    const uint i0 = KS * tiisg;
    device const float * convOutN = (device const float *)(mem + op.a);
    device const float * gN = (device const float *)(mem + op.b);
    device const float * betaN = (device const float *)(mem + op.c);
    device float * Sh = (device float *)(mem + op.d) + (ulong)hv * dS * dS;
    device float * oN = (device float *)(mem + op.e);
    float4 ls[KS];
    #pragma clang loop unroll(full)
    for (ushort m = 0; m < KS; m++) {
        ls[m] = *(device const float4 *)(Sh + (i0 + m) * dS + j);
    }
    device const float * q = convOutN + hk * dS + i0;
    device const float * k = convOutN + keyDim + hk * dS + i0;
    device const float * v = convOutN + 2 * keyDim + hv * dS + j;
    device const float * g = gN + hv;
    device const float * bt = betaN + hv;
    float4 k4 = *(device const float4 *)k;
    float4 q4 = *(device const float4 *)q;
    float4 vv = *(device const float4 *)v;
    float gg = *g;
    float bb = *bt;
    for (uint n = 0; n < run.rows; n++) {
        const uint step = n + 1 < run.rows ? 1 : 0;
        q += step * convDim;
        k += step * convDim;
        v += step * convDim;
        g += step * nV;
        bt += step * nV;
        const float4 kn = *(device const float4 *)k;
        const float4 qn = *(device const float4 *)q;
        const float4 vn = *(device const float4 *)v;
        const float gn = *g;
        const float bn = *bt;
        const float gamma = exp(gg);
        float4 ksum = 0.0f;
        #pragma clang loop unroll(full)
        for (ushort m = 0; m < KS; m++) {
            ls[m] *= gamma;
            ksum += ls[m] * k4[m];
        }
        const float4 sk = simd_sum(ksum);
        const float4 d = bb * (vv - sk);
        float4 osum = 0.0f;
        #pragma clang loop unroll(full)
        for (ushort m = 0; m < KS; m++) {
            ls[m] += k4[m] * d;
            osum += ls[m] * q4[m];
        }
        const float4 o = simd_sum(osum) * op.f0;
        if (tiisg == 0) {
            *(device float4 *)(oN + (ulong)n * valueDim + hv * dS + j) = o;
        }
        k4 = kn;
        q4 = qn;
        vv = vn;
        gg = gn;
        bb = bn;
    }
    #pragma clang loop unroll(full)
    for (ushort m = 0; m < KS; m++) {
        *(device float4 *)(Sh + (i0 + m) * dS + j) = ls[m];
    }
}

kernel void k_split_qgate(OP_ARGS, uint gid [[thread_position_in_grid]]) {
    const uint hd = op.p0;
    const uint nH = op.p1;
    const uint per = hd * nH;
    if (gid < run.rows * per) {
        device const float * qFull = (device const float *)(mem + op.a);
        device float * q = (device float *)(mem + op.b);
        device float * gate = (device float *)(mem + op.c);
        const uint n = gid / per;
        const uint r = gid % per;
        const uint h = r / hd;
        const uint i = r % hd;
        const uint src = n * 2 * per + h * 2 * hd;
        q[gid] = qFull[src + i];
        gate[gid] = qFull[src + hd + i];
    }
}

kernel void k_rope(OP_ARGS, uint gid [[thread_position_in_grid]]) {
    const uint hd = op.p0;
    const uint nH = op.p1;
    const uint nRot = op.p2;
    const uint hf = nRot / 2;
    const uint per = nH * hf;
    if (gid < run.rows * per) {
        device float * x = (device float *)(mem + op.a);
        const uint n = gid / per;
        const uint r = gid % per;
        const uint h = r / hf;
        const uint i = r % hf;
        const uint hoff = n * nH * hd + h * hd;
        const float freq = pow(op.f0, -2.0f * (float)i / (float)nRot);
        const float ang = (float)(run.pos + run.gap + n) * freq;
        const float c = cos(ang);
        const float s = sin(ang);
        const float p = x[hoff + i];
        const float q = x[hoff + i + hf];
        x[hoff + i] = p * c - q * s;
        x[hoff + i + hf] = p * s + q * c;
    }
}

kernel void k_kv_append(OP_ARGS, uint gid [[thread_position_in_grid]]) {
    const uint kv = op.p0;
    if (gid < run.rows * kv) {
        device const float * ks = (device const float *)(mem + op.a);
        device const float * vs = (device const float *)(mem + op.b);
        device half * K = (device half *)(mem + op.c);
        device half * V = (device half *)(mem + op.d);
        const uint n = gid / kv;
        const uint c = gid % kv;
        const ulong dst = (ulong)(run.pos + n) * kv + c;
        K[dst] = (half)ks[gid];
        V[dst] = (half)vs[gid];
    }
}

kernel void k_attn_dec(OP_ARGS,
                       threadgroup float * shmem [[threadgroup(0)]],
                       uint h [[threadgroup_position_in_grid]],
                       ushort sgitg [[simdgroup_index_in_threadgroup]],
                       ushort tiisg [[thread_index_in_simdgroup]]) {
    const ushort NSG = 4, TK = 32;
    const uint hd = op.p0;
    const uint nH = op.p1;
    const uint nKV = op.p2;
    const uint kvDim = op.p3;
    const uint T = run.pos + 1;
    const uint kvh = h / (nH / nKV);
    const uint off = h * hd;
    device const float * qh = (device const float *)(mem + op.a) + off;
    device const half * K = (device const half *)(mem + op.b);
    device const half * V = (device const half *)(mem + op.c);
    device const float * gate = (device const float *)(mem + op.d) + off;
    device float * out = (device float *)(mem + op.e) + off;
    threadgroup float * qs = shmem;
    threadgroup float * redM = qs + hd;
    threadgroup float * redL = redM + NSG;
    threadgroup float * redAcc = redL + NSG;
    for (uint i = sgitg * 32 + tiisg; i < hd; i += NSG * 32) {
        qs[i] = qh[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float m = -INFINITY, l = 0.0f;
    float4 acc4[2] = { 0.0f, 0.0f };
    threadgroup const float4 * q4 = (threadgroup const float4 *)qs;
    for (uint t0 = sgitg * TK; t0 < T; t0 += NSG * TK) {
        const uint tk = min((uint)TK, T - t0);
        float sc = -INFINITY;
        if (tiisg < tk) {
            device const half4 * k4 = (device const half4 *)
                (K + (ulong)(t0 + tiisg) * kvDim + kvh * hd);
            float4 p4 = 0.0f;
            for (uint i = 0; i < hd / 4; i++) {
                p4 += q4[i] * float4(k4[i]);
            }
            sc = (p4.x + p4.y + p4.z + p4.w) * op.f0;
        }
        const float mNew = max(m, simd_max(sc));
        const float corr = exp(m - mNew);
        const float w = sc > -INFINITY ? exp(sc - mNew) : 0.0f;
        l = l * corr + simd_sum(w);
        acc4[0] *= corr;
        acc4[1] *= corr;
        device const half * vp = V + (ulong)t0 * kvDim + kvh * hd;
        for (ushort t = 0; t < tk; t++) {
            const float wt = simd_broadcast(w, t);
            device const half4 * v4 = (device const half4 *)vp;
            acc4[0] += wt * float4(v4[tiisg]);
            acc4[1] += wt * float4(v4[tiisg + 32]);
            vp += kvDim;
        }
        m = mNew;
    }
    if (tiisg == 0) {
        redM[sgitg] = m;
        redL[sgitg] = l;
    }
    for (ushort u = 0; u < 2; u++) {
        const uint j = 4 * (tiisg + 32 * u);
        redAcc[sgitg * hd + j + 0] = acc4[u].x;
        redAcc[sgitg * hd + j + 1] = acc4[u].y;
        redAcc[sgitg * hd + j + 2] = acc4[u].z;
        redAcc[sgitg * hd + j + 3] = acc4[u].w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        float M = -INFINITY;
        for (ushort g = 0; g < NSG; g++) {
            M = max(M, redM[g]);
        }
        float L = 0.0f;
        for (ushort g = 0; g < NSG; g++) {
            L += redL[g] * exp(redM[g] - M);
        }
        const float inv = 1.0f / L;
        for (ushort u = 0; u < 8; u++) {
            const uint j = tiisg + 32 * u;
            float o = 0.0f;
            for (ushort g = 0; g < NSG; g++) {
                o += redAcc[g * hd + j] * exp(redM[g] - M);
            }
            out[j] = o * inv * sigmoidf(gate[j]);
        }
    }
}

#define FA_Q 8
#define FA_K 32

inline simdgroup_float8x8 fa_scores(threadgroup const half * qs, uint hd,
                                    device const half * kBase, uint kvDim) {
    simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (uint d = 0; d < hd; d += 8) {
        simdgroup_half8x8 qa, kb;
        simdgroup_load(qa, qs + d, hd, ulong2(0, 0), false);
        simdgroup_load(kb, kBase + d, kvDim, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s, qa, kb, s);
    }
    return s;
}

kernel void k_attn_pre(OP_ARGS,
                       threadgroup uchar * shmem [[threadgroup(0)]],
                       uint tgid [[threadgroup_position_in_grid]],
                       ushort tiitg [[thread_index_in_threadgroup]],
                       ushort sgitg [[simdgroup_index_in_threadgroup]],
                       ushort tiisg [[thread_index_in_simdgroup]]) {
    const uint hd = 256;
    const ushort OT = 8;
    const uint nH = op.p1;
    const uint nKV = op.p2;
    const uint kvDim = op.p3;
    const uint slice = sgitg * 64;
    const uint n0 = (tgid / nH) * FA_Q;
    const uint h = tgid % nH;
    const ushort nq = (ushort)min((uint)FA_Q, run.rows - n0);
    const uint kvh = h / (nH / nKV);
    const uint row = nH * hd;
    const uint base = n0 * row + h * hd;
    device const float * qN = (device const float *)(mem + op.a);
    device const half * K = (device const half *)(mem + op.b);
    device const half * V = (device const half *)(mem + op.c);
    device const float * gateN = (device const float *)(mem + op.d);
    device float * outN = (device float *)(mem + op.e);
    threadgroup half * qs = (threadgroup half *)shmem;
    threadgroup float * sBuf = (threadgroup float *)(qs + FA_Q * hd);
    threadgroup half * pBuf = (threadgroup half *)(sBuf + FA_Q * FA_K);
    threadgroup float * mRow = (threadgroup float *)(pBuf + FA_Q * FA_K);
    threadgroup float * lRow = mRow + FA_Q;
    threadgroup half * cDiag = (threadgroup half *)(lRow + FA_Q);
    for (uint i = tiitg; i < FA_Q * hd; i += 128) {
        const uint q = i / hd;
        qs[i] = q < nq ? (half)qN[base + q * row + i % hd] : 0.0h;
    }
    for (uint i = tiitg; i < FA_Q; i += 128) {
        mRow[i] = -INFINITY;
        lRow[i] = 0.0f;
    }
    for (uint i = tiitg; i < FA_Q * 8; i += 128) {
        cDiag[i] = 0.0h;
    }
    simdgroup_float8x8 o[OT];
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < OT; i++) {
        o[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }
    const uint T0 = run.pos + n0 + 1;
    const uint tEnd = run.pos + n0 + nq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t0 = 0; t0 < tEnd; t0 += FA_K) {
        const uint kt = t0 + sgitg * 8;
        const simdgroup_float8x8 sBlk = kt < tEnd
            ? fa_scores(qs, hd, K + (ulong)kt * kvDim + kvh * hd, kvDim)
            : make_filled_simdgroup_matrix<float, 8>(0.f);
        simdgroup_store(sBlk, sBuf + sgitg * 8, FA_K, ulong2(0, 0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tiitg; i < FA_Q * FA_K; i += 128) {
            const uint q = i / FA_K;
            const uint t = t0 + i % FA_K;
            sBuf[i] = (q < nq && t < T0 + q) ? sBuf[i] * op.f0 : -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint q = tiitg; q < FA_Q; q += 128) {
            float mx = mRow[q];
            for (ushort k = 0; k < FA_K; k++) {
                mx = max(mx, sBuf[q * FA_K + k]);
            }
            const float corr = mx > -INFINITY ? exp(mRow[q] - mx) : 1.0f;
            float sum = 0.0f;
            for (ushort k = 0; k < FA_K; k++) {
                const float e = sBuf[q * FA_K + k] > -INFINITY
                              ? exp(sBuf[q * FA_K + k] - mx) : 0.0f;
                pBuf[q * FA_K + k] = (half)e;
                sum += e;
            }
            mRow[q] = mx;
            lRow[q] = lRow[q] * corr + sum;
            cDiag[q * 8 + q] = (half)corr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_half8x8 dm;
        simdgroup_load(dm, cDiag, 8, ulong2(0, 0), false);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < OT; i++) {
            simdgroup_float8x8 t = make_filled_simdgroup_matrix<float, 8>(0.f);
            simdgroup_multiply_accumulate(t, dm, o[i], t);
            o[i] = t;
        }
        for (ushort kb = 0; kb < FA_K / 8; kb++) {
            const uint t = t0 + kb * 8;
            if (t < tEnd) {
                simdgroup_half8x8 pm;
                simdgroup_load(pm, pBuf + kb * 8, FA_K, ulong2(0, 0), false);
                device const half * vb = V + (ulong)t * kvDim + kvh * hd
                                       + slice;
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < OT; i++) {
                    simdgroup_half8x8 vv;
                    simdgroup_load(vv, vb + i * 8, kvDim, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(o[i], pm, vv, o[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tiitg; i < FA_Q * 8; i += 128) {
            cDiag[i] = 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float * mine = sBuf + sgitg * 64;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < OT; i++) {
        simdgroup_store(o[i], mine, 8, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort j = tiisg; j < FA_Q * 8; j += 32) {
            const uint q = j / 8;
            if (q < nq) {
                const uint at = base + q * row + slice + i * 8 + j % 8;
                const float v = mine[j] / lRow[q];
                outN[at] = v * sigmoidf(gateN[at]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void k_quant(OP_ARGS, uint gid [[thread_position_in_grid]]) {
    const uint blocks = op.p0 / 128;
    if (op.p1 != 0 && gid < run.rows * blocks) {
        device const float4 * x4 = (device const float4 *)
            ((device const float *)(mem + op.a) + (ulong)gid * 128);
        device char4 * q4 = (device char4 *)(mem + op.b + (ulong)gid * 128);
        float4 most4 = 0.0f;
        for (short i = 0; i < 32; i++) {
            most4 = max(most4, fabs(x4[i]));
        }
        const float most = max(max(most4.x, most4.y), max(most4.z, most4.w));
        const float inverse = most > 0.0f ? 127.0f / most : 0.0f;
        for (short i = 0; i < 32; i++) {
            q4[i] = char4(rint(x4[i] * inverse));
        }
        ((device float *)(mem + op.c))[gid] = most / 127.0f;
    }
}

kernel void k_silu_mul(OP_ARGS, uint gid [[thread_position_in_grid]]) {
    if (gid < op.p0) {
        device float * a = (device float *)(mem + op.a);
        device const float * b = (device const float *)(mem + op.b);
        a[gid] = siluf(a[gid]) * b[gid];
    }
}

constant uint GEMM_SHMEM = TENSOR ? 25344 : 16384;
constant uint GEMM_TOK = TENSOR ? 128 : 64;
constant uint GEMM_THREADS = TENSOR ? 256 : 128;

struct Emitter {
    device Op * ops;
    uint idx;
    ulong xq;
    ulong xs;
    ulong logits;
    uint had;

    void push(uint kid, Op o, uint gx, uint gy, uint tx, uint shmem,
              bool barrier) {
        o.kid = kid;
        o.gx = gx;
        o.gy = gy;
        o.tx = tx;
        o.shmem = shmem;
        o.barrier = barrier ? 1u : 0u;
        ops[idx++] = o;
    }

    void matmul(ulong woff, ulong x, ulong out, uint K, uint M, uint rows,
                bool barrier) {
        Op o = { woff, x, out, xq, xs, 0, K, M, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
        if (TENSOR && barrier && out != logits) {
            const uint n = rows * (K / 128);
            Op q = { 0, x, xq, xs, 0, 0, K, rows > 1 ? 1u : 0u };
            push(K_QUANT, q, (n + 255) / 256, 1, 256, 0, rows > 1);
        }
        if (rows == 1) {
            push(K_GEMV, o, (M + 3) / 4, 1, 32, 0, barrier);
        } else {
            push(K_GEMM, o, (rows + GEMM_TOK - 1) / GEMM_TOK, (M + 63) / 64,
                 GEMM_THREADS, GEMM_SHMEM,
                 barrier);
        }
    }

    void had512(ulong src, ulong dst, ulong signs, uint K, uint rows,
                bool inv, bool barrier) {
        const uint blocks = rows * (K / 512);
        const uint group = had / 512;
        Op o = { 0, src, dst, signs, 0, 0, K, blocks, group, 0,
                 rsqrt((float)had), 0, 0, 0, 0, 0, 0, 0 };
        push(inv ? K_HAD512_INV : K_HAD512, o, (blocks + 7) / 8, 1, 256,
             group > 1 ? 16384 : 16,
             barrier);
    }
};

kernel void encode_pass(device const Plan      & plan    [[buffer(0)]],
                        device const ModelDesc & md      [[buffer(1)]],
                        device const LayerDesc * layers  [[buffer(2)]],
                        device       Op        * ops     [[buffer(3)]],
                        device const uchar     * weights [[buffer(4)]],
                        device       uchar     * mem     [[buffer(5)]],
                        device const RunState  * run     [[buffer(6)]],
                        device       uint      * count   [[buffer(7)]],
                        constant     uint      & rowsArg [[buffer(8)]]) {
    const uint rows = rowsArg > 0 ? rowsArg : run->rows;
    const uint normTg = (md.dim / 512) * 32;
    const float hadScale = rsqrt((float)md.had);
    const uint normShmem = 128 + (md.had > 512 ? md.dim * 4 : 0);
    Emitter em = { ops, 0, md.xq, md.xs, md.logits, md.had };

    {
        const uint rowBytes = (md.dim / 128) * 28;
        Op o = { md.embed, md.ids, md.x, 0, 0, 0, md.dim, rowBytes };
        em.push(K_EMBED, o, (rows * md.dim + 255) / 256, 1, 256, 0, false);
    }
    em.had512(md.x, md.x, md.signs_dim, md.dim, rows, true, true);

    for (uint l = 0; l < md.layers; l++) {
        device const LayerDesc & y = layers[l];
        {
            Op o = { y.attn_norm, md.x, md.contrib, md.normed, md.rotated,
                     md.signs_dim, md.dim, md.had / 512, 0, 0, md.eps, hadScale };
            em.push(l == 0 ? K_NORM_HAD : K_ADD_NORM_HAD, o,
                    rows, 1, normTg, normShmem, true);
        }
        if (y.recurrent != 0) {
            em.matmul(y.qkv, md.rotated, md.mixed, md.dim, md.conv, rows,
                      true);
            em.matmul(y.z, md.rotated, md.z, md.dim, md.value, rows, false);
            {
                Op o = { y.beta, md.normed, md.beta, 0, 0, 0, md.dim,
                         md.vheads };
                em.push(K_F32_GEMM, o, md.vheads, rows, 32, 0, false);
            }
            {
                Op o = { y.alpha, md.normed, md.alpha, 0, 0, 0, md.dim,
                         md.vheads };
                em.push(K_F32_GEMM, o, md.vheads, rows, 32, 0, false);
            }
            {
                Op o = { y.conv_w, md.mixed, y.conv_s, md.conv_out, 0, 0,
                         md.conv, md.kernel_sz };
                em.push(K_GDN_CONV, o, (md.conv + 255) / 256, 1, 256, 0, true);
            }
            {
                Op o = { y.dt, md.beta, md.alpha, 0, 0, y.a, md.vheads };
                em.push(K_GDN_GATE, o,
                        (rows * md.vheads + 255) / 256, 1, 256, 0, false);
            }
            {
                Op o = { 0, md.conv_out, 0, 0, 0, 0, md.dstate, 2 * md.scans,
                         md.conv, 0, md.eps };
                em.push(K_L2_ROWS, o, rows * 2 * md.scans, 1, 128, 128, true);
            }
            {
                Op o = { 0, md.conv_out, md.alpha, md.beta, y.state_s, md.o,
                         md.vheads, md.scans, md.conv, md.key,
                         rsqrt((float)md.dstate) };
                em.push(K_GDN_SCAN, o, 8, md.vheads, 128, 0, true);
            }
            {
                Op o = { y.scan_norm, md.o, md.z, 0, 0, 0, md.dstate,
                         0, 0, 0, md.eps };
                em.push(K_RMS_ROWS_SILU, o, rows * md.vheads, 1, 128, 128,
                        true);
            }
            ulong projIn = md.o;
            if (md.grouped != 0) {
                Op o = { 0, md.o, md.z, 0, 0, 0, md.dstate, md.scans,
                         md.vheads / md.scans };
                em.push(K_HAD_GROUP, o,
                        (rows * md.value + 255) / 256, 1, 256, 0, true);
                projIn = md.z;
            }
            em.had512(projIn, projIn, md.signs_val, md.value, rows, false,
                      true);
            em.matmul(y.out, projIn, md.contrib, md.value, md.dim, rows, true);
        } else {
            em.matmul(y.q, md.rotated, md.qfull, md.dim, 2 * md.wide, rows,
                      true);
            em.matmul(y.k, md.rotated, md.ks, md.dim, md.kv, rows, false);
            em.matmul(y.v, md.rotated, md.vs, md.dim, md.kv, rows, false);
            {
                Op o = { 0, md.qfull, md.q, md.qgate, 0, 0, md.head,
                         md.heads };
                em.push(K_SPLIT_QGATE, o,
                        (rows * md.wide + 255) / 256, 1, 256, 0, true);
            }
            {
                Op o = { y.q_norm, md.q, 0, 0, 0, 0, md.head, 0, 0, 0,
                         md.eps };
                em.push(K_RMS_ROWS, o, rows * md.heads, 1, 128, 128, true);
            }
            {
                Op o = { y.k_norm, md.ks, 0, 0, 0, 0, md.head, 0, 0, 0,
                         md.eps };
                em.push(K_RMS_ROWS, o, rows * md.groups, 1, 128, 128, false);
            }
            {
                const uint total = rows * md.heads * (md.rot / 2);
                Op o = { 0, md.q, 0, 0, 0, 0, md.head, md.heads, md.rot, 0,
                         md.rope_base };
                em.push(K_ROPE, o, (total + 255) / 256, 1, 256, 0, true);
            }
            {
                const uint total = rows * md.groups * (md.rot / 2);
                Op o = { 0, md.ks, 0, 0, 0, 0, md.head, md.groups, md.rot, 0,
                         md.rope_base };
                em.push(K_ROPE, o, (total + 255) / 256, 1, 256, 0, false);
            }
            {
                Op o = { 0, md.ks, md.vs, y.keys_s, y.vals_s, 0, md.kv };
                em.push(K_KV_APPEND, o,
                        (rows * md.kv + 255) / 256, 1, 256, 0, true);
            }
            {
                Op o = { 0, md.q, y.keys_s, y.vals_s, md.qgate, md.mix,
                         md.head, md.heads, md.groups, md.kv,
                         rsqrt((float)md.head) };
                if (rows == 1) {
                    em.push(K_ATTN_DEC, o, md.heads, 1, 128,
                            (5 * md.head + 8) * 4, true);
                } else {
                    em.push(K_ATTN_PRE, o,
                            ((rows + FA_Q - 1) / FA_Q) * md.heads, 1, 128,
                            5824, true);
                }
            }
            em.had512(md.mix, md.mix, md.signs_wide, md.wide, rows, false,
                      true);
            em.matmul(y.out, md.mix, md.contrib, md.wide, md.dim, rows, true);
        }
        {
            Op o = { y.post_norm, md.x, md.contrib, md.normed, md.rotated,
                     md.signs_dim, md.dim, md.had / 512, 0, 0, md.eps, hadScale };
            em.push(K_ADD_NORM_HAD, o, rows, 1, normTg, normShmem, true);
        }
        em.matmul(y.gate, md.rotated, md.gate, md.dim, md.ffn, rows, true);
        em.matmul(y.up, md.rotated, md.up, md.dim, md.ffn, rows, false);
        {
            const uint total = rows * md.ffn;
            Op o = { 0, md.gate, md.up, 0, 0, 0, total };
            em.push(K_SILU_MUL, o, (total + 255) / 256, 1, 256, 0, true);
        }
        em.had512(md.gate, md.gate, md.signs_ffn, md.ffn, rows, false, true);
        em.matmul(y.down, md.gate, md.contrib, md.ffn, md.dim, rows, true);
    }

    {
        const ulong last = (ulong)(rows - 1) * md.dim * 4;
        Op o = { md.output_norm, md.x + last, md.contrib + last, md.normed,
                 md.rotated, md.signs_dim, md.dim, md.had / 512, 0, 0, md.eps, hadScale };
        em.push(K_ADD_NORM_HAD, o, 1, 1, normTg, normShmem, true);
    }
    em.matmul(md.unembed, md.rotated, md.logits, md.dim, md.vocab, 1, true);

    for (uint i = 0; i < em.idx; i++) {
        device const Op & o = ops[i];
        compute_command cmd(plan.icb, i);
        cmd.set_compute_pipeline_state(plan.pso[o.kid]);
        cmd.set_kernel_buffer(weights, 0);
        cmd.set_kernel_buffer(mem, 1);
        cmd.set_kernel_buffer(ops + i, 2);
        cmd.set_kernel_buffer(run, 3);
        if (o.shmem > 0) {
            cmd.set_threadgroup_memory_length(o.shmem, 0);
        }
        if (o.barrier != 0) {
            cmd.set_barrier();
        }
        cmd.concurrent_dispatch_threadgroups(uint3(o.gx, o.gy, 1),
                                             uint3(o.tx, 1, 1));
    }
    count[0] = em.idx;
}
