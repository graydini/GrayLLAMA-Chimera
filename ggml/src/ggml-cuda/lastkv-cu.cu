#include "common.cuh"
#include "lastkv-cu.cuh"

#include <cuda_fp16.h>
#include <cmath>

template <typename T> static __device__ __forceinline__ float lkv_to_f32(T v);
template <> __device__ __forceinline__ float lkv_to_f32<float>(float v) { return v; }
template <> __device__ __forceinline__ float lkv_to_f32<ggml_fp16_t>(ggml_fp16_t v) {
    return __half2float(*reinterpret_cast<const __half *>(&v));
}

static __device__ __forceinline__ float lkv_block_sum(float v, float * shm) {
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, o);
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        shm[warp] = v;
    }
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    if (warp == 0) {
        float r = lane < nw ? shm[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) {
            r += __shfl_down_sync(0xffffffffu, r, o);
        }
        if (lane == 0) {
            shm[0] = r;
        }
    }
    __syncthreads();
    const float out = shm[0];
    __syncthreads();
    return out;
}

template <typename T>
static __global__ void lastkv_attn_kernel(
        const float * __restrict__ q,
        const T     * __restrict__ k_own,
        const T     * __restrict__ v_own,
        const T     * __restrict__ k_don,
        const T     * __restrict__ v_don,
        const float * __restrict__ m_own,
        const float * __restrict__ m_don,
        const float * __restrict__ ad,
        const float * __restrict__ alpha_k,
        const float * __restrict__ alpha_v,
        float       * __restrict__ dst,
        const int64_t D, const int64_t Hq, const int64_t Sq, const int64_t Hkv, const int64_t nkv,
        const int64_t q_nb1, const int64_t q_nb2,
        const int64_t ko_nb1, const int64_t ko_nb2,
        const int64_t vo_nb1, const int64_t vo_nb2,
        const int64_t kd_nb1, const int64_t kd_nb2,
        const int64_t vd_nb1, const int64_t vd_nb2,
        const int64_t mo_nb1, const int64_t md_nb1,
        const int64_t d_nb1, const int64_t d_nb2,
        const float scale,
        const int adapter_mode, const int dyn_rank, const int gated_dyn, const int flags) {
    const int64_t iw = blockIdx.x;
    const int64_t s  = iw % Sq;
    const int64_t h  = iw / Sq;
    const int64_t hk = h / (Hq / Hkv);
    const int tid = threadIdx.x;
    const int64_t d = tid;
    const int64_t Rpad = dyn_rank > 0 ? dyn_rank : 1;

    extern __shared__ float smem[];
    float * qs  = smem;
    float * qn  = qs + D;
    float * tmp = qn + D;
    float * don = tmp + Rpad;
    float * red = don + D;

    float q_raw = 0.0f;
    if (d < D) {
        q_raw = q[(d) + h*q_nb1 + s*q_nb2];
    }
    if (d < D) {
        qs[d] = q_raw;
    }
    __syncthreads();

    const bool has_ad = (ad != nullptr) && (adapter_mode == 1);
    const bool has_alpha = (flags & 1) != 0;
    const int64_t mk_off  = 0;
    const int64_t mv_off  = Hkv*D*D;
    const int64_t dyn_off = 2*Hkv*D*D;

    float q_don = q_raw;
    float qn_d = 0.0f;
    if (has_ad && d < D) {
        const float * mk = ad + mk_off + hk*D*D;
        float acc = 0.0f;
        const float * row = mk + d*D;
        for (int64_t i = 0; i < D; ++i) {
            acc += qs[i]*row[i];
        }
        q_don = acc;
    }

    if (has_ad && gated_dyn && dyn_rank > 0) {
        const float rn = rsqrtf(lkv_block_sum(q_raw*q_raw, red) / (float) D + 1e-6f);
        qn_d = q_raw*rn;
        if (d < D) {
            qn[d] = qn_d;
        }
        __syncthreads();
        const float * w1 = ad + dyn_off + 0*Hq*D*dyn_rank + h*D*dyn_rank;
        const float * w3 = ad + dyn_off + 1*Hq*D*dyn_rank + h*D*dyn_rank;
        const float * w2 = ad + dyn_off + 2*Hq*D*dyn_rank + h*dyn_rank*D;
        for (int64_t r = tid; r < dyn_rank; r += blockDim.x) {
            float a = 0.0f, b = 0.0f;
            for (int64_t i = 0; i < D; ++i) {
                const float x = qn[i];
                a += x*w1[i*dyn_rank + r];
                b += x*w3[i*dyn_rank + r];
            }
            tmp[r] = (a / (1.0f + expf(-a))) * b;
        }
        __syncthreads();
        if (d < D) {
            float acc = 0.0f;
            for (int64_t r = 0; r < dyn_rank; ++r) {
                acc += tmp[r]*w2[r*D + d];
            }
            q_don += acc;
        }
    }

    const float ak = has_alpha ? alpha_k[hk] : 0.0f;
    const float av = has_alpha ? alpha_v[hk] : 0.0f;

    const T * ko_h = k_own + hk*ko_nb1;
    const T * vo_h = v_own + hk*vo_nb1;
    const T * kd_h = k_don + hk*kd_nb1;
    const T * vd_h = v_don + hk*vd_nb1;
    const float * mo = m_own + s*mo_nb1;
    const float * md = m_don + s*md_nb1;

    float m = -INFINITY;
    float l = 0.0f;
    float acc_own = 0.0f;
    float acc_don = 0.0f;

    for (int64_t p = 0; p < nkv; ++p) {
        const bool own_ok = isfinite(mo[p]) && mo[p] > -1e30f;
        const bool don_ok = isfinite(md[p]) && md[p] > -1e30f;
        if (!own_ok && !don_ok) {
            continue;
        }
        float so = 0.0f, sd = 0.0f;
        if (d < D) {
            const float ko = lkv_to_f32<T>(ko_h[p*ko_nb2 + d]);
            const float kd = lkv_to_f32<T>(kd_h[p*kd_nb2 + d]);
            so = q_raw*ko;
            sd = q_don*kd;
        }
        const float s_own = lkv_block_sum(so, red);
        const float s_don = lkv_block_sum(sd, red);

        float logit;
        float wo = 0.0f, wd = 0.0f;
        if (own_ok && don_ok) {
            logit = ak*s_own + (1.0f - ak)*s_don;
            wo = av;
            wd = 1.0f - av;
        } else if (own_ok) {
            logit = s_own;
            wo = 1.0f;
        } else {
            logit = s_don;
            wd = 1.0f;
        }
        logit *= scale;
        const float m_new = fmaxf(m, logit);
        const float corr = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float pwt = expf(logit - m_new);
        l = l*corr + pwt;
        m = m_new;
        acc_own *= corr;
        acc_don *= corr;
        if (d < D) {
            if (wo != 0.0f) {
                acc_own += pwt*wo*lkv_to_f32<T>(vo_h[p*vo_nb2 + d]);
            }
            if (wd != 0.0f) {
                acc_don += pwt*wd*lkv_to_f32<T>(vd_h[p*vd_nb2 + d]);
            }
        }
    }

    const float inv_l = (l > 0.0f) ? 1.0f / l : 0.0f;
    float out = acc_own*inv_l;
    const float o_don_d = acc_don*inv_l;

    if (has_ad) {
        if (d < D) {
            don[d] = o_don_d;
        }
        __syncthreads();
        float o_proj = 0.0f;
        if (d < D) {
            const float * mv = ad + mv_off + hk*D*D;
            for (int64_t i = 0; i < D; ++i) {
                o_proj += don[i]*mv[i*D + d];
            }
        }
        if (dyn_rank > 0 && !gated_dyn) {
            const float * dyn_q = ad + dyn_off + h*D*dyn_rank;
            const float * dyn_o = ad + dyn_off + Hq*D*dyn_rank + h*dyn_rank*D;
            for (int64_t r = tid; r < dyn_rank; r += blockDim.x) {
                float acc = 0.0f;
                for (int64_t i = 0; i < D; ++i) {
                    acc += don[i]*dyn_q[i*dyn_rank + r];
                }
                tmp[r] = acc;
            }
            __syncthreads();
            if (d < D) {
                for (int64_t r = 0; r < dyn_rank; ++r) {
                    o_proj += tmp[r]*dyn_o[r*D + d];
                }
            }
        } else if (dyn_rank > 0 && gated_dyn) {
            const float * dyno_w1 = ad + dyn_off + 3*Hq*D*dyn_rank + h*D*dyn_rank;
            const float * dyno_wq = ad + dyn_off + 4*Hq*D*dyn_rank + h*D*dyn_rank;
            const float * dyno_w2 = ad + dyn_off + 5*Hq*D*dyn_rank + h*dyn_rank*D;
            const float rn_o = rsqrtf(lkv_block_sum(o_don_d*o_don_d, red) / (float) D + 1e-6f);
            if (d < D) {
                qs[d] = o_don_d*rn_o; // on, reuses qs
            }
            __syncthreads();
            for (int64_t r = tid; r < dyn_rank; r += blockDim.x) {
                float a = 0.0f, b = 0.0f;
                for (int64_t i = 0; i < D; ++i) {
                    a += qs[i]*dyno_w1[i*dyn_rank + r];
                    b += qn[i]*dyno_wq[i*dyn_rank + r];
                }
                tmp[r] = (a / (1.0f + expf(-a))) * b;
            }
            __syncthreads();
            if (d < D) {
                for (int64_t r = 0; r < dyn_rank; ++r) {
                    o_proj += tmp[r]*dyno_w2[r*D + d];
                }
            }
        }
        out += o_proj;
    } else {
        out += o_don_d;
    }

    if (d < D) {
        dst[d + h*d_nb1 + s*d_nb2] = out;
    }
}

template <typename T>
static __global__ void lastkv_qwen4_attn_kernel(
        const float * __restrict__ q,
        const T     * __restrict__ k_own,
        const T     * __restrict__ v_own,
        const T     * __restrict__ k_don,
        const T     * __restrict__ v_don,
        const float * __restrict__ m_own,
        const float * __restrict__ m_don,
        const float * __restrict__ ad,
        float       * __restrict__ dst,
        const int64_t D, const int64_t Hq, const int64_t Sq, const int64_t Hkv, const int64_t nkv,
        const int64_t q_nb1, const int64_t q_nb2,
        const int64_t ko_nb1, const int64_t ko_nb2,
        const int64_t vo_nb1, const int64_t vo_nb2,
        const int64_t kd_nb1, const int64_t kd_nb2,
        const int64_t vd_nb1, const int64_t vd_nb2,
        const int64_t mo_nb1, const int64_t md_nb1,
        const int64_t d_nb1, const int64_t d_nb2,
        const float scale) {
    const int64_t iw = blockIdx.x;
    const int64_t s  = iw % Sq;
    const int64_t h  = iw / Sq;
    const int64_t G  = Hq / Hkv;
    const int64_t hk = h / G;
    const int d = threadIdx.x;
    const int64_t rope_d = 64, half_r = 32, nope_d = 192, R = 128;

    extern __shared__ float smem[];
    float * qs   = smem;
    float * qd0  = qs + D;
    float * qd1  = qd0 + D;
    float * conv = qd1 + D;
    float * qnu  = conv + 2*D;
    float * onu  = qnu + D;
    float * tmp  = onu + 2*D;
    float * red  = tmp + 128;

    const int64_t mk_a_off = 0, mk_b_off = 512, mk_nope_off = 1024, mv_off = 148480;
    const int64_t dynq_w1_off = 410624, dynq_w3_off = 803840, dynq_w2_off = 1197056;
    const int64_t dyno_w1_off = 1983488, dyno_wq_off = 3032064, dyno_w2_off = 3425280;

    const float qraw = (d < D) ? q[d + h*q_nb1 + s*q_nb2] : 0.0f;
    if (d < D) {
        qs[d] = qraw;
    }
    const float * md = m_don + s*md_nb1;
    float any = 0.0f;
    for (int64_t p = d; p < nkv; p += blockDim.x) {
        const float v = md[p];
        if (isfinite(v) && v > -1e30f) {
            any = 1.0f;
        }
    }
    const bool has_don = lkv_block_sum(any, red) > 0.5f;
    __syncthreads();

    if (has_don) {
        if (d < 128) {
            const int o = d / 64;
            const int pair = (d / 32) % 2;
            const int r = d % 32;
            const float a = ad[mk_a_off + (o*Hkv + hk)*half_r + r];
            const float b = ad[mk_b_off + (o*Hkv + hk)*half_r + r];
            const float q0 = qs[r], q1 = qs[half_r + r];
            const float val = pair == 0 ? q0*a + q1*b : -q0*b + q1*a;
            if (o == 0) {
                qd0[half_r*pair + r] = val;
            } else {
                qd1[half_r*pair + r] = val;
            }
        }
        for (int t = d; t < 384; t += (int) blockDim.x) {
            const int o = t / 192;
            const int dout = t % 192;
            const float * w = ad + mk_nope_off + (o*nope_d + dout)*(Hkv*nope_d) + hk*nope_d;
            float acc = 0.0f;
            for (int64_t din = 0; din < nope_d; ++din) {
                acc += qs[rope_d + din]*w[din];
            }
            if (o == 0) {
                qd0[rope_d + dout] = acc;
            } else {
                qd1[rope_d + dout] = acc;
            }
        }
        const float ssq = (d >= rope_d && d < D) ? qraw*qraw : 0.0f;
        const float rnq = rsqrtf(lkv_block_sum(ssq, red) / (float) nope_d + 1e-6f);
        if (d < D) {
            qnu[d] = (d >= rope_d) ? qraw*rnq : 0.0f;
        }
        const float ssp = (d >= rope_d && d < D) ? qd0[d]*qd0[d] + qd1[d]*qd1[d] : 0.0f;
        const float qn_rms = sqrtf(lkv_block_sum(ssp, red) / (float) (2*nope_d) + 1e-6f);
        __syncthreads();
        if (d < R) {
            float h1 = 0.0f, h3 = 0.0f;
            for (int64_t i = 0; i < nope_d; ++i) {
                const float x = qnu[rope_d + i];
                h1 += x*ad[dynq_w1_off + ((h*nope_d + i)*R + d)];
                h3 += x*ad[dynq_w3_off + ((h*nope_d + i)*R + d)];
            }
            tmp[d] = (h1 / (1.0f + expf(-h1))) * h3;
        }
        __syncthreads();
        for (int t = d; t < 384; t += (int) blockDim.x) {
            float acc = 0.0f;
            for (int64_t r = 0; r < R; ++r) {
                acc += tmp[r]*ad[dynq_w2_off + (h*R + r)*(2*nope_d) + t];
            }
            const float val = tanhf(acc)*qn_rms;
            const int o = t / 192;
            const int dout = t % 192;
            if (o == 0) {
                qd0[rope_d + dout] += val;
            } else {
                qd1[rope_d + dout] += val;
            }
        }
        __syncthreads();
    }

    const float * mo = m_own + s*mo_nb1;
    const T * ko_h = k_own + hk*ko_nb1;
    const T * vo_h = v_own + hk*vo_nb1;
    const T * kd0 = k_don;
    const T * kd1 = k_don + kd_nb1;
    const T * vd0 = v_don;
    const T * vd1 = v_don + vd_nb1;

    float m = -INFINITY, l = 0.0f;
    float oo = 0.0f, od0 = 0.0f, od1 = 0.0f;
    for (int64_t p = 0; p < nkv; ++p) {
        const float mop = mo[p];
        const float mdp = md[p];
        const bool own_ok = isfinite(mop) && mop > -1e30f;
        const bool don_ok = has_don && isfinite(mdp) && mdp > -1e30f;
        if (!own_ok && !don_ok) {
            continue;
        }
        float so = 0.0f, sd = 0.0f;
        if (own_ok && d < D) {
            so = qraw * lkv_to_f32<T>(ko_h[d + p*ko_nb2]);
        }
        const float s_own = lkv_block_sum(so, red);
        if (don_ok && d < D) {
            sd = qd0[d]*lkv_to_f32<T>(kd0[d + p*kd_nb2]) + qd1[d]*lkv_to_f32<T>(kd1[d + p*kd_nb2]);
        }
        const float s_don = lkv_block_sum(sd, red);
        const float logit = (own_ok ? s_own : s_don) * scale;
        const float m_new = fmaxf(m, logit);
        const float corr = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float pwt = expf(logit - m_new);
        l = l*corr + pwt;
        m = m_new;
        oo *= corr;
        od0 *= corr;
        od1 *= corr;
        if (own_ok && d < D) {
            oo += pwt*lkv_to_f32<T>(vo_h[d + p*vo_nb2]);
        }
        if (don_ok && d < D) {
            od0 += pwt*lkv_to_f32<T>(vd0[d + p*vd_nb2]);
            od1 += pwt*lkv_to_f32<T>(vd1[d + p*vd_nb2]);
        }
    }
    const float inv_l = (l > 0.0f) ? 1.0f/l : 0.0f;
    const float out_own = oo*inv_l;
    if (!has_don) {
        if (d < D) {
            dst[d + h*d_nb1 + s*d_nb2] = out_own;
        }
        return;
    }
    if (d < D) {
        conv[d] = od0*inv_l;
        conv[D + d] = od1*inv_l;
    }
    __syncthreads();
    float olin = 0.0f;
    for (int64_t a = 0; a < 2*D; ++a) {
        olin += conv[a]*ad[mv_off + a*(2*D) + hk*D + d];
    }
    const float ssc = (d < D) ? conv[d]*conv[d] + conv[D + d]*conv[D + d] : 0.0f;
    const float rnc = rsqrtf(lkv_block_sum(ssc, red) / (float) (2*D) + 1e-6f);
    if (d < D) {
        onu[d] = conv[d]*rnc;
        onu[D + d] = conv[D + d]*rnc;
    }
    const float ssr = (d >= rope_d && d < D) ? qraw*qraw : 0.0f;
    const float rnr = rsqrtf(lkv_block_sum(ssr, red) / (float) nope_d + 1e-6f);
    if (d < D) {
        qnu[d] = (d >= rope_d) ? qraw*rnr : 0.0f;
    }
    __syncthreads();
    if (d < R) {
        float g1 = 0.0f, gq = 0.0f;
        for (int64_t k = 0; k < 2*D; ++k) {
            g1 += onu[k]*ad[dyno_w1_off + ((h*(2*D) + k)*R + d)];
        }
        for (int64_t i = 0; i < nope_d; ++i) {
            gq += qnu[rope_d + i]*ad[dyno_wq_off + ((h*nope_d + i)*R + d)];
        }
        tmp[d] = (g1 / (1.0f + expf(-g1))) * gq;
    }
    __syncthreads();
    float doacc = 0.0f;
    for (int64_t r = 0; r < R; ++r) {
        doacc += tmp[r]*ad[dyno_w2_off + (h*R + r)*D + d];
    }
    const float ssol = lkv_block_sum(olin*olin, red);
    const float olrms = sqrtf(ssol / (float) D + 1e-6f);
    if (d < D) {
        dst[d + h*d_nb1 + s*d_nb2] = out_own + olin + tanhf(doacc)*olrms;
    }
}

bool ggml_cuda_internal_lastkv_attn_supported(const ggml_tensor * op) {
    if (op == nullptr || op->src[0] == nullptr) {
        return false;
    }
    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];
    const ggml_tensor * v = op->src[2];
    const ggml_tensor * kd = op->src[3];
    const ggml_tensor * mo = op->src[5];
    if (k == nullptr || v == nullptr || kd == nullptr || mo == nullptr || op->src[4] == nullptr ||
        op->src[6] == nullptr || op->src[7] == nullptr || op->src[8] == nullptr || op->src[9] == nullptr) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_F32) {
        return false;
    }
    if (v->type != k->type || kd->type != k->type || op->src[4]->type != k->type) {
        return false;
    }
    if (mo->type != GGML_TYPE_F32 || op->src[6]->type != GGML_TYPE_F32) {
        return false;
    }
    return true;
}

void ggml_cuda_internal_lastkv_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k_own = dst->src[1];
    const ggml_tensor * v_own = dst->src[2];
    const ggml_tensor * k_don = dst->src[3];
    const ggml_tensor * v_don = dst->src[4];
    const ggml_tensor * m_own = dst->src[5];
    const ggml_tensor * m_don = dst->src[6];
    const ggml_tensor * ad    = dst->src[7];
    const ggml_tensor * ak    = dst->src[8];
    const ggml_tensor * av    = dst->src[9];

    const float   scale        = ggml_get_op_params_f32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int32_t adapter_mode = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 4);
    const int32_t dyn_rank     = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 5);
    const int32_t gated_dyn    = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 6);
    const int32_t flags        = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 7);

    const int64_t D   = q->ne[0];
    const int64_t Hq  = q->ne[1];
    const int64_t Sq  = q->ne[2];
    const int64_t Hkv = k_own->ne[1];
    const int64_t nkv = k_own->ne[2];

    const int threads = (int) (((D + 31) / 32) * 32);
    const int Rpad = dyn_rank > 0 ? dyn_rank : 1;
    const size_t smem = (size_t) (3*D + Rpad + 32) * sizeof(float);
    const int64_t n_blocks = Hq*Sq;

    if (adapter_mode == 3) {
        const int threads_q4 = (int) D;
        const size_t smem_q4 = (size_t) (8*D + 160) * sizeof(float);
        if (k_own->type == GGML_TYPE_F16) {
            const int64_t es = 2;
            lastkv_qwen4_attn_kernel<ggml_fp16_t><<<(unsigned) n_blocks, threads_q4, smem_q4, ctx.stream()>>>(
                (const float *) q->data,
                (const ggml_fp16_t *) k_own->data, (const ggml_fp16_t *) v_own->data,
                (const ggml_fp16_t *) k_don->data, (const ggml_fp16_t *) v_don->data,
                (const float *) m_own->data, (const float *) m_don->data,
                (const float *) ad->data, (float *) dst->data,
                D, Hq, Sq, Hkv, nkv,
                q->nb[1]/4, q->nb[2]/4,
                k_own->nb[1]/es, k_own->nb[2]/es, v_own->nb[1]/es, v_own->nb[2]/es,
                k_don->nb[1]/es, k_don->nb[2]/es, v_don->nb[1]/es, v_don->nb[2]/es,
                m_own->nb[1]/4, m_don->nb[1]/4,
                dst->nb[1]/4, dst->nb[2]/4,
                scale);
        } else {
            const int64_t es = 4;
            lastkv_qwen4_attn_kernel<float><<<(unsigned) n_blocks, threads_q4, smem_q4, ctx.stream()>>>(
                (const float *) q->data,
                (const float *) k_own->data, (const float *) v_own->data,
                (const float *) k_don->data, (const float *) v_don->data,
                (const float *) m_own->data, (const float *) m_don->data,
                (const float *) ad->data, (float *) dst->data,
                D, Hq, Sq, Hkv, nkv,
                q->nb[1]/4, q->nb[2]/4,
                k_own->nb[1]/es, k_own->nb[2]/es, v_own->nb[1]/es, v_own->nb[2]/es,
                k_don->nb[1]/es, k_don->nb[2]/es, v_don->nb[1]/es, v_don->nb[2]/es,
                m_own->nb[1]/4, m_don->nb[1]/4,
                dst->nb[1]/4, dst->nb[2]/4,
                scale);
        }
        return;
    }

    const float * ad_ptr = (adapter_mode != 0) ? (const float *) ad->data : nullptr;
    const float * ak_ptr = (flags & 1) ? (const float *) ak->data : nullptr;
    const float * av_ptr = (flags & 1) ? (const float *) av->data : nullptr;

    if (k_own->type == GGML_TYPE_F16) {
        const int64_t es = 2;
        lastkv_attn_kernel<ggml_fp16_t><<<(unsigned) n_blocks, threads, smem, ctx.stream()>>>(
            (const float *) q->data,
            (const ggml_fp16_t *) k_own->data, (const ggml_fp16_t *) v_own->data,
            (const ggml_fp16_t *) k_don->data, (const ggml_fp16_t *) v_don->data,
            (const float *) m_own->data, (const float *) m_don->data,
            ad_ptr, ak_ptr, av_ptr, (float *) dst->data,
            D, Hq, Sq, Hkv, nkv,
            q->nb[1]/4, q->nb[2]/4,
            k_own->nb[1]/es, k_own->nb[2]/es, v_own->nb[1]/es, v_own->nb[2]/es,
            k_don->nb[1]/es, k_don->nb[2]/es, v_don->nb[1]/es, v_don->nb[2]/es,
            m_own->nb[1]/4, m_don->nb[1]/4,
            dst->nb[1]/4, dst->nb[2]/4,
            scale, adapter_mode, dyn_rank, gated_dyn, flags);
    } else {
        const int64_t es = 4;
        lastkv_attn_kernel<float><<<(unsigned) n_blocks, threads, smem, ctx.stream()>>>(
            (const float *) q->data,
            (const float *) k_own->data, (const float *) v_own->data,
            (const float *) k_don->data, (const float *) v_don->data,
            (const float *) m_own->data, (const float *) m_don->data,
            ad_ptr, ak_ptr, av_ptr, (float *) dst->data,
            D, Hq, Sq, Hkv, nkv,
            q->nb[1]/4, q->nb[2]/4,
            k_own->nb[1]/es, k_own->nb[2]/es, v_own->nb[1]/es, v_own->nb[2]/es,
            k_don->nb[1]/es, k_don->nb[2]/es, v_don->nb[1]/es, v_don->nb[2]/es,
            m_own->nb[1]/4, m_don->nb[1]/4,
            dst->nb[1]/4, dst->nb[2]/4,
            scale, adapter_mode, dyn_rank, gated_dyn, flags);
    }
}
