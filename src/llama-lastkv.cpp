#include "llama-lastkv.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct st_entry {
    std::string dtype;
    std::vector<int64_t> shape;
    size_t begin = 0;
    size_t end   = 0;
};

struct st_file {
    std::vector<uint8_t> raw;
    size_t data_base = 0;
    std::map<std::string, st_entry> entries;
};

static bool st_parse(const std::string & path, st_file & out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    f.seekg(0, std::ios::end);
    const std::streamoff fsize = f.tellg();
    f.seekg(0, std::ios::beg);
    if (fsize < 8) {
        return false;
    }
    out.raw.resize((size_t) fsize);
    f.read((char *) out.raw.data(), fsize);
    if (!f) {
        return false;
    }
    uint64_t hlen = 0;
    memcpy(&hlen, out.raw.data(), 8);
    if (hlen > out.raw.size() - 8) {
        return false;
    }
    const std::string hdr((const char *) out.raw.data() + 8, (size_t) hlen);
    out.data_base = 8 + (size_t) hlen;

    size_t pos = 0;
    while (pos < hdr.size()) {
        const size_t k0 = hdr.find('"', pos);
        if (k0 == std::string::npos) {
            break;
        }
        const size_t k1 = hdr.find('"', k0 + 1);
        if (k1 == std::string::npos) {
            break;
        }
        const std::string key = hdr.substr(k0 + 1, k1 - k0 - 1);
        if (key == "__metadata__") {
            pos = k1 + 1;
            continue;
        }
        const size_t ob = hdr.find('{', k1);
        if (ob == std::string::npos) {
            break;
        }
        const size_t cb = hdr.find('}', ob);
        if (cb == std::string::npos) {
            break;
        }
        const std::string body = hdr.substr(ob + 1, cb - ob - 1);
        st_entry e;
        const size_t d0 = body.find("\"dtype\"");
        if (d0 != std::string::npos) {
            const size_t q0 = body.find('"', body.find(':', d0) + 1);
            const size_t q1 = body.find('"', q0 + 1);
            if (q0 != std::string::npos && q1 != std::string::npos) {
                e.dtype = body.substr(q0 + 1, q1 - q0 - 1);
            }
        }
        const size_t s0 = body.find("\"shape\"");
        if (s0 != std::string::npos) {
            const size_t lb = body.find('[', s0);
            const size_t rb = body.find(']', lb);
            if (lb != std::string::npos && rb != std::string::npos) {
                const std::string sh = body.substr(lb + 1, rb - lb - 1);
                size_t p = 0;
                while (p < sh.size()) {
                    while (p < sh.size() && (sh[p] == ' ' || sh[p] == ',')) ++p;
                    if (p >= sh.size()) break;
                    size_t q = p;
                    while (q < sh.size() && sh[q] != ',') ++q;
                    e.shape.push_back(std::stoll(sh.substr(p, q - p)));
                    p = q + 1;
                }
            }
        }
        const size_t o0 = body.find("\"data_offsets\"");
        if (o0 != std::string::npos) {
            const size_t lb = body.find('[', o0);
            const size_t rb = body.find(']', lb);
            if (lb != std::string::npos && rb != std::string::npos) {
                const std::string off = body.substr(lb + 1, rb - lb - 1);
                const size_t comma = off.find(',');
                if (comma != std::string::npos) {
                    e.begin = (size_t) std::stoull(off.substr(0, comma));
                    e.end   = (size_t) std::stoull(off.substr(comma + 1));
                }
            }
        }
        out.entries[key] = e;
        pos = cb + 1;
    }
    return true;
}

static bool st_read_f32(const st_file & f, const std::string & key, std::vector<float> & out) {
    auto it = f.entries.find(key);
    if (it == f.entries.end()) {
        return false;
    }
    const st_entry & e = it->second;
    if (e.end < e.begin || f.data_base + e.end > f.raw.size()) {
        return false;
    }
    const uint8_t * src = f.raw.data() + f.data_base + e.begin;
    const size_t nbytes = e.end - e.begin;
    size_t esz = 4;
    if (e.dtype == "F32") esz = 4;
    else if (e.dtype == "F16") esz = 2;
    else if (e.dtype == "BF16") esz = 2;
    else {
        return false;
    }
    if (nbytes % esz != 0) {
        return false;
    }
    const size_t n = nbytes / esz;
    out.resize(n);
    if (e.dtype == "F32") {
        memcpy(out.data(), src, nbytes);
    } else if (e.dtype == "F16") {
        const uint16_t * h = (const uint16_t *) src;
        for (size_t i = 0; i < n; ++i) {
            out[i] = ggml_fp16_to_fp32((ggml_fp16_t) h[i]);
        }
    } else {
        const uint16_t * h = (const uint16_t *) src;
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = ((uint32_t) h[i]) << 16;
            float v;
            memcpy(&v, &u, sizeof(v));
            out[i] = v;
        }
    }
    return true;
}

static bool st_read_f32_slice(const st_file & f, const std::string & key, int64_t idx, std::vector<float> & out) {
    auto it = f.entries.find(key);
    if (it == f.entries.end()) {
        return false;
    }
    const st_entry & e = it->second;
    if (e.shape.empty() || idx < 0 || idx >= e.shape[0] || e.dtype != "F32") {
        return false;
    }
    int64_t per = 1;
    for (size_t i = 1; i < e.shape.size(); ++i) {
        per *= e.shape[i];
    }
    if (e.end < e.begin || (size_t) per * 4 > e.end - e.begin) {
        return false;
    }
    const size_t byte_off = f.data_base + e.begin + (size_t) idx * (size_t) per * 4;
    if (byte_off + (size_t) per * 4 > f.raw.size()) {
        return false;
    }
    out.resize((size_t) per);
    memcpy(out.data(), f.raw.data() + byte_off, (size_t) per * 4);
    return true;
}

static int64_t st_numel(const st_entry & e) {
    int64_t n = 1;
    for (int64_t d : e.shape) {
        n *= d;
    }
    return n;
}

static float sigmoidf_lastkv(float x) {
    return 1.0f / (1.0f + expf(-x));
}

} // namespace

std::unique_ptr<llama_lastkv_state> llama_lastkv_state_create(
        const llama_model & model,
        const llama_lastkv_params & params) {
    const auto & hparams = model.hparams;
    const int32_t n_layer = (int32_t) hparams.n_layer();

    auto st = std::make_unique<llama_lastkv_state>();
    st->mode = (int32_t) params.mode;
    st->chunk_size = params.chunk_size > 0 ? params.chunk_size : 1024;
    st->sink_tokens = params.sink_tokens >= 0 ? params.sink_tokens : 0;
    if (st->mode < 0 || st->mode > 2) {
        throw std::runtime_error(format("lastkv: unsupported mode %d", st->mode));
    }
    if (st->mode == LLAMA_LASTKV_MODE_SLIDING_1C && st->sink_tokens < 0) {
        throw std::runtime_error("lastkv: negative sink tokens");
    }

    int32_t donor = params.donor_layer;
    if (donor < 0) {
        donor = n_layer - 1;
    }
    if (donor < 0 || donor >= n_layer) {
        throw std::runtime_error(format("lastkv: donor layer %d out of range [0, %d)", donor, n_layer));
    }
    st->donor_layer = donor;

    const int32_t n_head = (int32_t) hparams.n_head(donor);
    const int32_t n_head_kv = (int32_t) hparams.n_head_kv(donor);
    const int32_t head_dim = (int32_t) hparams.n_embd_head_k(donor);
    if (head_dim != (int32_t) hparams.n_embd_head_v(donor)) {
        throw std::runtime_error("lastkv: requires n_embd_head_k == n_embd_head_v");
    }
    if (n_head <= 0 || n_head_kv <= 0 || n_head % n_head_kv != 0) {
        throw std::runtime_error("lastkv: invalid GQA head configuration");
    }
    if (head_dim > 256) {
        throw std::runtime_error(format("lastkv: head dim %d > 256 is not supported", head_dim));
    }
    const bool is_qwen4 = model.arch == LLM_ARCH_QWEN4EXP;
    for (int32_t il = 0; il < n_layer; ++il) {
        if (is_qwen4 && hparams.dsv4_compress_ratios[il] == 0) {
            continue;
        }
        if ((int32_t) hparams.n_head_kv(il) != n_head_kv || (int32_t) hparams.n_embd_head_k(il) != head_dim) {
            throw std::runtime_error("lastkv: all layers must share the same KV head count and head dim");
        }
    }
    st->n_q_heads = n_head;
    st->n_kv_heads = n_head_kv;
    st->head_dim = head_dim;

    st->consumer_to_donor.assign(n_layer, -1);
    for (int32_t il = 0; il < n_layer; ++il) {
        if (il != donor && (!is_qwen4 || hparams.dsv4_compress_ratios[il] > 0)) {
            st->consumer_to_donor[il] = donor;
        }
    }
    st->layers.resize(n_layer);
    for (auto & l : st->layers) {
        l = llama_lastkv_layer{};
    }

    if (params.alphas_path == nullptr || params.alphas_path[0] == '\0') {
        return st;
    }

    const std::string path = params.alphas_path;
    st_file sf;
    if (!st_parse(path, sf)) {
        throw std::runtime_error(format("lastkv: failed to read alphas file '%s'", path.c_str()));
    }

    const int64_t D = head_dim;
    const int64_t H = n_head_kv;
    const int64_t Hq = n_head;

    // allocate tensors per buffer type, as the control vector adapter does
    
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_map;
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it != ctx_map.end()) {
            return it->second;
        }
        ggml_init_params ip = {
            /*.mem_size   =*/ (size_t) n_layer * 12 * ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context * ctx = ggml_init(ip);
        if (!ctx) {
            return nullptr;
        }
        ctx_map[buft] = ctx;
        st->ctxs.emplace_back(ctx);
        return ctx;
    };

    std::vector<std::pair<ggml_tensor *, std::vector<float>>> uploads;

    if (sf.entries.count("blend_params.mv_hi") != 0) {
        if (!is_qwen4) {
            throw std::runtime_error("lastkv: blend_params.* layout requires a qwen4exp model");
        }
        if (D != 256 || H != 2 || Hq != 16 || hparams.dsv4_compress_ratios[donor] == 0) {
            throw std::runtime_error(format("lastkv: qwen4 adapter needs D=256, Hkv=2, Hq=16 and a QSA donor; got D=%d Hkv=%d Hq=%d",
                    (int) D, (int) H, (int) Hq));
        }
        std::vector<int32_t> consumers;
        for (int32_t il = 0; il < n_layer; ++il) {
            if (hparams.dsv4_compress_ratios[il] > 0 && il != donor) {
                consumers.push_back(il);
            }
        }
        const auto & sh_mv = sf.entries["blend_params.mv_hi"].shape;
        if (sh_mv.size() != 3 || sh_mv[0] != (int64_t) consumers.size() || sh_mv[1] != 512 || sh_mv[2] != 512) {
            throw std::runtime_error("lastkv: unexpected blend_params.mv_hi shape");
        }
        const int64_t n_cons = sh_mv[0];
        struct qtensor {
            const char * key;
            std::vector<int64_t> shape;
        };
        const std::vector<qtensor> tensors = {
            { "blend_params.mk_rope_a_hi", { n_cons, 2, 2, 32 } },
            { "blend_params.mk_rope_b_hi", { n_cons, 2, 2, 32 } },
            { "blend_params.mk_nope_hi",   { n_cons, 384, 384 } },
            { "blend_params.mv_hi",        { n_cons, 512, 512 } },
            { "blend_params.dynq_w1",      { n_cons, 16, 192, 128 } },
            { "blend_params.dynq_w3",      { n_cons, 16, 192, 128 } },
            { "blend_params.dynq_w2",      { n_cons, 16, 128, 384 } },
            { "blend_params.dyno_w1",      { n_cons, 16, 512, 128 } },
            { "blend_params.dyno_wq",      { n_cons, 16, 192, 128 } },
            { "blend_params.dyno_w2",      { n_cons, 16, 128, 256 } },
        };
        for (const auto & t : tensors) {
            auto it = sf.entries.find(t.key);
            if (it == sf.entries.end() || it->second.shape != t.shape) {
                throw std::runtime_error(format("lastkv: missing or bad shape for %s", t.key));
            }
        }
        for (int64_t ci = 0; ci < n_cons; ++ci) {
            const int32_t il = consumers[(size_t) ci];
            std::vector<float> ad;
            for (const auto & t : tensors) {
                std::vector<float> v;
                if (!st_read_f32_slice(sf, t.key, ci, v)) {
                    throw std::runtime_error(format("lastkv: failed to read %s at %d", t.key, (int) ci));
                }
                ad.insert(ad.end(), v.begin(), v.end());
            }
            ggml_backend_buffer_type_t buft = model.select_buft(il);
            ggml_context * ctx = ctx_for_buft(buft);
            if (!ctx) {
                throw std::runtime_error("lastkv: failed to create ggml context for qwen4 adapter");
            }
            llama_lastkv_layer lay;
            lay.adapter_mode = 3;
            lay.dyn_rank = 128;
            lay.gated_dyn = 1;
            ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) ad.size());
            lay.adapter = t;
            uploads.emplace_back(t, std::move(ad));
            st->layers[il] = lay;
            st->has_adapters = true;
        }
        for (auto & kv : ctx_map) {
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(kv.second, kv.first);
            if (!buf) {
                throw std::runtime_error("lastkv: failed to allocate qwen4 adapter weight buffer");
            }
            st->bufs.emplace_back(buf);
        }
        for (auto & up : uploads) {
            ggml_backend_tensor_set(up.first, up.second.data(), 0, up.second.size() * sizeof(float));
        }
        return st;
    }

    for (int32_t il = 0; il < n_layer; ++il) {
        if (il == donor) {
            continue;
        }
        const std::string lp = std::to_string(il);
        const std::string mk_key = "adapter." + lp + ".m_k";
        const std::string mv_key = "adapter." + lp + ".m_v";
        const bool has_mk = sf.entries.count(mk_key) != 0;
        const bool has_mv = sf.entries.count(mv_key) != 0;
        if (has_mk != has_mv) {
            throw std::runtime_error(format("lastkv: layer %d has only one of m_k/m_v", il));
        }

        std::vector<float> mk, mv;
        llama_lastkv_layer lay;

        if (has_mk) {
            if (!st_read_f32(sf, mk_key, mk) || !st_read_f32(sf, mv_key, mv)) {
                throw std::runtime_error(format("lastkv: failed to read adapter weights for layer %d", il));
            }
            const auto & emk = sf.entries[mk_key];
            const auto & emv = sf.entries[mv_key];
            if (emk.shape.size() == 3 && emv.shape.size() == 3) {
                if (emk.shape[0] != H || emk.shape[1] != D || emk.shape[2] != D ||
                    emv.shape[0] != H || emv.shape[1] != D || emv.shape[2] != D) {
                    throw std::runtime_error(format("lastkv: per-head adapter shape mismatch at layer %d", il));
                }
                lay.adapter_mode = 1;
            } else if (emk.shape.size() == 2 && emv.shape.size() == 2) {
                if (emk.shape[0] != H * D || emk.shape[1] != H * D ||
                    emv.shape[0] != H * D || emv.shape[1] != H * D) {
                    throw std::runtime_error(format("lastkv: cross-head adapter shape mismatch at layer %d", il));
                }
                lay.adapter_mode = 2;
            } else {
                throw std::runtime_error(format("lastkv: unsupported adapter rank at layer %d", il));
            }
            if (lay.adapter_mode == 2) {
                throw std::runtime_error("lastkv: cross-head dual donor adapter is not supported by the fused op yet");
            }
        }

        const bool has_gated = sf.entries.count("adapter." + lp + ".dynq_w1") != 0;
        const bool has_linear = sf.entries.count("adapter." + lp + ".dyn_q") != 0;
        std::vector<float> dyn_q, dyn_o, dynq_w1, dynq_w3, dynq_w2, dyno_w1, dyno_wq, dyno_w2;
        int64_t dyn_rank = 0;

        if (has_mk && (has_gated || has_linear)) {
            if (has_gated) {
                if (!st_read_f32(sf, "adapter." + lp + ".dynq_w1", dynq_w1) ||
                    !st_read_f32(sf, "adapter." + lp + ".dynq_w3", dynq_w3) ||
                    !st_read_f32(sf, "adapter." + lp + ".dynq_w2", dynq_w2) ||
                    !st_read_f32(sf, "adapter." + lp + ".dyno_w1", dyno_w1) ||
                    !st_read_f32(sf, "adapter." + lp + ".dyno_wq", dyno_wq) ||
                    !st_read_f32(sf, "adapter." + lp + ".dyno_w2", dyno_w2)) {
                    throw std::runtime_error(format("lastkv: failed to read gated dyn adapter at layer %d", il));
                }
                const auto & sh = sf.entries["adapter." + lp + ".dynq_w1"].shape;
                if (sh.size() != 3 || sh[0] != Hq || sh[1] != D) {
                    throw std::runtime_error(format("lastkv: bad gated dyn shape at layer %d", il));
                }
                dyn_rank = sh[2];
                lay.gated_dyn = 1;
            } else {
                if (!st_read_f32(sf, "adapter." + lp + ".dyn_q", dyn_q) ||
                    !st_read_f32(sf, "adapter." + lp + ".dyn_o", dyn_o)) {
                    throw std::runtime_error(format("lastkv: failed to read dyn adapter at layer %d", il));
                }
                const auto & sh = sf.entries["adapter." + lp + ".dyn_q"].shape;
                if (sh.size() != 3 || sh[0] != Hq || sh[1] != D) {
                    throw std::runtime_error(format("lastkv: bad dyn shape at layer %d", il));
                }
                dyn_rank = sh[2];
                lay.gated_dyn = 0;
            }
            lay.dyn_rank = (int32_t) dyn_rank;
        }

        std::vector<float> ad;
        if (lay.adapter_mode == 1) {
            ad.reserve((size_t) (2 * H * D * D + (has_gated ? 6 : has_linear ? 2 : 0) * Hq * D * dyn_rank));
            ad.insert(ad.end(), mk.begin(), mk.end());
            ad.insert(ad.end(), mv.begin(), mv.end());
            if (lay.dyn_rank > 0) {
                if (lay.gated_dyn) {
                    ad.insert(ad.end(), dynq_w1.begin(), dynq_w1.end());
                    ad.insert(ad.end(), dynq_w3.begin(), dynq_w3.end());
                    ad.insert(ad.end(), dynq_w2.begin(), dynq_w2.end());
                    ad.insert(ad.end(), dyno_w1.begin(), dyno_w1.end());
                    ad.insert(ad.end(), dyno_wq.begin(), dyno_wq.end());
                    ad.insert(ad.end(), dyno_w2.begin(), dyno_w2.end());
                } else {
                    ad.insert(ad.end(), dyn_q.begin(), dyn_q.end());
                    ad.insert(ad.end(), dyn_o.begin(), dyn_o.end());
                }
            }
        }

        std::vector<float> ak, av;
        const std::string gak = "gate." + lp + ".alpha_k_logit";
        const std::string gav = "gate." + lp + ".alpha_v_logit";
        const bool has_gates = sf.entries.count(gak) != 0 && sf.entries.count(gav) != 0;
        if (has_gates) {
            std::vector<float> lk, lv;
            if (!st_read_f32(sf, gak, lk) || !st_read_f32(sf, gav, lv) || lk.empty() || lv.empty()) {
                throw std::runtime_error(format("lastkv: failed to read blend gate at layer %d", il));
            }
            ak.resize((size_t) H);
            av.resize((size_t) H);
            for (int64_t h = 0; h < H; ++h) {
                ak[(size_t) h] = sigmoidf_lastkv(lk.size() == 1 ? lk[0] : lk[std::min<size_t>((size_t) h, lk.size() - 1)]);
                av[(size_t) h] = sigmoidf_lastkv(lv.size() == 1 ? lv[0] : lv[std::min<size_t>((size_t) h, lv.size() - 1)]);
            }
        }

        if (ad.empty() && ak.empty()) {
            continue;
        }

        ggml_backend_buffer_type_t buft = model.select_buft(il);
        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            throw std::runtime_error("lastkv: failed to create ggml context for adapter weights");
        }
        if (!ad.empty()) {
            ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) ad.size());
            lay.adapter = t;
            uploads.emplace_back(t, std::move(ad));
        }
        if (!ak.empty()) {
            lay.alpha_k = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) ak.size());
            lay.alpha_v = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) av.size());
            uploads.emplace_back(lay.alpha_k, std::move(ak));
            uploads.emplace_back(lay.alpha_v, std::move(av));
        }
        st->layers[il] = lay;
        st->has_adapters = true;
    }

    for (auto & kv : ctx_map) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(kv.second, kv.first);
        if (!buf) {
            throw std::runtime_error("lastkv: failed to allocate adapter weight buffer");
        }
        st->bufs.emplace_back(buf);
    }
    for (auto & up : uploads) {
        ggml_backend_tensor_set(up.first, up.second.data(), 0, up.second.size() * sizeof(float));
    }

    return st;
}
