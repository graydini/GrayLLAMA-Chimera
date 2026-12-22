#include "codec.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

// ---------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------

static std::string to_lower(std::string s) {
    for (auto & ch : s) {
        ch = (char) std::tolower((unsigned char) ch);
    }
    return s;
}

static bool reg_is_cuda(ggml_backend_dev_t dev) {
    if (!dev) {
        return false;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    const char * name = reg ? ggml_backend_reg_name(reg) : nullptr;
    if (!name) {
        return false;
    }
    return to_lower(name).find("cuda") != std::string::npos;
}

static std::string utf8_encode(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back((char) cp);
    } else if (cp < 0x800) {
        s.push_back((char) (0xC0 | (cp >> 6)));
        s.push_back((char) (0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back((char) (0xE0 | (cp >> 12)));
        s.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
        s.push_back((char) (0x80 | (cp & 0x3F)));
    } else {
        s.push_back((char) (0xF0 | (cp >> 18)));
        s.push_back((char) (0x80 | ((cp >> 12) & 0x3F)));
        s.push_back((char) (0x80 | ((cp >> 6) & 0x3F)));
        s.push_back((char) (0x80 | (cp & 0x3F)));
    }
    return s;
}

static std::vector<uint32_t> utf8_decode(const std::string & s) {
    std::vector<uint32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = (unsigned char) s[i];
        uint32_t cp = c;
        size_t n = 0;
        if (c < 0x80) {
            n = 0;
        } else if ((c >> 5) == 0x6) {
            cp = c & 0x1F;
            n = 1;
        } else if ((c >> 4) == 0xE) {
            cp = c & 0x0F;
            n = 2;
        } else if ((c >> 3) == 0x1E) {
            cp = c & 0x07;
            n = 3;
        } else {
            cp = 0xFFFD;
            n = 0;
        }
        if (i + n >= s.size() && n > 0) {
            cp = 0xFFFD;
            n = 0;
        }
        for (size_t k = 1; k <= n; ++k) {
            unsigned char cc = (unsigned char) s[i + k];
            if ((cc >> 6) != 0x2) {
                cp = 0xFFFD;
                break;
            }
            cp = (cp << 6) | (cc & 0x3F);
        }
        out.push_back(cp);
        i += n + 1;
    }
    return out;
}

// ---------------------------------------------------------------------------
// minimal JSON string->int parser for CLIP vocab.json
// ---------------------------------------------------------------------------

static void json_skip_ws(const std::string & s, size_t & i) {
    while (i < s.size() && std::isspace((unsigned char) s[i])) {
        ++i;
    }
}

static bool json_parse_string(const std::string & s, size_t & i, std::string & out) {
    if (i >= s.size() || s[i] != '"') {
        return false;
    }
    ++i;
    out.clear();
    while (i < s.size()) {
        char c = s[i++];
        if (c == '"') {
            return true;
        }
        if (c != '\\') {
            out.push_back(c);
            continue;
        }
        if (i >= s.size()) {
            return false;
        }
        char e = s[i++];
        switch (e) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                if (i + 4 > s.size()) {
                    return false;
                }
                uint32_t cp = 0;
                for (int k = 0; k < 4; ++k) {
                    char h = s[i++];
                    cp <<= 4;
                    if (h >= '0' && h <= '9') cp |= (uint32_t) (h - '0');
                    else if (h >= 'a' && h <= 'f') cp |= (uint32_t) (h - 'a' + 10);
                    else if (h >= 'A' && h <= 'F') cp |= (uint32_t) (h - 'A' + 10);
                    else return false;
                }
                if (cp >= 0xD800 && cp <= 0xDBFF && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                    size_t j = i + 2;
                    uint32_t lo = 0;
                    bool ok = true;
                    for (int k = 0; k < 4; ++k) {
                        char h = s[j++];
                        lo <<= 4;
                        if (h >= '0' && h <= '9') lo |= (uint32_t) (h - '0');
                        else if (h >= 'a' && h <= 'f') lo |= (uint32_t) (h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') lo |= (uint32_t) (h - 'A' + 10);
                        else ok = false;
                    }
                    if (ok && lo >= 0xDC00 && lo <= 0xDFFF) {
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                        i = j;
                    }
                }
                out += utf8_encode(cp);
                break;
            }
            default:
                return false;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// CLIP SimpleTokenizer (open_clip / OpenAI CLIP)
// ---------------------------------------------------------------------------

static bool is_space_cp(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v' ||
           cp == 0x00A0 || cp == 0x2000 || (cp >= 0x2001 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x3000;
}

static bool is_letter_cp(uint32_t cp) {
    if (cp < 0x80) {
        return (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z');
    }
    if (is_space_cp(cp)) {
        return false;
    }
    // rough Unicode category: treat most non-ASCII as letters, except punctuation blocks
    if ((cp >= 0x2000 && cp <= 0x206F) || (cp >= 0x3000 && cp <= 0x303F) ||
        (cp >= 0xFF00 && cp <= 0xFF0F) || (cp >= 0xFF1A && cp <= 0xFF20)) {
        return false;
    }
    return true;
}

static bool is_digit_cp(uint32_t cp) {
    return cp >= '0' && cp <= '9';
}

struct jev_clip_tokenizer {
    std::unordered_map<std::string, int> vocab;
    std::unordered_map<std::string, int> bpe_ranks;
    std::string byte_to_str[256];

    void init_bytes() {
        std::vector<int> bs, cs;
        for (int b = 33; b <= 126; ++b) bs.push_back(b);
        for (int b = 161; b <= 172; ++b) bs.push_back(b);
        for (int b = 174; b <= 255; ++b) bs.push_back(b);
        cs = bs;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                bs.push_back(b);
                cs.push_back(256 + n);
                ++n;
            }
        }
        for (size_t i = 0; i < bs.size(); ++i) {
            byte_to_str[bs[i]] = utf8_encode((uint32_t) cs[i]);
        }
    }

    bool load(const std::string & dir, std::string & err) {
        init_bytes();
        {
            std::ifstream f(dir + "/vocab.json", std::ios::binary);
            if (!f) {
                err = "cannot open " + dir + "/vocab.json";
                return false;
            }
            std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            size_t i = 0;
            json_skip_ws(s, i);
            if (i >= s.size() || s[i] != '{') {
                err = "bad vocab.json";
                return false;
            }
            ++i;
            while (true) {
                json_skip_ws(s, i);
                if (i < s.size() && s[i] == '}') {
                    break;
                }
                std::string key;
                if (!json_parse_string(s, i, key)) {
                    err = "bad vocab.json key";
                    return false;
                }
                json_skip_ws(s, i);
                if (i >= s.size() || s[i] != ':') {
                    err = "bad vocab.json colon";
                    return false;
                }
                ++i;
                json_skip_ws(s, i);
                int id = 0;
                bool neg = false;
                if (i < s.size() && s[i] == '-') {
                    neg = true;
                    ++i;
                }
                while (i < s.size() && std::isdigit((unsigned char) s[i])) {
                    id = id * 10 + (s[i] - '0');
                    ++i;
                }
                if (neg) id = -id;
                vocab[key] = id;
                json_skip_ws(s, i);
                if (i < s.size() && s[i] == ',') {
                    ++i;
                }
            }
        }
        {
            std::ifstream f(dir + "/merges.txt", std::ios::binary);
            if (!f) {
                err = "cannot open " + dir + "/merges.txt";
                return false;
            }
            std::string line;
            int rank = 0;
            while (std::getline(f, line)) {
                if (!line.empty() && line.back() == '\r') {
                    line.pop_back();
                }
                if (line.empty() || line[0] == '#') {
                    continue;
                }
                size_t sp = line.find(' ');
                if (sp == std::string::npos) {
                    continue;
                }
                std::string a = line.substr(0, sp);
                std::string b = line.substr(sp + 1);
                bpe_ranks[a + '\x01' + b] = rank++;
            }
        }
        return true;
    }

    std::string bpe(const std::string & token) const {
        // token is already the byte_encoder-mapped string of symbols (each symbol is one UTF-8 char)
        // Python works on unicode chars; bytes_to_unicode maps each byte to one codepoint.
        std::vector<uint32_t> cps = utf8_decode(token);
        std::vector<std::string> word;
        word.reserve(cps.size());
        for (size_t i = 0; i < cps.size(); ++i) {
            std::string sym = utf8_encode(cps[i]);
            if (i + 1 == cps.size()) {
                sym += "</w>";
            }
            word.push_back(sym);
        }
        if (word.empty()) {
            return token + "</w>";
        }
        if (word.size() == 1) {
            return word[0];
        }
        auto pair_rank = [&](const std::string & a, const std::string & b) -> int {
            auto it = bpe_ranks.find(a + '\x01' + b);
            return it == bpe_ranks.end() ? 0x3fffffff : it->second;
        };
        while (word.size() > 1) {
            int best = 0x3fffffff;
            size_t bi = word.size();
            for (size_t i = 0; i + 1 < word.size(); ++i) {
                int r = pair_rank(word[i], word[i + 1]);
                if (r < best) {
                    best = r;
                    bi = i;
                }
            }
            if (bi == word.size()) {
                break;
            }
            const std::string first = word[bi];
            const std::string second = word[bi + 1];
            std::vector<std::string> nw;
            nw.reserve(word.size());
            size_t i = 0;
            while (i < word.size()) {
                if (i + 1 < word.size() && word[i] == first && word[i + 1] == second) {
                    nw.push_back(first + second);
                    i += 2;
                } else {
                    nw.push_back(word[i]);
                    i += 1;
                }
            }
            word.swap(nw);
        }
        std::string out;
        for (size_t i = 0; i < word.size(); ++i) {
            if (i) out.push_back(' ');
            out += word[i];
        }
        return out;
    }

    static std::vector<uint32_t> clean(const std::string & text) {
        // basic html unescape (the common entities), whitespace clean, lower
        std::string s = text;
        auto replace_all = [&](const std::string & a, const std::string & b) {
            size_t p = 0;
            while ((p = s.find(a, p)) != std::string::npos) {
                s.replace(p, a.size(), b);
                p += b.size();
            }
        };
        replace_all("&amp;", "&");
        replace_all("&lt;", "<");
        replace_all("&gt;", ">");
        replace_all("&quot;", "\"");
        replace_all("&#39;", "'");
        replace_all("&#x27;", "'");
        std::vector<uint32_t> cps = utf8_decode(s);
        std::vector<uint32_t> out;
        bool pending_space = false;
        for (uint32_t cp : cps) {
            if (is_space_cp(cp)) {
                pending_space = !out.empty();
                continue;
            }
            if (pending_space) {
                out.push_back(' ');
                pending_space = false;
            }
            if (cp >= 'A' && cp <= 'Z') {
                cp = cp - 'A' + 'a';
            }
            out.push_back(cp);
        }
        return out;
    }

    bool encode(const std::string & text, std::vector<int> & ids, std::string & err) const {
        std::vector<uint32_t> cps = clean(text);
        auto push_piece = [&](const std::vector<uint32_t> & piece) -> bool {
            std::string raw;
            for (uint32_t cp : piece) {
                raw += utf8_encode(cp);
            }
            std::string mapped;
            for (unsigned char b : raw) {
                mapped += byte_to_str[b];
            }
            std::string merged = bpe(mapped);
            std::istringstream iss(merged);
            std::string tok;
            while (iss >> tok) {
                auto it = vocab.find(tok);
                if (it == vocab.end()) {
                    err = "CLIP token not in vocab: " + tok;
                    return false;
                }
                ids.push_back(it->second);
            }
            return true;
        };
        size_t i = 0;
        while (i < cps.size()) {
            uint32_t cp = cps[i];
            if (cp == '\'') {
                // contractions: 's 't 're 've 'm 'll 'd
                static const char * suffixes[] = {"s", "t", "re", "ve", "m", "ll", "d"};
                bool matched = false;
                for (const char * suf : suffixes) {
                    size_t n = std::strlen(suf);
                    if (i + 1 + n <= cps.size()) {
                        bool ok = true;
                        for (size_t k = 0; k < n; ++k) {
                            uint32_t c = cps[i + 1 + k];
                            if (c >= 'A' && c <= 'Z') c = c - 'A' + 'a';
                            if (c != (uint32_t) suf[k]) {
                                ok = false;
                                break;
                            }
                        }
                        if (ok) {
                            std::vector<uint32_t> piece(cps.begin() + i, cps.begin() + i + 1 + n);
                            if (!push_piece(piece)) return false;
                            i += 1 + n;
                            matched = true;
                            break;
                        }
                    }
                }
                if (matched) {
                    continue;
                }
            }
            if (is_letter_cp(cp)) {
                size_t j = i;
                while (j < cps.size() && is_letter_cp(cps[j])) {
                    ++j;
                }
                std::vector<uint32_t> piece(cps.begin() + i, cps.begin() + j);
                if (!push_piece(piece)) return false;
                i = j;
            } else if (is_digit_cp(cp)) {
                std::vector<uint32_t> piece(1, cp);
                if (!push_piece(piece)) return false;
                ++i;
            } else if (!is_space_cp(cp)) {
                size_t j = i;
                while (j < cps.size() && !is_space_cp(cps[j]) && !is_letter_cp(cps[j]) && !is_digit_cp(cps[j]) && cps[j] != '\'') {
                    ++j;
                }
                if (j == i) {
                    ++j;
                }
                std::vector<uint32_t> piece(cps.begin() + i, cps.begin() + j);
                if (!push_piece(piece)) return false;
                i = j;
            } else {
                ++i;
            }
        }
        return true;
    }

    bool tokenize77(const std::string & text, std::vector<int32_t> & out, std::string & err) const {
        std::vector<int> body;
        if (!encode(text, body, err)) {
            return false;
        }
        out.clear();
        out.push_back(49406);
        for (int id : body) {
            out.push_back(id);
        }
        out.push_back(49407);
        if (out.size() > 77) {
            out.resize(77);
            out[76] = 49407;
        }
        while (out.size() < 77) {
            out.push_back(0);
        }
        return true;
    }
};

// ---------------------------------------------------------------------------
// codec state
// ---------------------------------------------------------------------------

struct jev_codec {
    ggml_backend_t backend = nullptr;

    gguf_context * gguf = nullptr;
    ggml_context * wctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;
    std::unordered_map<std::string, ggml_tensor *> w;

    jev_clip_tokenizer tok;

    int image_size = 512;
    int grid = 32;
    int patch = 16;
    int width = 1024;
    int layers = 24;
    int heads = 16;
    int text_ctx = 77;
    int text_dim = 768;
    int clip_layers = 12;
    int clip_width = 768;
    int clip_heads = 12;
    int clip_vocab = 49408;
    int codebook_size = 8192;
    int token_size = 64;

    // small weights kept on host (read from the backend after load)
    std::vector<float> conv_out_w;  // [3][3][3][3] = torch (out,in,kh,kw)
    std::vector<float> conv_out_b;  // [3]
    std::vector<float> cond_task;   // [5][1024]
    std::vector<float> cond_w[4];   // conv_in weights, torch (out,in,kh,kw)
    std::vector<float> cond_b[4];
};

static ggml_tensor * need_w(jev_codec * c, const std::string & name) {
    auto it = c->w.find(name);
    if (it == c->w.end()) {
        return nullptr;
    }
    return it->second;
}

static std::string fmt_name(const char * fmt, int i) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), fmt, i);
    return std::string(buf);
}

static bool load_gguf_weights(jev_codec * c, const std::string & path, std::string & err) {
    ggml_context * wctx = nullptr;
    gguf_init_params gp = {
        /*no_alloc*/ true,
        /*ctx*/ &wctx,
    };
    gguf_context * gctx = gguf_init_from_file(path.c_str(), gp);
    if (!gctx || !wctx) {
        if (gctx) gguf_free(gctx);
        if (wctx) ggml_free(wctx);
        err = "cannot load GGUF " + path;
        return false;
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(wctx, c->backend);
    if (!buf) {
        gguf_free(gctx);
        ggml_free(wctx);
        err = "cannot allocate weight buffer for " + path;
        return false;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    FILE * f = std::fopen(path.c_str(), "rb");
    if (!f) {
        ggml_backend_buffer_free(buf);
        gguf_free(gctx);
        ggml_free(wctx);
        err = "cannot open " + path;
        return false;
    }
    bool ok = true;
    const int n = gguf_get_n_tensors(gctx);
    for (int i = 0; i < n; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        ggml_tensor * t = ggml_get_tensor(wctx, name);
        if (!t) {
            err = std::string("missing tensor in context: ") + name;
            ok = false;
            break;
        }
        const size_t off = gguf_get_data_offset(gctx) + gguf_get_tensor_offset(gctx, i);
        const size_t nbytes = ggml_nbytes(t);
#ifdef _WIN32
        if (_fseeki64(f, (__int64) off, SEEK_SET) != 0) {
#else
        if (fseeko(f, (off_t) off, SEEK_SET) != 0) {
#endif
            ok = false;
            break;
        }
        if (ggml_backend_buffer_is_host(buf)) {
            if (std::fread(t->data, 1, nbytes, f) != nbytes) {
                ok = false;
                break;
            }
        } else {
            std::vector<uint8_t> tmp(nbytes);
            if (std::fread(tmp.data(), 1, nbytes, f) != nbytes) {
                ok = false;
                break;
            }
            ggml_backend_tensor_set(t, tmp.data(), 0, nbytes);
        }
    }
    std::fclose(f);
    if (!ok) {
        ggml_backend_buffer_free(buf);
        gguf_free(gctx);
        ggml_free(wctx);
        err = "failed reading tensor data from " + path;
        return false;
    }

    c->gguf = gctx;
    c->wctx = wctx;
    c->wbuf = buf;
    c->w.clear();
    for (ggml_tensor * t = ggml_get_first_tensor(wctx); t; t = ggml_get_next_tensor(wctx, t)) {
        c->w[t->name] = t;
    }
    return true;
}

static bool read_u32(gguf_context * g, const char * key, int & val) {
    int id = gguf_find_key(g, key);
    if (id < 0) {
        return false;
    }
    if (gguf_get_kv_type(g, id) == GGUF_TYPE_UINT32) {
        val = (int) gguf_get_val_u32(g, id);
        return true;
    }
    if (gguf_get_kv_type(g, id) == GGUF_TYPE_INT32) {
        val = (int) gguf_get_val_i32(g, id);
        return true;
    }
    return false;
}

static bool fetch_f32_host(jev_codec * c, const std::string & name, std::vector<float> & out, std::string & err) {
    ggml_tensor * t = need_w(c, name);
    if (!t) {
        err = "missing tensor " + name;
        return false;
    }
    const size_t n = (size_t) ggml_nelements(t);
    out.resize(n);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, n * sizeof(float));
        return true;
    }
    if (t->type == GGML_TYPE_Q8_0) {
        std::vector<uint8_t> raw(ggml_nbytes(t));
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
        const size_t nblocks = n / 32;
        for (size_t b = 0; b < nblocks; ++b) {
            const uint8_t * blk = raw.data() + b * 34;
            uint16_t hbits;
            std::memcpy(&hbits, blk, 2);
            const float d = ggml_fp16_to_fp32(*(const ggml_fp16_t *) &hbits);
            const int8_t * qs = (const int8_t *) (blk + 2);
            for (int j = 0; j < 32; ++j) {
                out[b * 32 + j] = d * (float) qs[j];
            }
        }
        return true;
    }
    err = "tensor " + name + " has unsupported type for host copy";
    return false;
}

// ---------------------------------------------------------------------------
// ggml graph helpers
// ---------------------------------------------------------------------------

struct jev_graph {
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_gallocr_t allocr = nullptr;
    ggml_backend_t backend = nullptr;
};

static bool graph_begin(jev_graph & g, ggml_backend_t backend) {
    ggml_init_params p = {
        /*mem_size*/ 64u * 1024u * 1024u,
        /*mem_buffer*/ nullptr,
        /*no_alloc*/ true,
    };
    g.ctx = ggml_init(p);
    if (!g.ctx) {
        return false;
    }
    g.gf = ggml_new_graph_custom(g.ctx, 65536, false);
    if (!g.gf) {
        ggml_free(g.ctx);
        g.ctx = nullptr;
        return false;
    }
    g.backend = backend;
    g.allocr = nullptr;
    return true;
}

static bool graph_alloc(jev_graph & g) {
    g.allocr = ggml_gallocr_new(ggml_backend_get_default_buffer_type(g.backend));
    if (!g.allocr) {
        return false;
    }
    return ggml_gallocr_alloc_graph(g.allocr, g.gf);
}

static bool graph_run(jev_graph & g) {
    return ggml_backend_graph_compute(g.backend, g.gf) == GGML_STATUS_SUCCESS;
}

static void graph_end(jev_graph & g) {
    if (g.allocr) {
        ggml_gallocr_free(g.allocr);
        g.allocr = nullptr;
    }
    if (g.ctx) {
        ggml_free(g.ctx);
        g.ctx = nullptr;
    }
}

static void add_build(jev_graph & g, ggml_tensor * out) {
    ggml_build_forward_expand(g.gf, out);
}

static ggml_tensor * g_linear(ggml_context * ctx, ggml_tensor * x, ggml_tensor * W, ggml_tensor * b) {
    ggml_tensor * y = ggml_mul_mat(ctx, W, x);
    if (b) {
        y = ggml_add(ctx, y, b);
    }
    return y;
}

static ggml_tensor * g_ln(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * b, float eps) {
    ggml_tensor * y = ggml_norm(ctx, x, eps);
    if (w) y = ggml_mul(ctx, y, w);
    if (b) y = ggml_add(ctx, y, b);
    return y;
}

// pre-LN multi-head attention: residual + attn(hnorm)
static ggml_tensor * g_attn(ggml_context * ctx, ggml_tensor * residual, ggml_tensor * hnorm,
                           ggml_tensor * in_w, ggml_tensor * in_b,
                           ggml_tensor * out_w, ggml_tensor * out_b,
                           int n_head, int dim, ggml_tensor * mask) {
    const int64_t N = hnorm->ne[1];
    const int64_t hd = dim / n_head;
    ggml_tensor * qkv = g_linear(ctx, hnorm, in_w, in_b);  // [3*dim, N]
    // qkv is contiguous [3*dim, N]
    ggml_tensor * q = ggml_cont(ctx, ggml_view_2d(ctx, qkv, dim, N, qkv->nb[1], 0));
    ggml_tensor * k = ggml_cont(ctx, ggml_view_2d(ctx, qkv, dim, N, qkv->nb[1], (size_t) dim * sizeof(float)));
    ggml_tensor * v = ggml_cont(ctx, ggml_view_2d(ctx, qkv, dim, N, qkv->nb[1], (size_t) 2 * dim * sizeof(float)));

    const float scale = 1.0f / std::sqrt((float) hd);
    ggml_tensor * acc = nullptr;
    for (int h = 0; h < n_head; ++h) {
        ggml_tensor * qh = ggml_cont(ctx, ggml_view_2d(ctx, q, hd, N, q->nb[1], (size_t) h * hd * sizeof(float)));
        ggml_tensor * kh = ggml_cont(ctx, ggml_view_2d(ctx, k, hd, N, k->nb[1], (size_t) h * hd * sizeof(float)));
        ggml_tensor * vh = ggml_cont(ctx, ggml_view_2d(ctx, v, hd, N, v->nb[1], (size_t) h * hd * sizeof(float)));
        ggml_tensor * scores = ggml_mul_mat(ctx, kh, qh);  // [N, N]
        ggml_tensor * probs = ggml_soft_max_ext(ctx, scores, mask, scale, 0.0f);
        ggml_tensor * vt = ggml_cont(ctx, ggml_transpose(ctx, vh));  // [N, hd]
        ggml_tensor * out_h = ggml_mul_mat(ctx, vt, probs);          // [hd, N]
        if (!acc) {
            acc = out_h;
        } else {
            acc = ggml_concat(ctx, acc, out_h, 0);
        }
    }
    ggml_tensor * proj = g_linear(ctx, acc, out_w, out_b);
    return ggml_add(ctx, residual, proj);
}

// ---------------------------------------------------------------------------
// public API
// ---------------------------------------------------------------------------

jev_codec * jev_codec_load(const jev_codec_params & p, std::string & err) {
    jev_codec * c = new jev_codec();

    // backend selection
    ggml_backend_dev_t dev = nullptr;
    if (p.n_gpu_layers > 0) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            auto t = ggml_backend_dev_type(d);
            if ((t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) && reg_is_cuda(d)) {
                dev = d;
                break;
            }
        }
        if (!dev) {
            ggml_backend_load_all();
            for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                ggml_backend_dev_t d = ggml_backend_dev_get(i);
                auto t = ggml_backend_dev_type(d);
                if ((t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) && reg_is_cuda(d)) {
                    dev = d;
                    break;
                }
            }
        }
    }
    if (!dev) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    }
    if (!dev) {
        err = "no ggml backend device available";
        delete c;
        return nullptr;
    }
    c->backend = ggml_backend_dev_init(dev, nullptr);
    if (!c->backend) {
        err = "cannot init ggml backend";
        delete c;
        return nullptr;
    }

    if (!load_gguf_weights(c, p.codec_gguf, err)) {
        jev_codec_free(c);
        return nullptr;
    }

    read_u32(c->gguf, "jeveration_codec.image_size", c->image_size);
    read_u32(c->gguf, "jeveration_codec.grid_size", c->grid);
    read_u32(c->gguf, "jeveration_codec.patch_size", c->patch);
    read_u32(c->gguf, "jeveration_codec.width", c->width);
    read_u32(c->gguf, "jeveration_codec.layers", c->layers);
    read_u32(c->gguf, "jeveration_codec.heads", c->heads);
    read_u32(c->gguf, "jeveration_codec.text_context", c->text_ctx);
    read_u32(c->gguf, "jeveration_codec.text_dim", c->text_dim);
    read_u32(c->gguf, "jeveration_codec.clip_layers", c->clip_layers);
    read_u32(c->gguf, "jeveration_codec.clip_width", c->clip_width);
    read_u32(c->gguf, "jeveration_codec.clip_heads", c->clip_heads);
    read_u32(c->gguf, "jeveration_codec.clip_vocab", c->clip_vocab);
    read_u32(c->gguf, "jeveration_codec.codebook_size", c->codebook_size);
    read_u32(c->gguf, "jeveration_codec.token_size", c->token_size);

    if (!c->tok.load(p.clip_dir, err)) {
        jev_codec_free(c);
        return nullptr;
    }

    for (const char * name : {"codec.codebook", "clip.token_embedding.weight", "clip.positional_embedding",
                              "clip.ln_final.weight", "clip.ln_final.bias", "dec.decoder_embed.weight",
                              "dec.decoder_embed.bias", "dec.class_embedding", "dec.positional_embedding",
                              "dec.mask_token", "dec.latent_token_positional_embedding",
                              "dec.text_guidance_positional_embedding", "dec.ln_pre.weight", "dec.ln_pre.bias",
                              "dec.ln_post.weight", "dec.ln_post.bias", "dec.text_guidance_proj.weight",
                              "dec.text_guidance_proj.bias", "dec.ffn.0.weight", "dec.ffn.0.bias",
                              "dec.conv_out.weight", "dec.conv_out.bias"}) {
        if (!need_w(c, name)) {
            err = std::string("missing tensor ") + name;
            jev_codec_free(c);
            return nullptr;
        }
    }
    for (int i = 0; i < c->clip_layers; ++i) {
        for (const char * suffix : {"ln_1.weight", "ln_1.bias", "attn.in_proj_weight", "attn.in_proj_bias",
                                    "attn.out_proj.weight", "attn.out_proj.bias", "ln_2.weight", "ln_2.bias",
                                    "mlp.c_fc.weight", "mlp.c_fc.bias", "mlp.c_proj.weight", "mlp.c_proj.bias"}) {
            std::string n = "clip.resblocks." + std::to_string(i) + "." + suffix;
            if (!need_w(c, n)) {
                err = "missing tensor " + n;
                jev_codec_free(c);
                return nullptr;
            }
        }
    }
    for (int i = 0; i < c->layers; ++i) {
        for (const char * suffix : {"ln_1.weight", "ln_1.bias", "attn.in_proj_weight", "attn.in_proj_bias",
                                    "attn.out_proj.weight", "attn.out_proj.bias", "ln_2.weight", "ln_2.bias",
                                    "mlp.c_fc.weight", "mlp.c_fc.bias", "mlp.c_proj.weight", "mlp.c_proj.bias"}) {
            std::string n = "dec.transformer." + std::to_string(i) + "." + suffix;
            if (!need_w(c, n)) {
                err = "missing tensor " + n;
                jev_codec_free(c);
                return nullptr;
            }
        }
    }

    if (!fetch_f32_host(c, "dec.conv_out.weight", c->conv_out_w, err) ||
        !fetch_f32_host(c, "dec.conv_out.bias", c->conv_out_b, err)) {
        jev_codec_free(c);
        return nullptr;
    }

    // optional source-decoder host weights (conv_in, cond_task)
    if (need_w(c, "sdec.conv_out.weight") && need_w(c, "sdec.cond_task.weight")) {
        bool all_ok = true;
        const int conv_ids[4] = {0, 2, 4, 6};
        for (int i = 0; i < 4; ++i) {
            std::string wn = "sdec.cond_in." + std::to_string(conv_ids[i]) + ".weight";
            std::string bn = "sdec.cond_in." + std::to_string(conv_ids[i]) + ".bias";
            if (!need_w(c, wn) || !need_w(c, bn)) {
                all_ok = false;
                break;
            }
            if (!fetch_f32_host(c, wn, c->cond_w[i], err) || !fetch_f32_host(c, bn, c->cond_b[i], err)) {
                all_ok = false;
                break;
            }
        }
        if (all_ok && need_w(c, "sdec.cond_task.weight")) {
            if (!fetch_f32_host(c, "sdec.cond_task.weight", c->cond_task, err)) {
                all_ok = false;
            }
        }
        (void) all_ok;
    }

    return c;
}

void jev_codec_free(jev_codec * c) {
    if (!c) {
        return;
    }
    if (c->wbuf) {
        ggml_backend_buffer_free(c->wbuf);
    }
    if (c->gguf) {
        gguf_free(c->gguf);
    }
    if (c->wctx) {
        ggml_free(c->wctx);
    }
    if (c->backend) {
        ggml_backend_free(c->backend);
    }
    delete c;
}

// CLIP text tower: text tokens -> [768, 77] ggml layout (ne0=768, ne1=77)
static bool build_clip_text_graph(jev_codec * c, jev_graph & g, ggml_tensor * ids_in, ggml_tensor * mask_in, ggml_tensor * out) {
    ggml_context * ctx = g.ctx;
    ggml_tensor * tok = need_w(c, "clip.token_embedding.weight");
    ggml_tensor * pos = need_w(c, "clip.positional_embedding");
    ggml_tensor * x = ggml_add(ctx, ggml_get_rows(ctx, tok, ids_in), pos);  // [768, 77]
    for (int i = 0; i < c->clip_layers; ++i) {
        const std::string p = "clip.resblocks." + std::to_string(i) + ".";
        ggml_tensor * ln1w = need_w(c, p + "ln_1.weight");
        ggml_tensor * ln1b = need_w(c, p + "ln_1.bias");
        ggml_tensor * inw = need_w(c, p + "attn.in_proj_weight");
        ggml_tensor * inb = need_w(c, p + "attn.in_proj_bias");
        ggml_tensor * outw = need_w(c, p + "attn.out_proj.weight");
        ggml_tensor * outb = need_w(c, p + "attn.out_proj.bias");
        ggml_tensor * h = g_ln(ctx, x, ln1w, ln1b, 1e-5f);
        x = g_attn(ctx, x, h, inw, inb, outw, outb, c->clip_heads, c->clip_width, mask_in);
        ggml_tensor * ln2w = need_w(c, p + "ln_2.weight");
        ggml_tensor * ln2b = need_w(c, p + "ln_2.bias");
        ggml_tensor * fc_w = need_w(c, p + "mlp.c_fc.weight");
        ggml_tensor * fc_b = need_w(c, p + "mlp.c_fc.bias");
        ggml_tensor * cp_w = need_w(c, p + "mlp.c_proj.weight");
        ggml_tensor * cp_b = need_w(c, p + "mlp.c_proj.bias");
        ggml_tensor * h2 = g_ln(ctx, x, ln2w, ln2b, 1e-5f);
        h2 = g_linear(ctx, h2, fc_w, fc_b);
        h2 = ggml_gelu_quick(ctx, h2);
        h2 = g_linear(ctx, h2, cp_w, cp_b);
        x = ggml_add(ctx, x, h2);
    }
    ggml_tensor * y = g_ln(ctx, x, need_w(c, "clip.ln_final.weight"), need_w(c, "clip.ln_final.bias"), 1e-5f);
    // make sure y aliases out: use ggml_cpy? Instead ggml_view/cpy to output tensor
    ggml_tensor * cp = ggml_cpy(ctx, y, out);
    add_build(g, cp);
    return true;
}

static bool run_clip_text(jev_codec * c, const int32_t * ids77, float * out_768x77, std::string & err) {
    jev_graph g;
    if (!graph_begin(g, c->backend)) {
        err = "graph init failed";
        return false;
    }
    ggml_context * ctx = g.ctx;
    ggml_tensor * ids_in = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 77);
    ggml_set_input(ids_in);
    ggml_tensor * mask_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 77, 77);
    ggml_set_input(mask_in);
    ggml_tensor * out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c->clip_width, 77);
    ggml_set_output(out);
    build_clip_text_graph(c, g, ids_in, mask_in, out);
    if (!graph_alloc(g)) {
        err = "clip graph alloc failed";
        graph_end(g);
        return false;
    }
    ggml_backend_tensor_set(ids_in, ids77, 0, 77 * sizeof(int32_t));
    std::vector<float> mask(77 * 77);
    for (int q = 0; q < 77; ++q) {
        for (int k = 0; k < 77; ++k) {
            mask[k + q * 77] = (k <= q) ? 0.0f : -INFINITY;
        }
    }
    ggml_backend_tensor_set(mask_in, mask.data(), 0, mask.size() * sizeof(float));
    if (!graph_run(g)) {
        err = "clip graph compute failed";
        graph_end(g);
        return false;
    }
    ggml_backend_tensor_get(out, out_768x77, 0, 77 * c->clip_width * sizeof(float));
    graph_end(g);
    return true;
}

bool jev_codec_text_guidance(jev_codec * c, const char * text, float * out_77x768, std::string & err) {
    if (!c) {
        err = "null codec";
        return false;
    }
    std::vector<int32_t> ids;
    if (!c->tok.tokenize77(text ? text : "", ids, err)) {
        return false;
    }
    std::vector<float> buf((size_t) 77 * 768);
    if (!run_clip_text(c, ids.data(), buf.data(), err)) {
        return false;
    }
    std::memcpy(out_77x768, buf.data(), buf.size() * sizeof(float));
    return true;
}

// ---------------------------------------------------------------------------
// TA-TiTok decoder
// ---------------------------------------------------------------------------

static bool run_decoder(jev_codec * c, const std::string & prefix, const int32_t * codes,
                        const float * tg77x768, int task, const uint8_t * src_rgb,
                        const float * ce_input, uint8_t * out_rgb, std::string & err) {
    const int W = c->width;
    const int grid = c->grid;
    const int g2 = grid * grid;
    const int G = c->grid;
    const int patch = c->patch;
    const int seq_len = 1 + g2 + 128 + c->text_ctx;  // 1230

    jev_graph g;
    if (!graph_begin(g, c->backend)) {
        err = "graph init failed";
        return false;
    }
    ggml_context * ctx = g.ctx;

    ggml_tensor * codes_in = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 128);
    ggml_set_input(codes_in);
    ggml_tensor * tg_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c->text_dim, c->text_ctx);
    ggml_set_input(tg_in);

    ggml_tensor * ce_in = nullptr;
    if (!prefix.empty() && prefix == "sdec") {
        ce_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, W, g2);
        ggml_set_input(ce_in);
    }

    ggml_tensor * codebook = need_w(c, "codec.codebook");
    ggml_tensor * code_rows = ggml_get_rows(ctx, codebook, codes_in);  // [64, 128]
    ggml_tensor * x_lat = g_linear(ctx, code_rows, need_w(c, prefix + ".decoder_embed.weight"),
                                   need_w(c, prefix + ".decoder_embed.bias"));  // [W, 128]
    ggml_tensor * lat_pos = need_w(c, prefix + ".latent_token_positional_embedding");
    x_lat = ggml_add(ctx, x_lat, lat_pos);

    ggml_tensor * pos = need_w(c, prefix + ".positional_embedding");  // [W, g2+1]
    ggml_tensor * grid_pos = ggml_view_2d(ctx, pos, W, g2, pos->nb[1], pos->nb[1]);  // columns 1..g2
    ggml_tensor * mask_tok = need_w(c, prefix + ".mask_token");
    ggml_tensor * masks = ggml_add(ctx, ggml_repeat(ctx, mask_tok, grid_pos), grid_pos);  // [W, g2]

    ggml_tensor * cls_pos = ggml_cont(ctx, ggml_view_2d(ctx, pos, W, 1, pos->nb[1], 0));  // [W,1]
    ggml_tensor * cls = ggml_add(ctx, cls_pos, need_w(c, prefix + ".class_embedding"));   // [W,1]

    ggml_tensor * seq = ggml_concat(ctx, cls, masks, 1);        // [W, 1+g2]
    seq = ggml_concat(ctx, seq, x_lat, 1);                      // [W, 1+g2+128]

    ggml_tensor * tg = g_linear(ctx, tg_in, need_w(c, prefix + ".text_guidance_proj.weight"),
                                need_w(c, prefix + ".text_guidance_proj.bias"));  // [W, 77]
    tg = ggml_add(ctx, tg, need_w(c, prefix + ".text_guidance_positional_embedding"));
    seq = ggml_concat(ctx, seq, tg, 1);                         // [W, 1230]

    ggml_tensor * x = g_ln(ctx, seq, need_w(c, prefix + ".ln_pre.weight"), need_w(c, prefix + ".ln_pre.bias"), 1e-5f);

    const bool is_source = (prefix == "sdec") && ce_in != nullptr;
    int gate_idx = 0;
    for (int i = 0; i < c->layers; ++i) {
        const std::string p = prefix + ".transformer." + std::to_string(i) + ".";
        ggml_tensor * x_in = x;  // block input (pre-LN)
        ggml_tensor * h = g_ln(ctx, x, need_w(c, p + "ln_1.weight"), need_w(c, p + "ln_1.bias"), 1e-5f);
        x = g_attn(ctx, x, h, need_w(c, p + "attn.in_proj_weight"), need_w(c, p + "attn.in_proj_bias"),
                   need_w(c, p + "attn.out_proj.weight"), need_w(c, p + "attn.out_proj.bias"),
                   c->heads, W, nullptr);
        ggml_tensor * h2 = g_ln(ctx, x, need_w(c, p + "ln_2.weight"), need_w(c, p + "ln_2.bias"), 1e-5f);
        h2 = g_linear(ctx, h2, need_w(c, p + "mlp.c_fc.weight"), need_w(c, p + "mlp.c_fc.bias"));
        h2 = ggml_gelu(ctx, h2);
        h2 = g_linear(ctx, h2, need_w(c, p + "mlp.c_proj.weight"), need_w(c, p + "mlp.c_proj.bias"));
        x = ggml_add(ctx, x, h2);

        if (is_source && ((i + 1) % 4) == 0) {
            const std::string gp = prefix + ".cond_gates." + std::to_string(gate_idx) + ".";
            gate_idx++;
            ggml_tensor * gxw = need_w(c, gp + "gx.weight");
            ggml_tensor * gxb = need_w(c, gp + "gx.bias");
            ggml_tensor * gcw = need_w(c, gp + "gc.weight");
            ggml_tensor * gcb = need_w(c, gp + "gc.bias");
            ggml_tensor * pw = need_w(c, gp + "proj.weight");
            ggml_tensor * pb = need_w(c, gp + "proj.bias");
            ggml_tensor * xp = ggml_view_2d(ctx, x_in, W, g2, x_in->nb[1], x_in->nb[1]);  // patch columns
            ggml_tensor * xp_out = ggml_view_2d(ctx, x, W, g2, x->nb[1], x->nb[1]);
            ggml_tensor * sx = ggml_sigmoid(ctx, g_linear(ctx, xp, gxw, gxb));  // [1, g2]
            ggml_tensor * sc = ggml_sigmoid(ctx, g_linear(ctx, ce_in, gcw, gcb));  // [1, g2]
            ggml_tensor * pc = g_linear(ctx, ce_in, pw, pb);  // [W, g2]
            ggml_tensor * xp_keep = ggml_sub(ctx, xp_out, ggml_mul(ctx, xp_out, ggml_repeat(ctx, sx, xp_out)));  // xp * (1 - sx)
            ggml_tensor * hq = ggml_add(ctx, xp_keep, ggml_mul(ctx, pc, ggml_repeat(ctx, sc, pc)));
            // replace columns 1..g2
            ggml_tensor * c0 = ggml_cont(ctx, ggml_view_2d(ctx, x, W, 1, x->nb[1], 0));
            ggml_tensor * tail = ggml_cont(ctx, ggml_view_2d(ctx, x, W, seq_len - 1 - g2, x->nb[1], (size_t) (1 + g2) * x->nb[1]));
            x = ggml_concat(ctx, ggml_concat(ctx, c0, hq, 1), tail, 1);
        }
    }

    ggml_tensor * xp_final = ggml_cont(ctx, ggml_view_2d(ctx, x, W, g2, x->nb[1], x->nb[1]));
    xp_final = g_ln(ctx, xp_final, need_w(c, prefix + ".ln_post.weight"), need_w(c, prefix + ".ln_post.bias"), 1e-5f);
    ggml_tensor * pix = g_linear(ctx, xp_final, need_w(c, prefix + ".ffn.0.weight"), need_w(c, prefix + ".ffn.0.bias"));  // [768, 1024]
    ggml_tensor * out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * patch * patch, g2);
    ggml_set_output(out);
    ggml_tensor * cpy = ggml_cpy(ctx, pix, out);
    add_build(g, cpy);

    if (!graph_alloc(g)) {
        err = "decoder graph alloc failed";
        graph_end(g);
        return false;
    }

    ggml_backend_tensor_set(codes_in, codes, 0, 128 * sizeof(int32_t));
    ggml_backend_tensor_set(tg_in, tg77x768, 0, (size_t) c->text_ctx * c->text_dim * sizeof(float));
    if (is_source) {
        ggml_backend_tensor_set(ce_in, ce_input, 0, (size_t) W * g2 * sizeof(float));
    }
    if (!graph_run(g)) {
        err = "decoder graph compute failed";
        graph_end(g);
        return false;
    }

    std::vector<float> pix_host((size_t) (3 * patch * patch) * g2);
    ggml_backend_tensor_get(out, pix_host.data(), 0, pix_host.size() * sizeof(float));
    graph_end(g);

    // assemble [3, 512, 512] pre-conv image
    const int H = G * patch;
    std::vector<float> pre((size_t) 3 * H * H, 0.0f);
    const int tok_dim = 3 * patch * patch;
    for (int ty = 0; ty < G; ++ty) {
        for (int tx = 0; tx < G; ++tx) {
            const float * vec = &pix_host[(size_t) (ty * G + tx) * tok_dim];
            for (int p1 = 0; p1 < patch; ++p1) {
                const int y = ty * patch + p1;
                for (int p2 = 0; p2 < patch; ++p2) {
                    const int xx = tx * patch + p2;
                    const int vidx = (p1 * patch + p2) * 3;
                    for (int ch = 0; ch < 3; ++ch) {
                        pre[((size_t) ch * H + y) * H + xx] = vec[vidx + ch];
                    }
                }
            }
        }
    }

    // host-side 3x3 conv_out, padding 1 (weights torch layout [out][in][kh][kw])
    const float * cw = c->conv_out_w.data();
    const float * cb = c->conv_out_b.data();
    for (int y = 0; y < H; ++y) {
        for (int xx = 0; xx < H; ++xx) {
            float acc[3] = {cb[0], cb[1], cb[2]};
            for (int o = 0; o < 3; ++o) {
                for (int in = 0; in < 3; ++in) {
                    for (int ky = 0; ky < 3; ++ky) {
                        int yy = y + ky - 1;
                        if (yy < 0 || yy >= H) continue;
                        for (int kx = 0; kx < 3; ++kx) {
                            int x2 = xx + kx - 1;
                            if (x2 < 0 || x2 >= H) continue;
                            const float wv = cw[(((o * 3 + in) * 3 + ky) * 3 + kx)];
                            acc[o] += wv * pre[((size_t) in * H + yy) * H + x2];
                        }
                    }
                }
            }
            for (int o = 0; o < 3; ++o) {
                float v = acc[o];
                if (v < 0.0f) v = 0.0f;
                if (v > 1.0f) v = 1.0f;
                float q = std::nearbyintf(v * 255.0f);
                if (q < 0.0f) q = 0.0f;
                if (q > 255.0f) q = 255.0f;
                out_rgb[((size_t) y * H + xx) * 3 + o] = (uint8_t) q;
            }
        }
    }
    return true;
}

bool jev_codec_decode(jev_codec * c, const int32_t * codes, const char * text, uint8_t * out_rgb, std::string & err) {
    if (!c) {
        err = "null codec";
        return false;
    }
    std::vector<float> tg((size_t) 77 * 768);
    if (!jev_codec_text_guidance(c, text ? text : "", tg.data(), err)) {
        return false;
    }
    return run_decoder(c, "dec", codes, tg.data(), 0, nullptr, nullptr, out_rgb, err);
}

// ---------------------------------------------------------------------------
// source decoder helpers: conv net on CPU for cond_in
// ---------------------------------------------------------------------------

static void conv3x3_s2_p1(const float * in, int in_c, int H, const float * w, int out_c, const float * b, float * out) {
    const int OH = (H + 1) / 2;  // floor((H + 2*1 - 3)/2) + 1 = floor((H-1)/2)+1
    for (int o = 0; o < out_c; ++o) {
        for (int y = 0; y < OH; ++y) {
            for (int x = 0; x < OH; ++x) {
                float s = b[o];
                for (int i = 0; i < in_c; ++i) {
                    for (int ky = 0; ky < 3; ++ky) {
                        int yy = y * 2 + ky - 1;
                        if (yy < 0 || yy >= H) continue;
                        for (int kx = 0; kx < 3; ++kx) {
                            int xx = x * 2 + kx - 1;
                            if (xx < 0 || xx >= H) continue;
                            const float wv = w[(((o * in_c + i) * 3 + ky) * 3 + kx)];
                            s += wv * in[((size_t) i * H + yy) * H + xx];
                        }
                    }
                }
                out[((size_t) o * OH + y) * OH + x] = 0.5f * s * (1.0f + std::erff(s * 0.70710678118654752f));
            }
        }
    }
}

static void conv2x2_s2(const float * in, int in_c, int H, const float * w, int out_c, const float * b, float * out) {
    const int OH = H / 2;
    for (int o = 0; o < out_c; ++o) {
        for (int y = 0; y < OH; ++y) {
            for (int x = 0; x < OH; ++x) {
                float s = b[o];
                for (int i = 0; i < in_c; ++i) {
                    for (int ky = 0; ky < 2; ++ky) {
                        for (int kx = 0; kx < 2; ++kx) {
                            const float wv = w[(((o * in_c + i) * 2 + ky) * 2 + kx)];
                            s += wv * in[((size_t) i * H + (y * 2 + ky)) * H + (x * 2 + kx)];
                        }
                    }
                }
                out[((size_t) o * OH + y) * OH + x] = s;
            }
        }
    }
}

// compute the source condition grid ce [W, g2] (ggml layout: channel fastest, then token)
static bool compute_source_cond(const jev_codec * c, const uint8_t * src_rgb, int task, std::vector<float> & ce_out) {
    if (c->cond_w[0].empty() || c->cond_task.empty()) {
        return false;
    }
    const int S = c->image_size;  // 512
    std::vector<float> x((size_t) 3 * S * S);
    for (int i = 0; i < S * S; ++i) {
        for (int ch = 0; ch < 3; ++ch) {
            x[((size_t) ch * S + i / S) * S + (i % S)] = src_rgb[(size_t) i * 3 + ch] / 255.0f;
        }
    }
    // layer 0: 3 -> 64, stride 2 pad 1
    {
        std::vector<float> y((size_t) 64 * 256 * 256);
        conv3x3_s2_p1(x.data(), 3, 512, c->cond_w[0].data(), 64, c->cond_b[0].data(), y.data());
        x.swap(y);
    }
    // layer 1: 64 -> 128
    {
        std::vector<float> y((size_t) 128 * 128 * 128);
        conv3x3_s2_p1(x.data(), 64, 256, c->cond_w[1].data(), 128, c->cond_b[1].data(), y.data());
        x.swap(y);
    }
    // layer 2: 128 -> 256
    {
        std::vector<float> y((size_t) 256 * 64 * 64);
        conv3x3_s2_p1(x.data(), 128, 128, c->cond_w[2].data(), 256, c->cond_b[2].data(), y.data());
        x.swap(y);
    }
    // layer 3: 256 -> 1024, kernel 2 stride 2 pad 0
    {
        std::vector<float> y((size_t) 1024 * 32 * 32);
        conv2x2_s2(x.data(), 256, 64, c->cond_w[3].data(), 1024, c->cond_b[3].data(), y.data());
        x.swap(y);
    }
    const int g2 = c->grid * c->grid;
    const int W = c->width;
    const int t_use = (task < 0 || task > 4) ? 0 : task;
    ce_out.assign((size_t) W * g2, 0.0f);
    for (int t = 0; t < g2; ++t) {
        for (int ch = 0; ch < W; ++ch) {
            ce_out[(size_t) t * W + ch] = x[(size_t) ch * g2 + t] + c->cond_task[(size_t) t_use * W + ch];
        }
    }
    return true;
}

bool jev_codec_decode_source(jev_codec * c, const int32_t * codes, const char * text, int task,
                             const uint8_t * src_rgb, uint8_t * out_rgb, std::string & err) {
    if (!c) {
        err = "null codec";
        return false;
    }
    if (!c->conv_out_w.empty() && need_w(c, "sdec.conv_out.weight")) {
        // source decoder uses its own conv_out and ffn weights
    }
    // use sdec conv_out weights (host copy)
    std::vector<float> save_w = c->conv_out_w;
    std::vector<float> save_b = c->conv_out_b;
    if (!fetch_f32_host(c, "sdec.conv_out.weight", c->conv_out_w, err) ||
        !fetch_f32_host(c, "sdec.conv_out.bias", c->conv_out_b, err)) {
        c->conv_out_w = save_w;
        c->conv_out_b = save_b;
        return false;
    }
    std::vector<float> tg((size_t) 77 * 768);
    bool ok = jev_codec_text_guidance(c, text ? text : "", tg.data(), err);
    std::vector<float> ce;
    if (ok) {
        if (!compute_source_cond(c, src_rgb, task, ce)) {
            err = "source decoder cond_in weights missing or failed";
            ok = false;
        }
    }
    if (ok) {
        ok = run_decoder(c, "sdec", codes, tg.data(), task, src_rgb, ce.data(), out_rgb, err);
    }
    c->conv_out_w = save_w;
    c->conv_out_b = save_b;
    return ok;
}
