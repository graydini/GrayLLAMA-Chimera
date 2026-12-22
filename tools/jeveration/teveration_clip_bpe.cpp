// Ported from Teveration (https://github.com/DmitrofNETDev/Teveration-2), Apache-2.0.
#include "teveration_clip_bpe.h"
#include "teveration_util.h"

#include <climits>

namespace tev {

static std::string utf8(int cp) {
    std::string s;
    if (cp < 0x80) s += (char) cp;
    else if (cp < 0x800) { s += (char) (0xC0 | (cp >> 6)); s += (char) (0x80 | (cp & 0x3F)); }
    else { s += (char) (0xE0 | (cp >> 12)); s += (char) (0x80 | ((cp >> 6) & 0x3F)); s += (char) (0x80 | (cp & 0x3F)); }
    return s;
}

void ClipBpe::init(const std::vector<std::string> & vocab, const std::vector<std::string> & merges) {
    for (size_t i = 0; i < vocab.size(); i++) encoder[vocab[i]] = (int32_t) i;
    for (size_t i = 0; i < merges.size(); i++) {
        const size_t sp = merges[i].find(' ');
        ranks[{merges[i].substr(0, sp), merges[i].substr(sp + 1)}] = (int) i;
    }
    // bytes_to_unicode of the original tokenizer: printable bytes map to themselves, the rest to 256, 257, ...
    int n = 0;
    for (int b = 0; b < 256; b++) {
        const bool keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        byte_str[b] = utf8(keep ? b : 256 + n++);
    }
    if (!encoder.count("<start_of_text>") || !encoder.count("<end_of_text>")) fail("CLIP vocabulary lacks its start / end tokens");
    sot = encoder["<start_of_text>"];
    eot = encoder["<end_of_text>"];
}

void ClipBpe::bpe(const std::string & word, std::vector<int32_t> & out) const {
    std::vector<std::string> w;
    for (unsigned char ch : word) w.push_back(byte_str[ch]);
    if (w.empty()) return;
    w.back() += "</w>";
    while (w.size() > 1) {
        int best = INT_MAX;
        size_t at = 0;
        for (size_t i = 0; i + 1 < w.size(); i++) {
            auto it = ranks.find({w[i], w[i + 1]});
            if (it != ranks.end() && it->second < best) { best = it->second; at = i; }
        }
        if (best == INT_MAX) break;
        const std::string a = w[at], b = w[at + 1];
        std::vector<std::string> m;
        for (size_t i = 0; i < w.size();) {                       // merge every occurrence of the pair, left to right
            if (i + 1 < w.size() && w[i] == a && w[i + 1] == b) { m.push_back(a + b); i += 2; }
            else { m.push_back(w[i]); i += 1; }
        }
        w.swap(m);
    }
    for (const std::string & t : w) {
        auto it = encoder.find(t);
        if (it != encoder.end()) out.push_back(it->second);
    }
}

std::vector<int32_t> ClipBpe::encode(const std::string & text, int context) const {
    // clean: collapse white space, lower case (ASCII)
    std::string s;
    bool space = false;
    for (unsigned char ch : text) {
        if (ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == '\f' || ch == '\v') { space = !s.empty(); continue; }
        if (space) { s += ' '; space = false; }
        s += (char) ((ch >= 'A' && ch <= 'Z') ? ch + 32 : ch);
    }
    auto is_letter = [](unsigned char c) { return (c >= 'a' && c <= 'z') || c >= 0x80; };      // bytes of non-ASCII text count as letters
    auto is_digit = [](unsigned char c) { return c >= '0' && c <= '9'; };
    static const char * contractions[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};
    std::vector<int32_t> ids = {sot};
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = (unsigned char) s[i];
        if (c == ' ') { i++; continue; }
        size_t j = i;
        bool matched = false;
        if (c == '\'') {
            for (const char * k : contractions) {
                const size_t n = strlen(k);
                if (s.compare(i, n, k) == 0) { j = i + n; matched = true; break; }
            }
        }
        if (!matched) {
            if (is_letter(c)) { while (j < s.size() && is_letter((unsigned char) s[j])) j++; }
            else if (is_digit(c)) { j = i + 1; }
            else { while (j < s.size() && s[j] != ' ' && !is_letter((unsigned char) s[j]) && !is_digit((unsigned char) s[j])) j++; }
        }
        bpe(s.substr(i, j - i), ids);
        i = j;
    }
    ids.push_back(eot);
    if ((int) ids.size() > context) {
        ids.resize(context);
        ids.back() = eot;
    }
    ids.resize(context, 0);
    return ids;
}

}  // namespace tev
