// CLIP's byte-pair tokenizer (the one of open_clip's SimpleTokenizer), from the vocabulary and merges stored in the GGUF.
// Ported from Teveration (https://github.com/DmitrofNETDev/Teveration-2), Apache-2.0.
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace tev {

struct ClipBpe {
    void init(const std::vector<std::string> & vocab, const std::vector<std::string> & merges);
    // text -> exactly `context` ids: <start> tokens <end>, zero padded; longer texts are cut and still end with <end>
    std::vector<int32_t> encode(const std::string & text, int context = 77) const;

private:
    std::unordered_map<std::string, int32_t> encoder;
    std::map<std::pair<std::string, std::string>, int> ranks;
    std::string byte_str[256];
    int32_t sot = 0, eot = 0;
    void bpe(const std::string & word, std::vector<int32_t> & out) const;
};

}  // namespace tev
