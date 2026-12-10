#include "server-voxcpm.h"

#include "common.h"
#include "log.h"
#include "server-http.h"
#include "server-models.h"
#include "server-context.h"

#include "voxcpm/audio_io.h"
#include "voxcpm/backend.h"
#include "voxcpm/server_common.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using njson = nlohmann::json;

// the voice engine has its own log prefix so it is distinguishable from llm traffic
#define VOX_DBG(fmt, ...) LOG_DBG("vox  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define VOX_INF(fmt, ...) LOG_INF("vox  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define VOX_WRN(fmt, ...) LOG_WRN("vox  %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define VOX_ERR(fmt, ...) LOG_ERR("vox  %12.*s: " fmt, 12, __func__, __VA_ARGS__)

namespace {

std::string json_str(const njson & body, const std::string & key, const std::string & def = "") {
    const auto it = body.find(key);
    return it != body.end() && it->is_string() ? it->get<std::string>() : def;
}

double json_num(const njson & body, const std::string & key, double def) {
    const auto it = body.find(key);
    if (it == body.end() || !it->is_number()) {
        return def;
    }
    return it->get<double>();
}

server_http_res_ptr make_error(int status, const std::string & type, const std::string & message) {
    auto res = std::make_unique<server_http_res>();
    res->status = status;
    res->data = njson{{"error", {{"message", message}, {"type", type}}}}.dump();
    return res;
}

// a voice id is a filesystem-safe handle: [A-Za-z0-9._-]
std::string sanitize_id(const std::string & name) {
    std::string out;
    out.reserve(name.size());
    for (unsigned char c : name) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.') {
            out.push_back((char) c);
        } else if (c == ' ' || c == '\'') {
            out.push_back('_');
        } else if (c >= 0x80) {
            out.push_back('_');
        }
    }
    while (!out.empty() && out.back() == '_') {
        out.pop_back();
    }
    return out;
}

// ---------------------------------------------------------------------------
// External tools. Clips are cut and normalised with ffmpeg, catalog references
// are transcoded with it, and YouTube audio is pulled with yt-dlp. All of them
// run as subprocesses so the engine itself carries no media or download code.
// ---------------------------------------------------------------------------

int run_command(const std::string & command) {
#ifdef _WIN32
    // one outer quote pair keeps cmd.exe from stripping the quotes around paths
    return std::system(("cmd /c \"" + command + "\"").c_str());
#else
    return std::system(command.c_str());
#endif
}

const char * null_device() {
#ifdef _WIN32
    return "NUL";
#else
    return "/dev/null";
#endif
}

fs::path temp_path(const std::string & stem, const std::string & ext) {
    static std::atomic<uint64_t> counter{0};
    std::error_code ec;
    fs::path dir = fs::temp_directory_path(ec);
    if (ec) {
        dir = fs::current_path(ec);
    }
    std::ostringstream name;
    name << stem << '-' << (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count()
         << '-' << counter.fetch_add(1) << ext;
    return dir / name.str();
}

std::string read_text_file(const fs::path & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return "";
    }
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

// ffmpeg, ffprobe and yt-dlp are installed side by side: whoever points the
// engine at one of them should not have to name the others.
std::string sibling_tool(const std::string & tool, const std::string & name) {
    if (tool.empty()) {
        return name;
    }
    std::error_code ec;
    const fs::path p(tool);
    const fs::path dir = p.parent_path();
    if (!dir.empty() && fs::is_directory(dir, ec)) {
#ifdef _WIN32
        const fs::path cand = dir / (name + ".exe");
#else
        const fs::path cand = dir / name;
#endif
        if (fs::exists(cand, ec)) {
            return cand.string();
        }
    }
    return name;
}

double probe_duration(const std::string & ffmpeg, const fs::path & path) {
    const std::string ffprobe = sibling_tool(ffmpeg, "ffprobe");
    const fs::path out = temp_path("vox-probe", ".txt");
    std::ostringstream cmd;
    cmd << '"' << ffprobe << "\" -v error -show_entries format=duration"
        << " -of default=noprint_wrappers=1:nokey=1 \"" << path.string() << "\""
        << " > \"" << out.string() << "\" 2>" << null_device();
    run_command(cmd.str());
    const std::string text = read_text_file(out);
    std::error_code ec;
    fs::remove(out, ec);
    try {
        return std::stod(text);
    } catch (const std::exception &) {
        return 0.0;
    }
}

// A reference clip outside this range either cannot characterise a voice or is
// long enough to exhaust the card when the audio VAE encodes it.
constexpr double kMinClipSeconds = 3.0;
constexpr double kMaxClipSeconds = 60.0;

// Cut [start, end) out of a recording and normalise it to the 16 kHz mono wav a
// reference is encoded from. A range longer than a minute is capped rather than
// rejected, so dropping a whole file usually still yields a usable voice.
bool transcode_clip(const std::string & ffmpeg, const fs::path & in, const fs::path & out,
                    double start, double end, double * clip_seconds, std::string * error) {
    const double src_len = probe_duration(ffmpeg, in);
    if (src_len <= 0.0) {
        *error = "could not read the audio length (ffprobe must sit beside ffmpeg)";
        return false;
    }
    const double s = std::max(0.0, start);
    const double wanted_end = end > 0.0 ? std::min(end, src_len) : src_len;
    if (wanted_end <= s) {
        *error = "end time must be after start time";
        return false;
    }
    if (wanted_end - s < kMinClipSeconds) {
        *error = "that range is shorter than 3 s; a reference needs at least 3 s of speech";
        return false;
    }
    const double dur = std::min(wanted_end - s, kMaxClipSeconds);

    std::ostringstream cmd;
    cmd << '"' << ffmpeg << "\" -y";
    if (s > 0.0) {
        cmd << " -ss " << std::fixed << std::setprecision(3) << s;
    }
    cmd << " -t " << std::fixed << std::setprecision(3) << dur
        << " -i \"" << in.string() << "\" -vn"
        << " -af \"dynaudnorm=f=200:g=5:p=0.9,alimiter=limit=0.95\""
        << " -ac 1 -ar 16000 -c:a pcm_s16le \"" << out.string() << "\""
        << " > " << null_device() << " 2>" << null_device();
    const int rc = run_command(cmd.str());

    std::error_code ec;
    if (rc != 0 || !fs::exists(out, ec) || fs::file_size(out, ec) < 1024) {
        fs::remove(out, ec);
        *error = "ffmpeg could not prepare that clip";
        return false;
    }
    *clip_seconds = dur;
    return true;
}

std::string resolve_ytdlp(const std::string & configured, const std::string & ffmpeg) {
    std::vector<std::string> candidates;
    if (!configured.empty()) {
        candidates.push_back(configured);
    }
    if (const char * env = std::getenv("VOXCPM_YTDLP"); env != nullptr && *env != '\0') {
        candidates.push_back(env);
    }
    const std::string sibling = sibling_tool(ffmpeg, "yt-dlp");
    if (sibling != "yt-dlp") {
        candidates.push_back(sibling);
    }
    candidates.push_back("yt-dlp");
    for (const auto & cand : candidates) {
        VOX_INF("[voxcpm] probing yt-dlp candidate '%s'\n", cand.c_str());
        const fs::path out = temp_path("vox-ytdlp", ".txt");
        std::ostringstream cmd;
        // stdin from NUL: the engine's own stdin is the router's command pipe,
        // and a downloader must never wait on it
        cmd << '"' << cand << "\" --version > \"" << out.string() << "\" 2>" << null_device()
            << " <" << null_device();
        const int rc = run_command(cmd.str());
        std::error_code ec;
        fs::remove(out, ec);
        VOX_INF("[voxcpm] yt-dlp candidate '%s' rc=%d\n", cand.c_str(), rc);
        if (rc == 0) {
            return cand;
        }
    }
    return "";
}

bool looks_like_url(const std::string & url) {
    if (url.size() < 12) {
        return false;
    }
    if (url.compare(0, 8, "https://") != 0 && url.compare(0, 7, "http://") != 0) {
        return false;
    }
    return url.find_first_of("\"\r\n") == std::string::npos;
}

njson yt_probe(const std::string & ytdlp, const std::string & url) {
    VOX_INF("[voxcpm] yt-dlp: reading metadata for %s\n", url.c_str());
    const fs::path out = temp_path("vox-yt", ".json");
    std::ostringstream cmd;
    cmd << '"' << ytdlp << "\" --no-playlist --no-warnings --ignore-config --dump-single-json"
        << " --skip-download --socket-timeout 15 --retries 1 \"" << url << "\" > \"" << out.string()
        << "\" 2>" << null_device() << " <" << null_device();
    const int rc = run_command(cmd.str());
    const std::string text = read_text_file(out);
    std::error_code ec;
    fs::remove(out, ec);
    VOX_INF("[voxcpm] yt-dlp metadata rc=%d (%zu bytes)\n", rc, text.size());
    if (rc != 0) {
        throw std::runtime_error("yt-dlp could not read that URL (private, age-locked or unavailable)");
    }
    // take the last JSON object: yt-dlp may print warnings before it
    std::string payload;
    std::stringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) {
        if (!line.empty() && line.front() == '{') {
            payload = line;
        }
    }
    if (payload.empty()) {
        throw std::runtime_error("yt-dlp returned no metadata for that URL");
    }
    const njson meta = njson::parse(payload);
    njson out_json = njson{{"title", json_str(meta, "title")},
                           {"uploader", json_str(meta, "uploader", json_str(meta, "channel"))},
                           {"duration", json_num(meta, "duration", 0.0)},
                           {"id", json_str(meta, "id")},
                           {"url", json_str(meta, "webpage_url", url)}};
    return out_json;
}

bool yt_download(const std::string & ytdlp, const std::string & url, const fs::path & dir,
                 fs::path * produced, std::string * error) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    const fs::path log = dir / "yt-dlp.log";
    std::ostringstream cmd;
    cmd << '"' << ytdlp << "\" --no-playlist --no-warnings --no-progress --ignore-config"
        << " --socket-timeout 30 --retries 3"
        << " -f bestaudio/best -o \"" << (dir / "audio.%(ext)s").string() << "\" \"" << url << "\""
        << " > " << null_device() << " 2>\"" << log.string() << "\" <" << null_device();
    if (run_command(cmd.str()) != 0) {
        std::string tail = read_text_file(log);
        if (tail.size() > 400) {
            tail = tail.substr(tail.size() - 400);
        }
        *error = "yt-dlp could not download that audio: " + tail;
        return false;
    }
    uintmax_t best_size = 0;
    for (const auto & entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) {
            continue;
        }
        const fs::path p = entry.path();
        const std::string ext = p.extension().string();
        if (ext == ".part" || ext == ".ytdl" || ext == ".log") {
            continue;
        }
        const uintmax_t size = entry.file_size(ec);
        if (size > best_size) {
            best_size = size;
            *produced = p;
        }
    }
    if (produced->empty()) {
        *error = "yt-dlp produced no audio file";
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Long text is spoken in short parts. The model's coherent window is roughly
// 15-20 s (a longer pass repeats words and drifts off the text) and one frame of
// decode is ~0.16 s of audio, so a long take is split on sentence boundaries and
// each part is generated as a continuation of the part before it. This is the
// splitter the audio pipeline used, ported verbatim: whole sentences are packed
// up to the target, and the hard ceiling is only ever reached by a single
// pathological sentence, which is broken at clause punctuation then words.
// ---------------------------------------------------------------------------

const std::set<std::string> & text_abbreviations() {
    static const std::set<std::string> words = {
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt",
        "vs", "etc", "ie", "eg", "al", "inc", "ltd", "co", "corp",
        "dept", "est", "fig", "no", "vol", "pp", "ca", "approx",
    };
    return words;
}

std::string trim_copy(const std::string & s) {
    size_t begin = 0;
    size_t end = s.size();
    while (begin < end && std::isspace((unsigned char) s[begin])) {
        ++begin;
    }
    while (end > begin && std::isspace((unsigned char) s[end - 1])) {
        --end;
    }
    return s.substr(begin, end - begin);
}

// true when s[i] terminates a sentence; width is the byte length of the mark
bool sentence_stop(const std::string & s, size_t i, size_t * width) {
    const unsigned char c = (unsigned char) s[i];
    if (c == '.' || c == '!' || c == '?') {
        *width = 1;
        return true;
    }
    // U+2026 HORIZONTAL ELLIPSIS
    if (c == 0xE2 && i + 2 < s.size() && (unsigned char) s[i + 1] == 0x80 &&
            (unsigned char) s[i + 2] == 0xA6) {
        *width = 3;
        return true;
    }
    return false;
}

// "Mr." ends in a period without ending the sentence; without this the splitter
// hands the model a one-word fragment like "Mr."
bool ends_with_abbreviation(const std::string & sentence) {
    std::string body = trim_copy(sentence);
    while (!body.empty() && (body.back() == '"' || body.back() == '\'' || body.back() == ')' || body.back() == ']')) {
        body.pop_back();
    }
    if (!body.empty() && (body.back() == '.' || body.back() == '!' || body.back() == '?')) {
        body.pop_back();
    } else if (body.size() >= 3 && (unsigned char) body[body.size() - 3] == 0xE2) {
        body.erase(body.size() - 3);
    }
    const size_t space = body.find_last_of(" \t\n");
    const std::string word = trim_copy(space == std::string::npos ? body : body.substr(space + 1));
    if (word.empty()) {
        return false;
    }
    if (word.size() == 1 && std::isalpha((unsigned char) word[0])) {
        return true; // an initial, as in "J. R. R. Tolkien"
    }
    std::string lower = word;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return (char) std::tolower(c); });
    return text_abbreviations().count(lower) != 0;
}

std::vector<std::string> split_sentences(const std::string & text) {
    std::vector<std::string> out;
    if (text.empty()) {
        return out;
    }

    // paragraphs first: a blank line is a real break, never a sentence run-on
    std::vector<std::string> paragraphs;
    {
        std::string cur;
        std::stringstream lines(text);
        std::string line;
        while (std::getline(lines, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            bool blank = true;
            for (char c : line) {
                if (!std::isspace((unsigned char) c)) {
                    blank = false;
                    break;
                }
            }
            if (blank) {
                if (!cur.empty()) {
                    paragraphs.push_back(cur);
                    cur.clear();
                }
                continue;
            }
            if (!cur.empty()) {
                cur.push_back(' ');
            }
            cur += trim_copy(line);
        }
        if (!cur.empty()) {
            paragraphs.push_back(cur);
        }
    }

    for (const auto & para : paragraphs) {
        std::string flat;
        flat.reserve(para.size());
        bool space = false;
        for (char c : para) {
            if (std::isspace((unsigned char) c)) {
                space = true;
                continue;
            }
            if (space && !flat.empty()) {
                flat.push_back(' ');
            }
            space = false;
            flat.push_back(c);
        }

        size_t start = 0;
        size_t i = 0;
        while (i < flat.size()) {
            size_t width = 0;
            if (!sentence_stop(flat, i, &width)) {
                ++i;
                continue;
            }
            size_t j = i + width;
            while (j < flat.size() && (flat[j] == '"' || flat[j] == '\'' || flat[j] == ')' || flat[j] == ']')) {
                ++j;
            }
            const bool at_break = j >= flat.size() || flat[j] == ' ';
            if (at_break) {
                const std::string candidate = trim_copy(flat.substr(start, j - start));
                if (!candidate.empty() && !ends_with_abbreviation(candidate)) {
                    out.push_back(candidate);
                    while (j < flat.size() && flat[j] == ' ') {
                        ++j;
                    }
                    start = j;
                    i = j;
                    continue;
                }
            }
            i = j;
        }
        if (start < flat.size()) {
            const std::string tail = trim_copy(flat.substr(start));
            if (!tail.empty()) {
                out.push_back(tail);
            }
        }
    }
    return out;
}

std::vector<std::string> wrap_words(const std::string & text, size_t max_chars) {
    std::vector<std::string> lines;
    std::istringstream words(text);
    std::string word;
    std::string cur;
    while (words >> word) {
        const std::string candidate = cur.empty() ? word : cur + " " + word;
        if (candidate.size() <= max_chars) {
            cur = candidate;
            continue;
        }
        if (!cur.empty()) {
            lines.push_back(cur);
            cur.clear();
        }
        std::string rest = word;
        while (rest.size() > max_chars) {
            lines.push_back(rest.substr(0, max_chars));
            rest = rest.substr(max_chars);
        }
        cur = rest;
    }
    if (!cur.empty()) {
        lines.push_back(cur);
    }
    return lines;
}

std::vector<std::string> hard_split(const std::string & sentence, size_t max_chars) {
    if (sentence.size() <= max_chars) {
        return { sentence };
    }
    std::vector<std::string> clauses;
    size_t start = 0;
    for (size_t i = 0; i < sentence.size(); ++i) {
        const char c = sentence[i];
        if (c != ';' && c != ':' && c != ',' && c != '-') {
            continue;
        }
        size_t j = i + 1;
        while (j < sentence.size() && sentence[j] == ' ') {
            ++j;
        }
        clauses.push_back(trim_copy(sentence.substr(start, j - start)));
        start = j;
        i = j;
    }
    if (start < sentence.size()) {
        clauses.push_back(trim_copy(sentence.substr(start)));
    }

    std::vector<std::string> pieces;
    for (const auto & clause : clauses) {
        if (clause.empty()) {
            continue;
        }
        if (clause.size() <= max_chars) {
            pieces.push_back(clause);
        } else {
            const std::vector<std::string> wrapped = wrap_words(clause, max_chars);
            pieces.insert(pieces.end(), wrapped.begin(), wrapped.end());
        }
    }
    return pieces;
}

std::vector<std::string> chunk_text(const std::string & text, size_t target_chars, size_t max_chars) {
    constexpr size_t kMinChunkChars = 40;
    std::vector<std::string> chunks;
    const std::string body = trim_copy(text);
    if (body.empty()) {
        return chunks;
    }
    if (target_chars == 0) {
        target_chars = 240;
    }
    if (max_chars < target_chars) {
        max_chars = target_chars;
    }

    std::vector<std::string> atoms;
    for (const auto & sentence : split_sentences(body)) {
        if (sentence.size() > max_chars) {
            const std::vector<std::string> pieces = hard_split(sentence, max_chars);
            atoms.insert(atoms.end(), pieces.begin(), pieces.end());
        } else {
            atoms.push_back(sentence);
        }
    }

    std::string cur;
    for (const auto & atom : atoms) {
        const std::string candidate = cur.empty() ? atom : cur + " " + atom;
        if (cur.empty() || candidate.size() <= target_chars) {
            cur = candidate;
            continue;
        }
        chunks.push_back(cur);
        cur = atom;
    }
    if (!cur.empty()) {
        chunks.push_back(cur);
    }

    // a very short trailing part sounds clipped on its own; fold it back
    if (chunks.size() >= 2 && chunks.back().size() < kMinChunkChars) {
        const std::string tail = chunks.back();
        const std::string merged = chunks[chunks.size() - 2] + " " + tail;
        if (merged.size() <= max_chars) {
            chunks.pop_back();
            chunks.back() = merged;
        }
    }
    return chunks;
}

struct catalog_voice {
    std::string id;      // sanitized handle, also the feature-store id
    std::string name;    // display name from the map
    std::string vox_id;  // VoxCeleb2 speaker directory, e.g. id00012
    std::string gender;
    std::string set;
};

class voxcpm_engine {
public:
    explicit voxcpm_engine(const common_params & params)
        : model_path(params.voxcpm_model)
        , catalog_dir(params.voxcpm_catalog_dir)
        , csv_path(params.voxcpm_catalog_csv)
        , cache_dir(params.voxcpm_cache_dir)
        , ffmpeg(params.voxcpm_ffmpeg)
        , voices_dir(params.voxcpm_voices_dir)
        , timesteps(params.voxcpm_timesteps)
        , threads(params.voxcpm_threads)
        , chunk_target_chars(std::max(1, params.voxcpm_chunk_target_chars))
        , chunk_max_chars(std::max(params.voxcpm_chunk_target_chars, params.voxcpm_chunk_max_chars))
        , max_decode_steps(std::max(0, params.voxcpm_max_decode_steps))
        , backend(params.voxcpm_cpu ? voxcpm::BackendType::CPU : voxcpm::BackendType::CUDA) {
        if (cache_dir.empty()) {
            cache_dir = (fs::path(voices_dir) / "_celebvox2_cache").string();
        }
    }

    void load_catalog() {
        std::lock_guard<std::mutex> lock(catalog_mutex);
        if (catalog_loaded) {
            return;
        }
        catalog_loaded = true;

        if (csv_path.empty()) {
            csv_path = (fs::path(catalog_dir) / "voxceleb2_to_names.csv").string();
        }
        std::ifstream in(csv_path);
        if (!in) {
            VOX_WRN("[voxcpm] voice map not found: %s (only the registered voices are listed)\n", csv_path.c_str());
            return;
        }

        std::string line;
        std::getline(in, line); // header
        size_t skipped_missing = 0;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            // VoxCeleb2_ID,VGGFace2_ID,Name,Gender,Set
            std::vector<std::string> cols;
            std::stringstream ss(line);
            std::string col;
            while (std::getline(ss, col, ',')) {
                cols.push_back(col);
            }
            if (cols.size() < 4 || cols[0].empty() || cols[2].empty()) {
                continue;
            }
            const std::string & vox_id = cols[0];
            if (!catalog_dir.empty()) {
                std::error_code ec;
                if (!fs::is_directory(fs::path(catalog_dir) / "aac" / vox_id, ec)) {
                    ++skipped_missing;
                    continue; // the map lists more speakers than are downloaded
                }
            }
            catalog_voice v;
            v.name   = cols[2];
            v.id     = sanitize_id(cols[2]);
            v.vox_id = vox_id;
            v.gender = cols[3];
            v.set    = cols.size() > 4 ? cols[4] : "";
            if (v.id.empty()) {
                continue;
            }
            catalog.emplace(v.id, std::move(v));
        }
        VOX_INF("[voxcpm] voice catalog: %zu mapped speakers with audio (%zu map rows without audio skipped)\n",
                catalog.size(), skipped_missing);
    }

    njson list_voices(const std::string & query, size_t limit) {
        std::lock_guard<std::mutex> lock(catalog_mutex);

        std::string needle = query;
        std::transform(needle.begin(), needle.end(), needle.begin(), [](unsigned char c) { return (char) std::tolower(c); });

        auto matches = [&](const std::string & name) {
            if (needle.empty()) {
                return true;
            }
            std::string lower = name;
            std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return (char) std::tolower(c); });
            return lower.find(needle) != std::string::npos;
        };

        njson data = njson::array();
        std::map<std::string, bool> seen;

        // registered voices first: what was added through POST /v1/voices (the
        // store this process owns) and then the shared library it was pointed
        // at. A registered voice is exactly what VoiceStore writes: a manifest
        // plus its prompt features. Anything else cannot be spoken.
        auto add_registered = [&](const std::string & dir, bool editable) {
            if (dir.empty()) {
                return;
            }
            std::error_code ec;
            fs::directory_iterator it(dir, ec);
            if (ec) {
                return;
            }
            std::vector<std::string> ids;
            for (const auto & entry : it) {
                if (!entry.is_directory(ec)) {
                    continue;
                }
                const fs::path voice_dir = entry.path();
                if (!fs::exists(voice_dir / "manifest.json", ec) || !fs::exists(voice_dir / "prompt_feat.bin", ec)) {
                    continue;
                }
                ids.push_back(voice_dir.filename().string());
            }
            std::sort(ids.begin(), ids.end());
            for (const auto & id : ids) {
                if (seen.count(id) != 0 || !matches(id)) {
                    continue;
                }
                seen[id] = true;
                njson voice = {{"id", id}, {"name", id}, {"source", "library"}, {"url", "/v1/voices/" + id}};
                // only a voice added through this engine keeps its clip, so only
                // that one can be deleted here; a cached reference to a shared or
                // catalog voice is not the voice itself
                if (editable && fs::exists(fs::path(dir) / id / "prompt.wav", ec)) {
                    voice["editable"] = true;
                }
                data.push_back(voice);
            }
        };
        add_registered(own_voices_dir(), true);
        add_registered(voices_dir, false);

        std::vector<const catalog_voice *> catalog_sorted;
        catalog_sorted.reserve(catalog.size());
        for (const auto & [id, v] : catalog) {
            if (seen.count(id) == 0 && matches(v.name)) {
                catalog_sorted.push_back(&v);
            }
        }
        std::sort(catalog_sorted.begin(), catalog_sorted.end(),
                  [](const catalog_voice * a, const catalog_voice * b) { return a->name < b->name; });

        for (const auto * v : catalog_sorted) {
            if (limit > 0 && data.size() >= limit) {
                break;
            }
            data.push_back({{"id", v->id}, {"name", v->name}, {"gender", v->gender},
                            {"source", "celebvox2"}, {"url", "/v1/voices/" + v->id}});
        }

        return njson{{"object", "list"}, {"data", data}, {"count", data.size()}, {"catalog_size", catalog.size()}};
    }

    void ensure_loaded() {
        std::lock_guard<std::mutex> lock(load_mutex);
        if (core) {
            return;
        }
        VOX_INF("[voxcpm] loading %s on %s (%d threads)\n", model_path.c_str(),
                backend == voxcpm::BackendType::CUDA ? "CUDA" : "CPU", threads);
        auto created = std::make_unique<voxcpm::VoxCPMServiceCore>(model_path, backend, threads);
        created->load();
        core = std::move(created);

        // the registered store may belong to another account (the console task runs
        // as a different user), so it can be readable but not writable: keep it for
        // reading and put anything new in a store this process owns
        const fs::path own = fs::path(cache_dir) / "_features";
        std::error_code ec;
        fs::create_directories(own, ec);
        if (!ec) {
            own_store = std::make_unique<voxcpm::VoiceStore>(own.string());
        } else {
            VOX_WRN("cannot create the voice store at %s (%s)\n", own.string().c_str(), ec.message().c_str());
        }
        try {
            voices = std::make_unique<voxcpm::VoiceStore>(voices_dir);
        } catch (const std::exception & e) {
            VOX_WRN("registered voice store %s is read-only (%s); listing it only\n",
                    voices_dir.c_str(), e.what());
            voices = nullptr;
        }
        VOX_INF("[voxcpm] model loaded, sample_rate=%d patch_size=%d feat_dim=%d\n",
                core->sample_rate(), core->patch_size(), core->feat_dim());
    }

    bool loaded() const {
        return core != nullptr;
    }

    std::vector<uint8_t> synthesize(const njson & body, const std::string & text, const std::string & voice_id,
                                    voxcpm::AudioResponseFormat format) {
        ensure_loaded();

        const std::vector<std::string> parts =
            chunk_text(text, (size_t) chunk_target_chars, (size_t) chunk_max_chars);
        if (parts.empty()) {
            throw std::runtime_error("nothing to speak");
        }

        // One seed for the whole take: every part draws from the same noise
        // stream, so a long text keeps its character across the joins and a rerun
        // with the same seed reproduces the audio.
        int64_t seed = (int64_t) json_num(body, "seed", -1.0);
        if (seed < 0) {
            seed = (int64_t) (std::random_device{}() & 0x7fffffff);
        }
        const float cfg   = (float) json_num(body, "cfg_value", 2.0);
        const int   steps = (int)   json_num(body, "inference_timesteps", timesteps);

        const voxcpm::PromptFeatures base = prompt_for(voice_id);
        VOX_INF("[voxcpm] speaking %zu part(s) for '%s' (seed=%lld, budget=%d frames)\n",
                parts.size(), voice_id.c_str(), (long long) seed, max_decode_steps);

        std::vector<float> joined;
        int sample_rate = 0;

        // The first part is the master: every later part resumes from that same
        // audio. Chaining part N from part N-1 would re-encode a generated
        // signal at every join (a copy of a copy), so each part would inherit the
        // previous join's drift and the delivery would degrade down the passage.
        voxcpm::PromptFeatures master_prompt;
        bool have_master = false;

        for (size_t i = 0; i < parts.size(); ++i) {
            voxcpm::SynthesisRequest request;
            request.text                = parts[i];
            request.prompt              = have_master ? master_prompt : base;
            request.cfg_value           = cfg;
            request.inference_timesteps = steps;
            request.seed                = seed;
            request.max_decode_steps    = max_decode_steps;
            // a part that runs several times longer than its text can explain
            // has started repeating: retry it with fresh noise instead of
            // handing the caller a droning take
            request.retry_badcase       = true;

            voxcpm::SynthesisResult result = core->synthesize(request);
            if (result.waveform.empty()) {
                throw std::runtime_error("the engine produced no audio for part " + std::to_string(i + 1));
            }
            if (sample_rate == 0) {
                sample_rate = result.sample_rate;
            }
            VOX_INF("[voxcpm] part %zu/%zu: %zu chars -> %.2f s\n", i + 1, parts.size(), parts[i].size(),
                    (double) result.waveform.size() / (double) std::max(1, result.sample_rate));

            if (!joined.empty()) {
                // a deliberate small gap stops the seam sounding clipped without
                // reading as an unnatural pause
                const size_t gap = (size_t) std::lround(0.18 * (double) std::max(1, result.sample_rate));
                joined.insert(joined.end(), gap, 0.0f);
            }
            joined.insert(joined.end(), result.waveform.begin(), result.waveform.end());

            if (i == 0 && parts.size() > 1) {
                // built once, then reused verbatim: the prompt never changes
                // size and is never re-derived from generated audio
                have_master = continuation_prompt(voice_id, result.waveform, parts.front(), sample_rate,
                                                 &master_prompt);
            }
        }

        const double speed = json_num(body, "speed", 1.0);
        if (speed != 1.0 && speed > 0.1 && speed < 4.0) {
            joined = voxcpm::resample_audio_linear(joined, speed);
        }

        std::vector<uint8_t> bytes = voxcpm::encode_audio(format, joined, sample_rate);
        if (bytes.empty()) {
            throw std::runtime_error("failed to encode the synthesized audio");
        }
        return bytes;
    }

    // reference audio for a voice, so callers can audition what they added and
    // the catalog
    std::vector<uint8_t> reference_audio(const std::string & id) {
        const std::string stored = registered_wav(id);
        if (!stored.empty()) {
            std::ifstream f(stored, std::ios::binary);
            if (f) {
                return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            }
        }
        const catalog_voice * v = find_catalog(id);
        if (v == nullptr) {
            throw std::runtime_error("voice '" + id + "' has no reference audio in the catalog");
        }
        const std::string wav = ensure_reference_wav(*v);
        std::ifstream f(wav, std::ios::binary);
        if (!f) {
            throw std::runtime_error("cannot read reference audio for '" + id + "'");
        }
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        return bytes;
    }

    size_t catalog_size() {
        std::lock_guard<std::mutex> lock(catalog_mutex);
        return catalog.size();
    }

    // -----------------------------------------------------------------------
    // Registration. A clip becomes a voice the engine can speak: with a
    // transcript it is encoded as a prompt (Hi-Fi conditioning, which is what
    // keeps a long take aligned to its text), without one as a reference, the
    // same way catalog speakers are. Both go into the store this process owns,
    // so nothing written here can damage the shared library.
    // -----------------------------------------------------------------------
    njson register_voice(const std::string & raw_id, const std::string & text, const fs::path & wav,
                         const std::string & source, double clip_seconds) {
        ensure_loaded();

        const std::string id = sanitize_id(raw_id);
        if (id.empty()) {
            throw std::runtime_error("voice id is required");
        }
        std::error_code ec;
        if (!fs::exists(wav, ec) || fs::file_size(wav, ec) < 1024) {
            throw std::runtime_error("the reference clip is empty");
        }

        std::ifstream in(wav, std::ios::binary);
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const voxcpm::DecodedAudio decoded = voxcpm::decode_audio_from_memory(bytes.data(), bytes.size());
        const std::vector<float> mono = voxcpm::convert_to_mono(decoded);
        if (mono.empty()) {
            throw std::runtime_error("could not decode the reference clip");
        }

        const std::string transcript = trim_copy(text);
        VOX_INF("[voxcpm] registering '%s' (%.1f s, %s)\n", id.c_str(),
                (double) mono.size() / (double) std::max(1, decoded.sample_rate),
                transcript.empty() ? "reference only" : "with transcript");

        voxcpm::PromptFeatures features = transcript.empty()
            ? core->encode_reference_audio(id, mono, decoded.sample_rate)
            : core->encode_prompt_audio(id, transcript, mono, decoded.sample_rate);

        voxcpm::VoiceStore * store = own_store ? own_store.get() : voices.get();
        if (store == nullptr) {
            throw std::runtime_error("no writable voice store is available");
        }
        store->save_voice(features);

        // the clip itself is kept beside its features so the voice can be
        // auditioned and re-encoded without the original upload
        const fs::path dir = fs::path(store->root_dir()) / id;
        fs::create_directories(dir, ec);
        fs::copy_file(wav, dir / "prompt.wav", fs::copy_options::overwrite_existing, ec);

        return njson{{"id", id},
                     {"object", "voice"},
                     {"source", source},
                     {"prompt_text", features.prompt_text},
                     {"prompt_audio_length", features.prompt_audio_length},
                     {"reference_audio_length", features.reference_audio_length},
                     {"clip_seconds", clip_seconds}};
    }

    njson delete_voice(const std::string & raw_id) {
        const std::string id = sanitize_id(raw_id);
        if (id.empty()) {
            throw std::runtime_error("voice id is required");
        }
        std::error_code ec;
        const fs::path dir = fs::path(own_voices_dir()) / id;
        if (!fs::exists(dir, ec)) {
            throw std::runtime_error("'" + id + "' is not a voice this engine added; catalog and shared-library voices stay read-only");
        }
        fs::remove_all(dir, ec);
        if (ec) {
            throw std::runtime_error("could not delete '" + id + "': " + ec.message());
        }
        VOX_INF("[voxcpm] deleted voice '%s'\n", id.c_str());
        return njson{{"deleted", id}};
    }

private:
    std::string own_voices_dir() const {
        return (fs::path(cache_dir) / "_features").string();
    }

    // the clip a registered voice was built from, when it was added here
    std::string registered_wav(const std::string & id) const {
        for (const std::string & dir : { own_voices_dir(), voices_dir }) {
            if (dir.empty()) {
                continue;
            }
            const fs::path wav = fs::path(dir) / id / "prompt.wav";
            std::error_code ec;
            if (fs::exists(wav, ec) && fs::file_size(wav, ec) > 1024) {
                return wav.string();
            }
        }
        return "";
    }

    const catalog_voice * find_catalog(const std::string & id) {
        std::lock_guard<std::mutex> lock(catalog_mutex);
        const auto it = catalog.find(id);
        return it == catalog.end() ? nullptr : &it->second;
    }

    voxcpm::PromptFeatures prompt_for(const std::string & id) {
        if (own_store && own_store->has_voice(id)) {
            return own_store->load_voice(id);
        }
        if (voices && voices->has_voice(id)) {
            return voices->load_voice(id);
        }

        const std::string wav = ensure_reference_wav_by_id(id);
        std::ifstream f(wav, std::ios::binary);
        if (!f) {
            throw std::runtime_error("cannot read reference audio for '" + id + "'");
        }
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());

        const voxcpm::DecodedAudio decoded = voxcpm::decode_audio_from_memory(bytes.data(), bytes.size());
        const std::vector<float> mono = voxcpm::convert_to_mono(decoded);
        if (mono.empty()) {
            throw std::runtime_error("reference audio for '" + id + "' is empty");
        }

        VOX_INF("[voxcpm] encoding reference features for '%s' (%.1f s @ %d Hz)\n", id.c_str(),
                (double) mono.size() / (double) decoded.sample_rate, decoded.sample_rate);

        voxcpm::PromptFeatures features = core->encode_reference_audio(id, mono, decoded.sample_rate);
        features.prompt_text.clear(); // reference-only cloning: no transcript
        if (own_store) {
            own_store->save_voice(features);
            return own_store->load_voice(id);
        }
        if (voices) {
            voices->save_voice(features);
            return voices->load_voice(id);
        }
        throw std::runtime_error("no writable voice store is available");
    }

    // One master prompt for the whole take. The first part is generated from the
    // reference voice; that take is the master, and every later part resumes from
    // it. The master is encoded once per request and reused verbatim, so the
    // prompt is the same size at the last part as at the second, and no join is
    // ever derived from another join — which is what keeps a long passage from
    // degrading part after part.
    //
    // The master's text is the prompt transcript: a transcript that disagrees
    // with its audio misaligns the conditioning, which is what turns the later
    // parts of a long text into garbled, off-text audio.
    bool continuation_prompt(const std::string & base_id, const std::vector<float> & master,
                             const std::string & master_text, int sample_rate,
                             voxcpm::PromptFeatures * out) {
        constexpr double kMinSeconds = 2.0;
        size_t last = 0;
        for (size_t i = 0; i < master.size(); ++i) {
            if (std::fabs(master[i]) >= 0.01f) {
                last = i + 1; // trailing silence carries nothing to continue from
            }
        }
        if (sample_rate <= 0 || last == 0) {
            return false;
        }
        const double seconds = (double) last / (double) sample_rate;
        if (seconds < kMinSeconds) {
            VOX_WRN("[voxcpm] master part is only %.1f s; speaking every part from the base voice\n", seconds);
            return false;
        }

        // Encoded from this take's own first part, in memory: the master is the
        // audio the caller just heard, so no join is ever conditioned on a take
        // from an earlier run.
        const std::string cont_id = base_id.substr(0, std::min<size_t>(base_id.size(), 40)) + "-c";
        VOX_INF("[voxcpm] master continuation ready (%.1f s); every later part resumes from it\n", seconds);
        *out = core->encode_prompt_audio(
            cont_id, master_text,
            std::vector<float>(master.begin(), master.begin() + (std::ptrdiff_t) last), sample_rate);
        return true;
    }

    std::string ensure_reference_wav_by_id(const std::string & id) {
        const catalog_voice * v = find_catalog(id);
        if (v == nullptr) {
            throw std::runtime_error("unknown voice '" + id + "'");
        }
        return ensure_reference_wav(*v);
    }

    std::string ensure_reference_wav(const catalog_voice & v) {
        const fs::path cached = fs::path(cache_dir) / (v.id + ".wav");
        std::error_code ec;
        if (fs::exists(cached, ec) && fs::file_size(cached, ec) > 1024) {
            return cached.string();
        }

        const fs::path speaker_dir = fs::path(catalog_dir) / "aac" / v.vox_id;
        fs::path best;
        uintmax_t best_size = 0;
        if (fs::is_directory(speaker_dir, ec)) {
            for (const auto & entry : fs::recursive_directory_iterator(speaker_dir, ec)) {
                if (!entry.is_regular_file(ec)) {
                    continue;
                }
                if (entry.path().extension() != ".m4a" && entry.path().extension() != ".wav") {
                    continue;
                }
                const uintmax_t size = entry.file_size(ec);
                if (size > best_size) {
                    best_size = size;
                    best = entry.path();
                }
            }
        }
        if (best.empty()) {
            throw std::runtime_error("no audio clips for voice '" + v.name + "'");
        }

        fs::create_directories(cache_dir, ec);
        std::ostringstream cmd;
        cmd << '"' << ffmpeg << "\" -y -i \"" << best.string() << "\" -t 10 -ar 24000 -ac 1 -c:a pcm_s16le \""
            << cached.string() << "\" >NUL 2>NUL";
        // the whole command stays inside one outer quote pair so cmd.exe does not
        // strip the quotes around the ffmpeg path when it parses /c
        const int rc = std::system(("cmd /c \"" + cmd.str() + "\"").c_str());
        if (rc != 0 || !fs::exists(cached, ec)) {
            VOX_WRN("[voxcpm] transcode failed (rc=%d) for '%s': %s\n", rc, v.name.c_str(), cmd.str().c_str());
            throw std::runtime_error("ffmpeg could not transcode a clip for voice '" + v.name + "'");
        }
        return cached.string();
    }

    const std::string model_path;
    std::string catalog_dir;
    std::string csv_path;
    std::string cache_dir;
    const std::string ffmpeg;
    const std::string voices_dir;
    const int timesteps;
    const int threads;
    const int chunk_target_chars;
    const int chunk_max_chars;
    const int max_decode_steps;
    const voxcpm::BackendType backend;

    std::mutex load_mutex;
    std::unique_ptr<voxcpm::VoxCPMServiceCore> core;
    std::unique_ptr<voxcpm::VoiceStore> voices;
    std::unique_ptr<voxcpm::VoiceStore> own_store;

    std::mutex catalog_mutex;
    bool catalog_loaded = false;
    std::map<std::string, catalog_voice> catalog;
};

std::atomic<bool> g_stop{false};

void on_signal(int) {
    g_stop.store(true);
}

}  // namespace

bool server_voxcpm_enabled(const common_params & params) {
    return !params.voxcpm_model.empty();
}

int server_voxcpm_run(common_params & params) {
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    g_stop.store(false);

    // A long take's final AudioVAE decode allocates in proportion to its length:
    // a 203-frame take built a single 1.75 GB decode graph and died with
    // cudaMalloc OOM beside the weights. The engine decodes in slices instead,
    // which keeps the peak in the low hundreds of MB. It reads the window from
    // the environment, so it has to be set before the model loads.
    if (std::getenv("VOXCPM_AUDIO_DECODE_CHUNK_FRAMES") == nullptr) {
#ifdef _WIN32
        _putenv_s("VOXCPM_AUDIO_DECODE_CHUNK_FRAMES", "32");
#else
        setenv("VOXCPM_AUDIO_DECODE_CHUNK_FRAMES", "32", 0);
#endif
    }

    auto engine = std::make_shared<voxcpm_engine>(params);
    engine->load_catalog();

    if (params.voxcpm_voices_dir.empty()) {
        VOX_ERR("%s", "--voxcpm-voices-dir is required (the prompt-feature store)\n");
        return 1;
    }
    if (!fs::exists(params.voxcpm_model)) {
        VOX_ERR("VoxCPM model not found: %s\n", params.voxcpm_model.c_str());
        return 1;
    }

    server_http_context http;
    if (!http.init(params)) {
        VOX_ERR("%s", "failed to initialize HTTP server\n");
        return 1;
    }

    http.get("/health", [engine](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        res->data = njson{{"status", "ok"}, {"engine", "voxcpm2"}, {"loaded", engine->loaded()},
                         {"voices", engine->catalog_size()}}.dump();
        return res;
    });

    http.get("/v1/health", [engine](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        res->data = njson{{"status", "ok"}, {"engine", "voxcpm2"}, {"loaded", engine->loaded()}}.dump();
        return res;
    });

    http.get("/v1/models", [](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        res->data = njson{{"object", "list"},
                         {"data", njson::array({njson{{"id", "voxcpm2"}, {"object", "model"}, {"owned_by", "local"}}})}}
                        .dump();
        return res;
    });

    http.get("/v1/voices", [engine](const server_http_req & req) {
        try {
            const std::string q = req.get_param("q");
            const std::string limit_s = req.get_param("limit");
            size_t limit = 0;
            if (!limit_s.empty()) {
                limit = (size_t) std::max(0, std::atoi(limit_s.c_str()));
            }
            auto res = std::make_unique<server_http_res>();
            res->data = engine->list_voices(q, limit).dump();
            return res;
        } catch (const std::exception & e) {
            return make_error(500, "server_error", e.what());
        }
    });

    http.get("/v1/voices/:id", [engine](const server_http_req & req) {
        try {
            auto res = std::make_unique<server_http_res>();
            res->content_type = "audio/wav";
            const std::vector<uint8_t> bytes = engine->reference_audio(req.get_param("id"));
            res->data.assign(bytes.begin(), bytes.end());
            return res;
        } catch (const std::exception & e) {
            return make_error(404, "invalid_request_error", e.what());
        }
    });

    const std::string ffmpeg_path = params.voxcpm_ffmpeg;
    const std::string ytdlp_path  = params.voxcpm_ytdlp;

    // register a voice from an uploaded clip: id, optional transcript and the
    // audio itself. start/end cut it down with ffmpeg before it is encoded.
    http.post("/v1/voices", [engine, ffmpeg_path](const server_http_req & req) {
        std::vector<fs::path> staged;
        auto clean = [&staged]() {
            std::error_code ec;
            for (const auto & p : staged) {
                fs::remove(p, ec);
            }
        };
        try {
            njson body = req.body.empty() ? njson::object() : njson::parse(req.body);
            const uploaded_file * file = nullptr;
            if (const auto it = req.files.find("audio"); it != req.files.end()) {
                file = &it->second;
            } else if (!req.files.empty()) {
                file = &req.files.begin()->second; // be forgiving about the field name
            }
            if (file == nullptr || file->data.empty()) {
                return make_error(400, "invalid_request_error", "attach the reference audio as 'audio'");
            }

            std::string id = json_str(body, "id");
            if (id.empty()) {
                id = fs::path(file->filename).stem().string();
            }
            std::string ext = fs::path(file->filename).extension().string();
            if (ext.size() > 8) {
                ext.clear();
            }

            const fs::path raw = temp_path("vox-upload", ext);
            staged.push_back(raw);
            {
                std::ofstream out(raw, std::ios::binary);
                out.write((const char *) file->data.data(), (std::streamsize) file->data.size());
            }

            const fs::path wav = temp_path("vox-clip", ".wav");
            staged.push_back(wav);
            double seconds = 0.0;
            std::string error;
            if (!transcode_clip(ffmpeg_path, raw, wav, json_num(body, "start", 0.0), json_num(body, "end", 0.0),
                                &seconds, &error)) {
                clean();
                return make_error(400, "invalid_request_error", error);
            }

            const njson out = engine->register_voice(id, json_str(body, "text"), wav,
                                                     json_str(body, "source", "upload"), seconds);
            clean();
            auto res = std::make_unique<server_http_res>();
            res->data = out.dump();
            return res;
        } catch (const std::exception & e) {
            clean();
            return make_error(400, "invalid_request_error", e.what());
        }
    });

    http.del("/v1/voices/:id", [engine](const server_http_req & req) {
        try {
            auto res = std::make_unique<server_http_res>();
            res->data = engine->delete_voice(req.get_param("id")).dump();
            return res;
        } catch (const std::exception & e) {
            return make_error(404, "invalid_request_error", e.what());
        }
    });

    http.get("/v1/voices/youtube/probe", [ffmpeg_path, ytdlp_path](const server_http_req & req) {
        try {
            const std::string url = trim_copy(req.get_param("url"));
            if (!looks_like_url(url)) {
                return make_error(400, "invalid_request_error", "enter a YouTube URL");
            }
            const std::string ytdlp = resolve_ytdlp(ytdlp_path, ffmpeg_path);
            if (ytdlp.empty()) {
                return make_error(503, "server_error",
                    "yt-dlp was not found: put yt-dlp.exe beside ffmpeg, add it to PATH, or pass --voxcpm-ytdlp");
            }
            auto res = std::make_unique<server_http_res>();
            res->data = yt_probe(ytdlp, url).dump();
            return res;
        } catch (const std::exception & e) {
            return make_error(400, "invalid_request_error", e.what());
        }
    });

    http.post("/v1/voices/youtube", [engine, ffmpeg_path, ytdlp_path](const server_http_req & req) {
        const fs::path work = temp_path("vox-youtube", "");
        std::error_code ec;
        try {
            njson body = req.body.empty() ? njson::object() : njson::parse(req.body);
            const std::string url = trim_copy(json_str(body, "url"));
            if (!looks_like_url(url)) {
                return make_error(400, "invalid_request_error", "enter a YouTube URL");
            }
            const std::string ytdlp = resolve_ytdlp(ytdlp_path, ffmpeg_path);
            if (ytdlp.empty()) {
                return make_error(503, "server_error",
                    "yt-dlp was not found: put yt-dlp.exe beside ffmpeg, add it to PATH, or pass --voxcpm-ytdlp");
            }

            std::string id = json_str(body, "id");
            std::string title;
            if (id.empty()) {
                const njson meta = yt_probe(ytdlp, url); // also validates the URL
                title = json_str(meta, "title");
                id = sanitize_id(title);
            }

            fs::create_directories(work, ec);
            fs::path downloaded;
            std::string error;
            if (!yt_download(ytdlp, url, work, &downloaded, &error)) {
                fs::remove_all(work, ec);
                return make_error(400, "invalid_request_error", error);
            }

            const fs::path wav = temp_path("vox-youtube-clip", ".wav");
            double seconds = 0.0;
            const bool ok = transcode_clip(ffmpeg_path, downloaded, wav, json_num(body, "start", 0.0),
                                           json_num(body, "end", 0.0), &seconds, &error);
            fs::remove_all(work, ec);
            if (!ok) {
                fs::remove(wav, ec);
                return make_error(400, "invalid_request_error", error);
            }

            njson out = engine->register_voice(id, json_str(body, "text"), wav, "youtube", seconds);
            fs::remove(wav, ec);
            out["title"] = title;
            out["url"] = url;
            auto res = std::make_unique<server_http_res>();
            res->data = out.dump();
            return res;
        } catch (const std::exception & e) {
            fs::remove_all(work, ec);
            return make_error(400, "invalid_request_error", e.what());
        }
    });

    auto speech = [engine](const server_http_req & req) {
        njson body;
        try {
            body = req.body.empty() ? njson::object() : njson::parse(req.body);
        } catch (const std::exception & e) {
            return make_error(400, "invalid_request_error", std::string("invalid JSON body: ") + e.what());
        }

        try {
            const std::string text = json_str(body, "input");
            if (text.empty()) {
                return make_error(400, "invalid_request_error", "missing 'input' (the text to speak)");
            }
            const std::string voice = json_str(body, "voice");
            if (voice.empty()) {
                return make_error(400, "invalid_request_error", "missing 'voice' (see GET /v1/voices)");
            }

            const std::string format_name = json_str(body, "response_format", "wav");
            const voxcpm::AudioResponseFormat format = voxcpm::parse_audio_response_format(format_name);
            if (!voxcpm::audio_response_format_supported(format)) {
                return make_error(400, "invalid_request_error",
                                  "output format '" + format_name + "' is not available in this build (wav or pcm only)");
            }

            const std::vector<uint8_t> bytes = engine->synthesize(body, text, voice, format);
            auto res = std::make_unique<server_http_res>();
            res->content_type = voxcpm::audio_content_type(format);
            res->data.assign(bytes.begin(), bytes.end());
            return res;
        } catch (const std::exception & e) {
            return make_error(400, "invalid_request_error", e.what());
        }
    };

    http.post("/v1/audio/speech", speech);
    http.post("/audio/speech", speech);

    if (!http.start()) {
        VOX_ERR("%s", "failed to start the HTTP server\n");
        return 1;
    }
    // no llama model is loaded in this mode: the voice engine is ready at once
    http.is_ready.store(true);

    // when the router spawned this process as a model instance, tell it the
    // voice engine is loaded so it starts proxying speech requests here
    server_child child;
    std::thread child_monitor;
    if (child.is_child()) {
        child_monitor = child.setup([](int) { g_stop.store(true); });
        common_json info;
        info["id"]     = "voxcpm2";
        info["name"]   = "voxcpm2";
        info["engine"] = "voxcpm2";
        child.notify_to_router(server_state_to_str(SERVER_STATE_READY), info);
    }

    VOX_INF("VoxCPM voice engine listening on %s (catalog: %zu voices, store: %s)\n",
            http.listening_address.c_str(), engine->catalog_size(), params.voxcpm_voices_dir.c_str());

    while (!g_stop.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }

    http.stop();
    if (child_monitor.joinable()) {
        child_monitor.join();
    }
    return 0;
}
