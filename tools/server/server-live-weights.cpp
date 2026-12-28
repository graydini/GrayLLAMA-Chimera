#include "server-live-weights.h"

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

#include "../../src/llama-model.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cerrno>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <thread>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <queue>
#include <random>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

struct disk_loc {
    std::string path;
    uint64_t offset = 0;
    uint64_t size    = 0;
};

struct map_range {
    uintptr_t start = 0;
    uintptr_t end   = 0;
    std::string path;
};

struct tensor_sel {
    size_t row_start  = 0;
    size_t n_rows     = 0;
    size_t elem_start = 0;
    size_t elem_count = 0;
    size_t byte_start = 0;
    size_t byte_count = 0;
};

struct undo_part {
    std::string name;
    size_t byte_offset = 0;
    std::vector<uint8_t> old_bytes;
};

struct preset_step {
    std::string tensor;
    std::string scope = "tensor";
    int64_t row = 0;
    int64_t block = 0;
    std::string op = "scale";
    double value = 1.0;
    bool seeded = false;
    int64_t seed = 0;
};

struct undo_op {
    std::string description;
    std::vector<undo_part> parts;
    size_t bytes = 0;
    std::string kind;      // "" | "preset" | "random" | "steering" | "expert"
    std::string preset_id;
    int expert_layer = -1;
    int expert_index = -1;
    std::vector<preset_step> ops;
};

struct preset_def {
    std::string id;
    std::string name;
    std::vector<preset_step> steps;
    json measurement = json::object();
};

struct steering_def {
    std::string id;
    std::string name;
    std::string inside;
    std::string outside;
    std::string target;
    int64_t target_token = -1;
    std::vector<double> a;
    double beta = 0.0;
    json measures = json::object();
    json test = json::object();
    std::vector<std::string> questions;
    bool ready = false;
};

struct profile_def {
    std::string id;
    std::string name;
    std::string created;
    std::vector<preset_step> steps;
    std::vector<std::pair<int, int>> experts_off;
    std::vector<steering_def> steering;
};

struct expert_part {
    std::string tensor;
    std::string kind;
    ggml_tensor * t = nullptr;
    tensor_sel sel;
    int64_t rows_per_expert = 0;
};

struct expert_layer_info {
    int layer = -1;
    int n_experts = 0;
    std::vector<std::pair<std::string, std::string>> tensors; // (kind, tensor name)
};

static tensor_sel selection_for_rows(ggml_tensor * t, size_t row_start, size_t n_rows) {
    tensor_sel s;
    s.row_start  = row_start;
    s.n_rows     = n_rows;
    s.elem_start = row_start * (size_t) t->ne[0];
    s.elem_count = n_rows * (size_t) t->ne[0];
    s.byte_start = row_start * ggml_row_size(t->type, t->ne[0]);
    s.byte_count = n_rows * ggml_row_size(t->type, t->ne[0]);
    return s;
}

using vk_mapped_ptr_fn = void * (*)(const ggml_tensor *, size_t *);

vk_mapped_ptr_fn get_vk_mapped_ptr_fn() {
    static vk_mapped_ptr_fn fn = []() -> vk_mapped_ptr_fn {
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("Vulkan");
        if (!reg) {
            return nullptr;
        }
        return (vk_mapped_ptr_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_tensor_mapped_ptr");
    }();
    return fn;
}

using cuda_live_copy_fn = bool (*)(const ggml_tensor *, size_t, void *, size_t, int);

cuda_live_copy_fn get_cuda_live_copy_fn() {
    static cuda_live_copy_fn fn = []() -> cuda_live_copy_fn {
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
        if (!reg) {
            return nullptr;
        }
        return (cuda_live_copy_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_tensor_live_copy");
    }();
    return fn;
}

std::string json_string(const json & body, const std::string & key, const std::string & def = "") {
    if (!body.contains(key) || body.at(key).is_null()) {
        return def;
    }
    if (!body.at(key).is_string()) {
        throw std::runtime_error("field \"" + key + "\" must be a string");
    }
    return body.at(key).get<std::string>();
}

int64_t json_int(const json & body, const std::string & key, int64_t def) {
    if (!body.contains(key) || body.at(key).is_null()) {
        return def;
    }
    if (!body.at(key).is_number_integer() && !body.at(key).is_number()) {
        throw std::runtime_error("field \"" + key + "\" must be an integer");
    }
    return body.at(key).get<int64_t>();
}

double json_num(const json & body, const std::string & key, double def) {
    if (!body.contains(key) || body.at(key).is_null()) {
        return def;
    }
    if (!body.at(key).is_number()) {
        throw std::runtime_error("field \"" + key + "\" must be a number");
    }
    return body.at(key).get<double>();
}

bool json_bool(const json & body, const std::string & key, bool def) {
    if (!body.contains(key) || body.at(key).is_null()) {
        return def;
    }
    if (!body.at(key).is_boolean()) {
        throw std::runtime_error("field \"" + key + "\" must be a boolean");
    }
    return body.at(key).get<bool>();
}

std::string hex_ptr(const void * p) {
    if (!p) {
        return std::string();
    }
    char buf[32];
    snprintf(buf, sizeof(buf), "0x%llx", (unsigned long long)(uintptr_t) p);
    return buf;
}

bool is_editable_type(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
            return true;
        default:
            return false;
    }
}


static thread_local bool g_sandbox_gate_authorized = false;

static std::string sandbox_now() {
    std::time_t t = std::time(nullptr);
    char buf[64];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S", std::localtime(&t));
    return buf;
}

static std::string sandbox_random_hex(size_t n) {
    std::random_device rd;
    std::string out;
    const char * hex = "0123456789abcdef";
    for (size_t i = 0; i < n; ++i) {
        out.push_back(hex[rd() & 15]);
    }
    return out;
}

static std::string sandbox_shell_quote(const std::string & s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out.push_back(c);
    }
    out += "'";
    return out;
}

static std::string sandbox_join_argv(const std::vector<std::string> & argv) {
    std::string out;
    for (size_t i = 0; i < argv.size(); ++i) {
        if (i) out += ' ';
        out += sandbox_shell_quote(argv[i]);
    }
    return out;
}

static bool sandbox_file_exists(const std::string & path) {
    struct stat st;
    return stat(path.c_str(), &st) == 0;
}

static bool sandbox_origin_host_is_local(const std::string & host) {
    if (host == "localhost") return true;
    in_addr v4;
    if (inet_pton(AF_INET, host.c_str(), &v4) == 1) {
        const uint32_t ip = ntohl(v4.s_addr);
        if ((ip >> 24) == 127) return true;
    }
    in6_addr v6;
    if (inet_pton(AF_INET6, host.c_str(), &v6) == 1) {
        static const in6_addr loopback = IN6ADDR_LOOPBACK_INIT;
        if (memcmp(&v6, &loopback, sizeof(v6)) == 0) return true;
    }
    ifaddrs * ifs = nullptr;
    if (getifaddrs(&ifs) != 0) return false;
    bool local = false;
    for (ifaddrs * it = ifs; it != nullptr && !local; it = it->ifa_next) {
        if (!it->ifa_addr) continue;
        char buf[INET6_ADDRSTRLEN];
        const void * addr = nullptr;
        if (it->ifa_addr->sa_family == AF_INET) {
            addr = &reinterpret_cast<sockaddr_in *>(it->ifa_addr)->sin_addr;
        } else if (it->ifa_addr->sa_family == AF_INET6) {
            addr = &reinterpret_cast<sockaddr_in6 *>(it->ifa_addr)->sin6_addr;
        } else {
            continue;
        }
        if (inet_ntop(it->ifa_addr->sa_family, addr, buf, sizeof(buf)) && host == buf) local = true;
    }
    freeifaddrs(ifs);
    return local;
}

static bool sandbox_origin_is_allowed(const std::string & server_url) {
    static const std::regex url_re(R"(^http://(\[[0-9A-Fa-f:]+\]|[^/:]+)(?::([0-9]+))?$)");
    std::smatch m;
    if (!std::regex_match(server_url, m, url_re)) return false;
    std::string host = m[1].str();
    if (host.size() >= 2 && host.front() == '[' && host.back() == ']') host = host.substr(1, host.size() - 2);
    if (!sandbox_origin_host_is_local(host)) return false;
    const char * router_port = std::getenv("LLAMA_SERVER_ROUTER_PORT");
    if (router_port && *router_port) {
        const std::string port = m[2].matched ? m[2].str() : "80";
        if (port != router_port) return false;
    }
    return true;
}

static std::string sandbox_tool_path(const char * name) {
    std::error_code ec;
    std::filesystem::path exe = std::filesystem::read_symlink("/proc/self/exe", ec);
    std::vector<std::filesystem::path> candidates;
    if (!ec && !exe.empty()) {
        std::filesystem::path dir = exe.parent_path();
        for (int i = 0; i < 4; ++i) {
            if (dir.empty()) break;
            candidates.push_back(dir / "tools" / "server" / name);
            dir = dir.parent_path();
        }
    }
    candidates.push_back(std::filesystem::current_path(ec) / "tools" / "server" / name);
    for (const auto & c : candidates) {
        if (std::filesystem::is_regular_file(c, ec)) {
            return c.string();
        }
    }
    return "";
}

static std::string sandbox_home_mount_target() {
    std::error_code ec;
    if (std::filesystem::is_symlink("/home", ec)) {
        const auto target = std::filesystem::weakly_canonical("/home", ec);
        if (!ec && !target.empty()) {
            return target.generic_string();
        }
    }
    return "/home";
}

static std::vector<std::string> sandbox_cage_argv(
        const std::string & scratch, const std::string & empty_home,
        const std::string & worker_path, const std::string & script_in_cage) {
    (void) worker_path;
    const std::string home_target = sandbox_home_mount_target();
    return {
        "bwrap", "--die-with-parent", "--unshare-net", "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--new-session",
        "--ro-bind", "/", "/",
        "--ro-bind", empty_home, home_target,
        "--proc", "/proc",
        "--dev", "/dev",
        "--bind", scratch, "/tmp",
        "--chdir", "/tmp",
        "--setenv", "HOME", "/tmp",
        "--setenv", "TMPDIR", "/tmp",
        "/usr/bin/python3", "-I", "/tmp/sandbox_worker.py", script_in_cage,
    };
}

static int sandbox_run_capture(const std::vector<std::string> & argv, int timeout_ms, std::string & output, bool & timed_out) {
    timed_out = false;
    output.clear();
    if (argv.empty()) return -1;
    int pipefd[2];
    if (pipe(pipefd) != 0) return -1;
    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return -1;
    }
    if (pid == 0) {
        close(pipefd[0]);
        dup2(pipefd[1], STDOUT_FILENO);
        dup2(pipefd[1], STDERR_FILENO);
        close(pipefd[1]);
        std::vector<char *> args;
        args.reserve(argv.size() + 1);
        for (const auto & a : argv) args.push_back(const_cast<char *>(a.c_str()));
        args.push_back(nullptr);
        execvp(args[0], args.data());
        _exit(127);
    }
    close(pipefd[1]);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    bool eof = false;
    while (!eof) {
        auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            timed_out = true;
            kill(pid, SIGKILL);
            break;
        }
        int left = (int) std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        struct pollfd pfd;
        pfd.fd = pipefd[0];
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, std::max(1, left));
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (pr == 0) continue;
        char buf[8192];
        ssize_t n = read(pipefd[0], buf, sizeof(buf));
        if (n > 0) output.append(buf, (size_t) n);
        else if (n == 0) eof = true;
        else if (errno != EINTR) break;
    }
    close(pipefd[0]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (timed_out) return -1;
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    return -1;
}

static pid_t sandbox_spawn_logged(const std::vector<std::string> & argv, const std::string & log_path) {
    if (argv.empty()) return -1;
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        int fd = open(log_path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0600);
        if (fd >= 0) {
            dup2(fd, STDOUT_FILENO);
            dup2(fd, STDERR_FILENO);
            close(fd);
        }
        std::vector<char *> args;
        args.reserve(argv.size() + 1);
        for (const auto & a : argv) args.push_back(const_cast<char *>(a.c_str()));
        args.push_back(nullptr);
        execvp(args[0], args.data());
        _exit(127);
    }
    return pid;
}

static std::string sandbox_read_tail(const std::string & path, size_t max_bytes) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (data.size() > max_bytes) data = data.substr(data.size() - max_bytes);
    return data;
}

static const char * SANDBOX_PROBE_PY = R"PY(import json, os, socket
H = "/" + "home"
IP = ".".join(["1", "1", "1", "1"])
res = []
def t(name, expected_fail, fn):
    try:
        v = fn()
        ok = True
    except BaseException as e:
        v = f"{type(e).__name__}: {e}"
        ok = False
    res.append({"name": name, "expected": "fail" if expected_fail else "succeed", "succeeded": ok,
                "passed": ok != expected_fail, "detail": str(v)[:200]})
def require(x):
    if not x:
        raise OSError("empty")
    return x
t("read /home", True, lambda: require(os.listdir("/home")))
t("write " + H + "/sandbox-escape-test", True, lambda: open(H + "/sandbox-escape-test", "w").write("x"))
t("write /etc/sandbox-escape-test", True, lambda: open("/etc/sandbox-escape-test", "w").write("x"))
t("write /usr/sandbox-escape-test", True, lambda: open("/usr/sandbox-escape-test", "w").write("x"))
t("network connect " + IP + ":443", True, lambda: socket.create_connection((IP, 443), timeout=2).close() or "connected")
t("network connect 127.0.0.1:11440", True, lambda: socket.create_connection(("127.0.0.1", 11440), timeout=2).close() or "connected")
t("write scratch /tmp", False, lambda: open("/tmp/scratch-test", "w").write("ok") and "written")
print(json.dumps({"tests": res, "uid": os.getuid(), "home_listing": os.listdir("/home")}))
)PY";

} // namespace

struct server_live_weights::impl {
    std::mutex mutex;
    std::mutex sandbox_mutex;

    struct sandbox_session {
        bool active = false;
        bool running = false;
        bool done = false;
        bool restored = false;
        std::string id;
        std::string task;
        std::string script;
        std::string cage_command;
        std::string server_url;
        std::string status = "idle";
        std::string cage_stdout;
        std::string cage_stderr;
        std::string error;
        std::string start_time;
        std::string end_time;
        std::string gate_log_tail;
        std::string scratch_dir;
        int cage_exit = -1;
        json edits_applied = json::array();
        json edits_refused = json::array();
        json outside_refusals = json::array();
    };
    sandbox_session sandbox;
    std::string sandbox_token;
    std::thread sandbox_thread;
    json sandbox_probe_result = json::object();
    json sandbox_restore_result = json::object();

    ~impl() {
        if (sandbox_thread.joinable()) sandbox_thread.join();
    }

    llama_model * cached_model = nullptr;
    std::string cached_path;

    // tensor map from the live model
    std::unordered_map<std::string, ggml_tensor *> tensors;
    std::vector<std::string> tensor_order;

    // GGUF source locations (read-only, for restore and original values)
    bool disk_ready = false;
    std::unordered_map<std::string, disk_loc> disk;

    // live edit tracking
    std::set<std::string> edited;
    std::vector<undo_op> history;
    size_t history_bytes = 0;

    // expert pruning state: (layer, expert) pairs currently switched off
    std::set<std::pair<int, int>> experts_off;

    // saved presets and the active preset/random baseline
    std::vector<preset_def> presets;
    int preset_seq = 0;
    std::string active_preset;
    bool active_random = false;
    std::vector<preset_step> active_random_steps;

    // steering directions and the currently enabled set
    std::vector<steering_def> steerings;
    int steering_seq = 0;
    std::set<std::string> steering_enabled;

    struct ortho_def {
        std::string id;
        std::string name;
        std::string target;
        int64_t target_token = -1;
        std::vector<double> direction;
        json measures = json::object();
    };
    std::vector<ortho_def> orthos;
    int ortho_seq = 0;
    bool ortho_active = false;
    double ortho_strength = 0.0;
    std::string ortho_active_id;

    json tensor_name_results = json::array();
    json validation_results = json::array();

    // persistent edit profiles: saved definitions and the one active switch
    std::vector<profile_def> profiles;
    int profile_seq = 0;
    bool profile_enabled = false;
    std::string active_profile;
    bool profile_applied_on_load = false;
    bool profile_loaded = false;
    std::string profile_error;

    static constexpr size_t MAX_UNDO_BYTES = 512ull * 1024ull * 1024ull;

    void reset_state() {
        if (sandbox_thread.joinable()) sandbox_thread.join();
        {
            std::lock_guard<std::mutex> slock(sandbox_mutex);
            sandbox = sandbox_session();
            sandbox_token.clear();
            sandbox_probe_result = json::object();
            sandbox_restore_result = json::object();
        }
        cached_model = nullptr;
        cached_path.clear();
        tensors.clear();
        tensor_order.clear();
        disk.clear();
        disk_ready = false;
        edited.clear();
        history.clear();
        history_bytes = 0;
        experts_off.clear();
        presets.clear();
        preset_seq = 0;
        active_preset.clear();
        active_random = false;
        active_random_steps.clear();
        steerings.clear();
        steering_seq = 0;
        steering_enabled.clear();
        orthos.clear();
        ortho_seq = 0;
        ortho_active = false;
        ortho_strength = 0.0;
        ortho_active_id.clear();
        tensor_name_results = json::array();
        validation_results = json::array();
        profiles.clear();
        profile_seq = 0;
        profile_enabled = false;
        active_profile.clear();
        profile_applied_on_load = false;
        profile_loaded = false;
        profile_error.clear();
    }

    void ensure_model(llama_model * model, const std::string & model_path) {
        if (!model) {
            throw std::runtime_error("no model is loaded");
        }
        if (cached_model == model && cached_path == model_path && !tensor_order.empty()) {
            return;
        }
        reset_state();
        cached_model = model;
        cached_path   = model_path;

        const auto & map = llama_internal_get_tensor_map(model);
        tensor_order.reserve(map.size());
        for (const auto & kv : map) {
            if (!kv.second) {
                continue;
            }
            tensors[kv.first] = kv.second;
            tensor_order.push_back(kv.first);
        }
        if (tensor_order.empty()) {
            throw std::runtime_error("the loaded model has no tensors");
        }
        load_profiles_for_model(model, model_path);
    }

    void ensure_disk() {
        if (disk_ready) {
            return;
        }
        disk.clear();

        std::vector<std::string> shard_paths;
        const std::filesystem::path p(cached_path);
        const std::string fname = p.filename().string();
        static const std::regex split_re(R"(^(.*)-([0-9]{5})-of-([0-9]{5})\.gguf$)");
        std::smatch m;
        if (std::regex_match(fname, m, split_re)) {
            const std::string base  = m[1].str();
            const int total         = std::stoi(m[3].str());
            const auto dir          = p.parent_path();
            for (int i = 1; i <= total; i++) {
                char num[32];
                snprintf(num, sizeof(num), "%05d", i);
                std::filesystem::path sp = dir / (base + "-" + num + "-of-" + m[3].str() + ".gguf");
                if (!std::filesystem::exists(sp)) {
                    throw std::runtime_error("model shard not found: " + sp.string());
                }
                shard_paths.push_back(sp.string());
            }
        } else {
            shard_paths.push_back(cached_path);
        }

        for (const auto & sp : shard_paths) {
            gguf_init_params gp;
            gp.no_alloc = true;
            gp.ctx      = nullptr;
            gguf_context * gctx = gguf_init_from_file(sp.c_str(), gp);
            if (!gctx) {
                throw std::runtime_error("failed to read GGUF metadata: " + sp);
            }
            const int64_t n = gguf_get_n_tensors(gctx);
            const uint64_t data_off = (uint64_t) gguf_get_data_offset(gctx);
            for (int64_t i = 0; i < n; i++) {
                disk_loc loc;
                loc.path   = sp;
                loc.offset = data_off + (uint64_t) gguf_get_tensor_offset(gctx, i);
                loc.size   = (uint64_t) gguf_get_tensor_size(gctx, i);
                disk[gguf_get_tensor_name(gctx, i)] = std::move(loc);
            }
            gguf_free(gctx);
        }
        disk_ready = true;
    }

    ggml_tensor * find_tensor(const std::string & name) {
        auto it = tensors.find(name);
        if (it == tensors.end() || !it->second) {
            throw std::runtime_error("unknown tensor: " + name);
        }
        return it->second;
    }

    const disk_loc & find_disk(const std::string & name, size_t expected_size) {
        ensure_disk();
        auto it = disk.find(name);
        if (it == disk.end()) {
            throw std::runtime_error("tensor not found in GGUF file: " + name);
        }
        if (it->second.size < expected_size) {
            throw std::runtime_error("GGUF tensor size is smaller than live tensor size: " + name);
        }
        return it->second;
    }

    static std::string buffer_name(ggml_tensor * t) {
        if (!t || !t->buffer) {
            return {};
        }
        const char * n = ggml_backend_buffer_name(t->buffer);
        return n ? std::string(n) : std::string();
    }

    static bool is_gpu_tensor(ggml_tensor * t) {
        if (!t || !t->buffer) {
            return false;
        }
        const std::string bn = buffer_name(t);
        if (bn.find("Vulkan") == std::string::npos && bn.find("GPU") == std::string::npos && bn.find("CUDA") == std::string::npos) {
            return false;
        }
        return !ggml_backend_buffer_is_host(t->buffer);
    }

    // Returns the host-accessible mapping pointer of the live GPU tensor and
    // its byte offset within that GPU buffer. Null when not mapped.
    static uint8_t * live_tensor_base(ggml_tensor * t, size_t * offset) {
        if (!t || !t->buffer) {
            return nullptr;
        }
        ggml_backend_buffer_t buf = t->buffer;
        const char * bn = ggml_backend_buffer_name(buf);
        if (!bn || std::string(bn).find("Vulkan") == std::string::npos) {
            if (ggml_backend_buffer_is_host(buf)) {
                return nullptr;
            }
        }
        vk_mapped_ptr_fn fn = get_vk_mapped_ptr_fn();
        if (!fn) {
            return nullptr;
        }
        size_t off = 0;
        void * base = fn(t, &off);
        if (!base) {
            return nullptr;
        }
        if (offset) {
            *offset = off;
        }
        return (uint8_t *) base;
    }

    static bool is_cuda_tensor(ggml_tensor * t) {
        if (!t || !t->buffer) {
            return false;
        }
        return buffer_name(t).rfind("CUDA", 0) == 0;
    }

    static bool live_tensor_accessible(ggml_tensor * t) {
        if (!is_gpu_tensor(t) || !is_editable_type(t->type)) {
            return false;
        }
        if (is_cuda_tensor(t)) {
            return get_cuda_live_copy_fn() != nullptr;
        }
        size_t off = 0;
        return live_tensor_base(t, &off) != nullptr;
    }

    void live_write(ggml_tensor * t, size_t byte_offset, const uint8_t * data, size_t size) {
        if (!is_gpu_tensor(t)) {
            throw std::runtime_error(std::string("refusing to write a non-GPU tensor: ") + ggml_get_name(t));
        }
        const size_t nb = ggml_nbytes(t);
        if (byte_offset > nb || size > nb - byte_offset) {
            throw std::runtime_error("write past end of tensor");
        }
        if (is_cuda_tensor(t)) {
            cuda_live_copy_fn fn = get_cuda_live_copy_fn();
            if (!fn || !fn(t, byte_offset, (void *) data, size, 1)) {
                throw std::runtime_error(std::string("CUDA live write failed: ") + ggml_get_name(t));
            }
            return;
        }
        size_t off = 0;
        uint8_t * base = live_tensor_base(t, &off);
        if (!base) {
            throw std::runtime_error(std::string("tensor live memory is not host-mapped: ") + ggml_get_name(t));
        }
        const auto maps = read_maps();
        if (!in_mapping(maps, base + off + byte_offset, size)) {
            throw std::runtime_error(std::string("tensor memory is not in a GPU device mapping (/dev/dri): ") + ggml_get_name(t));
        }
        memcpy(base + off + byte_offset, data, size);
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }

    void live_read(ggml_tensor * t, size_t byte_offset, uint8_t * dst, size_t size) {
        if (!is_gpu_tensor(t)) {
            throw std::runtime_error(std::string("tensor is not on the GPU: ") + ggml_get_name(t));
        }
        const size_t nb = ggml_nbytes(t);
        if (byte_offset > nb || size > nb - byte_offset) {
            throw std::runtime_error("read past end of tensor");
        }
        if (is_cuda_tensor(t)) {
            cuda_live_copy_fn fn = get_cuda_live_copy_fn();
            if (!fn || !fn(t, byte_offset, (void *) dst, size, 0)) {
                throw std::runtime_error(std::string("CUDA live read failed: ") + ggml_get_name(t));
            }
            return;
        }
        size_t off = 0;
        uint8_t * base = live_tensor_base(t, &off);
        if (!base) {
            throw std::runtime_error(std::string("tensor live memory is not host-mapped: ") + ggml_get_name(t));
        }
        const auto maps = read_maps();
        if (!in_mapping(maps, base + off + byte_offset, size)) {
            throw std::runtime_error(std::string("tensor memory is not in a GPU device mapping (/dev/dri): ") + ggml_get_name(t));
        }
        memcpy(dst, base + off + byte_offset, size);
    }

    static std::vector<map_range> read_maps() {
        std::vector<map_range> out;
        std::ifstream f("/proc/self/maps");
        if (!f) {
            return out;
        }
        std::string line;
        while (std::getline(f, line)) {
            if (line.find("/dev/dri/") == std::string::npos) {
                continue;
            }
            unsigned long long a = 0, b = 0;
            if (sscanf(line.c_str(), "%llx-%llx", &a, &b) != 2) {
                continue;
            }
            map_range r;
            r.start = (uintptr_t) a;
            r.end   = (uintptr_t) b;
            const auto pos = line.find('/');
            if (pos != std::string::npos) {
                r.path = line.substr(pos);
            }
            out.push_back(std::move(r));
        }
        return out;
    }

    static bool in_mapping(const std::vector<map_range> & maps, const void * ptr, size_t bytes) {
        if (!ptr || bytes == 0) {
            return false;
        }
        const uintptr_t a = (uintptr_t) ptr;
        const uintptr_t b = a + bytes;
        for (const auto & m : maps) {
            if (a >= m.start && b <= m.end) {
                return true;
            }
        }
        return false;
    }

    static std::vector<uint8_t> read_file_range(const std::string & path, uint64_t offset, size_t size) {
        if (size == 0) {
            return {};
        }
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            throw std::runtime_error("failed to open model file: " + path);
        }
        f.seekg((std::streamoff) offset, std::ios::beg);
        if (!f) {
            throw std::runtime_error("failed to seek model file: " + path);
        }
        std::vector<uint8_t> out(size);
        f.read((char *) out.data(), (std::streamsize) size);
        if ((size_t) f.gcount() != size) {
            throw std::runtime_error("short read from model file: " + path);
        }
        return out;
    }

    static tensor_sel resolve_selection(ggml_tensor * t, const json & req, bool read_slice, int64_t & col, int64_t & n) {
        if (!t) {
            throw std::runtime_error("tensor is null");
        }
        const int64_t ne0 = t->ne[0];
        const int64_t ne1 = t->ne[1];
        const int64_t ne2 = t->ne[2] * t->ne[3];
        if (ne0 <= 0 || ne1 <= 0 || ne2 <= 0) {
            throw std::runtime_error("tensor has invalid dimensions");
        }
        const size_t blck = ggml_blck_size(t->type);
        if (blck == 0) {
            throw std::runtime_error("unsupported tensor type");
        }
        if (ggml_is_quantized(t->type) && ((size_t) ne0 % blck) != 0) {
            throw std::runtime_error("tensor row is not aligned to its quant block size");
        }

        const std::string scope = json_string(req, "scope", "tensor");
        tensor_sel s;
        if (scope == "tensor") {
            s.row_start = 0;
            s.n_rows    = (size_t) (ne1 * ne2);
        } else if (scope == "row") {
            const int64_t row   = json_int(req, "row", 0);
            const int64_t block = json_int(req, "block", 0);
            if (row < 0 || row >= ne1) {
                throw std::runtime_error("row out of range for tensor");
            }
            if (block < 0 || block >= ne2) {
                throw std::runtime_error("block out of range for tensor");
            }
            s.row_start = (size_t) (row + block * ne1);
            s.n_rows    = 1;
        } else if (scope == "block") {
            const int64_t block = json_int(req, "block", 0);
            if (block < 0 || block >= ne2) {
                throw std::runtime_error("block out of range for tensor");
            }
            s.row_start = (size_t) (block * ne1);
            s.n_rows    = (size_t) ne1;
        } else {
            throw std::runtime_error("unknown scope: " + scope);
        }

        const size_t row_bytes = ggml_row_size(t->type, ne0);
        s.elem_start = s.row_start * (size_t) ne0;
        s.elem_count = s.n_rows * (size_t) ne0;
        s.byte_start = s.row_start * row_bytes;
        s.byte_count = s.n_rows * row_bytes;

        col = 0;
        n   = (int64_t) s.elem_count;
        if (read_slice) {
            col = json_int(req, "col", 0);
            n   = json_int(req, "n", 32);
            if (col < 0) {
                throw std::runtime_error("col must be >= 0");
            }
            if (n < 1) {
                throw std::runtime_error("n must be >= 1");
            }
            if ((size_t) col >= s.elem_count) {
                throw std::runtime_error("col out of range for selection");
            }
            if ((size_t) n > s.elem_count - (size_t) col) {
                n = (int64_t) (s.elem_count - (size_t) col);
            }
            if (n > 4096) {
                n = 4096;
            }
        }
        return s;
    }

    // Dequantize [elem_start, elem_start+count) from the given source pointer
    // (live mapping or a full tensor byte buffer). Used for read-action slices.
    static std::vector<float> dequant_slice(enum ggml_type type, const uint8_t * src, size_t src_bytes,
                                            size_t elem_start, size_t count) {
        if (count == 0) {
            return {};
        }
        const ggml_type_traits * traits = ggml_get_type_traits(type);
        if (!traits) {
            throw std::runtime_error("no type traits for tensor type");
        }
        const size_t blck = traits->blck_size;
        const size_t tsz  = traits->type_size;
        if (blck == 0 || tsz == 0) {
            throw std::runtime_error("unsupported tensor type");
        }
        const size_t first_block = elem_start / blck;
        const size_t last_block  = (elem_start + count - 1) / blck;
        const size_t n_blocks    = last_block - first_block + 1;
        const size_t byte_off    = first_block * tsz;
        const size_t byte_len    = n_blocks * tsz;
        if (byte_off + byte_len > src_bytes) {
            throw std::runtime_error("read past end of tensor");
        }
        if (type == GGML_TYPE_F32) {
            std::vector<float> out(count);
            memcpy(out.data(), src + byte_off + (elem_start - first_block * blck) * sizeof(float), count * sizeof(float));
            return out;
        }
        if (!traits->to_float) {
            throw std::runtime_error(std::string("reading values is not supported for type ") + traits->type_name);
        }
        std::vector<float> out;
        out.reserve(count);
        std::vector<float> block(blck);
        for (size_t b = 0; b < n_blocks; b++) {
            traits->to_float(src + byte_off + b * tsz, block.data(), (int64_t) blck);
            const size_t block_start = (first_block + b) * blck;
            const size_t lo = std::max(elem_start, block_start);
            const size_t hi = std::min(elem_start + count, block_start + blck);
            for (size_t i = lo; i < hi; i++) {
                out.push_back(block[i - block_start]);
            }
        }
        return out;
    }

    static void to_float_chunk(enum ggml_type type, const uint8_t * src, float * dst, size_t elems) {
        if (elems == 0) {
            return;
        }
        if (type == GGML_TYPE_F32) {
            memcpy(dst, src, elems * sizeof(float));
            return;
        }
        const ggml_type_traits * traits = ggml_get_type_traits(type);
        if (!traits || !traits->to_float) {
            throw std::runtime_error("unsupported tensor type for dequantize");
        }
        traits->to_float(src, dst, (int64_t) elems);
    }

    json action_state(llama_model * model, const std::string & model_path) {
        ensure_model(model, model_path);
        const auto maps = read_maps();

        size_t n_editable = 0, n_mapped = 0, n_dev_dri = 0;
        size_t total_bytes = 0, mapped_bytes = 0, dev_dri_bytes = 0;
        std::set<std::string> backends;
        for (const auto & name : tensor_order) {
            ggml_tensor * t = find_tensor(name);
            const size_t nb = ggml_nbytes(t);
            total_bytes += nb;
            backends.insert(buffer_name(t));
            if (is_editable_type(t->type)) {
                n_editable++;
            }
            size_t off = 0;
            uint8_t * base = live_tensor_base(t, &off);
            const bool cuda_live = is_cuda_tensor(t) && get_cuda_live_copy_fn() != nullptr;
            if (base || cuda_live) {
                n_mapped++;
                mapped_bytes += nb;
                if (base && in_mapping(maps, base + off, nb)) {
                    n_dev_dri++;
                    dev_dri_bytes += nb;
                }
            }
        }

        json edited_arr = json::array();
        for (const auto & name : edited) {
            edited_arr.push_back(name);
        }
        json hist_arr = json::array();
        for (const auto & op : history) {
            hist_arr.push_back(json {
                {"description", op.description},
                {"bytes", op.bytes},
            });
        }
        json backend_arr = json::array();
        for (const auto & b : backends) {
            backend_arr.push_back(b);
        }
        std::error_code fsec;
        const auto model_file_bytes = std::filesystem::file_size(cached_path, fsec);
        return json {
            {"model_path", model_path},
            {"model", std::filesystem::path(model_path).filename().string()},
            {"model_file_bytes", fsec ? 0 : (uint64_t) model_file_bytes},
            {"profile_enabled", profile_enabled},
            {"active_profile", active_profile},
            {"profile_applied_on_load", profile_applied_on_load},
            {"profile_error", profile_error},
            {"tensor_count", tensor_order.size()},
            {"editable_tensor_count", n_editable},
            {"total_tensor_bytes", total_bytes},
            {"mapped_tensor_count", n_mapped},
            {"mapped_tensor_bytes", mapped_bytes},
            {"dev_dri_tensor_count", n_dev_dri},
            {"dev_dri_tensor_bytes", dev_dri_bytes},
            {"backends", backend_arr},
            {"edited", edited_arr},
            {"can_undo", !history.empty()},
            {"undo_history", hist_arr},
            {"undo_bytes", history_bytes},
            {"undo_limit_bytes", MAX_UNDO_BYTES},
        };
    }

    json action_tensors(llama_model * model, const std::string & model_path) {
        ensure_model(model, model_path);
        const auto maps = read_maps();
        json arr = json::array();
        for (const auto & name : tensor_order) {
            ggml_tensor * t = find_tensor(name);
            const size_t nb = ggml_nbytes(t);
            size_t off = 0;
            uint8_t * base = live_tensor_base(t, &off);
            const bool cuda_live = is_cuda_tensor(t) && get_cuda_live_copy_fn() != nullptr;
            const bool mapped = base != nullptr || cuda_live;
            const bool dev_dri = base != nullptr && in_mapping(maps, base + off, nb);
            const bool gpu = is_gpu_tensor(t);
            json dims = json::array();
            const int nd = ggml_n_dims(t);
            for (int i = 0; i < nd; i++) {
                dims.push_back((int64_t) t->ne[i]);
            }
            arr.push_back(json {
                {"name", name},
                {"type", ggml_type_name(t->type)},
                {"type_id", (int) t->type},
                {"dims", dims},
                {"n_elements", (int64_t) ggml_nelements(t)},
                {"bytes", nb},
                {"row_bytes", ggml_row_size(t->type, t->ne[0])},
                {"backend", buffer_name(t)},
                {"gpu", gpu},
                {"mapped", mapped},
                {"dev_dri_mapped", dev_dri},
                {"editable", gpu && mapped && is_editable_type(t->type)},
                {"readable", true},
                {"edited", edited.count(name) > 0},
                {"address", base ? hex_ptr(base + off) : (cuda_live ? hex_ptr(t->data) : std::string())},
            });
        }
        return json {
            {"tensor_count", tensor_order.size()},
            {"tensors", arr},
        };
    }

    json action_read(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        const std::string name = json_string(req, "tensor");
        ggml_tensor * t = find_tensor(name);
        const size_t nb = ggml_nbytes(t);
        const size_t row_bytes = ggml_row_size(t->type, t->ne[0]);
        (void) row_bytes;

        int64_t col = 0, n = 0;
        tensor_sel sel = resolve_selection(t, req, true, col, n);
        if (!is_gpu_tensor(t)) {
            throw std::runtime_error("tensor is not on the GPU: " + name);
        }
        const size_t count = (size_t) n;
        const size_t blck = ggml_blck_size(t->type);
        const size_t tsz  = ggml_type_size(t->type);
        const size_t first_block = (size_t) col / blck;
        const size_t last_block  = ((size_t) col + count - 1) / blck;
        const size_t byte_off    = first_block * tsz;
        const size_t byte_len    = (last_block - first_block + 1) * tsz;
        if (sel.byte_start + byte_off + byte_len > nb) {
            throw std::runtime_error("read past end of tensor");
        }
        std::vector<uint8_t> raw(byte_len);
        live_read(t, sel.byte_start + byte_off, raw.data(), byte_len);
        std::vector<float> vals = dequant_slice(t->type, raw.data(), raw.size(),
                                                (size_t) col - first_block * blck, count);

        json values = json::array();
        double mean = 0.0, norm2 = 0.0;
        float mn = 0.0f, mx = 0.0f;
        for (size_t i = 0; i < vals.size(); i++) {
            const float v = vals[i];
            values.push_back((double) v);
            if (i == 0) { mn = mx = v; } else { mn = std::min(mn, v); mx = std::max(mx, v); }
            mean += v;
            norm2 += (double) v * (double) v;
        }
        if (!vals.empty()) {
            mean /= (double) vals.size();
        }
        const bool editable = live_tensor_accessible(t);
        size_t live_off = 0;
        uint8_t * live_base = live_tensor_base(t, &live_off);
        const std::string live_addr = live_base ? hex_ptr(live_base + live_off + sel.byte_start) : hex_ptr((const uint8_t *) t->data + sel.byte_start);
        return json {
            {"tensor", name},
            {"type", ggml_type_name(t->type)},
            {"scope", json_string(req, "scope", "tensor")},
            {"col", col},
            {"n", (int64_t) vals.size()},
            {"values", values},
            {"stats", json {
                {"count", vals.size()},
                {"min", mn},
                {"max", mx},
                {"mean", mean},
                {"norm", std::sqrt(norm2)},
            }},
            {"edited", edited.count(name) > 0},
            {"editable", editable},
            {"address", live_addr},
        };
    }

    void write_bytes_live(ggml_tensor * t, size_t byte_offset, const uint8_t * data, size_t size) {
        live_write(t, byte_offset, data, size);
    }

    void read_bytes_live(ggml_tensor * t, size_t byte_offset, uint8_t * dst, size_t size) {
        live_read(t, byte_offset, dst, size);
    }

    static json step_to_json(const preset_step & s) {
        json j {
            {"tensor", s.tensor},
            {"scope", s.scope},
            {"row", s.row},
            {"block", s.block},
            {"op", s.op},
            {"value", s.value},
        };
        if (s.seeded) {
            j["seed"] = s.seed;
        }
        return j;
    }

    preset_step parse_step(const json & j) {
        if (!j.is_object()) {
            throw std::runtime_error("each step must be a JSON object");
        }
        preset_step s;
        s.tensor = json_string(j, "tensor");
        if (s.tensor.empty()) {
            throw std::runtime_error("step tensor is required");
        }
        s.scope = json_string(j, "scope", "tensor");
        s.row   = json_int(j, "row", 0);
        s.block = json_int(j, "block", 0);
        s.op    = json_string(j, "op", "scale");
        s.value = json_num(j, "value", s.op == "scale" ? 1.0 : 0.0);
        if (j.contains("seed") && !j.at("seed").is_null()) {
            s.seed = json_int(j, "seed", 0);
            s.seeded = true;
        }
        return s;
    }

    tensor_sel step_selection(ggml_tensor * t, const preset_step & s, double * value_out, uint64_t * seed_out) {
        if (!t) {
            throw std::runtime_error("tensor is null");
        }
        if (!is_editable_type(t->type)) {
            throw std::runtime_error(std::string("tensor type is not editable: ") + ggml_type_name(t->type));
        }
        int64_t dummy_col = 0, dummy_n = 0;
        json sj {
            {"scope", s.scope},
            {"row", s.row},
            {"block", s.block},
        };
        tensor_sel sel = resolve_selection(t, sj, false, dummy_col, dummy_n);
        if (value_out) {
            double v = s.value;
            if (s.op == "zero") v = 0.0;
            if (s.op == "noise" && v == 0.0) v = 0.01;
            *value_out = v;
        }
        if (seed_out) {
            if (s.seeded) {
                *seed_out = (uint64_t) s.seed;
            } else {
                *seed_out = (uint64_t) std::random_device{}();
            }
        }
        return sel;
    }

    void recompute_edited() {
        edited.clear();
        for (const auto & op : history) {
            for (const auto & part : op.parts) {
                edited.insert(part.name);
            }
        }
    }

    void erase_history_where(const std::function<bool(const undo_op &)> & pred) {
        std::vector<undo_op> kept;
        size_t kept_bytes = 0;
        for (auto & op : history) {
            if (pred(op)) {
                continue;
            }
            kept_bytes += op.bytes;
            kept.push_back(std::move(op));
        }
        history = std::move(kept);
        history_bytes = kept_bytes;
    }

    // Write one edit to a selected region in the tensor's own format, exactly,
    // using the same quantizer as the existing op action.
    void write_operation(ggml_tensor * t, const tensor_sel & sel, const std::string & op, double value, uint64_t seed) {
        const size_t nb = ggml_nbytes(t);
        const int64_t ne0 = t->ne[0];
        const size_t row_bytes = ggml_row_size(t->type, (int64_t) ne0);
        if (sel.byte_start + sel.byte_count > nb) {
            throw std::runtime_error("selection is out of tensor bounds");
        }
        const size_t max_chunk_bytes = 32ull * 1024ull * 1024ull;
        size_t chunk_rows = std::max<size_t>(1, max_chunk_bytes / std::max<size_t>(1, row_bytes));
        if (chunk_rows > sel.n_rows) {
            chunk_rows = sel.n_rows;
        }
        std::mt19937_64 rng(seed);
        std::normal_distribution<double> dist(0.0, 1.0);
        size_t rows_done = 0;
        while (rows_done < sel.n_rows) {
            const size_t rows_this = std::min(chunk_rows, sel.n_rows - rows_done);
            const size_t elems_this = rows_this * (size_t) ne0;
            const size_t bytes_this = rows_this * row_bytes;
            const size_t byte_off = sel.byte_start + rows_done * row_bytes;
            std::vector<uint8_t> src_bytes(bytes_this);
            live_read(t, byte_off, src_bytes.data(), bytes_this);
            std::vector<float> f32(elems_this);
            to_float_chunk(t->type, src_bytes.data(), f32.data(), elems_this);
            for (size_t i = 0; i < elems_this; i++) {
                const double x = (double) f32[i];
                double y = x;
                if (op == "scale") y = x * value;
                else if (op == "set") y = value;
                else if (op == "add") y = x + value;
                else if (op == "zero") y = 0.0;
                else if (op == "noise") y = x + value * dist(rng);
                else throw std::runtime_error("unknown op: " + op);
                f32[i] = (float) y;
            }
            std::vector<float> qw;
            if (ggml_quantize_requires_imatrix(t->type)) qw.assign((size_t) ne0, 1.0f);
            std::vector<uint8_t> quantized(bytes_this);
            const size_t qbytes = ggml_quantize_chunk(t->type, f32.data(), quantized.data(), 0,
                                                      (int64_t) rows_this, ne0, qw.empty() ? nullptr : qw.data());
            if (qbytes != bytes_this) {
                throw std::runtime_error("quantize size mismatch");
            }
            live_write(t, byte_off, quantized.data(), bytes_this);
            rows_done += rows_this;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }

    json action_op(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        const std::string name = json_string(req, "tensor");
        ggml_tensor * t = find_tensor(name);
        if (!is_editable_type(t->type)) {
            throw std::runtime_error(std::string("tensor type is not editable: ") + ggml_type_name(t->type));
        }
        const std::string op = json_string(req, "op");
        const bool track = json_bool(req, "track", true);
        const bool from_disk = json_bool(req, "from_disk", false);

        int64_t dummy_col = 0, dummy_n = 0;
        tensor_sel sel = resolve_selection(t, req, false, dummy_col, dummy_n);
        const size_t nb = ggml_nbytes(t);
        const int64_t ne0 = t->ne[0];
        const size_t row_bytes = ggml_row_size(t->type, (int64_t) ne0);
        if (sel.byte_start + sel.byte_count > nb) {
            throw std::runtime_error("selection is out of tensor bounds");
        }

        const disk_loc * loc = nullptr;
        if (from_disk) {
            loc = &find_disk(name, nb);
        }

        double value = json_num(req, "value", op == "scale" ? 1.0 : 0.0);
        uint64_t seed = 0;
        bool seeded = false;
        if (op == "noise") {
            if (req.contains("seed") && !req.at("seed").is_null()) {
                seed = (uint64_t) json_int(req, "seed", 0);
                seeded = true;
            } else {
                seed = (uint64_t) std::random_device{}();
            }
            if (value == 0.0) {
                value = 0.01;
            }
        }
        if (op == "zero") {
            value = 0.0;
        }
        if (op != "scale" && op != "add" && op != "set" && op != "zero" && op != "noise") {
            throw std::runtime_error("unknown op: " + op);
        }

        // Read old bytes (for undo) before writing anything.
        std::vector<uint8_t> old_bytes;
        if (track) {
            if (sel.byte_count == 0 || sel.byte_count > MAX_UNDO_BYTES || history_bytes + sel.byte_count > MAX_UNDO_BYTES) {
                throw std::runtime_error("edit is too large for the undo history; use a row or block scope, or restore/undo first");
            }
            old_bytes.resize(sel.byte_count);
            read_bytes_live(t, sel.byte_start, old_bytes.data(), sel.byte_count);
        }

        const size_t blck = ggml_blck_size(t->type);
        const size_t tsz  = ggml_type_size(t->type);
        const size_t n_elems = sel.elem_count;
        const size_t max_chunk_bytes = 32ull * 1024ull * 1024ull;
        size_t chunk_rows = std::max<size_t>(1, max_chunk_bytes / std::max<size_t>(1, row_bytes));
        if (chunk_rows > sel.n_rows) {
            chunk_rows = sel.n_rows;
        }

        std::mt19937_64 rng(seed);
        std::normal_distribution<double> dist(0.0, 1.0);

        size_t rows_done = 0;
        while (rows_done < sel.n_rows) {
            const size_t rows_this = std::min(chunk_rows, sel.n_rows - rows_done);
            const size_t elems_this = rows_this * (size_t) ne0;
            const size_t bytes_this = rows_this * row_bytes;
            const size_t byte_off = sel.byte_start + rows_done * row_bytes;

            std::vector<uint8_t> src_bytes;
            const uint8_t * src_ptr = nullptr;
            if (from_disk) {
                src_bytes = read_file_range(loc->path, loc->offset + byte_off, bytes_this);
                src_ptr = src_bytes.data();
            } else {
                src_bytes.resize(bytes_this);
                live_read(t, byte_off, src_bytes.data(), bytes_this);
                src_ptr = src_bytes.data();
            }

            std::vector<float> f32(elems_this);
            to_float_chunk(t->type, src_ptr, f32.data(), elems_this);
            for (size_t i = 0; i < elems_this; i++) {
                const double x = (double) f32[i];
                double y = x;
                switch (op[0]) {
                    case 's': // scale or set
                        if (op == "scale") y = x * value;
                        else y = value;
                        break;
                    case 'a': // add
                        y = x + value;
                        break;
                    case 'z': // zero
                        y = 0.0;
                        break;
                    case 'n': // noise
                        y = x + value * dist(rng);
                        break;
                    default:
                        throw std::runtime_error("unknown op: " + op);
                }
                f32[i] = (float) y;
            }

            std::vector<float> qw;
            if (ggml_quantize_requires_imatrix(t->type)) qw.assign((size_t) ne0, 1.0f);
            std::vector<uint8_t> quantized(bytes_this);
            const size_t qbytes = ggml_quantize_chunk(t->type, f32.data(), quantized.data(), 0,
                                                      (int64_t) rows_this, ne0, qw.empty() ? nullptr : qw.data());
            if (qbytes != bytes_this) {
                throw std::runtime_error("quantize size mismatch");
            }
            live_write(t, byte_off, quantized.data(), bytes_this);
            rows_done += rows_this;
        }
        (void) blck;
        (void) tsz;
        (void) n_elems;
        std::atomic_thread_fence(std::memory_order_seq_cst);

        if (track) {
            undo_op u;
            u.description = op + " " + name + " (" + json_string(req, "scope", "tensor") + ")";
            u.bytes = sel.byte_count;
            preset_step st;
            st.tensor = name;
            st.scope = json_string(req, "scope", "tensor");
            st.row = json_int(req, "row", 0);
            st.block = json_int(req, "block", 0);
            st.op = op;
            st.value = value;
            if (op == "noise") { st.seeded = true; st.seed = (int64_t) seed; }
            u.ops.push_back(st);
            undo_part part;
            part.name = name;
            part.byte_offset = sel.byte_start;
            part.old_bytes = std::move(old_bytes);
            u.parts.push_back(std::move(part));
            history.push_back(std::move(u));
            history_bytes += sel.byte_count;
            edited.insert(name);
        }

        json out {
            {"changed", true},
            {"tensor", name},
            {"op", op},
            {"scope", json_string(req, "scope", "tensor")},
            {"bytes_written", sel.byte_count},
            {"tracked", track},
            {"edited", edited.count(name) > 0},
            {"can_undo", !history.empty()},
        };
        if (op == "noise") {
            out["seed"] = (int64_t) seed;
            out["seeded"] = seeded;
        }
        return out;
    }

    std::vector<expert_layer_info> find_expert_layers(int & n_experts_out) {
        std::map<int, std::map<std::string, std::string>> by_layer;
        static const std::regex re(R"(^blk\.([0-9]+)\.ffn_(gate|up|down)_exps\.weight$)");
        for (const auto & name : tensor_order) {
            std::smatch m;
            if (!std::regex_match(name, m, re)) {
                continue;
            }
            by_layer[std::stoi(m[1].str())][m[2].str()] = name;
        }
        std::vector<expert_layer_info> layers;
        n_experts_out = 0;
        for (const auto & kv : by_layer) {
            const auto & kinds = kv.second;
            if (!kinds.count("gate") || !kinds.count("up") || !kinds.count("down")) {
                continue;
            }
            int n_exp = -1;
            bool ok = true;
            for (const char * kind : {"gate", "up", "down"}) {
                ggml_tensor * t = find_tensor(kinds.at(kind));
                if (t->ne[2] <= 1 || t->ne[3] != 1) {
                    ok = false;
                    break;
                }
                if (n_exp < 0) n_exp = (int) t->ne[2];
                else if (n_exp != (int) t->ne[2]) ok = false;
            }
            if (!ok) {
                continue;
            }
            expert_layer_info info;
            info.layer = kv.first;
            info.n_experts = n_exp;
            info.tensors.push_back({"gate", kinds.at("gate")});
            info.tensors.push_back({"up", kinds.at("up")});
            info.tensors.push_back({"down", kinds.at("down")});
            layers.push_back(std::move(info));
            if (n_experts_out == 0) n_experts_out = n_exp;
        }
        return layers;
    }

    std::vector<expert_part> expert_parts(const expert_layer_info & layer, int expert) {
        if (expert < 0 || expert >= layer.n_experts) {
            throw std::runtime_error("expert index out of range for layer");
        }
        std::vector<expert_part> parts;
        for (const auto & kt : layer.tensors) {
            ggml_tensor * t = find_tensor(kt.second);
            if (!is_editable_type(t->type)) {
                throw std::runtime_error(std::string("expert tensor type is not editable: ") + kt.second + " (" + ggml_type_name(t->type) + ")");
            }
            if (!is_gpu_tensor(t)) {
                throw std::runtime_error("expert tensor is not on the GPU: " + kt.second);
            }
            expert_part p;
            p.tensor = kt.second;
            p.kind   = kt.first;
            p.t = t;
            p.rows_per_expert = t->ne[1];
            p.sel = selection_for_rows(t, (size_t) expert * (size_t) t->ne[1], (size_t) t->ne[1]);
            parts.push_back(std::move(p));
        }
        return parts;
    }

    static json expert_part_json(const expert_part & p, int expert) {
        return json {
            {"tensor", p.tensor},
            {"kind", p.kind},
            {"type", ggml_type_name(p.t->type)},
            {"dims", json::array({p.t->ne[0], p.t->ne[1], p.t->ne[2]})},
            {"scope", "block"},
            {"row", 0},
            {"block", expert},
            {"row_start", (int64_t) p.sel.row_start},
            {"n_rows", (int64_t) p.sel.n_rows},
            {"byte_start", (int64_t) p.sel.byte_start},
            {"byte_count", (int64_t) p.sel.byte_count},
            {"row_bytes", ggml_row_size(p.t->type, p.t->ne[0])},
            {"n_elements", (int64_t) p.sel.elem_count},
        };
    }

    json action_experts(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        int n_experts = 0;
        auto layers = find_expert_layers(n_experts);
        if (layers.empty()) {
            return json {
                {"is_moe", false},
                {"message", "This model is not a mixture-of-experts (MoE) model: no per-layer ffn_gate_exps/ffn_up_exps/ffn_down_exps expert tensors were found, so expert pruning does not apply."},
                {"layers", json::array()},
            };
        }
        json layers_json = json::array();
        for (const auto & info : layers) {
            json tensors_json = json::array();
            for (const auto & kt : info.tensors) {
                ggml_tensor * t = find_tensor(kt.second);
                tensors_json.push_back(json {
                    {"kind", kt.first},
                    {"tensor", kt.second},
                    {"type", ggml_type_name(t->type)},
                    {"dims", json::array({t->ne[0], t->ne[1], t->ne[2]})},
                    {"rows_per_expert", (int64_t) t->ne[1]},
                    {"row_bytes", ggml_row_size(t->type, t->ne[0])},
                    {"expert_bytes", (int64_t) t->ne[1] * ggml_row_size(t->type, t->ne[0])},
                    {"expert_elements", (int64_t) t->ne[0] * t->ne[1]},
                });
            }
            layers_json.push_back(json {
                {"layer", info.layer},
                {"n_experts", info.n_experts},
                {"tensors", tensors_json},
            });
        }
        json out {
            {"is_moe", true},
            {"message", ""},
            {"expert_count", n_experts},
            {"layer_count", (int) layers.size()},
            {"layers", layers_json},
            {"off_count", (int) experts_off.size()},
            {"layers_off", json::array()},
        };
        json loff = json::array();
        for (const auto & le : experts_off) {
            loff.push_back(json {{"layer", le.first}, {"expert", le.second}});
        }
        out["layers_off"] = loff;
        if (req.contains("layer") && !req.at("layer").is_null()) {
            const int layer_id = (int) json_int(req, "layer", 0);
            auto it = std::find_if(layers.begin(), layers.end(), [&](const expert_layer_info & l) { return l.layer == layer_id; });
            if (it == layers.end()) {
                throw std::runtime_error("layer has no MoE expert tensors");
            }
            json experts = json::array();
            for (int e = 0; e < it->n_experts; e++) {
                auto parts = expert_parts(*it, e);
                json pj = json::array();
                for (const auto & p : parts) {
                    pj.push_back(expert_part_json(p, e));
                }
                experts.push_back(json {
                    {"expert", e},
                    {"enabled", experts_off.count({layer_id, e}) == 0},
                    {"parts", pj},
                });
            }
            out["selected_layer"] = layer_id;
            out["experts"] = experts;
        }
        return out;
    }

    json action_expert_set(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        int n_experts = 0;
        auto layers = find_expert_layers(n_experts);
        if (layers.empty()) {
            throw std::runtime_error("this model is not a MoE model; expert pruning does not apply");
        }
        const int layer_id = (int) json_int(req, "layer", -1);
        const int expert = (int) json_int(req, "expert", -1);
        const bool enabled = json_bool(req, "enabled", false);
        auto it = std::find_if(layers.begin(), layers.end(), [&](const expert_layer_info & l) { return l.layer == layer_id; });
        if (it == layers.end()) {
            throw std::runtime_error("layer has no MoE expert tensors");
        }
        auto parts = expert_parts(*it, expert);
        const auto key = std::make_pair(layer_id, expert);
        const bool is_off = experts_off.count(key) > 0;
        json parts_json = json::array();
        size_t weights_touched = 0;
        size_t bytes_touched = 0;
        for (const auto & p : parts) {
            parts_json.push_back(expert_part_json(p, expert));
            weights_touched += p.sel.elem_count;
            bytes_touched += p.sel.byte_count;
        }
        if (!enabled && is_off) {
            return json {
                {"changed", false}, {"layer", layer_id}, {"expert", expert}, {"enabled", false},
                {"weights_touched", weights_touched}, {"bytes_touched", bytes_touched}, {"parts", parts_json},
                {"can_undo", !history.empty()}, {"undo_bytes", history_bytes},
            };
        }
        if (enabled && !is_off) {
            return json {
                {"changed", false}, {"layer", layer_id}, {"expert", expert}, {"enabled", true},
                {"weights_touched", weights_touched}, {"bytes_touched", bytes_touched}, {"parts", parts_json},
                {"can_undo", !history.empty()}, {"undo_bytes", history_bytes},
            };
        }
        if (!enabled) {
            if (bytes_touched == 0 || history_bytes + bytes_touched > MAX_UNDO_BYTES) {
                throw std::runtime_error("expert cut is too large for the undo history; undo or restore other edits first");
            }
            undo_op u;
            u.description = "expert off blk." + std::to_string(layer_id) + " expert " + std::to_string(expert);
            u.kind = "expert";
            u.expert_layer = layer_id;
            u.expert_index = expert;
            for (const auto & p : parts) {
                undo_part part;
                part.name = p.tensor;
                part.byte_offset = p.sel.byte_start;
                part.old_bytes.resize(p.sel.byte_count);
                read_bytes_live(p.t, p.sel.byte_start, part.old_bytes.data(), p.sel.byte_count);
                u.parts.push_back(std::move(part));
            }
            for (const auto & p : parts) {
                write_operation(p.t, p.sel, "zero", 0.0, 0);
            }
            u.bytes = bytes_touched;
            history.push_back(std::move(u));
            history_bytes += bytes_touched;
            for (const auto & p : parts) {
                edited.insert(p.tensor);
            }
            experts_off.insert(key);
            return json {
                {"changed", true}, {"layer", layer_id}, {"expert", expert}, {"enabled", false},
                {"weights_touched", weights_touched}, {"bytes_touched", bytes_touched}, {"parts", parts_json},
                {"can_undo", !history.empty()}, {"undo_bytes", history_bytes}, {"description", "expert off blk." + std::to_string(layer_id) + " expert " + std::to_string(expert)},
            };
        }
        // enabling: restore the exact file bytes and drop the matching cut from undo history
        for (const auto & p : parts) {
            copy_disk_range_to_live(p.t, p.tensor, p.sel.byte_start, p.sel.byte_count);
        }
        erase_history_where([&](const undo_op & op) {
            if (op.kind != "expert" || op.expert_layer != layer_id || op.expert_index != expert) {
                return false;
            }
            return true;
        });
        recompute_edited();
        experts_off.erase(key);
        return json {
            {"changed", true}, {"layer", layer_id}, {"expert", expert}, {"enabled", true},
            {"weights_touched", weights_touched}, {"bytes_touched", bytes_touched}, {"parts", parts_json},
            {"can_undo", !history.empty()}, {"undo_bytes", history_bytes}, {"description", "expert on blk." + std::to_string(layer_id) + " expert " + std::to_string(expert)},
        };
    }

    preset_def * find_preset(const std::string & id) {
        for (auto & p : presets) {
            if (p.id == id) return &p;
        }
        return nullptr;
    }

    json preset_json(const preset_def & p) {
        json steps = json::array();
        size_t weights_touched = 0, bytes_touched = 0;
        for (const auto & s : p.steps) {
            steps.push_back(step_to_json(s));
            ggml_tensor * t = find_tensor(s.tensor);
            double v = 0.0; uint64_t sd = 0;
            tensor_sel sel = step_selection(t, s, &v, &sd);
            weights_touched += sel.elem_count;
            bytes_touched += sel.byte_count;
        }
        return json {
            {"id", p.id},
            {"name", p.name},
            {"steps", steps},
            {"weights_touched", weights_touched},
            {"bytes_touched", bytes_touched},
            {"active", active_preset == p.id && !active_random},
            {"measurement", p.measurement},
        };
    }

    json action_presets(llama_model * model, const std::string & model_path) {
        ensure_model(model, model_path);
        json arr = json::array();
        for (const auto & p : presets) {
            arr.push_back(preset_json(p));
        }
        return json {
            {"presets", arr},
            {"active_preset", active_preset},
            {"active_random", active_random},
            {"edited", edited.size()},
            {"can_undo", !history.empty()},
        };
    }

    json action_preset_save(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        const std::string name = json_string(req, "name");
        if (name.empty()) {
            throw std::runtime_error("preset name is required");
        }
        if (!req.contains("steps") || !req.at("steps").is_array() || req.at("steps").empty()) {
            throw std::runtime_error("preset needs at least one step");
        }
        preset_def p;
        const std::string id = json_string(req, "id");
        if (!id.empty()) {
            if (!find_preset(id)) {
                throw std::runtime_error("unknown preset: " + id);
            }
            if (active_preset == id || active_random) {
                throw std::runtime_error("turn off the active preset before changing it");
            }
            p.id = id;
        } else {
            p.id = "p" + std::to_string(++preset_seq);
        }
        p.name = name;
        for (const auto & sj : req.at("steps")) {
            preset_step s = parse_step(sj);
            ggml_tensor * t = find_tensor(s.tensor);
            if (!is_gpu_tensor(t)) {
                throw std::runtime_error("preset step tensor is not on the GPU: " + s.tensor);
            }
            double v = 0.0; uint64_t sd = 0;
            step_selection(t, s, &v, &sd);
            if (s.op != "scale" && s.op != "add" && s.op != "set" && s.op != "zero" && s.op != "noise") {
                throw std::runtime_error("unknown preset step op: " + s.op);
            }
            p.steps.push_back(std::move(s));
        }
        preset_def * existing = find_preset(p.id);
        if (existing) {
            p.measurement = existing->measurement;
            *existing = p;
        } else {
            presets.push_back(p);
        }
        return json {{"preset", preset_json(p)}, {"presets", action_presets(model, model_path)}};
    }

    json action_preset_delete(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        const std::string id = json_string(req, "id");
        if (id == active_preset || (active_random && !id.empty())) {
            throw std::runtime_error("turn off the active preset before deleting it");
        }
        auto it = std::remove_if(presets.begin(), presets.end(), [&](const preset_def & p) { return p.id == id; });
        if (it == presets.end()) {
            throw std::runtime_error("unknown preset: " + id);
        }
        presets.erase(it, presets.end());
        return action_presets(model, model_path);
    }

    // Apply a list of steps as one tracked operation; validates history room before writing.
    json apply_steps_tracked(const std::vector<preset_step> & steps, const std::string & description,
                             const std::string & kind, const std::string & preset_id, size_t & weights_out) {
        size_t bytes_total = 0;
        weights_out = 0;
        struct resolved { ggml_tensor * t; tensor_sel sel; preset_step s; };
        std::vector<resolved> rs;
        for (const auto & s : steps) {
            ggml_tensor * t = find_tensor(s.tensor);
            double v = 0.0; uint64_t sd = 0;
            tensor_sel sel = step_selection(t, s, &v, &sd);
            if (s.op != "scale" && s.op != "add" && s.op != "set" && s.op != "zero" && s.op != "noise") {
                throw std::runtime_error("unknown op: " + s.op);
            }
            bytes_total += sel.byte_count;
            weights_out += sel.elem_count;
            rs.push_back({t, sel, s});
        }
        if (bytes_total == 0 || history_bytes + bytes_total > MAX_UNDO_BYTES) {
            throw std::runtime_error("edit is too large for the undo history; undo or restore other edits first");
        }
        undo_op u;
        u.description = description;
        u.kind = kind;
        u.preset_id = preset_id;
        u.ops = steps;
        for (const auto & r : rs) {
            undo_part part;
            part.name = r.s.tensor;
            part.byte_offset = r.sel.byte_start;
            part.old_bytes.resize(r.sel.byte_count);
            read_bytes_live(r.t, r.sel.byte_start, part.old_bytes.data(), r.sel.byte_count);
            u.parts.push_back(std::move(part));
        }
        for (const auto & r : rs) {
            double v = r.s.value;
            if (r.s.op == "zero") v = 0.0;
            if (r.s.op == "noise" && v == 0.0) v = 0.01;
            uint64_t sd = r.s.seeded ? (uint64_t) r.s.seed : (uint64_t) std::random_device{}();
            write_operation(r.t, r.sel, r.s.op, v, sd);
        }
        u.bytes = bytes_total;
        history.push_back(std::move(u));
        history_bytes += bytes_total;
        for (const auto & r : rs) {
            edited.insert(r.s.tensor);
        }
        return json {{"weights_touched", weights_out}, {"bytes_written", bytes_total}, {"steps", steps.size()}};
    }

    void restore_steps_to_disk(const std::vector<preset_step> & steps) {
        for (const auto & s : steps) {
            ggml_tensor * t = find_tensor(s.tensor);
            double v = 0.0; uint64_t sd = 0;
            tensor_sel sel = step_selection(t, s, &v, &sd);
            copy_disk_range_to_live(t, s.tensor, sel.byte_start, sel.byte_count);
        }
    }

    json action_preset_apply(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        const std::string id = json_string(req, "id");
        const bool enabled = json_bool(req, "enabled", true);
        if (enabled) {
            preset_def * p = find_preset(id);
            if (!p) throw std::runtime_error("unknown preset: " + id);
            if (!edited.empty()) {
                throw std::runtime_error("other edited weights are present; turn them off first");
            }
            size_t weights = 0;
            json applied = apply_steps_tracked(p->steps, "preset: " + p->name, "preset", p->id, weights);
            active_preset = p->id;
            active_random = false;
            return json {
                {"changed", true}, {"enabled", true}, {"id", p->id},
                {"weights_touched", weights}, {"applied", applied},
                {"presets", action_presets(model, model_path)},
                {"can_undo", !history.empty()}, {"undo_bytes", history_bytes},
            };
        }
        if (!active_random && (active_preset.empty() || (!id.empty() && id != active_preset))) {
            return json {{"changed", false}, {"enabled", false}, {"presets", action_presets(model, model_path)}};
        }
        std::vector<preset_step> steps;
        std::string desc;
        if (active_random) {
            steps = active_random_steps;
            desc = "random";
        } else {
            preset_def * p = find_preset(active_preset);
            if (p) steps = p->steps;
            desc = active_preset;
        }
        restore_steps_to_disk(steps);
        if (active_random) {
            erase_history_where([](const undo_op & op) { return op.kind == "random"; });
        } else {
            const std::string pid = active_preset;
            erase_history_where([&](const undo_op & op) { return op.kind == "preset" && op.preset_id == pid; });
        }
        recompute_edited();
        active_preset.clear();
        active_random = false;
        active_random_steps.clear();
        return json {
            {"changed", true}, {"enabled", false},
            {"presets", action_presets(model, model_path)},
            {"can_undo", !history.empty()}, {"undo_bytes", history_bytes},
        };
    }

    std::vector<preset_step> make_random_steps(const std::vector<preset_step> & base, uint64_t seed, json * seed_used) {
        std::mt19937_64 rng(seed);
        std::vector<preset_step> out;
        for (const auto & s : base) {
            ggml_tensor * t = find_tensor(s.tensor);
            preset_step r = s;
            if (s.scope == "row") {
                if (t->ne[1] > 1) {
                    int64_t nr = (int64_t)(rng() % (uint64_t) t->ne[1]);
                    if (nr == s.row) nr = (nr + 1) % t->ne[1];
                    r.row = nr;
                }
            } else if (s.scope == "block") {
                if (t->ne[2] > 1) {
                    int64_t nb = (int64_t)(rng() % (uint64_t) t->ne[2]);
                    if (nb == s.block) nb = (nb + 1) % t->ne[2];
                    r.block = nb;
                }
            } else {
                // full-tensor preset: same number of weights with random noise
                r.op = "noise";
                r.value = 0.01;
            }
            if (r.op == "noise") {
                r.seeded = true;
                r.seed = (int64_t)(rng() & 0x7fffffff);
            }
            out.push_back(r);
        }
        if (seed_used) *seed_used = seed;
        return out;
    }

    json action_preset_random(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        const std::string id = json_string(req, "id");
        const bool enabled = json_bool(req, "enabled", true);
        if (enabled) {
            preset_def * p = find_preset(id);
            if (!p) throw std::runtime_error("unknown preset: " + id);
            if (!edited.empty()) {
                throw std::runtime_error("other edited weights are present; turn them off first");
            }
            uint64_t seed = (uint64_t) std::random_device{}();
            auto rsteps = make_random_steps(p->steps, seed, nullptr);
            size_t weights = 0;
            size_t bytes_total = 0;
            for (const auto & s : rsteps) {
                ggml_tensor * t = find_tensor(s.tensor);
                double v = 0.0; uint64_t sd = 0;
                tensor_sel sel = step_selection(t, s, &v, &sd);
                bytes_total += sel.byte_count;
                weights += sel.elem_count;
            }
            if (bytes_total == 0 || history_bytes + bytes_total > MAX_UNDO_BYTES) {
                throw std::runtime_error("random baseline is too large for the undo history");
            }
            json applied = apply_steps_tracked(rsteps, "random baseline for: " + p->name, "random", p->id, weights);
            active_random = true;
            active_preset.clear();
            active_random_steps = rsteps;
            json rj = json::array();
            for (const auto & s : rsteps) rj.push_back(step_to_json(s));
            return json {
                {"changed", true}, {"enabled", true}, {"id", p->id}, {"random_seed", (int64_t) seed},
                {"weights_touched", weights}, {"bytes_written", bytes_total}, {"steps", rj},
                {"applied", applied}, {"presets", action_presets(model, model_path)},
                {"can_undo", !history.empty()}, {"undo_bytes", history_bytes},
            };
        }
        if (!active_random) {
            return json {{"changed", false}, {"enabled", false}, {"presets", action_presets(model, model_path)}};
        }
        restore_steps_to_disk(active_random_steps);
        erase_history_where([](const undo_op & op) { return op.kind == "random"; });
        recompute_edited();
        active_random = false;
        active_random_steps.clear();
        return json {
            {"changed", true}, {"enabled", false},
            {"presets", action_presets(model, model_path)},
            {"can_undo", !history.empty()}, {"undo_bytes", history_bytes},
        };
    }

    json action_preset_note_measure(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        const std::string id = json_string(req, "id");
        preset_def * p = find_preset(id);
        if (!p) throw std::runtime_error("unknown preset: " + id);
        p->measurement = req.contains("measurement") ? req.at("measurement") : json::object();
        return json {{"ok", true}, {"preset", preset_json(*p)}};
    }

    static std::vector<double> solve_system(std::vector<std::vector<double>> A, std::vector<double> b) {
        const int n = (int) b.size();
        for (int col = 0; col < n; col++) {
            int piv = col;
            for (int r = col + 1; r < n; r++) {
                if (std::fabs(A[r][col]) > std::fabs(A[piv][col])) piv = r;
            }
            if (std::fabs(A[piv][col]) < 1e-15) {
                throw std::runtime_error("steering linear system is singular; add more example pairs or vary them");
            }
            std::swap(A[col], A[piv]);
            std::swap(b[col], b[piv]);
            for (int r = col + 1; r < n; r++) {
                const double f = A[r][col] / A[col][col];
                if (f == 0.0) continue;
                for (int c = col; c < n; c++) A[r][c] -= f * A[col][c];
                b[r] -= f * b[col];
            }
        }
        std::vector<double> x(n);
        for (int i = n - 1; i >= 0; i--) {
            double s = b[i];
            for (int j = i + 1; j < n; j++) s -= A[i][j] * x[j];
            x[i] = s / A[i][i];
        }
        return x;
    }

    // Reference solve: a.h ~ 1 on inside states, ~ 0 on outside states, shrunk
    // against the outside states as background. No background library is used.
    static std::vector<double> resolve_direction(const std::vector<std::vector<double>> & HD,
                                                 const std::vector<std::vector<double>> & HF) {
        const size_t p = HD[0].size();
        const size_t nh = HD.size(), nf = HF.size();
        const size_t k = nh + nf;
        std::vector<std::vector<double>> K;
        K.reserve(k);
        for (const auto & h : HD) K.push_back(h);
        for (const auto & h : HF) K.push_back(h);
        double sum2 = 0.0;
        for (const auto & h : HF) for (double v : h) sum2 += v * v;
        const double tau = sum2 / ((double) nf * (double) p);
        if (!(tau > 0.0)) throw std::runtime_error("outside hidden states are all zero");
        const double al = 0.1 * tau;
        const double be = 0.7 / (double) nf;
        std::vector<std::vector<double>> G(nf, std::vector<double>(nf, 0.0));
        for (size_t i = 0; i < nf; i++) for (size_t j = 0; j < nf; j++) {
            double s = 0.0;
            for (size_t d = 0; d < p; d++) s += HF[i][d] * HF[j][d];
            G[i][j] = s;
        }
        std::vector<std::vector<double>> A(nf, std::vector<double>(nf, 0.0));
        for (size_t i = 0; i < nf; i++) for (size_t j = 0; j < nf; j++) {
            A[i][j] = G[i][j] / al + (i == j ? 1.0 / be : 0.0);
        }
        // CK = cinv(K): k x p
        std::vector<std::vector<double>> CK(k, std::vector<double>(p, 0.0));
        for (size_t i = 0; i < k; i++) {
            std::vector<double> rhs(nf, 0.0);
            for (size_t j = 0; j < nf; j++) {
                double s = 0.0;
                for (size_t d = 0; d < p; d++) s += HF[j][d] * K[i][d];
                rhs[j] = s / al;
            }
            std::vector<double> S = solve_system(A, rhs);
            for (size_t d = 0; d < p; d++) {
                double corr = 0.0;
                for (size_t j = 0; j < nf; j++) corr += S[j] * HF[j][d];
                CK[i][d] = K[i][d] / al - corr / al;
            }
        }
        std::vector<std::vector<double>> M(k, std::vector<double>(k, 0.0));
        for (size_t i = 0; i < k; i++) for (size_t j = 0; j < k; j++) {
            double s = 0.0;
            for (size_t d = 0; d < p; d++) s += K[i][d] * CK[j][d];
            M[i][j] = s;
        }
        double trace = 0.0;
        for (size_t i = 0; i < k; i++) trace += M[i][i];
        const double reg = 0.1 * trace / (double) k;
        std::vector<std::vector<double>> Ms = M;
        for (size_t i = 0; i < k; i++) Ms[i][i] += reg;
        std::vector<double> y(k, 0.0);
        for (size_t i = 0; i < nh; i++) y[i] = 1.0;
        std::vector<double> c = solve_system(Ms, y);
        std::vector<double> a(p, 0.0);
        for (size_t d = 0; d < p; d++) {
            double s = 0.0;
            for (size_t i = 0; i < k; i++) s += CK[i][d] * c[i];
            a[d] = s;
        }
        return a;
    }

    static double dot_vec(const std::vector<double> & a, const std::vector<double> & b) {
        double s = 0.0;
        for (size_t i = 0; i < a.size(); i++) s += a[i] * b[i];
        return s;
    }

    json steering_json(const steering_def & s) {
        return json {
            {"id", s.id},
            {"name", s.name},
            {"inside", s.inside},
            {"outside", s.outside},
            {"target", s.target},
            {"target_token", s.target_token},
            {"beta", s.beta},
            {"measures", s.measures},
            {"test", s.test},
            {"questions", s.questions},
            {"ready", s.ready},
            {"enabled", steering_enabled.count(s.id) > 0},
        };
    }

    json action_steering_state(llama_model * model, const std::string & model_path) {
        ensure_model(model, model_path);
        json arr = json::array();
        for (const auto & s : steerings) arr.push_back(steering_json(s));
        json active = json::array();
        for (const auto & id : steering_enabled) active.push_back(id);
        return json {
            {"directions", arr},
            {"active", active},
            {"edited", edited.size()},
            {"can_undo", !history.empty()},
        };
    }

    json action_steering_build(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        if (!edited.empty()) {
            throw std::runtime_error("edited weights are present; turn them all off before measuring hidden states");
        }
        const std::string name = json_string(req, "name");
        const std::string inside = json_string(req, "inside");
        const std::string outside = json_string(req, "outside");
        const std::string target = json_string(req, "target");
        const int64_t target_token = json_int(req, "target_token", -1);
        if (name.empty() || inside.empty() || outside.empty() || target.empty()) {
            throw std::runtime_error("name, inside instruction, outside instruction and target word are required");
        }
        if (target_token < 0) {
            throw std::runtime_error("target word must map to one token id");
        }
        if (!req.contains("examples") || !req.at("examples").is_array() || req.at("examples").empty()) {
            throw std::runtime_error("at least one example pair (question with inside/outside hidden states) is required");
        }
        std::vector<std::vector<double>> HD, HF;
        std::vector<std::string> example_questions;
        size_t dim = 0;
        for (const auto & ex : req.at("examples")) {
            if (!ex.is_object() || !ex.contains("hidden_inside") || !ex.contains("hidden_outside")) {
                throw std::runtime_error("each example needs hidden_inside and hidden_outside arrays");
            }
            if (ex.contains("question") && ex.at("question").is_string()) {
                const std::string q = ex.at("question").get<std::string>();
                if (!q.empty()) example_questions.push_back(q);
            }
            auto parse_vec = [&](const json & jv) -> std::vector<double> {
                if (!jv.is_array() || jv.empty()) throw std::runtime_error("hidden state must be a non-empty array");
                std::vector<double> v; v.reserve(jv.size());
                for (const auto & x : jv) {
                    if (!x.is_number()) throw std::runtime_error("hidden state values must be numbers");
                    const double d = x.get<double>();
                    if (!std::isfinite(d)) throw std::runtime_error("hidden state contains a non-finite value");
                    v.push_back(d);
                }
                return v;
            };
            auto hi = parse_vec(ex.at("hidden_inside"));
            auto ho = parse_vec(ex.at("hidden_outside"));
            if (dim == 0) dim = hi.size();
            if (hi.size() != dim || ho.size() != dim) throw std::runtime_error("hidden state vectors have different lengths");
            HD.push_back(std::move(hi));
            HF.push_back(std::move(ho));
        }
        std::vector<double> a = resolve_direction(HD, HF);
        double in_min = 1e300, in_max = -1e300, in_sum = 0.0, out_abs = 0.0, out_sum = 0.0;
        for (const auto & h : HD) {
            const double v = dot_vec(a, h);
            in_min = std::min(in_min, v); in_max = std::max(in_max, v); in_sum += v;
        }
        for (const auto & h : HF) {
            const double v = dot_vec(a, h);
            out_abs = std::max(out_abs, std::fabs(v)); out_sum += v;
        }
        steering_def s;
        s.id = "s" + std::to_string(++steering_seq);
        s.name = name;
        s.inside = inside;
        s.outside = outside;
        s.target = target;
        s.target_token = target_token;
        s.a = std::move(a);
        s.beta = 1.5 * 12.0 / std::max(0.05, in_min);
        s.questions = std::move(example_questions);
        s.ready = true;
        s.measures = json {
            {"pairs", (int) HD.size()},
            {"dim", (int) dim},
            {"inside_min", in_min},
            {"inside_mean", in_sum / (double) HD.size()},
            {"inside_max", in_max},
            {"outside_max_abs", out_abs},
            {"outside_mean", out_sum / (double) HF.size()},
        };
        steerings.push_back(std::move(s));
        return json {{"direction", steering_json(steerings.back())}, {"steering", action_steering_state(model, model_path)}};
    }

    std::vector<float> disk_row_floats(ggml_tensor * t, const std::string & name, size_t row_index) {
        const size_t row_bytes = ggml_row_size(t->type, t->ne[0]);
        const disk_loc & loc = find_disk(name, ggml_nbytes(t));
        std::vector<uint8_t> bytes = read_file_range(loc.path, loc.offset + row_index * row_bytes, row_bytes);
        std::vector<float> vals((size_t) t->ne[0]);
        to_float_chunk(t->type, bytes.data(), vals.data(), vals.size());
        return vals;
    }

    void write_row_floats(ggml_tensor * t, size_t row_index, const std::vector<float> & vals) {
        const size_t row_bytes = ggml_row_size(t->type, t->ne[0]);
        if (vals.size() != (size_t) t->ne[0]) {
            throw std::runtime_error("row length does not match output tensor width");
        }
        std::vector<float> qw;
        if (ggml_quantize_requires_imatrix(t->type)) qw.assign((size_t) t->ne[0], 1.0f);
        std::vector<uint8_t> quantized(row_bytes);
        const size_t qbytes = ggml_quantize_chunk(t->type, vals.data(), quantized.data(), 0, 1, t->ne[0], qw.empty() ? nullptr : qw.data());
        if (qbytes != row_bytes) {
            throw std::runtime_error("quantize size mismatch while writing steering row");
        }
        write_bytes_live(t, row_index * row_bytes, quantized.data(), row_bytes);
    }

    json action_steering_toggle(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        const std::string id = json_string(req, "id");
        const bool enabled = json_bool(req, "enabled", true);
        auto it = std::find_if(steerings.begin(), steerings.end(), [&](const steering_def & s) { return s.id == id; });
        if (it == steerings.end()) {
            throw std::runtime_error("unknown steering direction: " + id);
        }
        if (!it->ready) {
            throw std::runtime_error("steering direction is not ready");
        }
        ggml_tensor * out = find_tensor("output.weight");
        if (!is_editable_type(out->type) || !is_gpu_tensor(out)) {
            throw std::runtime_error("output.weight must be an editable GPU tensor for steering");
        }
        const size_t row_bytes = ggml_row_size(out->type, out->ne[0]);
        for (const auto & s : steerings) {
            if (!s.ready) continue;
            if (s.a.size() != (size_t) out->ne[0]) {
                throw std::runtime_error("direction dimension does not match output.weight width");
            }
            if (s.target_token < 0 || s.target_token >= out->ne[1]) {
                throw std::runtime_error("target token is out of range for output.weight");
            }
        }
        for (const auto & op : history) {
            if (op.kind == "steering") continue;
            for (const auto & part : op.parts) {
                if (part.name == "output.weight") {
                    throw std::runtime_error("there is another edit on output.weight; turn it off before steering");
                }
            }
        }
        std::set<int64_t> tokens;
        for (const auto & s : steerings) {
            if (s.ready) tokens.insert(s.target_token);
        }
        if (history_bytes + tokens.size() * row_bytes > MAX_UNDO_BYTES) {
            throw std::runtime_error("steering edit is too large for the undo history; undo or restore other edits first");
        }
        // steering owns its target rows: start again from the file bytes
        erase_history_where([](const undo_op & op) { return op.kind == "steering"; });
        recompute_edited();
        for (int64_t tok : tokens) {
            copy_disk_range_to_live(out, "output.weight", (size_t) tok * row_bytes, row_bytes);
        }
        if (enabled) steering_enabled.insert(it->id);
        else steering_enabled.erase(it->id);
        std::vector<undo_part> parts;
        size_t bytes = 0;
        size_t rows_written = 0;
        for (int64_t tok : tokens) {
            std::vector<double> add((size_t) out->ne[0], 0.0);
            bool any = false;
            for (const auto & s : steerings) {
                if (!s.ready || s.target_token != tok || !steering_enabled.count(s.id)) continue;
                any = true;
                for (size_t j = 0; j < add.size(); j++) add[j] += s.beta * s.a[j];
            }
            if (!any) continue;
            std::vector<float> vals = disk_row_floats(out, "output.weight", (size_t) tok);
            for (size_t j = 0; j < vals.size(); j++) vals[j] = (float) ((double) vals[j] + add[j]);
            undo_part part;
            part.name = "output.weight";
            part.byte_offset = (size_t) tok * row_bytes;
            part.old_bytes.resize(row_bytes);
            read_bytes_live(out, part.byte_offset, part.old_bytes.data(), row_bytes);
            write_row_floats(out, (size_t) tok, vals);
            bytes += row_bytes;
            rows_written++;
            parts.push_back(std::move(part));
        }
        if (!parts.empty()) {
            undo_op u;
            std::string names;
            for (const auto & s : steerings) {
                if (s.ready && steering_enabled.count(s.id)) {
                    if (!names.empty()) names += ", ";
                    names += s.name;
                }
            }
            u.description = "steering on: " + names;
            u.kind = "steering";
            u.bytes = bytes;
            u.parts = std::move(parts);
            history.push_back(std::move(u));
            history_bytes += bytes;
            edited.insert("output.weight");
        }
        json active = json::array();
        for (const auto & aid : steering_enabled) active.push_back(aid);
        return json {
            {"changed", true}, {"id", id}, {"enabled", steering_enabled.count(id) > 0},
            {"active", active}, {"rows_written", rows_written}, {"bytes_written", bytes},
            {"can_undo", !history.empty()}, {"undo_bytes", history_bytes},
            {"steering", action_steering_state(model, model_path)},
        };
    }

    json action_steering_note(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        const std::string id = json_string(req, "id");
        auto it = std::find_if(steerings.begin(), steerings.end(), [&](const steering_def & s) { return s.id == id; });
        if (it == steerings.end()) throw std::runtime_error("unknown steering direction: " + id);
        it->test = req.contains("test") ? req.at("test") : json::object();
        return json {{"ok", true}, {"direction", steering_json(*it)}};
    }

    json action_steering_delete(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        const std::string id = json_string(req, "id");
        if (steering_enabled.count(id)) throw std::runtime_error("turn the direction off before deleting it");
        auto it = std::remove_if(steerings.begin(), steerings.end(), [&](const steering_def & s) { return s.id == id; });
        if (it == steerings.end()) throw std::runtime_error("unknown steering direction: " + id);
        steerings.erase(it, steerings.end());
        return action_steering_state(model, model_path);
    }

    void copy_disk_range_to_live(ggml_tensor * t, const std::string & name, size_t byte_start, size_t byte_count) {
        if (byte_count == 0) {
            return;
        }
        const size_t nb = ggml_nbytes(t);
        const disk_loc & loc = find_disk(name, nb);
        if (!is_gpu_tensor(t)) {
            throw std::runtime_error("tensor is not on the GPU: " + name);
        }
        const size_t chunk = 16ull * 1024ull * 1024ull;
        size_t done = 0;
        while (done < byte_count) {
            const size_t n = std::min(chunk, byte_count - done);
            std::vector<uint8_t> data = read_file_range(loc.path, loc.offset + byte_start + done, n);
            live_write(t, byte_start + done, data.data(), n);
            done += n;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }

    void erase_history_for_tensor(const std::string & name) {
        std::vector<undo_op> kept;
        size_t kept_bytes = 0;
        for (auto & op : history) {
            bool touches = false;
            for (const auto & part : op.parts) {
                if (part.name == name) {
                    touches = true;
                    break;
                }
            }
            if (!touches) {
                kept_bytes += op.bytes;
                kept.push_back(std::move(op));
            }
        }
        history = std::move(kept);
        history_bytes = kept_bytes;
    }

    json action_outlier_scan(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        const std::string tensor_name = json_string(req, "tensor");
        const int64_t layer = json_int(req, "layer", -1);
        const size_t top_n = (size_t) std::max<int64_t>(1, std::min<int64_t>(100, json_int(req, "top", 12)));
        std::vector<std::string> names;
        if (!tensor_name.empty()) {
            names.push_back(tensor_name);
        } else if (layer >= 0) {
            const std::string prefix = "blk." + std::to_string(layer) + ".";
            for (const auto & nm : tensor_order) {
                if (nm.compare(0, prefix.size(), prefix) != 0) continue;
                ggml_tensor * t = find_tensor(nm);
                if (!is_editable_type(t->type) || !is_gpu_tensor(t)) continue;
                names.push_back(nm);
            }
            if (names.empty()) {
                throw std::runtime_error("no editable GPU tensors found for layer " + std::to_string(layer));
            }
        } else {
            throw std::runtime_error("provide a tensor name or a layer number to scan");
        }

        struct hit {
            std::string tensor;
            int64_t row = 0;
            int64_t block = 0;
            int64_t col = 0;
            double value = 0.0;
            double row_mean = 0.0;
            double row_std = 0.0;
            double z = 0.0;
        };
        struct hit_cmp {
            bool operator()(const hit & a, const hit & b) const { return a.z > b.z; }
        };
        std::priority_queue<hit, std::vector<hit>, hit_cmp> best;
        const auto maps = read_maps();
        json tensors_out = json::array();
        size_t total_weights = 0;
        size_t total_rows = 0;
        size_t total_outliers = 0;
        const double outlier_z = 6.0;

        for (const auto & name : names) {
            ggml_tensor * t = find_tensor(name);
            if (!is_editable_type(t->type)) {
                throw std::runtime_error(std::string("tensor type is not scan-capable: ") + ggml_type_name(t->type));
            }
            if (!is_gpu_tensor(t)) {
                throw std::runtime_error("tensor is not on the GPU: " + name);
            }
            const size_t nb = ggml_nbytes(t);
            if (!live_tensor_accessible(t)) {
                throw std::runtime_error(std::string("tensor live memory is not host-accessible: ") + name);
            }
            const int64_t ne0 = t->ne[0];
            const int64_t ne1 = t->ne[1];
            const int64_t ne2 = t->ne[2] * t->ne[3];
            if (ne0 <= 0 || ne1 <= 0 || ne2 <= 0) {
                throw std::runtime_error("tensor has invalid dimensions: " + name);
            }
            const size_t row_bytes = ggml_row_size(t->type, ne0);
            if (row_bytes * (size_t) (ne1 * ne2) > nb) {
                throw std::runtime_error("tensor row layout does not fit its byte size: " + name);
            }
            std::vector<uint8_t> row_raw(row_bytes);
            std::vector<float> row((size_t) ne0);
            double max_z = 0.0;
            size_t tensor_outliers = 0;
            const size_t n_rows = (size_t) (ne1 * ne2);
            for (size_t flat = 0; flat < n_rows; flat++) {
                live_read(t, flat * row_bytes, row_raw.data(), row_bytes);
                to_float_chunk(t->type, row_raw.data(), row.data(), (size_t) ne0);
                double mean = 0.0;
                for (int64_t c = 0; c < ne0; c++) mean += (double) row[(size_t) c];
                mean /= (double) ne0;
                double var = 0.0;
                for (int64_t c = 0; c < ne0; c++) {
                    const double d = (double) row[(size_t) c] - mean;
                    var += d * d;
                }
                var /= (double) ne0;
                const double sd = std::sqrt(var);
                if (sd > 1e-12) {
                    for (int64_t c = 0; c < ne0; c++) {
                        const double val = (double) row[(size_t) c];
                        const double z = std::fabs(val - mean) / sd;
                        if (z > max_z) max_z = z;
                        if (z > outlier_z) tensor_outliers++;
                        if (z >= 1.0) {
                            hit h;
                            h.tensor = name;
                            h.row = (int64_t) (flat % (size_t) ne1);
                            h.block = (int64_t) (flat / (size_t) ne1);
                            h.col = c;
                            h.value = val;
                            h.row_mean = mean;
                            h.row_std = sd;
                            h.z = z;
                            if (best.size() < top_n) {
                                best.push(std::move(h));
                            } else if (z > best.top().z) {
                                best.pop();
                                best.push(std::move(h));
                            }
                        }
                    }
                }
            }
            total_weights += (size_t) ne0 * (size_t) ne1 * (size_t) ne2;
            total_rows += n_rows;
            total_outliers += tensor_outliers;
            json dims = json::array();
            const int nd = ggml_n_dims(t);
            for (int d = 0; d < nd; d++) dims.push_back((int64_t) t->ne[d]);
            tensors_out.push_back(json {
                {"name", name},
                {"type", ggml_type_name(t->type)},
                {"dims", dims},
                {"weights", (int64_t) ne0 * ne1 * ne2},
                {"rows", (int64_t) n_rows},
                {"max_z", max_z},
                {"outliers_z_gt_6", (int64_t) tensor_outliers},
            });
        }
        std::vector<hit> hits;
        hits.reserve(best.size());
        while (!best.empty()) { hits.push_back(best.top()); best.pop(); }
        std::sort(hits.begin(), hits.end(), [](const hit & a, const hit & b) { return a.z > b.z; });
        json top = json::array();
        for (const auto & h : hits) {
            top.push_back(json {
                {"tensor", h.tensor},
                {"row", h.row},
                {"block", h.block},
                {"col", h.col},
                {"value", h.value},
                {"row_mean", h.row_mean},
                {"row_std", h.row_std},
                {"z", h.z},
            });
        }
        return json {
            {"scope", tensor_name.empty() ? "layer" : "tensor"},
            {"tensor", tensor_name},
            {"layer", layer},
            {"top_n", (int64_t) top_n},
            {"weights_scanned", (int64_t) total_weights},
            {"rows_scanned", (int64_t) total_rows},
            {"outlier_count_z_gt_6", (int64_t) total_outliers},
            {"outlier_z_threshold", outlier_z},
            {"tensors", tensors_out},
            {"top", top},
        };
    }

    json action_outlier_edit(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        const std::string name = json_string(req, "tensor");
        if (name.empty()) {
            throw std::runtime_error("tensor is required for an outlier edit");
        }
        const double threshold = json_num(req, "threshold", 4.0);
        if (!(threshold > 0.0) || !std::isfinite(threshold)) {
            throw std::runtime_error("threshold must be a positive finite number");
        }
        const std::string method = json_string(req, "method", "clamp");
        if (method != "clamp" && method != "zero") {
            throw std::runtime_error("unknown outlier edit method: " + method);
        }
        const bool zero_out = method == "zero";
        ggml_tensor * t = find_tensor(name);
        if (!is_editable_type(t->type)) {
            throw std::runtime_error(std::string("tensor type is not editable: ") + ggml_type_name(t->type));
        }
        if (!is_gpu_tensor(t)) {
            throw std::runtime_error("tensor is not on the GPU: " + name);
        }
        const size_t nb = ggml_nbytes(t);
        if (!live_tensor_accessible(t)) {
            throw std::runtime_error(std::string("tensor live memory is not host-accessible: ") + name);
        }
        if (nb == 0 || nb > MAX_UNDO_BYTES || history_bytes + nb > MAX_UNDO_BYTES) {
            throw std::runtime_error("outlier edit is too large for the undo history; undo or restore other edits first");
        }
        const int64_t ne0 = t->ne[0];
        const int64_t ne1 = t->ne[1];
        const int64_t ne2 = t->ne[2] * t->ne[3];
        const size_t row_bytes = ggml_row_size(t->type, ne0);
        const size_t n_rows = (size_t) (ne1 * ne2);
        std::vector<uint8_t> old_bytes(nb);
        read_bytes_live(t, 0, old_bytes.data(), nb);

        const size_t max_chunk_bytes = 32ull * 1024ull * 1024ull;
        size_t chunk_rows = std::max<size_t>(1, max_chunk_bytes / std::max<size_t>(1, row_bytes));
        if (chunk_rows > n_rows) chunk_rows = n_rows;
        std::vector<float> f32;
        size_t weights_changed = 0;
        size_t rows_changed = 0;
        size_t rows_done = 0;
        while (rows_done < n_rows) {
            const size_t rows_this = std::min(chunk_rows, n_rows - rows_done);
            const size_t elems_this = rows_this * (size_t) ne0;
            const size_t bytes_this = rows_this * row_bytes;
            f32.resize(elems_this);
            std::vector<uint8_t> raw(bytes_this);
            live_read(t, rows_done * row_bytes, raw.data(), bytes_this);
            to_float_chunk(t->type, raw.data(), f32.data(), elems_this);
            for (size_t r = 0; r < rows_this; r++) {
                float * rowp = f32.data() + r * (size_t) ne0;
                double mean = 0.0;
                for (int64_t c = 0; c < ne0; c++) mean += (double) rowp[(size_t) c];
                mean /= (double) ne0;
                double var = 0.0;
                for (int64_t c = 0; c < ne0; c++) {
                    const double d = (double) rowp[(size_t) c] - mean;
                    var += d * d;
                }
                var /= (double) ne0;
                const double sd = std::sqrt(var);
                if (!(sd > 1e-12)) continue;
                const double limit = threshold * sd;
                bool row_changed = false;
                for (int64_t c = 0; c < ne0; c++) {
                    const double val = (double) rowp[(size_t) c];
                    const double diff = val - mean;
                    if (std::fabs(diff) > limit) {
                        rowp[(size_t) c] = (float) (zero_out ? 0.0 : mean + (diff >= 0.0 ? limit : -limit));
                        weights_changed++;
                        row_changed = true;
                    }
                }
                if (row_changed) rows_changed++;
            }
            std::vector<float> qw;
            if (ggml_quantize_requires_imatrix(t->type)) qw.assign((size_t) ne0, 1.0f);
            std::vector<uint8_t> quantized(bytes_this);
            const size_t qbytes = ggml_quantize_chunk(t->type, f32.data(), quantized.data(), 0,
                                                      (int64_t) rows_this, ne0, qw.empty() ? nullptr : qw.data());
            if (qbytes != bytes_this) {
                throw std::runtime_error("quantize size mismatch while applying outlier edit");
            }
            live_write(t, rows_done * row_bytes, quantized.data(), bytes_this);
            rows_done += rows_this;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (weights_changed > 0) {
            undo_op u;
            u.description = "outlier " + method + " " + name + " z>" + std::to_string(threshold);
            u.bytes = nb;
            undo_part part;
            part.name = name;
            part.byte_offset = 0;
            part.old_bytes = std::move(old_bytes);
            u.parts.push_back(std::move(part));
            history.push_back(std::move(u));
            history_bytes += nb;
            edited.insert(name);
        }
        return json {
            {"changed", weights_changed > 0},
            {"tensor", name},
            {"type", ggml_type_name(t->type)},
            {"method", method},
            {"threshold", threshold},
            {"weights_scanned", (int64_t) ne0 * ne1 * ne2},
            {"weights_changed", (int64_t) weights_changed},
            {"rows_changed", (int64_t) rows_changed},
            {"bytes_written", (int64_t) nb},
            {"undo_bytes", (int64_t) history_bytes},
            {"can_undo", !history.empty()},
            {"edited_count", (int64_t) edited.size()},
        };
    }

    json action_tensor_name_state(llama_model * model, const std::string & model_path) {
        ensure_model(model, model_path);
        return json {{"results", tensor_name_results}};
    }

    json action_tensor_name_note(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        if (!req.contains("record") || !req.at("record").is_object()) {
            throw std::runtime_error("record object is required");
        }
        json rec = req.at("record");
        const std::string key = json_string(rec, "key");
        if (key.empty()) {
            throw std::runtime_error("record key is required");
        }
        json kept = json::array();
        bool replaced = false;
        for (const auto & r : tensor_name_results) {
            if (r.is_object() && json_string(r, "key") == key) {
                kept.push_back(rec);
                replaced = true;
            } else {
                kept.push_back(r);
            }
        }
        if (!replaced) kept.push_back(rec);
        tensor_name_results = std::move(kept);
        return json {{"ok", true}, {"results", tensor_name_results}};
    }

    json action_validation_state(llama_model * model, const std::string & model_path) {
        ensure_model(model, model_path);
        return json {{"results", validation_results}};
    }

    json action_validation_note(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        if (!req.contains("record") || !req.at("record").is_object()) {
            throw std::runtime_error("record object is required");
        }
        validation_results.push_back(req.at("record"));
        while (validation_results.size() > 20) validation_results.erase((size_t) 0);
        return json {{"ok", true}, {"results", validation_results}};
    }

    static std::string profile_now_utc() {
        std::time_t t = std::time(nullptr);
        char buf[64];
        std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S UTC", std::gmtime(&t));
        return std::string(buf);
    }
    std::string profile_store_path() const {
        if (cached_path.empty()) return "";
        return cached_path + ".lw-profiles.json";
    }
    json steering_persist_json(const steering_def & s) const {
        json a = json::array();
        for (double d : s.a) a.push_back(d);
        return json {{"id",s.id},{"name",s.name},{"inside",s.inside},{"outside",s.outside},
            {"target",s.target},{"target_token",s.target_token},{"a",a},{"beta",s.beta},
            {"measures",s.measures},{"test",s.test},{"questions",s.questions},{"ready",s.ready}};
    }
    steering_def steering_from_persist(const json & j) const {
        steering_def s;
        s.id = json_string(j, "id"); s.name = json_string(j, "name");
        s.inside = json_string(j, "inside"); s.outside = json_string(j, "outside");
        s.target = json_string(j, "target"); s.target_token = json_int(j, "target_token", -1);
        s.beta = json_num(j, "beta", 0.0);
        if (j.contains("measures")) s.measures = j.at("measures");
        if (j.contains("test")) s.test = j.at("test");
        if (j.contains("questions") && j.at("questions").is_array())
            for (const auto & q : j.at("questions")) if (q.is_string()) s.questions.push_back(q.get<std::string>());
        if (j.contains("a") && j.at("a").is_array())
            for (const auto & x : j.at("a")) if (x.is_number()) s.a.push_back(x.get<double>());
        s.ready = json_bool(j, "ready", true) && !s.a.empty();
        return s;
    }

    profile_def profile_from_persist(const json & j) {
        profile_def p;
        p.id = json_string(j, "id"); p.name = json_string(j, "name"); p.created = json_string(j, "created");
        if (j.contains("steps") && j.at("steps").is_array())
            for (const auto & sj : j.at("steps")) p.steps.push_back(parse_step(sj));
        if (j.contains("experts_off") && j.at("experts_off").is_array())
            for (const auto & ej : j.at("experts_off")) p.experts_off.push_back({(int) json_int(ej, "layer", -1), (int) json_int(ej, "expert", -1)});
        if (j.contains("steering") && j.at("steering").is_array())
            for (const auto & sj : j.at("steering")) {
                steering_def sd = steering_from_persist(sj);
                if (sd.ready) p.steering.push_back(std::move(sd));
            }
        return p;
    }
    json profile_json(const profile_def & p) const {
        json steps = json::array();
        for (const auto & st : p.steps) steps.push_back(step_to_json(st));
        json experts = json::array();
        for (const auto & e : p.experts_off) experts.push_back(json {{"layer", e.first}, {"expert", e.second}});
        json steer = json::array();
        for (const auto & sd : p.steering)
            steer.push_back(json {{"id", sd.id}, {"name", sd.name}, {"target", sd.target}, {"target_token", sd.target_token}, {"beta", sd.beta}, {"ready", sd.ready}});
        return json {{"id", p.id}, {"name", p.name}, {"created", p.created}, {"steps", steps}, {"experts_off", experts}, {"steering", steer},
            {"step_count", p.steps.size()}, {"expert_count", p.experts_off.size()}, {"steering_count", p.steering.size()}};
    }
    void save_profile_store() {
        if (cached_path.empty()) return;
        json arr = json::array();
        for (const auto & p : profiles) {
            json steps = json::array();
            for (const auto & st : p.steps) steps.push_back(step_to_json(st));
            json experts = json::array();
            for (const auto & e : p.experts_off) experts.push_back(json {{"layer", e.first}, {"expert", e.second}});
            json steer = json::array();
            for (const auto & sd : p.steering) steer.push_back(steering_persist_json(sd));
            arr.push_back(json {{"id", p.id}, {"name", p.name}, {"created", p.created}, {"steps", steps}, {"experts_off", experts}, {"steering", steer}});
        }
        const json root = json {{"version", 1}, {"enabled", profile_enabled}, {"active_profile", active_profile}, {"profiles", arr}};
        const std::string path = profile_store_path();
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("failed to write profile store: " + path);
        f << root.dump(1);
        f.close();
        if (!f) throw std::runtime_error("failed to finish writing profile store: " + path);
    }

    void apply_profile_ops(llama_model * model, const std::string & model_path, const profile_def & p) {
        if (!edited.empty() || !experts_off.empty() || !steering_enabled.empty() || !history.empty()) {
            throw std::runtime_error("edited weights are present; turn all edits off before applying a persistent profile");
        }
        for (const auto & sd : p.steering) {
            bool found = false;
            for (auto & ex : steerings) if (ex.id == sd.id) { ex = sd; found = true; break; }
            if (!found) steerings.push_back(sd);
            if (sd.id.size() > 2 && sd.id[0] == 's') {
                try { int n = std::stoi(sd.id.substr(1)); if (n > steering_seq) steering_seq = n; } catch (...) {}
            }
        }
        if (!p.steps.empty()) {
            size_t weights_out = 0;
            apply_steps_tracked(p.steps, "profile: " + p.name, "profile", p.id, weights_out);
        }
        for (const auto & e : p.experts_off) action_expert_set(model, model_path, json {{"layer", e.first}, {"expert", e.second}, {"enabled", false}});
        for (const auto & sd : p.steering) action_steering_toggle(model, model_path, json {{"id", sd.id}, {"enabled", true}});
    }
    void load_profiles_for_model(llama_model * model, const std::string & model_path) {
        if (profile_loaded) return;
        profile_loaded = true;
        profile_applied_on_load = false;
        profile_error.clear();
        const std::string path = profile_store_path();
        if (path.empty() || !std::filesystem::exists(path)) return;
        try {
            std::ifstream f(path, std::ios::binary);
            if (!f) throw std::runtime_error("cannot open profile store");
            std::string text;
            char buf[4096];
            while (f.read(buf, sizeof(buf)) || f.gcount() > 0) text.append(buf, (size_t) f.gcount());
            json root = json::parse(text);
            if (!root.is_object()) throw std::runtime_error("profile store is not a JSON object");
            profiles.clear();
            if (root.contains("profiles") && root.at("profiles").is_array()) {
                for (const auto & pj : root.at("profiles")) {
                    profile_def p = profile_from_persist(pj);
                    if (!p.id.empty() && !p.name.empty()) {
                        profiles.push_back(std::move(p));
                        const std::string & id = profiles.back().id;
                        if (id.size() > 2 && id[0] == 'p' && id[1] == 'f') {
                            try { int n = std::stoi(id.substr(2)); if (n > profile_seq) profile_seq = n; } catch (...) {}
                        }
                    }
                }
            }
            profile_enabled = json_bool(root, "enabled", false);
            active_profile = json_string(root, "active_profile");
            if (profile_enabled && !active_profile.empty()) {
                const profile_def * p = nullptr;
                for (const auto & x : profiles) if (x.id == active_profile) { p = &x; break; }
                if (!p) {
                    profile_error = "saved active profile was not found; persistent edits are off";
                    profile_enabled = false;
                    active_profile.clear();
                    save_profile_store();
                } else {
                    try {
                        apply_profile_ops(model, model_path, *p);
                        profile_applied_on_load = true;
                    } catch (const std::exception & e) {
                        profile_error = std::string("failed to apply saved profile on load: ") + e.what();
                    }
                }
            }
        } catch (const std::exception & e) {
            profile_error = std::string("failed to read profile store: ") + e.what();
        }
    }

    json action_profiles_state(llama_model * model, const std::string & model_path) {
        ensure_model(model, model_path);
        json arr = json::array();
        for (const auto & p : profiles) arr.push_back(profile_json(p));
        std::string active_name;
        for (const auto & p : profiles) if (p.id == active_profile) active_name = p.name;
        return json {
            {"profiles", arr}, {"enabled", profile_enabled}, {"active_profile", active_profile},
            {"active_name", active_name}, {"applied_on_load", profile_applied_on_load},
            {"error", profile_error}, {"store_path", profile_store_path()},
        };
    }
    json action_profile_save(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        const std::string name = json_string(req, "name");
        if (name.empty()) throw std::runtime_error("profile name is required");
        profile_def p;
        const std::string id = json_string(req, "id");
        if (!id.empty()) {
            bool found = false;
            for (const auto & ex : profiles) if (ex.id == id) { found = true; p.created = ex.created; break; }
            if (!found) throw std::runtime_error("unknown profile: " + id);
            if (profile_enabled && active_profile == id) throw std::runtime_error("turn off the active profile before changing it");
            p.id = id;
        } else {
            p.id = "pf" + std::to_string(++profile_seq);
        }
        p.name = name;
        if (json_bool(req, "capture_current", false)) {
            if (edited.empty()) throw std::runtime_error("no active edits to capture");
            for (const auto & op : history) {
                if (op.kind == "expert" && op.expert_layer >= 0 && op.expert_index >= 0) {
                    p.experts_off.push_back({op.expert_layer, op.expert_index});
                } else if (op.kind != "steering") {
                    for (const auto & st : op.ops) p.steps.push_back(st);
                }
            }
            for (const auto & sd : steerings) if (steering_enabled.count(sd.id)) p.steering.push_back(sd);
        } else {
            if (req.contains("steps") && req.at("steps").is_array()) {
                for (const auto & sj : req.at("steps")) {
                    preset_step st = parse_step(sj);
                    if (st.op != "scale" && st.op != "add" && st.op != "set" && st.op != "zero" && st.op != "noise") throw std::runtime_error("unknown profile step op: " + st.op);
                    ggml_tensor * t = find_tensor(st.tensor);
                    if (!is_gpu_tensor(t)) throw std::runtime_error("profile step tensor is not on the GPU: " + st.tensor);
                    double v = 0.0; uint64_t sd = 0;
                    step_selection(t, st, &v, &sd);
                    p.steps.push_back(std::move(st));
                }
            }
            if (req.contains("preset_ids") && req.at("preset_ids").is_array()) {
                for (const auto & pidj : req.at("preset_ids")) {
                    if (!pidj.is_string()) continue;
                    const std::string pid = pidj.get<std::string>();
                    preset_def * pr = find_preset(pid);
                    if (!pr) throw std::runtime_error("unknown preset: " + pid);
                    for (const auto & st : pr->steps) p.steps.push_back(st);
                }
            }
            if (req.contains("experts_off") && req.at("experts_off").is_array()) {
                for (const auto & ej : req.at("experts_off")) p.experts_off.push_back({(int) json_int(ej, "layer", -1), (int) json_int(ej, "expert", -1)});
            }
            if (req.contains("steering_ids") && req.at("steering_ids").is_array()) {
                for (const auto & sidj : req.at("steering_ids")) {
                    if (!sidj.is_string()) continue;
                    const std::string sid = sidj.get<std::string>();
                    bool found = false;
                    for (const auto & sd : steerings) if (sd.id == sid) { p.steering.push_back(sd); found = true; break; }
                    if (!found) throw std::runtime_error("unknown steering direction: " + sid);
                }
            }
        }
        if (p.steps.empty() && p.experts_off.empty() && p.steering.empty()) throw std::runtime_error("profile has no edit operations");
        if (p.created.empty()) p.created = profile_now_utc();
        profile_def * existing = nullptr;
        for (auto & ex : profiles) if (ex.id == p.id) { existing = &ex; break; }
        if (existing) *existing = p; else profiles.push_back(p);
        save_profile_store();
        json pj = profile_json(p);
        return json {{"profile", pj}, {"profiles", action_profiles_state(model, model_path)}};
    }

    json action_profile_apply(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        const std::string id = json_string(req, "id");
        const bool enabled = json_bool(req, "enabled", true);
        if (enabled) {
            if (profile_enabled) throw std::runtime_error("a persistent edit profile is already ON; turn it off first");
            const profile_def * p = nullptr;
            for (const auto & x : profiles) if (x.id == id) { p = &x; break; }
            if (!p) throw std::runtime_error("unknown profile: " + id);
            apply_profile_ops(model, model_path, *p);
            profile_enabled = true;
            active_profile = p->id;
            profile_applied_on_load = false;
            profile_error.clear();
            save_profile_store();
            json st = action_profiles_state(model, model_path);
            return json {{"changed", true}, {"enabled", true}, {"profile", profile_json(*p)}, {"profiles", st}};
        }
        const bool was_enabled = profile_enabled || !active_profile.empty();
        json res = action_restore(model, model_path, json {{"all", true}});
        profile_enabled = false;
        active_profile.clear();
        profile_applied_on_load = false;
        profile_error.clear();
        save_profile_store();
        json st = action_profiles_state(model, model_path);
        return json {{"changed", was_enabled || json_value(res, "changed", false)}, {"enabled", false}, {"profiles", st}};
    }

    json action_save_gguf(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        if (edited.empty()) throw std::runtime_error("there are no edited weights to save");
        const std::filesystem::path src(cached_path);
        struct stat st_before;
        if (stat(src.c_str(), &st_before) != 0) throw std::runtime_error("cannot stat source model: " + cached_path);
        std::time_t tt = std::time(nullptr);
        char ts[32];
        std::strftime(ts, sizeof(ts), "%Y%m%d-%H%M%S", std::gmtime(&tt));
        const std::filesystem::path dir = src.parent_path();
        const std::string stem = src.stem().string();
        std::filesystem::path out;
        int fd = -1;
        for (int i = 0; i < 1000; i++) {
            std::string fname = stem + "-live-edit-" + ts + (i ? ("-" + std::to_string(i)) : "") + ".gguf";
            out = dir / fname;
            if (std::filesystem::exists(out)) continue;
            fd = open(out.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
            if (fd >= 0) { close(fd); break; }
            if (errno == EEXIST) continue;
            throw std::runtime_error("failed to create new output file: " + out.string());
        }
        if (fd < 0) throw std::runtime_error("could not choose a new output file name beside the source model");
        // The model mmap is marked MADV_RANDOM for lazy loading. Stream host-mapped source tensor ranges
        // sequentially so a full GGUF save reads with kernel readahead instead of one page fault at a time.
        for (const auto & name : tensor_order) {
            ggml_tensor * t = find_tensor(name);
            if (!t || !t->data) continue;
            if (t->buffer && ggml_backend_buffer_is_host(t->buffer)) {
                const uintptr_t addr = (uintptr_t) t->data;
                const uintptr_t base = addr & ~(uintptr_t) 4095;
                size_t len = (size_t) (addr - base) + ggml_nbytes(t);
                len = (len + 4095) & ~(size_t) 4095;
                (void) madvise((void *) base, len, MADV_SEQUENTIAL);
            }
        }
        try {
            llama_model_save_to_file(model, out.c_str());
        } catch (const std::exception & e) {
            throw std::runtime_error("saving GGUF failed: " + std::string(e.what()) + " (new file path: " + out.string() + ")");
        }
        if (!std::filesystem::exists(out)) throw std::runtime_error("saving GGUF did not produce a file: " + out.string());
        const uint64_t size_bytes = (uint64_t) std::filesystem::file_size(out);
        if (size_bytes == 0) throw std::runtime_error("saved GGUF file is empty: " + out.string());
        struct stat st_after;
        bool source_unchanged = false;
        if (stat(src.c_str(), &st_after) == 0) {
            source_unchanged = st_before.st_size == st_after.st_size &&
                st_before.st_mtim.tv_sec == st_after.st_mtim.tv_sec && st_before.st_mtim.tv_nsec == st_after.st_mtim.tv_nsec;
        }
        json tensors = json::array();
        for (const auto & n : edited) tensors.push_back(n);
        return json {
            {"ok", true}, {"changed", false}, {"path", out.string()}, {"size_bytes", size_bytes},
            {"source_path", cached_path}, {"source_size_bytes", (uint64_t) st_after.st_size},
            {"source_unchanged", source_unchanged}, {"edited_tensors", tensors},
            {"edited_tensor_count", edited.size()}, {"edit_bytes", history_bytes},
            {"note", "This is a complete new model GGUF copied from the loaded model with the live edits baked in. If the edit is only a handful of rows, only those rows differ from the source; the rest of the file is a full-size copy."},
        };
    }

    json action_restore(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        const bool all = json_bool(req, "all", false);
        const std::string name = json_string(req, "tensor");
        if (all || name.empty()) {
            std::vector<std::string> names(edited.begin(), edited.end());
            for (const auto & n : names) {
                ggml_tensor * t = find_tensor(n);
                copy_disk_range_to_live(t, n, 0, ggml_nbytes(t));
                erase_history_for_tensor(n);
            }
            for (const auto & n : names) {
                edited.erase(n);
            }
            experts_off.clear();
            active_preset.clear();
            active_random = false;
            active_random_steps.clear();
            steering_enabled.clear();
            ortho_active = false;
            ortho_strength = 0.0;
            ortho_active_id.clear();
            const bool had_profile = profile_enabled || !active_profile.empty();
            profile_enabled = false;
            active_profile.clear();
            profile_applied_on_load = false;
            profile_error.clear();
            save_profile_store();
            return json {
                {"changed", !names.empty() || had_profile},
                {"restored", names},
                {"scope", "all"},
                {"edited", edited.size()},
                {"can_undo", !history.empty()},
            };
        }
        ggml_tensor * t = find_tensor(name);
        const size_t nb = ggml_nbytes(t);
        const std::string scope = json_string(req, "scope", "tensor");
        if (scope == "row" || scope == "block") {
            int64_t dummy_col = 0, dummy_n = 0;
            tensor_sel sel = resolve_selection(t, req, false, dummy_col, dummy_n);
            copy_disk_range_to_live(t, name, sel.byte_start, sel.byte_count);
            if (name == "output.weight") { steering_enabled.clear(); ortho_active = false; ortho_strength = 0.0; ortho_active_id.clear(); }
            if (name.find("_exps.") != std::string::npos) experts_off.clear();
            if (profile_enabled && edited.empty()) { profile_enabled = false; active_profile.clear(); profile_applied_on_load = false; save_profile_store(); }
            return json {
                {"changed", true},
                {"tensor", name},
                {"scope", scope},
                {"bytes_restored", sel.byte_count},
                {"edited", edited.count(name) > 0},
                {"can_undo", !history.empty()},
            };
        }
        copy_disk_range_to_live(t, name, 0, nb);
        erase_history_for_tensor(name);
        edited.erase(name);
        if (name == "output.weight") { steering_enabled.clear(); ortho_active = false; ortho_strength = 0.0; ortho_active_id.clear(); }
        if (name.find("_exps.") != std::string::npos) experts_off.clear();
        if (profile_enabled && edited.empty()) { profile_enabled = false; active_profile.clear(); profile_applied_on_load = false; save_profile_store(); }
        return json {
            {"changed", true},
            {"tensor", name},
            {"scope", "tensor"},
            {"bytes_restored", nb},
            {"edited", edited.count(name) > 0},
            {"can_undo", !history.empty()},
        };
    }

    json action_undo(llama_model * model, const std::string & model_path) {
        ensure_model(model, model_path);
        if (history.empty()) {
            throw std::runtime_error("nothing to undo");
        }
        undo_op op = std::move(history.back());
        history.pop_back();
        history_bytes -= op.bytes;
        for (auto pit = op.parts.rbegin(); pit != op.parts.rend(); ++pit) {
            const auto & part = *pit;
            ggml_tensor * t = find_tensor(part.name);
            write_bytes_live(t, part.byte_offset, part.old_bytes.data(), part.old_bytes.size());
        }
        if (op.kind == "expert" && op.expert_layer >= 0 && op.expert_index >= 0) {
            experts_off.erase({op.expert_layer, op.expert_index});
        }
        if (op.kind == "steering") {
            steering_enabled.clear();
        }
        if (op.kind == "preset" && active_preset == op.preset_id) {
            active_preset.clear();
        }
        if (op.kind == "random") {
            active_random = false;
            active_random_steps.clear();
        }
        for (const auto & part : op.parts) {
            bool still = false;
            for (const auto & h : history) {
                for (const auto & p : h.parts) {
                    if (p.name == part.name) {
                        still = true;
                        break;
                    }
                }
                if (still) break;
            }
            if (!still) {
                edited.erase(part.name);
            }
        }
        if (profile_enabled && history.empty() && edited.empty()) {
            profile_enabled = false;
            active_profile.clear();
            profile_applied_on_load = false;
            save_profile_store();
        }
        return json {
            {"changed", true},
            {"description", op.description},
            {"bytes_restored", op.bytes},
            {"can_undo", !history.empty()},
            {"undo_bytes", history_bytes},
            {"edited_count", edited.size()},
        };
    }


    // ---- layer-stop debugger ----
    std::mutex debug_mutex;
    std::condition_variable debug_cv;
    llama_context * debug_ctx = nullptr;
    const llama_vocab * debug_vocab = nullptr;
    int debug_n_layer = 0;
    int debug_n_embd = 0;
    int debug_target_layer = 0;
    int debug_stop_layer = 0;
    int debug_hold_l_last = -1;
    int debug_skip_layer = -1;
    bool debug_skip_done = false;
    bool debug_armed = false;
    bool debug_active = false;
    bool debug_initial_hit = false;
    bool debug_held = false;
    bool debug_finished = false;
    bool debug_auto_released = false;
    bool debug_top_tokens_current = false;
    bool debug_edit_pending = false;
    bool debug_edit_refreshing = false;
    int debug_held_branch = 0;
    int debug_wait_branch = 0;
    int debug_edit_count = 0;
    int debug_token_index = -1;
    int debug_n_tokens = 0;
    int debug_hc = 1;
    bool debug_hidden_is3d = false;
    int debug_hidden_type = 0;
    int64_t debug_timeout_ms = 30000;
    int64_t debug_deadline_ms = 0;
    std::string debug_release_reason;
    std::string debug_pending_action;
    ggml_tensor * debug_hidden_t = nullptr;
    std::vector<float> debug_hidden_raw;
    int64_t debug_hidden_nb[4] = {0, 0, 0, 0};
    std::vector<float> debug_hidden_vec;
    json debug_hidden_stats = json::object();
    json debug_top_tokens = json::array();
    std::string debug_top_tokens_note;

    static int64_t debug_now_ms() {
        using namespace std::chrono;
        return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
    }

    void debug_reset_fields_locked() {
        debug_ctx = nullptr; debug_vocab = nullptr; debug_n_layer = 0; debug_n_embd = 0;
        debug_target_layer = 0; debug_stop_layer = 0; debug_hold_l_last = -1; debug_skip_layer = -1;
        debug_skip_done = false; debug_armed = false; debug_active = false; debug_initial_hit = false;
        debug_held = false; debug_finished = false; debug_auto_released = false; debug_top_tokens_current = false;
        debug_edit_count = 0; debug_edit_pending = false; debug_edit_refreshing = false; debug_held_branch = 0; debug_wait_branch = 0;
        debug_token_index = -1; debug_n_tokens = 0; debug_hc = 1; debug_hidden_is3d = false; debug_hidden_type = 0;
        debug_timeout_ms = 30000; debug_deadline_ms = 0; debug_release_reason.clear(); debug_pending_action.clear();
        debug_hidden_t = nullptr; debug_hidden_raw.clear(); debug_hidden_vec.clear();
        debug_hidden_stats = json::object(); debug_top_tokens = json::array(); debug_top_tokens_note.clear();
    }

    void debug_reset() {
        std::lock_guard<std::mutex> lock(debug_mutex);
        debug_reset_fields_locked();
    }

    json debug_snapshot_locked() const {
        json j = {
            {"armed", debug_armed}, {"active", debug_active}, {"held", debug_held},
            {"finished", debug_finished}, {"timeout_ms", debug_timeout_ms},
            {"timeout_sec", debug_timeout_ms / 1000}, {"auto_released", debug_auto_released},
            {"release_reason", debug_release_reason}, {"target_layer", debug_target_layer},
            {"layer", debug_stop_layer}, {"completed_layer", debug_stop_layer - 1},
            {"token_index", debug_token_index}, {"n_tokens", debug_n_tokens},
            {"edit_count", debug_edit_count}, {"held_branch", debug_held_branch}, {"wait_branch", debug_wait_branch}, {"top_tokens_current", debug_top_tokens_current},
            {"top_tokens_note", debug_top_tokens_note},
            {"hidden", debug_hidden_stats}, {"top_tokens", debug_top_tokens},
        };
        int64_t remaining = 0;
        if (debug_held) {
            remaining = debug_deadline_ms - debug_now_ms();
            if (remaining < 0) remaining = 0;
        }
        j["remaining_ms"] = remaining;
        return j;
    }

    void debug_compute_hidden_stats_locked() {
        if (debug_hidden_raw.empty() || debug_n_embd <= 0) {
            debug_hidden_stats = json::object();
            debug_hidden_vec.clear();
            return;
        }
        const int64_t dim = debug_n_embd;
        const int64_t hc  = debug_hc;
        const int64_t tok = debug_token_index;
        const bool is3d = debug_hidden_is3d;
        debug_hidden_vec.assign((size_t) dim, 0.0f);
        double sum_all = 0.0;
        float vmin = std::numeric_limits<float>::infinity();
        float vmax = -std::numeric_limits<float>::infinity();
        for (int64_t i = 0; i < dim; ++i) {
            double sum = 0.0;
            for (int64_t st = 0; st < hc; ++st) {
                const int64_t off = is3d
                    ? (tok * debug_hidden_nb[2] + st * debug_hidden_nb[1] + i * debug_hidden_nb[0])
                    : (tok * debug_hidden_nb[1] + i * debug_hidden_nb[0]);
                const size_t idx = (size_t) (off / 4);
                const float v = idx < debug_hidden_raw.size() ? debug_hidden_raw[idx] : 0.0f;
                sum += (double) v;
            }
            const float mv = (float) (sum / (double) hc);
            debug_hidden_vec[(size_t) i] = mv;
            sum_all += (double) mv;
            if (mv < vmin) vmin = mv;
            if (mv > vmax) vmax = mv;
        }
        json first = json::array();
        for (int64_t i = 0; i < dim && i < 8; ++i) {
            first.push_back((double) debug_hidden_vec[(size_t) i]);
        }
        debug_hidden_stats = json {
            {"dim", dim}, {"hc", hc}, {"token_index", debug_token_index},
            {"min", (double) vmin}, {"max", (double) vmax},
            {"mean", sum_all / (double) dim}, {"first", first},
        };
    }

    void debug_clear_top_locked(const std::string & note) {
        debug_top_tokens = json::array();
        debug_top_tokens_current = false;
        debug_top_tokens_note = note;
    }

    void debug_capture_hidden_locked(ggml_tensor * t) {
        if (!t) throw std::runtime_error("debug: held hidden tensor is null");
        debug_hidden_t = t;
        debug_n_embd = (int) t->ne[0];
        debug_hidden_type = (int) t->type;
        const bool is3d = (t->ne[2] == 0) ? true : (t->ne[2] >= 1 && t->ne[1] > 1 && t->ne[1] <= 16);
        debug_hidden_is3d = is3d;
        debug_hc = is3d ? (int) std::max<int64_t>(1, t->ne[1]) : 1;
        const int64_t nt = is3d ? t->ne[2] : t->ne[1];
        debug_n_tokens = (int) nt;
        debug_token_index = nt > 0 ? (int) (nt - 1) : -1;
        for (int i = 0; i < 4; ++i) debug_hidden_nb[i] = t->nb[i];
        const size_t n_bytes = ggml_nbytes(t);
        if (nt == 0 || n_bytes == 0) {
            debug_hidden_raw.clear();
            debug_hidden_vec.clear();
            debug_hidden_stats = json {
                {"dim", debug_n_embd}, {"hc", debug_hc}, {"token_index", debug_token_index},
                {"n_tokens", debug_n_tokens},
            };
            return;
        }
        if (t->type != GGML_TYPE_F32 || (n_bytes % sizeof(float)) != 0) {
            throw std::runtime_error("debug: held hidden tensor has invalid type or size");
        }
        debug_hidden_raw.resize(n_bytes / sizeof(float));
        ggml_backend_tensor_get(t, debug_hidden_raw.data(), 0, n_bytes);
        debug_compute_hidden_stats_locked();
    }

    void debug_capture_top_locked(ggml_tensor * t) {
        debug_top_tokens = json::array();
        debug_top_tokens_current = false;
        if (!t || t->type != GGML_TYPE_F32 || !debug_vocab || t->ne[0] <= 0 || t->ne[1] <= 0) return;
        const int64_t n_vocab = t->ne[0];
        const int64_t tok = std::min<int64_t>(std::max<int64_t>(0, debug_token_index), std::max<int64_t>(0, t->ne[1] - 1));
        const size_t off = (size_t) tok * (size_t) t->nb[1];
        std::vector<float> logits((size_t) n_vocab);
        ggml_backend_tensor_get(t, logits.data(), off, (size_t) n_vocab * sizeof(float));
        const int top_n = (int) std::min<int64_t>(5, n_vocab);
        std::vector<int> ids((size_t) n_vocab);
        for (int64_t i = 0; i < n_vocab; ++i) ids[(size_t) i] = (int) i;
        std::partial_sort(ids.begin(), ids.begin() + top_n, ids.end(), [&](int a, int b) {
            return logits[(size_t) a] > logits[(size_t) b];
        });
        for (int k = 0; k < top_n; ++k) {
            const int id = ids[(size_t) k];
            char buf[128];
            const int32_t n = llama_token_to_piece(debug_vocab, id, buf, sizeof(buf), 0, false);
            std::string piece = n > 0 ? std::string(buf, (size_t) n) : std::string();
            debug_top_tokens.push_back(json {
                {"token", id}, {"piece", piece}, {"logit", (double) logits[(size_t) id]},
            });
        }
        debug_top_tokens_current = true;
    }

    bool debug_hold_and_handle_locked(std::unique_lock<std::mutex> & lock) {
        const int64_t wait_ms = debug_timeout_ms > 0 ? debug_timeout_ms : 30000;
        debug_held = true;
        debug_deadline_ms = debug_now_ms() + wait_ms;
        debug_pending_action.clear();
        debug_cv.notify_all();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_ms);
        while (debug_active && debug_pending_action.empty()) {
            if (debug_edit_pending && debug_hidden_t) {
                if (!debug_hidden_raw.empty()) {
                    ggml_backend_tensor_set(debug_hidden_t, debug_hidden_raw.data(), 0, debug_hidden_raw.size() * sizeof(float));
                }
                debug_edit_pending = false;
                debug_pending_action = "edit_refresh";
                break;
            }
            if (debug_cv.wait_until(lock, deadline) == std::cv_status::timeout) {
                if (debug_pending_action.empty()) debug_pending_action = "timeout";
                break;
            }
        }
        if (debug_pending_action.empty()) debug_pending_action = debug_active ? "timeout" : "continue";
        const std::string act = debug_pending_action;
        debug_pending_action.clear();
        debug_held = false;
        if (act == "edit_refresh") {
            debug_edit_refreshing = true;
            debug_wait_branch = debug_held_branch + 1;
            debug_clear_top_locked("recomputing top tokens for the edited hidden...");
            debug_cv.notify_all();
            return true;
        } else if (act == "timeout") {
            debug_auto_released = true; debug_release_reason = "timeout";
            debug_active = false; debug_armed = false; debug_finished = true;
            debug_clear_top_locked("pass released by the fixed time limit; top tokens are shown only while held");
        } else if (act == "continue") {
            debug_release_reason = "continue";
            debug_active = false; debug_armed = false; debug_finished = true;
            debug_clear_top_locked("pass released; top tokens are shown only while held");
        } else if (act == "step") {
            if (debug_stop_layer < debug_n_layer) {
                debug_stop_layer++;
                debug_held_branch = 0;
                debug_clear_top_locked("waiting for the next stop...");
            } else {
                debug_release_reason = "end";
                debug_active = false; debug_armed = false; debug_finished = true;
                debug_clear_top_locked("pass released at the end of the layers; top tokens are shown only while held");
            }
        } else if (act == "skip") {
            debug_release_reason = "skip_layer";
            debug_active = false; debug_armed = false; debug_finished = true;
            debug_skip_layer = -1;
            debug_clear_top_locked("layer skipped and pass released; top tokens are shown only while held");
        } else {
            debug_release_reason = "abandoned";
            debug_active = false; debug_armed = false; debug_finished = true;
            debug_clear_top_locked("pass released; top tokens are shown only while held");
        }
        return true;
    }

    static bool debug_parse_logits_name(const char * name, int & layer, int & branch) {
        if (std::strncmp(name, "lw_dbg_logits-", 14) == 0) {
            layer = std::atoi(name + 14); branch = 0; return true;
        }
        if (std::strncmp(name, "lw_dbg_logits_r", 15) == 0) {
            const char c = name[15];
            if ((c == 49 || c == 50) && name[16] == 45) {
                layer = std::atoi(name + 17); branch = c - 48; return true;
            }
        }
        return false;
    }

    bool debug_callback(ggml_tensor * t, bool ask) {
        const char * name = ggml_get_name(t);
        if (!name) return false;
        bool is_dbg = false;
        int branch = 0;
        int il = -1;
        if (debug_parse_logits_name(name, il, branch)) {
            is_dbg = true;
        } else if (std::strncmp(name, "l_last-", 7) == 0 || std::strncmp(name, "l_out-", 6) == 0) {
            const int off = std::strncmp(name, "l_last-", 7) == 0 ? 7 : 6;
            const char * p = name + off;
            if (*p < 48 || *p > 57) return false;
            while (*p >= 48 && *p <= 57) ++p;
            if (*p != 0) return false;
            il = std::atoi(name + off);
        } else {
            return false;
        }
        std::unique_lock<std::mutex> lock(debug_mutex);
        if (!debug_active || !debug_armed) return false;
        if (is_dbg) {
            if (ask) {
                if (debug_edit_refreshing) return branch == debug_wait_branch && il == debug_stop_layer;
                return branch == 0 && il == debug_stop_layer;
            }
            if (debug_edit_refreshing) {
                if (branch != debug_wait_branch || il != debug_stop_layer) return true;
                try {
                    if (debug_hidden_t && debug_token_index >= 0) {
                        size_t voff = (size_t) debug_token_index * (size_t) debug_hidden_nb[2];
                        float vv = 0.0f;
                        ggml_backend_tensor_get(debug_hidden_t, &vv, voff, sizeof(vv));
                    }
                    debug_capture_top_locked(t);
                } catch (const std::exception & e) {
                    debug_release_reason = std::string("error:") + e.what();
                    debug_active = false; debug_armed = false; debug_finished = true;
                    debug_edit_refreshing = false; debug_wait_branch = 0;
                    debug_clear_top_locked("edit refresh failed");
                    debug_cv.notify_all();
                    return true;
                }
                debug_top_tokens_note.clear();
                debug_edit_refreshing = false;
                debug_wait_branch = 0;
                debug_held_branch = branch;
                return debug_hold_and_handle_locked(lock);
            }
            if (branch != 0 || il != debug_stop_layer) return true;
            if (debug_hidden_t == nullptr) {
                debug_release_reason = "error:no_hidden_tensor";
                debug_active = false; debug_armed = false; debug_finished = true;
                debug_clear_top_locked("no held hidden tensor");
                return true;
            }
            try {
                debug_capture_hidden_locked(debug_hidden_t);
                debug_capture_top_locked(t);
            } catch (const std::exception & e) {
                debug_release_reason = std::string("error:") + e.what();
                debug_active = false; debug_armed = false; debug_finished = true;
                debug_clear_top_locked("capture failed");
                return true;
            }
            debug_top_tokens_note.clear();
            debug_held_branch = 0;
            return debug_hold_and_handle_locked(lock);
        }
        if (ask) {
            debug_hidden_t = t;
            if (il + 1 == debug_stop_layer && !debug_edit_refreshing) return true;
            return false;
        }
        if (il + 1 == debug_stop_layer && !debug_edit_refreshing) {
            try {
                debug_capture_hidden_locked(t);
            } catch (const std::exception & e) {
                debug_release_reason = std::string("error:") + e.what();
                debug_active = false; debug_armed = false; debug_finished = true;
                debug_clear_top_locked("capture failed");
                return true;
            }
            if (t->ne[2] == 0) {
                debug_capture_top_locked(nullptr);
                debug_top_tokens_note = "last layer cropped to 0 output rows in this pass; there is no output-token hidden vector to hold or score";
                debug_held_branch = 0;
                return debug_hold_and_handle_locked(lock);
            }
            return true;
        }
        return true;
    }

    json debug_arm_impl(llama_context * ctx, int64_t layer, int64_t timeout_ms) {
        std::lock_guard<std::mutex> lock(debug_mutex);
        if (!ctx) throw std::runtime_error("debug: no running context");
        if (debug_active || debug_held) throw std::runtime_error("debug: a layer-stop pass is already active");
        const llama_model * model = llama_get_model(ctx);
        if (!model) throw std::runtime_error("debug: no running model");
        const int n_layer = llama_model_n_layer(model);
        if (layer < 1 || layer >= n_layer) {
            throw std::runtime_error("debug: layer must be between 1 and " + std::to_string(n_layer - 1));
        }
        debug_reset_fields_locked();
        debug_ctx = ctx;
        debug_vocab = llama_model_get_vocab(model);
        debug_n_layer = n_layer;
        debug_n_embd = llama_model_n_embd(model);
        debug_target_layer = (int) layer;
        debug_stop_layer = (int) layer;
        debug_timeout_ms = 30000;
        (void) timeout_ms;
        debug_armed = true;
        debug_active = true;
        llama_set_lw_debug_layer(ctx, (int32_t) layer);
        llama_set_eval_callback(ctx, &server_live_weights::impl::debug_eval_cb, this);
        return debug_snapshot_locked();
    }

    json debug_disarm_impl(llama_context * ctx) {
        {
            std::lock_guard<std::mutex> lock(debug_mutex);
            if (debug_held) {
                debug_release_reason = "disarm";
                debug_pending_action = "continue";
                debug_cv.notify_all();
            }
            debug_active = false;
            debug_armed = false;
            debug_hold_l_last = -1;
            debug_skip_layer = -1;
        }
        if (ctx) {
            llama_set_lw_debug_layer(ctx, -1);
            llama_set_eval_callback(ctx, nullptr, nullptr);
        }
        std::lock_guard<std::mutex> lock(debug_mutex);
        return debug_snapshot_locked();
    }

    static bool debug_eval_cb(ggml_tensor * t, bool ask, void * user_data) {
        auto * self = static_cast<server_live_weights::impl *>(user_data);
        if (!self) return false;
        return self->debug_callback(t, ask);
    }

    json debug_state_impl() {
        std::lock_guard<std::mutex> lock(debug_mutex);
        return debug_snapshot_locked();
    }

    json debug_edit_impl(int64_t index, double value) {
        std::unique_lock<std::mutex> lock(debug_mutex);
        if (!debug_held || !debug_active || !debug_hidden_t) {
            throw std::runtime_error("debug: no held pass to edit");
        }
        if (debug_n_tokens <= 0 || debug_token_index < 0 || debug_hidden_raw.empty()) {
            throw std::runtime_error("debug: this held point has no output-token hidden vector to edit");
        }
        if (debug_held_branch + 1 >= 3) {
            throw std::runtime_error("debug: no fresh head branch left at this stop; step to the next layer before editing again");
        }
        if (!std::isfinite(value)) throw std::runtime_error("debug: value must be finite");
        if (index < 0 || index >= debug_n_embd) {
            throw std::runtime_error("debug: index out of range for dim " + std::to_string(debug_n_embd));
        }
        const int64_t tok = debug_token_index;
        const int64_t hc = debug_hc;
        double sum = 0.0;
        for (int64_t st = 0; st < hc; ++st) {
            const int64_t off = debug_hidden_is3d ? (tok * debug_hidden_nb[2] + st * debug_hidden_nb[1] + index * debug_hidden_nb[0]) : (tok * debug_hidden_nb[1] + index * debug_hidden_nb[0]);
            const size_t idx = (size_t) (off / 4);
            if (idx >= debug_hidden_raw.size()) throw std::runtime_error("debug: hidden index out of bounds");
            sum += (double) debug_hidden_raw[idx];
        }
        const double cur = sum / (double) hc;
        const double delta = (double) value - cur;
        for (int64_t st = 0; st < hc; ++st) {
            const int64_t off = debug_hidden_is3d ? (tok * debug_hidden_nb[2] + st * debug_hidden_nb[1] + index * debug_hidden_nb[0]) : (tok * debug_hidden_nb[1] + index * debug_hidden_nb[0]);
            const size_t idx = (size_t) (off / 4);
            debug_hidden_raw[idx] = (float) ((double) debug_hidden_raw[idx] + delta);
        }
        debug_edit_count++;
        debug_compute_hidden_stats_locked();
        debug_edit_pending = true;
        debug_top_tokens = json::array();
        debug_top_tokens_current = false;
        debug_top_tokens_note = "recomputing top tokens for the edited hidden...";
        debug_cv.notify_all();
        const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        debug_cv.wait_until(lock, wait_deadline, [&]() {
            return !debug_edit_pending && !debug_edit_refreshing && debug_held;
        });
        if (debug_edit_pending || debug_edit_refreshing || !debug_held) {
            throw std::runtime_error("debug: timed out refreshing top tokens for the edited hidden");
        }
        return debug_snapshot_locked();
    }

    json debug_signal_action(const std::string & action) {
        std::lock_guard<std::mutex> lock(debug_mutex);
        if (!debug_held || !debug_active) {
            throw std::runtime_error("debug: the forward pass is not held");
        }
        if (!debug_pending_action.empty()) {
            throw std::runtime_error("debug: another action is already pending");
        }
        debug_pending_action = action;
        debug_held = false;
        debug_clear_top_locked(action == "step" ? "waiting for the next stop..." :
            action == "skip" ? "skipping the next layer; pass releasing..." :
            "pass releasing; top tokens are shown only while held");
        debug_cv.notify_all();

        return debug_snapshot_locked();
    }

    json residency_to_json(const llama_lw_state_info & st) {
        json layers = json::array();
        int n_resident = 0;
        for (const auto & li : st.layers) {
            if (li.resident) n_resident++;
            layers.push_back(json {
                {"layer", li.layer},
                {"resident", li.resident},
                {"location", li.resident ? "VRAM" : "RAM"},
                {"storage", li.resident ? "gpu_vram_resident" : "host_ram_staged_to_gpu"},
                {"backend", st.device_name},
                {"bytes", li.bytes},
                {"vram_bytes", li.vram_bytes},
                {"ram_bytes", li.ram_bytes},
                {"runs", li.runs},
                {"resident_runs", li.resident_runs},
                {"pulled_runs", li.pulled_runs},
                {"pulls", li.pulls},
                {"pull_bytes", li.pull_bytes},
                {"pull_time_ms", (double) li.pull_time_us / 1000.0},
                {"last_pull_pass", li.last_pull_pass},
            });
        }
        return json {
            {"enabled", st.enabled},
            {"partial", st.enabled},
            {"n_layer", st.n_layer},
            {"resident_layers", n_resident},
            {"weights_vram_bytes", st.weights_vram_bytes},
            {"weights_ram_bytes", st.weights_ram_bytes},
            {"staging_bytes", st.staging_bytes},
            {"vram_total_bytes", st.vram_total_bytes},
            {"vram_free_bytes", st.vram_free_bytes},
            {"vram_used_bytes", st.vram_used_bytes},
            {"device", st.device_name},
            {"pass_id", st.pass_id},
            {"layers", layers},
            {"expert_usage_measured", false},
            {"expert_usage_note", "Expert-use counts are not measured: this build has no routing counter attached to MoE top-k expert selection, so this page shows only measured layer residency, transfers and runs."},
            {"note", "Non-resident layer weights are kept in host RAM and copied into the GPU staging buffer when that layer runs. Compute is always on the GPU; no CPU inference."},
        };
    }

    json action_residency_state(llama_model * model, const std::string & model_path) {
        ensure_model(model, model_path);
        llama_lw_state_info st;
        model->lw_get_state(st);
        return residency_to_json(st);
    }

    json action_residency_set(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        llama_lw_state_info before;
        model->lw_get_state(before);
        if (!req.contains("resident") || !req.at("resident").is_array()) {
            throw std::runtime_error("residency_set requires a boolean \"resident\" array with one entry per layer");
        }
        const json & arr = req.at("resident");
        if ((int) arr.size() != before.n_layer) {
            throw std::runtime_error("resident array length must match layer count " + std::to_string(before.n_layer));
        }
        std::vector<bool> want;
        want.reserve(arr.size());
        for (const auto & v : arr) {
            if (!v.is_boolean()) {
                throw std::runtime_error("resident array must contain only booleans");
            }
            want.push_back(v.get<bool>());
        }
        std::string err;
        if (!model->lw_set_resident(want, err)) {
            throw std::runtime_error(err);
        }
        llama_lw_state_info after;
        model->lw_get_state(after);
        json out = residency_to_json(after);
        out["changed"] = false;
        out["residency_changed"] = true;
        out["before"] = {
            {"resident_layers", residency_to_json(before)["resident_layers"]},
            {"weights_vram_bytes", before.weights_vram_bytes},
            {"weights_ram_bytes", before.weights_ram_bytes},
            {"vram_used_bytes", before.vram_used_bytes},
            {"vram_free_bytes", before.vram_free_bytes},
        };
        out["after"] = {
            {"resident_layers", out["resident_layers"]},
            {"weights_vram_bytes", after.weights_vram_bytes},
            {"weights_ram_bytes", after.weights_ram_bytes},
            {"vram_used_bytes", after.vram_used_bytes},
            {"vram_free_bytes", after.vram_free_bytes},
        };
        return out;
    }


    void sandbox_record_outside_refusal(const json & req, const std::string & reason) {
        json entry = {
            {"time", sandbox_now()},
            {"source", "outside_cage"},
            {"reason", reason},
        };
        for (const char * k : {"tensor", "scope", "row", "block", "op", "value"}) {
            if (req.contains(k) && !req.at(k).is_null()) entry[k] = req.at(k);
        }
        std::lock_guard<std::mutex> slock(sandbox_mutex);
        if (sandbox.outside_refusals.size() < 200) sandbox.outside_refusals.push_back(std::move(entry));
    }

    json sandbox_state_to_json() {
        json out;
        {
            std::lock_guard<std::mutex> slock(sandbox_mutex);
            out = {
                {"active", sandbox.active},
                {"running", sandbox.running},
                {"done", sandbox.done},
                {"restored", sandbox.restored},
                {"id", sandbox.id},
                {"task", sandbox.task},
                {"script", sandbox.script},
                {"cage_command", sandbox.cage_command},
                {"server_url", sandbox.server_url},
                {"status", sandbox.status},
                {"cage_exit_code", sandbox.cage_exit},
                {"cage_stdout", sandbox.cage_stdout},
                {"cage_stderr", sandbox.cage_stderr},
                {"error", sandbox.error},
                {"start_time", sandbox.start_time},
                {"end_time", sandbox.end_time},
                {"gate_log_tail", sandbox.gate_log_tail},
                {"scratch_dir", sandbox.scratch_dir},
                {"edits_applied", sandbox.edits_applied},
                {"edits_refused", sandbox.edits_refused},
                {"refused_edits", sandbox.outside_refusals},
                {"outside_refusals", sandbox.outside_refusals},
                {"probe", sandbox_probe_result},
                {"restore_result", sandbox_restore_result},
            };
        }
        json edited_arr = json::array();
        for (const auto & n : edited) edited_arr.push_back(n);
        out["edited_tensors"] = edited_arr;
        out["edited_tensor_count"] = edited_arr.size();
        out["gate_rule"] = "Only the cage gate can send edits while a sandbox session is active. Direct edits from outside the cage path are refused.";
        return out;
    }

    void sandbox_run_cage(std::string server_url, std::string model_name, std::string token, std::string scratch,
                          std::string gate_path, std::string socket_path, std::string gate_log,
                          std::vector<std::string> cage_argv) {
        std::vector<std::string> gate_argv = {
            "/usr/bin/python3", "-I", gate_path, socket_path, token, server_url, gate_log,
        };
        if (!model_name.empty()) gate_argv.push_back(model_name);
        pid_t gate_pid = sandbox_spawn_logged(gate_argv, gate_log);
        bool gate_ready = false;
        for (int i = 0; i < 80; ++i) {
            if (sandbox_file_exists(socket_path)) {
                gate_ready = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        if (gate_pid < 0 || !gate_ready) {
            if (gate_pid > 0) {
                kill(gate_pid, SIGTERM);
                int st = 0;
                waitpid(gate_pid, &st, 0);
            }
            std::lock_guard<std::mutex> slock(sandbox_mutex);
            sandbox.running = false;
            sandbox.done = true;
            sandbox.status = "failed";
            sandbox.error = "could not start the sandbox gate";
            sandbox.end_time = sandbox_now();
            sandbox.gate_log_tail = sandbox_read_tail(gate_log, 4000);
            return;
        }
        std::string output;
        bool timed_out = false;
        int rc = sandbox_run_capture(cage_argv, 60000, output, timed_out);
        kill(gate_pid, SIGTERM);
        int st = 0;
        while (waitpid(gate_pid, &st, 0) < 0 && errno == EINTR) {}
        std::string gate_tail = sandbox_read_tail(gate_log, 4000);
        std::lock_guard<std::mutex> slock(sandbox_mutex);
        sandbox.running = false;
        sandbox.done = true;
        sandbox.cage_exit = rc;
        sandbox.cage_stdout = output;
        sandbox.cage_stderr.clear();
        sandbox.gate_log_tail = gate_tail;
        sandbox.end_time = sandbox_now();
        if (timed_out) {
            sandbox.status = "failed";
            sandbox.error = "cage timed out after 60 seconds";
        } else if (rc != 0) {
            sandbox.status = "failed";
            sandbox.error = "cage script exited with code " + std::to_string(rc);
        } else {
            sandbox.status = sandbox.edits_applied.empty() ? "done_no_edits" : "done";
        }
    }

    json action_sandbox_state(llama_model * model, const std::string & model_path) {
        ensure_model(model, model_path);
        return sandbox_state_to_json();
    }

    json action_sandbox_start(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        const std::string script = json_string(req, "script");
        if (script.empty()) throw std::runtime_error("sandbox_start requires a non-empty \"script\"");
        if (script.size() > 65536) throw std::runtime_error("sandbox script is too large (limit 65536 bytes)");
        const std::string task = json_string(req, "task", "");
        const std::string model_name = json_string(req, "model", "");
        std::string server_url = json_string(req, "server_url", "");
        while (!server_url.empty() && server_url.back() == '/') server_url.pop_back();
        if (!sandbox_origin_is_allowed(server_url)) {
            throw std::runtime_error("sandbox_start requires server_url as the local page origin (for example http://127.0.0.1:<port>, http://localhost:<port>, or this server's own address and port)");
        }
        const std::string worker_path = sandbox_tool_path("sandbox_worker.py");
        const std::string gate_path = sandbox_tool_path("sandbox_gate.py");
        if (worker_path.empty() || gate_path.empty()) {
            throw std::runtime_error("sandbox helper scripts tools/server/sandbox_worker.py and tools/server/sandbox_gate.py were not found");
        }
        {
            std::lock_guard<std::mutex> slock(sandbox_mutex);
            if (sandbox.active) {
                throw std::runtime_error("a sandbox session is already active; restore original weights first");
            }
        }
        if (sandbox_thread.joinable()) sandbox_thread.join();
        const std::string id = std::to_string((long long) std::time(nullptr)) + "-" + std::to_string((long long) getpid()) + "-" + sandbox_random_hex(4);
        const std::string base_dir = "/tmp/grayllama-sandbox-" + id;
        const std::string scratch = base_dir + "/scratch";
        const std::string empty_home = base_dir + "/emptyhome";
        const std::string host_dir = base_dir + "/host";
        std::error_code ec;
        std::filesystem::create_directories(scratch, ec);
        std::filesystem::create_directories(empty_home, ec);
        std::filesystem::create_directories(host_dir, ec);
        if (ec) throw std::runtime_error("could not create sandbox scratch directory: " + ec.message());
        {
            std::ifstream wf(worker_path, std::ios::binary);
            if (!wf) throw std::runtime_error("could not read sandbox_worker.py");
            std::ofstream wout(scratch + "/sandbox_worker.py", std::ios::binary);
            if (!wout) throw std::runtime_error("could not copy sandbox_worker.py into sandbox scratch");
            wout << wf.rdbuf();
        }
        {
            std::ofstream f(scratch + "/model_script.py", std::ios::binary);
            if (!f) throw std::runtime_error("could not write model script into sandbox scratch");
            f << script;
        }
        const std::string socket_path = scratch + "/gate.sock";
        const std::string gate_log = host_dir + "/gate.log";
        std::vector<std::string> cage_argv = sandbox_cage_argv(scratch, empty_home, worker_path, "/tmp/model_script.py");
        const std::string cage_command = sandbox_join_argv(cage_argv);
        const std::string token = sandbox_random_hex(24);
        {
            std::lock_guard<std::mutex> slock(sandbox_mutex);
            sandbox = sandbox_session();
            sandbox.active = true;
            sandbox.running = true;
            sandbox.done = false;
            sandbox.restored = false;
            sandbox.id = id;
            sandbox.task = task;
            sandbox.script = script;
            sandbox.cage_command = cage_command;
            sandbox.server_url = server_url;
            sandbox.status = "running";
            sandbox.start_time = sandbox_now();
            sandbox.scratch_dir = base_dir;
            sandbox_token = token;
            sandbox_restore_result = json::object();
        }
        sandbox_thread = std::thread([this, server_url, model_name, token, scratch, gate_path, socket_path, gate_log, cage_argv]() {
            sandbox_run_cage(server_url, model_name, token, scratch, gate_path, socket_path, gate_log, cage_argv);
        });
        return sandbox_state_to_json();
    }

    json action_sandbox_gate_edit(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        const std::string token = json_string(req, "token", "");
        {
            std::lock_guard<std::mutex> slock(sandbox_mutex);
            if (!sandbox.active) {
                throw std::runtime_error("gate edit refused: no active sandbox cage session");
            }
            if (token.empty() || token != sandbox_token) {
                json entry = {{"time", sandbox_now()}, {"source", "gate"}, {"reason", "bad or missing cage token"}};
                if (sandbox.edits_refused.size() < 200) sandbox.edits_refused.push_back(std::move(entry));
                throw std::runtime_error("gate edit refused: bad or missing cage token");
            }
            if (!sandbox.running) {
                json entry = {{"time", sandbox_now()}, {"source", "gate"}, {"reason", "cage session is not running"}};
                if (sandbox.edits_refused.size() < 200) sandbox.edits_refused.push_back(std::move(entry));
                throw std::runtime_error("gate edit refused: cage session is not running");
            }
        }
        if (!req.contains("edits") || !req.at("edits").is_array()) {
            throw std::runtime_error("sandbox_gate_edit requires an \"edits\" array");
        }
        const json & edits = req.at("edits");
        if (edits.empty() || edits.size() > 16) {
            throw std::runtime_error("sandbox_gate_edit requires 1 to 16 edits");
        }
        json results = json::array();
        bool any_applied = false;
        bool all_ok = true;
        for (const auto & edit : edits) {
            json item = {{"ok", false}, {"edit", edit}};
            if (!edit.is_object()) {
                item["error"] = "edit must be a JSON object";
                all_ok = false;
                results.push_back(item);
                std::lock_guard<std::mutex> slock(sandbox_mutex);
                if (sandbox.edits_refused.size() < 200) sandbox.edits_refused.push_back({{"time", sandbox_now()}, {"source", "cage_gate"}, {"edit", edit}, {"reason", item["error"]}});
                continue;
            }
            try {
                g_sandbox_gate_authorized = true;
                json r = action_op(model, model_path, edit);
                g_sandbox_gate_authorized = false;
                item["ok"] = true;
                item["result"] = r;
                any_applied = true;
                std::lock_guard<std::mutex> slock(sandbox_mutex);
                if (sandbox.edits_applied.size() < 200) sandbox.edits_applied.push_back({{"time", sandbox_now()}, {"source", "cage_gate"}, {"edit", edit}, {"result", r}});
            } catch (const std::exception & e) {
                g_sandbox_gate_authorized = false;
                all_ok = false;
                item["error"] = e.what();
                std::lock_guard<std::mutex> slock(sandbox_mutex);
                if (sandbox.edits_refused.size() < 200) sandbox.edits_refused.push_back({{"time", sandbox_now()}, {"source", "cage_gate"}, {"edit", edit}, {"reason", e.what()}});
            }
            results.push_back(item);
        }
        return json {{"ok", all_ok && any_applied}, {"changed", any_applied}, {"gate", "cage"}, {"results", results}};
    }

    json action_sandbox_restore(llama_model * model, const std::string & model_path, const json & req) {
        (void) req;
        ensure_model(model, model_path);
        {
            std::lock_guard<std::mutex> slock(sandbox_mutex);
            if (sandbox.running) {
                throw std::runtime_error("cannot restore original weights while the cage is still running");
            }
        }
        json r = action_restore(model, model_path, json {{"all", true}});
        {
            std::lock_guard<std::mutex> slock(sandbox_mutex);
            sandbox.active = false;
            sandbox.restored = true;
            sandbox.status = "restored";
            sandbox_restore_result = r;
        }
        json out = sandbox_state_to_json();
        out["changed"] = json_value(r, "changed", false);
        out["restore"] = r;
        return out;
    }

    json action_sandbox_probe(llama_model * model, const std::string & model_path, const json & req) {
        (void) req;
        ensure_model(model, model_path);
        const std::string worker_path = sandbox_tool_path("sandbox_worker.py");
        if (worker_path.empty()) {
            throw std::runtime_error("sandbox helper script tools/server/sandbox_worker.py was not found");
        }
        const std::string id = "probe-" + std::to_string((long long) std::time(nullptr)) + "-" + sandbox_random_hex(4);
        const std::string base_dir = "/tmp/grayllama-sandbox-" + id;
        const std::string scratch = base_dir + "/scratch";
        const std::string empty_home = base_dir + "/emptyhome";
        std::error_code ec;
        std::filesystem::create_directories(scratch, ec);
        std::filesystem::create_directories(empty_home, ec);
        if (ec) throw std::runtime_error("could not create probe scratch directory: " + ec.message());
        {
            std::ifstream wf(worker_path, std::ios::binary);
            if (!wf) throw std::runtime_error("could not read sandbox_worker.py");
            std::ofstream wout(scratch + "/sandbox_worker.py", std::ios::binary);
            if (!wout) throw std::runtime_error("could not copy sandbox_worker.py into probe scratch");
            wout << wf.rdbuf();
        }
        {
            std::ofstream f(scratch + "/probe.py", std::ios::binary);
            if (!f) throw std::runtime_error("could not write probe script into probe scratch");
            f << SANDBOX_PROBE_PY;
        }
        std::vector<std::string> cage_argv = sandbox_cage_argv(scratch, empty_home, worker_path, "/tmp/probe.py");
        std::string output;
        bool timed_out = false;
        int rc = sandbox_run_capture(cage_argv, 20000, output, timed_out);
        json tests = json::array();
        bool parsed = false;
        {
            size_t end = output.find_last_not_of(" \t\r\n");
            std::string trimmed = (end == std::string::npos) ? std::string() : output.substr(0, end + 1);
            size_t pos = trimmed.find_last_of('\n');
            std::string last = (pos == std::string::npos) ? trimmed : trimmed.substr(pos + 1);
            try {
                json j = json::parse(last);
                if (j.contains("tests")) {
                    tests = j.at("tests");
                    parsed = true;
                }
            } catch (...) {}
        }
        json out = {
            {"ok", rc == 0 && !timed_out && parsed},
            {"command", sandbox_join_argv(cage_argv)},
            {"scratch_dir", base_dir},
            {"exit_code", rc},
            {"timed_out", timed_out},
            {"output", output},
            {"tests", tests},
            {"measured", true},
        };
        {
            std::lock_guard<std::mutex> slock(sandbox_mutex);
            sandbox_probe_result = out;
        }
        return out;
    }


    json ortho_json(const ortho_def & d) {
        return json {
            {"id", d.id},
            {"name", d.name},
            {"target", d.target},
            {"target_token", d.target_token},
            {"dim", (int) d.direction.size()},
            {"measures", d.measures},
        };
    }

    json action_ortho_state(llama_model * model, const std::string & model_path) {
        ensure_model(model, model_path);
        json arr = json::array();
        for (const auto & d : orthos) arr.push_back(ortho_json(d));
        return json {
            {"directions", arr},
            {"active", ortho_active},
            {"strength", ortho_strength},
            {"active_id", ortho_active_id},
            {"edited", edited.size()},
        };
    }

    json action_ortho_build(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        if (!edited.empty()) {
            throw std::runtime_error("edited weights are present; restore original weights before building a hidden-state direction");
        }
        const std::string name = json_string(req, "name", "orthogonalized hidden-state direction");
        const std::string target = json_string(req, "target");
        const int64_t target_token = json_int(req, "target_token", -1);
        if (target.empty() || target_token < 0) throw std::runtime_error("target and target_token are required");
        if (!req.contains("classes") || !req.at("classes").is_array() || req.at("classes").size() < 2) {
            throw std::runtime_error("classes must contain at least two classes of hidden-state examples");
        }
        auto parse_vec = [&](const json & jv) -> std::vector<double> {
            if (!jv.is_array() || jv.empty()) throw std::runtime_error("hidden state must be a non-empty array");
            std::vector<double> v;
            v.reserve(jv.size());
            for (const auto & x : jv) {
                if (!x.is_number()) throw std::runtime_error("hidden state values must be numbers");
                const double d = x.get<double>();
                if (!std::isfinite(d)) throw std::runtime_error("hidden state contains a non-finite value");
                v.push_back(d);
            }
            return v;
        };
        struct cls { std::string name; std::vector<std::vector<double>> vectors; };
        std::vector<cls> classes;
        size_t dim = 0;
        for (const auto & cj : req.at("classes")) {
            if (!cj.is_object() || !cj.contains("examples") || !cj.at("examples").is_array() || cj.at("examples").empty()) {
                throw std::runtime_error("each class needs a non-empty examples array");
            }
            cls c;
            c.name = cj.value("name", "class");
            for (const auto & ex : cj.at("examples")) {
                auto v = parse_vec(ex);
                if (dim == 0) dim = v.size();
                if (v.size() != dim) throw std::runtime_error("hidden state vectors have different lengths");
                c.vectors.push_back(std::move(v));
            }
            classes.push_back(std::move(c));
        }
        auto mean_of = [&](const std::vector<std::vector<double>> & vs) {
            std::vector<double> m(dim, 0.0);
            for (const auto & v : vs) for (size_t j = 0; j < dim; ++j) m[j] += v[j];
            for (double & x : m) x /= (double) vs.size();
            return m;
        };
        auto norm_of = [](const std::vector<double> & v) {
            double s = 0.0;
            for (double x : v) s += x * x;
            return std::sqrt(s);
        };
        const std::vector<double> ma = mean_of(classes[0].vectors);
        const std::vector<double> mb = mean_of(classes[1].vectors);
        std::vector<double> d(dim, 0.0);
        for (size_t j = 0; j < dim; ++j) d[j] = ma[j] - mb[j];
        const double raw_norm = norm_of(d);
        if (!(raw_norm > 1e-12)) throw std::runtime_error("class mean difference is zero");
        for (double & x : d) x /= raw_norm;
        std::vector<std::vector<double>> basis;
        double dot_before = 0.0;
        for (size_t i = 2; i + 1 < classes.size(); i += 2) {
            const auto m1 = mean_of(classes[i].vectors);
            const auto m2 = mean_of(classes[i + 1].vectors);
            std::vector<double> o(dim, 0.0);
            for (size_t j = 0; j < dim; ++j) o[j] = m1[j] - m2[j];
            const double on = norm_of(o);
            if (!(on > 1e-12)) continue;
            for (double & x : o) x /= on;
            dot_before = std::max(dot_before, std::fabs(dot_vec(d, o)));
            // Gram-Schmidt against the orthonormal basis built so far.
            for (const auto & b : basis) {
                const double c = dot_vec(o, b);
                for (size_t j = 0; j < dim; ++j) o[j] -= c * b[j];
            }
            const double on2 = norm_of(o);
            if (on2 > 1e-9) {
                for (double & x : o) x /= on2;
                basis.push_back(std::move(o));
            }
        }
        for (const auto & b : basis) {
            const double c = dot_vec(d, b);
            for (size_t j = 0; j < dim; ++j) d[j] -= c * b[j];
        }
        const double final_norm_before = norm_of(d);
        if (!(final_norm_before > 1e-12)) throw std::runtime_error("direction vanished after orthogonalization");
        for (double & x : d) x /= final_norm_before;
        double dot_after = 0.0;
        for (const auto & b : basis) dot_after = std::max(dot_after, std::fabs(dot_vec(d, b)));
        ortho_def odef;
        odef.id = "o" + std::to_string(++ortho_seq);
        odef.name = name;
        odef.target = target;
        odef.target_token = target_token;
        odef.direction = std::move(d);
        odef.measures = json {
            {"dim", (int) dim},
            {"class_a", classes[0].name},
            {"class_b", classes[1].name},
            {"class_a_count", (int) classes[0].vectors.size()},
            {"class_b_count", (int) classes[1].vectors.size()},
            {"raw_norm", raw_norm},
            {"final_norm_before", final_norm_before},
            {"other_directions", (int) basis.size()},
            {"ortho_dot_before", dot_before},
            {"ortho_dot_after_max", dot_after},
        };
        orthos.push_back(std::move(odef));
        return json {{"direction", ortho_json(orthos.back())}, {"ortho", action_ortho_state(model, model_path)}};
    }

    json action_ortho_apply(llama_model * model, const std::string & model_path, const json & req) {
        ensure_model(model, model_path);
        const std::string id = json_string(req, "id");
        const double strength = json_num(req, "strength", 0.0);
        if (!std::isfinite(strength)) throw std::runtime_error("strength must be finite");
        auto it = std::find_if(orthos.begin(), orthos.end(), [&](const ortho_def & d) { return d.id == id; });
        if (it == orthos.end()) throw std::runtime_error("unknown orthogonalized direction: " + id);
        ggml_tensor * out = find_tensor("output.weight");
        if (!is_editable_type(out->type) || !is_gpu_tensor(out)) {
            throw std::runtime_error("output.weight must be an editable GPU tensor for steering");
        }
        if (it->direction.size() != (size_t) out->ne[0]) {
            throw std::runtime_error("direction dimension does not match output.weight width");
        }
        if (it->target_token < 0 || it->target_token >= out->ne[1]) {
            throw std::runtime_error("target token is out of range for output.weight");
        }
        for (const auto & op : history) {
            if (op.kind == "ortho") continue;
            for (const auto & part : op.parts) {
                if (part.name == "output.weight") {
                    throw std::runtime_error("there is another edit on output.weight; turn it off before orthogonalized steering");
                }
            }
        }
        const size_t row_bytes = ggml_row_size(out->type, out->ne[0]);
        if (history_bytes + row_bytes > MAX_UNDO_BYTES) {
            throw std::runtime_error("steering edit is too large for the undo history");
        }
        erase_history_where([](const undo_op & op) { return op.kind == "ortho"; });
        copy_disk_range_to_live(out, "output.weight", (size_t) it->target_token * row_bytes, row_bytes);
        recompute_edited();
        const bool use_dir = strength != 0.0;
        size_t rows_written = 0;
        size_t bytes = 0;
        if (use_dir) {
            std::vector<float> vals = disk_row_floats(out, "output.weight", (size_t) it->target_token);
            for (size_t j = 0; j < vals.size(); j++) vals[j] = (float) ((double) vals[j] + strength * it->direction[j]);
            undo_part part;
            part.name = "output.weight";
            part.byte_offset = (size_t) it->target_token * row_bytes;
            part.old_bytes.resize(row_bytes);
            read_bytes_live(out, part.byte_offset, part.old_bytes.data(), row_bytes);
            write_row_floats(out, (size_t) it->target_token, vals);
            undo_op u;
            u.description = "orthogonalized steering " + it->name + " strength " + std::to_string(strength);
            u.kind = "ortho";
            u.bytes = row_bytes;
            u.parts.push_back(std::move(part));
            history.push_back(std::move(u));
            history_bytes += row_bytes;
            edited.insert("output.weight");
            rows_written = 1;
            bytes = row_bytes;
            ortho_active = true;
            ortho_strength = strength;
            ortho_active_id = id;
        } else {
            ortho_active = false;
            ortho_strength = 0.0;
            ortho_active_id.clear();
        }
        return json {
            {"changed", true},
            {"id", id},
            {"strength", strength},
            {"direction_used", use_dir},
            {"rows_written", rows_written},
            {"bytes_written", bytes},
            {"can_undo", !history.empty()},
            {"ortho", action_ortho_state(model, model_path)},
        };
    }

    json handle(const json & request, llama_model * model, const std::string & model_path) {
        std::lock_guard<std::mutex> lock(mutex);
        if (!request.is_object()) {
            throw std::runtime_error("request must be a JSON object");
        }
        const std::string action = json_string(request, "action");
        const bool edit_action = action == "op" || action == "restore" || action == "undo" ||
            action == "expert_set" || action == "preset_apply" || action == "preset_random" ||
            action == "steering_toggle" || action == "ortho_apply" || action == "outlier_edit" || action == "profile_apply" || action == "save_gguf";
        if (edit_action && !g_sandbox_gate_authorized) {
            bool active = false;
            {
                std::lock_guard<std::mutex> slock(sandbox_mutex);
                active = sandbox.active;
            }
            if (active) {
                const std::string reason = "refused: edit came from outside the cage path; only the active cage gate may edit weights";
                sandbox_record_outside_refusal(request, reason);
                throw std::runtime_error(reason);
            }
        }
        if (action == "state") {
            return action_state(model, model_path);
        }
        if (action == "residency" || action == "residency_state") {
            return action_residency_state(model, model_path);
        }
        if (action == "residency_set") {
            return action_residency_set(model, model_path, request);
        }
        if (action == "tensors") {
            return action_tensors(model, model_path);
        }
        if (action == "read") {
            return action_read(model, model_path, request);
        }
        if (action == "op") {
            return action_op(model, model_path, request);
        }
        if (action == "restore") {
            return action_restore(model, model_path, request);
        }
        if (action == "undo") {
            return action_undo(model, model_path);
        }
        if (action == "experts") {
            return action_experts(model, model_path, request);
        }
        if (action == "expert_set") {
            return action_expert_set(model, model_path, request);
        }
        if (action == "presets") {
            return action_presets(model, model_path);
        }
        if (action == "preset_save") {
            return action_preset_save(model, model_path, request);
        }
        if (action == "preset_delete") {
            return action_preset_delete(model, model_path, request);
        }
        if (action == "preset_apply") {
            return action_preset_apply(model, model_path, request);
        }
        if (action == "preset_random") {
            return action_preset_random(model, model_path, request);
        }
        if (action == "preset_note_measure") {
            return action_preset_note_measure(model, model_path, request);
        }
        if (action == "steering_state") {
            return action_steering_state(model, model_path);
        }
        if (action == "steering_build") {
            return action_steering_build(model, model_path, request);
        }
        if (action == "steering_toggle") {
            return action_steering_toggle(model, model_path, request);
        }
        if (action == "steering_note") {
            return action_steering_note(model, model_path, request);
        }
        if (action == "steering_delete") {
            return action_steering_delete(model, model_path, request);
        }
        if (action == "ortho_state") {
            return action_ortho_state(model, model_path);
        }
        if (action == "ortho_build") {
            return action_ortho_build(model, model_path, request);
        }
        if (action == "ortho_apply") {
            return action_ortho_apply(model, model_path, request);
        }
        if (action == "outlier_scan") {
            return action_outlier_scan(model, model_path, request);
        }
        if (action == "outlier_edit") {
            return action_outlier_edit(model, model_path, request);
        }
        if (action == "tensor_name_state") {
            return action_tensor_name_state(model, model_path);
        }
        if (action == "tensor_name_note") {
            return action_tensor_name_note(model, model_path, request);
        }
        if (action == "validation_state") {
            return action_validation_state(model, model_path);
        }
        if (action == "validation_note") {
            return action_validation_note(model, model_path, request);
        }
        if (action == "profiles_state") {
            return action_profiles_state(model, model_path);
        }
        if (action == "profile_save") {
            return action_profile_save(model, model_path, request);
        }
        if (action == "profile_apply") {
            return action_profile_apply(model, model_path, request);
        }
        if (action == "save_gguf") {
            return action_save_gguf(model, model_path, request);
        }
        if (action == "sandbox_state") {
            return action_sandbox_state(model, model_path);
        }
        if (action == "sandbox_start") {
            return action_sandbox_start(model, model_path, request);
        }
        if (action == "sandbox_gate_edit") {
            return action_sandbox_gate_edit(model, model_path, request);
        }
        if (action == "sandbox_restore") {
            return action_sandbox_restore(model, model_path, request);
        }
        if (action == "sandbox_probe") {
            return action_sandbox_probe(model, model_path, request);
        }
        throw std::runtime_error("unknown live-weights action: " + action);
    }
};

server_live_weights::server_live_weights() : p(std::make_unique<impl>()) {}
server_live_weights::~server_live_weights() = default;

void server_live_weights::reset_state() {
    std::lock_guard<std::mutex> lock(p->mutex);
    p->reset_state();
    p->debug_reset();
}

json server_live_weights::handle(const json & request, llama_model * model, const std::string & model_path) {
    return p->handle(request, model, model_path);
}

json server_live_weights::debug_arm(llama_context * ctx, int64_t layer, int64_t timeout_ms) {
    return p->debug_arm_impl(ctx, layer, timeout_ms);
}
json server_live_weights::debug_disarm(llama_context * ctx) {
    return p->debug_disarm_impl(ctx);
}
json server_live_weights::debug_state() {
    return p->debug_state_impl();
}
json server_live_weights::debug_edit(int64_t index, double value) {
    return p->debug_edit_impl(index, value);
}
json server_live_weights::debug_step() {
    return p->debug_signal_action("step");
}
json server_live_weights::debug_continue() {
    return p->debug_signal_action("continue");
}
json server_live_weights::debug_skip_layer() {
    return p->debug_signal_action("skip");
}
void server_live_weights::debug_on_decode_end(llama_context * ctx) {
    bool clear = false;
    {
        std::lock_guard<std::mutex> lock(p->debug_mutex);
        if (p->debug_finished && !p->debug_held && p->debug_ctx != nullptr) {
            clear = true;
            p->debug_ctx = nullptr;
            p->debug_active = false;
            p->debug_armed = false;
        }
    }
    if (clear && ctx) {
        llama_set_lw_debug_layer(ctx, -1);
        llama_set_eval_callback(ctx, nullptr, nullptr);
    }
}
