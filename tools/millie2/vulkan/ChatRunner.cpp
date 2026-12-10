#include <random>
#include "ChatGeneration.hpp"
#include <atomic>
#include <cstdlib>
#include "../ChatHTTP.hpp"
#include "Tokenizer.hpp"
#include "cpp-httplib/httplib.h"
#include <iostream>

using millie2::Json;

using millie2::readText;
using millie2::respond;

int main(int argc, char **argv) {
    try {
        if (argc != 12 && argc != 14) {
            std::cerr << "Usage: millie-serve DEVICE MODEL ASSETS SHADERS TOKENIZER_ASSETS TEMPLATE POLICY CONTEXT BATCH DRAFT_TOKENS PORT [RESIDENT_TOKENS BIAS_STD]\n";
            return 2;
        }
        const std::string model = argv[2], assets = argv[3];
        const auto tokenizerAssets = std::filesystem::path(argv[5]);
        const auto chatTemplate = readText(argv[6]);
        const auto policy = Json::parse(readText(argv[7]));
        const auto manifest = Json::parse(readText(std::filesystem::path(assets) / "manifest.json"));
        if (manifest.at("model_sha256") != policy.at("model_sha256"))
            throw std::invalid_argument("Model manifest and sampling policy differ");
        const auto policy_id = policy.at("policy_id").get<std::string>();
        std::string alias;
        if (policy_id == "millie-2-q3-sampling") alias = "millie-2-q3";
        else if (policy_id == "millie-2-ternary-sampling") alias = "millie-2-ternary";
        else throw std::invalid_argument("Unrecognized release sampling policy");
        const int device = std::stoi(argv[1]), context = std::stoi(argv[8]);
        const int batch = std::stoi(argv[9]), drafts = std::stoi(argv[10]), port = std::stoi(argv[11]);
        if (device < 0 || context < 1 || uint32_t(context) > millie_vk::Model::context_limit() || batch < 1 || batch > 8192 ||
            drafts < 1 || drafts > 4 || port < 1 || port > 65535)
            throw std::invalid_argument("Invalid device, context, batch, draft length, or port");
        const int resident = argc == 14 ? std::stoi(argv[12]) : 0;
        const float bias = argc == 14 ? std::stof(argv[13]) : 0;
        if (argc == 14 && (resident < 2048 || resident > 262144 || resident % 4 ||
                           !std::isfinite(bias) || bias < 0 || bias > 8))
            throw std::invalid_argument("Invalid streamed attention profile");
        millie_vk::ChatGeneration engine(device, model, assets, argv[4], context, batch, drafts, policy, resident, bias);
        DemoTokenizer tokenizer((tokenizerAssets / "demo-tokenizer.json").string());
        const auto vocab = millie2::readTokenBytes(tokenizerAssets);
        std::mutex inference;
        std::random_device random;
        const auto requestPrefix = "chatcmpl-" + std::to_string(random()) + "-" + std::to_string(random()) + "-";
        std::atomic<uint64_t> requestNumber{0};
        httplib::Server server;
        millie2::chatMetadata(server, alias, manifest.at("model_sha256"), context, engine.configuration());
        server.Post("/tokenize", [&](const httplib::Request &request, httplib::Response &response) {
            try {
                const auto body = Json::parse(request.body);
                respond(response, {{"tokens", tokenizer.encode(body.value("content", body.value("prompt", std::string()))) }});
            } catch (const std::exception &error) {
                respond(response, {{"error", {{"message", error.what()}}}}, 400);
            }
        });
        server.Post("/render", [&](const httplib::Request &request, httplib::Response &response) {
            try {
                auto body = Json::parse(request.body);
                millie2::prepareThinking(body);
                respond(response, {{"prompt", millie2::render(body, chatTemplate)}});
            } catch (const std::exception &error) {
                respond(response, {{"error", {{"message", error.what()}}}}, 400);
            }
        });
        server.Post("/v1/chat/completions", [&](const httplib::Request &request, httplib::Response &response) {
            try {
                auto body = Json::parse(request.body);
                if (std::getenv("MILLIE_LOG_REQUESTS")) {
                    std::cerr << "chat-request " << request.body.substr(0, 2000) << '\n';
                }
                const bool thinking = millie2::prepareThinking(body);
                if (!std::getenv("MILLIE_ENABLE_TOOLS")) {
                    // The web UI always advertises its client-side helper tools.
                    // This backend answers them as plain chat; leaving the tool
                    // preamble in makes the released model emit a single token
                    // and stop, which renders as an empty assistant bubble.
                    body["tools"] = Json::array();
                }
                const auto tools = body.value("tools", Json::array());
                auto ids = tokenizer.encode(millie2::render(body, chatTemplate));
                int maxTokens = body.value("max_tokens", body.value("n_predict", 256));
                if (maxTokens <= 0) {
                    // llama-ui sends -1 to mean "until the context is full".
                    maxTokens = std::min<int>(4096, int(context) - int(ids.size()));
                }
                if (maxTokens < 1 || maxTokens > 4096 || ids.empty()
                    || ids.size() + maxTokens > size_t(context)) {
                    throw std::invalid_argument("Invalid prompt or output budget");
                }
                const auto seed = body.value("seed", policy.at("default_seed").get<uint32_t>());
                response.set_chunked_content_provider("text/event-stream",
                    [&, ids = std::move(ids), maxTokens, seed, tools, thinking](size_t, httplib::DataSink &sink) {
                        const auto requestId = requestPrefix + std::to_string(++requestNumber);
                        return millie2::streamReply(sink, requestId, alias, thinking, tools, maxTokens, vocab,
                            [&](auto emit) {
                                std::lock_guard lock(inference);
                                auto result = engine.generate(ids, maxTokens, seed, [&] {
                                    if (!sink.is_writable()) throw std::runtime_error("Client disconnected");
                                }, emit);
                                if (std::getenv("MILLIE_LOG_REQUESTS")) {
                                    std::cerr << "chat-done prompt=" << ids.size()
                                              << " generated=" << result.generated << '\n';
                                }
                                return millie2::ChatUsage{ids.size(), result.generated, result.cached};
                            });
                    });
            } catch (const std::exception &error) {
                if (std::getenv("MILLIE_LOG_REQUESTS")) {
                    std::cerr << "chat-error " << error.what() << '\n';
                }
                respond(response, {{"error", {{"message", error.what()}}}}, 400);
            }
        });
        // Serve the fork's compiled llama-ui and the /props model metadata it
        // expects at startup, so the Millie backend is inspectable in the same
        // web GUI as the rest of beellama instead of a bare API surface.
        server.Get("/props", [&](const httplib::Request &, httplib::Response &response) {
            const auto & params = policy.at("parameters");
            respond(response, {
                {"model_path", model},
                {"model_alias", alias},
                {"n_ctx", context},
                {"total_slots", 1},
                {"build_info", "beellama millie2 vulkan"},
                {"chat_template", chatTemplate},
                {"default_generation_settings", {
                    {"n_predict", -1},
                    {"temperature", params.value("temperature", 1.0)},
                    {"top_p", params.value("top_p", 0.95)},
                    {"top_k", params.value("top_k", 20)},
                    {"min_p", params.value("min_p", 0.0)},
                    {"repeat_penalty", params.value("repetition_penalty", 1.0)},
                    {"seed", policy.value("default_seed", 42u)},
                }},
            });
        });
        if (const char * ui_env = std::getenv("MILLIE_UI_DIR"); ui_env && *ui_env) {
            if (!server.set_mount_point("/", ui_env)) {
                std::cerr << "warning: could not mount llama-ui from " << ui_env << '\n';
            } else {
                std::cerr << "serving llama-ui from " << ui_env << '\n';
            }
        }
        // Listen on every interface by default; this server is reached over the LAN,
        // not only from the machine that runs it. MILLIE_HTTP_HOST overrides it.
        const char * host_env = std::getenv("MILLIE_HTTP_HOST");
        const std::string host = host_env && *host_env ? host_env : "0.0.0.0";
        std::cerr << "millie-serve listening on " << host << ':' << port << '\n';
        if (!server.listen(host, port)) throw std::runtime_error("Could not bind " + host + ":" + std::to_string(port));
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
