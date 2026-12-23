#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace mk {

constexpr const char * kOpenCodeGoBase = "https://opencode.ai/inference/go";

class BillingViolationError : public std::runtime_error { using std::runtime_error::runtime_error; };
class LLMRequestError : public std::runtime_error { using std::runtime_error::runtime_error; };

struct LLMConfig {
    std::string provider = "openai_compatible";
    std::string base_url = "https://api.openai.com/v1";
    std::string model = "deepseek-flash";
    std::string fast_model;
    std::string api_key;           // explicit key (if empty, read env api_key_env + .env)
    std::string api_key_env = "OPENAI_API_KEY";
    std::optional<std::string> reasoning_effort;
    std::string json_schema_mode = "strict";  // strict | json_object | prompt
    std::map<std::string, std::string> extra_headers;
    std::string user_agent = "memkernel/1.0";
    double timeout_s = 90.0;
    int32_t max_retries = 4;
    double min_interval_s = 0.02;
    bool use_cache = false;
    std::string cache_dir = ".memkernel_cache/llm";
    std::string audit_path = ".memkernel_cache/llm_audit.jsonl";
    std::string default_session_id = "memkernel-default";
    bool enforce_go_billing = false;
    std::string usage_url;
};

struct LLMResponse {
    std::string content;
    std::string model;
    std::string finish_reason = "stop";
    nlohmann::json tool_calls = nlohmann::json::array();
    int64_t prompt_tokens = 0;
    int64_t completion_tokens = 0;
    int64_t reasoning_tokens = 0;
    int64_t cached_tokens = 0;
    std::string billing_source;
    double cost = 0.0;
    double allowance_usd = 0.0;
    double latency_ms = 0.0;
    bool from_cache = false;
    nlohmann::json raw_usage = nlohmann::json::object();

    nlohmann::json to_cache_json() const;
    static LLMResponse from_cache_json(const nlohmann::json & j);
};

struct ChatRequestOptions {
    std::string model;                          // empty -> config default
    int32_t max_tokens = 512;
    double temperature = 0.0;
    std::optional<nlohmann::json> response_format;
    std::optional<nlohmann::json> tools;
    std::optional<nlohmann::json> tool_choice;
    std::string session_id;                     // empty -> config default
    std::optional<std::string> reasoning_effort;
    std::optional<bool> use_cache;              // nullopt -> config default
    std::string tag;
};

// Parse JSON dict tolerating fenced markdown blocks (matches llm.py:_extract_json_object).
std::optional<nlohmann::json> extract_json_object(const std::string & text);

// Assert OpenCode Go billing metadata (billing_source in {"go","go-plus"} and cost == 0.0).
struct GoBillingInfo {
    std::string billing_source;
    double cost = 0.0;
    double allowance_usd = 0.0;
};
GoBillingInfo verify_go_billing(const nlohmann::json & usage);

// Exact Python-compatible SHA-256 cache key over canonical sorted compact JSON payload.
std::string llm_cache_key(const nlohmann::json & payload);

class LLMClient {
public:
    // Optional intercept callback: return a response to short-circuit cache/HTTP (for mocks, host LLM, or stubs).
    using OverrideFn = std::function<std::optional<LLMResponse>(
        const nlohmann::json & /*payload*/,
        const std::string & /*cache_key*/,
        const std::string & /*tag*/
    )>;
    using StreamDeltaFn = std::function<void(const std::string & /*delta*/)>;

    explicit LLMClient(const LLMConfig & cfg, OverrideFn override_fn = nullptr);

    const LLMConfig & config() const { return cfg_; }
    const std::string & chat_url() const { return chat_url_; }
    void set_override_handler(OverrideFn fn) {
        std::lock_guard<std::mutex> lk(mu_);
        override_fn_ = std::move(fn);
    }

    LLMResponse chat(const nlohmann::json & messages, const ChatRequestOptions & opts = {});

    std::pair<std::optional<nlohmann::json>, LLMResponse> chat_json(
        const nlohmann::json & messages,
        const std::string & schema_name,
        const nlohmann::json & schema,
        const ChatRequestOptions & opts = {}
    );

    LLMResponse chat_stream(
        const nlohmann::json & messages,
        const StreamDeltaFn & on_delta,
        const ChatRequestOptions & opts = {}
    );

    nlohmann::json get_usage();
    nlohmann::json stats_json() const;

private:
    std::string resolve_api_key() const;
    std::string cache_file_path(const std::string & model, const std::string & key) const;
    nlohmann::json build_payload(const nlohmann::json & messages, const ChatRequestOptions & opts, bool stream) const;
    std::vector<std::string> build_headers(const std::string & session_id) const;
    nlohmann::json http_json(const std::string & url, const nlohmann::json * payload, const std::string & session_id);
    LLMResponse http_stream(
        const std::string & url,
        const nlohmann::json & payload,
        const std::string & session_id,
        const std::string & req_model,
        const StreamDeltaFn & on_delta
    );
    void record_audit(const LLMResponse & resp, const std::string & session_id, const std::string & tag) const;
    void record_live_stats(const LLMResponse & resp);

    LLMConfig cfg_;
    std::string base_url_;
    std::string chat_url_;
    OverrideFn override_fn_;

    mutable std::mutex mu_;
    mutable std::mutex audit_mu_;
    double last_req_monotonic_ = 0.0;

    int64_t n_live_calls_ = 0;
    int64_t n_cache_hits_ = 0;
    int64_t total_prompt_tokens_ = 0;
    int64_t total_completion_tokens_ = 0;
    int64_t total_reasoning_tokens_ = 0;
    int64_t total_cached_tokens_ = 0;
    double total_allowance_usd_ = 0.0;
    double total_cost_usd_ = 0.0;
    std::vector<double> live_latencies_ms_;
};

}  // namespace mk
