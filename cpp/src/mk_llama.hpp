#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct llama_model;
struct llama_context;
struct llama_vocab;
struct llama_batch_ext;
struct ggml_threadpool;

namespace mk {

constexpr int32_t kEmbedFullDim = 1024;
constexpr int32_t kEmbedDefaultDim = 128;

constexpr const char * kEmbedQueryTask =
    "Given a question, retrieve the stored memory notes that answer it";
constexpr const char * kRerankDefaultInstruction =
    "Given a question, retrieve the stored memory notes that answer it";
constexpr const char * kRerankSystem =
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    "Note that the answer can only be \"yes\" or \"no\".";
constexpr const char * kRerankPrefix =
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    "Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
    "<|im_start|>user\n";
constexpr const char * kRerankSuffix =
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

void ensure_llama_backend_init();

struct GpuMemInfo {
    bool available = false;
    std::string device_name;
    double free_mb = 0.0;
    double total_mb = 0.0;
    double used_mb = 0.0;
};

GpuMemInfo query_gpu_mem_info();

// Cooperative GPU pause/yield gate shared across embedder, reranker, and background threads.
// Host calls pause() to immediately stop new GPU chunk submissions and wait for the current
// in-flight chunk (<= 8 rerank docs) to finish and yield the GPU; resume() wakes waiters.
class GpuPauseGate {
public:
    bool enter(const std::function<bool()> & abort_check = nullptr);
    void leave();
    void pause();
    void resume();
    void notify_abort();
    void shutdown();
    bool is_paused() const;
    int32_t active_chunks() const;

private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable ack_cv_;
    bool paused_ = false;
    bool shutdown_ = false;
    int32_t active_ = 0;
};

// CUDA stream priority control (-1 = low/background, 0 = normal, +1 = high). No-op on CPU-only builds.
bool set_gpu_priority(int32_t priority_level);
int32_t get_gpu_priority();

// Pin a POSIX thread (Linux pthread_t) to a set of CPU core indices (no-op if empty or unsupported).
bool apply_thread_cpu_affinity(std::uintptr_t native_thread_handle, const std::vector<int32_t> & cpus);

// L2 normalize in-place (returns L2 norm before normalization).
float l2_normalize_inplace(float * v, int32_t dim);

// Truncate full vector to `dim` and L2-renormalize (matches memkernel/embed.py:trunc_renorm).
void trunc_renorm(const float * src, int32_t full_dim, float * dst, int32_t dim);

// Symmetric int8 quantization matching memkernel/embed.py:quantize_int8 (FP16 scale).
void quantize_int8(const float * src, int32_t dim, int8_t * dst, uint16_t * out_scale_f16);

// Helper: float32 <-> IEEE 754 binary16 conversion (round-to-nearest-even).
uint16_t float_to_fp16(float f);
float fp16_to_float(uint16_t h);

struct LlamaBackendConfig {
    std::string model_path;
    int32_t n_gpu_layers = 999;   // 999 = full GPU offload, 0 = pure CPU (AVX2)
    int32_t n_ctx = 4096;
    int32_t n_batch = 4096;
    int32_t n_ubatch = 4096;
    int32_t n_threads = 0;        // 0 = auto (physical/logical cores)
    int32_t n_threads_batch = 0;  // 0 = auto
    int32_t max_len = 512;
    int32_t chunk_size = 8;       // reranker docs per sub-batch (pause check between chunks)
    bool flash_attn = true;
};

class LlamaTokenizer {
public:
    explicit LlamaTokenizer(const llama_vocab * vocab);
    std::vector<int32_t> encode(const std::string & text, bool add_special = false, bool parse_special = false) const;
    std::string decode(const int32_t * ids, size_t n_ids, bool remove_special = true) const;
    std::string decode(const std::vector<int32_t> & ids, bool remove_special = true) const {
        return decode(ids.data(), ids.size(), remove_special);
    }
    int32_t count_tokens(const std::string & text) const;

private:
    const llama_vocab * vocab_ = nullptr;
};

class LlamaEmbedder {
public:
    // Load owned GGUF model from disk.
    explicit LlamaEmbedder(const LlamaBackendConfig & cfg);
    // Borrow host-loaded llama_model* (shares CUDA context & weights; caller retains model lifetime).
    LlamaEmbedder(llama_model * borrowed_model, const LlamaBackendConfig & cfg);
    ~LlamaEmbedder();

    LlamaEmbedder(const LlamaEmbedder &) = delete;
    LlamaEmbedder & operator=(const LlamaEmbedder &) = delete;

    const llama_vocab * vocab() const;
    int32_t full_dim() const { return full_dim_; }
    double load_ms() const { return load_ms_; }

    // Returns row-major float32 [texts.size() * full_dim_], L2-normalized.
    std::vector<float> embed_full(
        const std::vector<std::string> & texts,
        bool is_query,
        GpuPauseGate * gate = nullptr,
        const std::function<bool()> & abort_check = nullptr
    );
    // Returns row-major float32 [texts.size() * dim], truncated & L2-renormalized.
    std::vector<float> embed_docs(
        const std::vector<std::string> & texts,
        int32_t dim = kEmbedDefaultDim,
        GpuPauseGate * gate = nullptr,
        const std::function<bool()> & abort_check = nullptr
    );
    // Returns float32 [dim], truncated & L2-renormalized.
    std::vector<float> embed_query(
        const std::string & text,
        int32_t dim = kEmbedDefaultDim,
        GpuPauseGate * gate = nullptr,
        const std::function<bool()> & abort_check = nullptr
    );

    void set_threads(int32_t n_threads, int32_t n_threads_batch);
    bool set_cpu_affinity(const std::vector<int32_t> & cpus, int32_t n_threads = 0);

private:
    void init_context(const LlamaBackendConfig & cfg);
    void clear_threadpool_locked();
    void sync_stream_priority_locked();
    std::vector<int32_t> tokenize_for_embed(const std::string & text) const;
    void ensure_query_prefix_locked();

    LlamaBackendConfig cfg_;
    llama_model * model_ = nullptr;
    bool own_model_ = false;
    bool q_prefix_warm_ = false;
    llama_context * ctx_ = nullptr;
    llama_batch_ext * batch_ = nullptr;
    ggml_threadpool * threadpool_ = nullptr;
    std::vector<int32_t> q_prefix_ids_;
    int32_t full_dim_ = kEmbedFullDim;
    int32_t eos_id_ = 151643;
    int32_t applied_priority_level_ = 0;
    double load_ms_ = 0.0;
    mutable std::mutex mu_;
};

class LlamaReranker {
public:
    // Pause hook invoked between candidate chunks; should block while paused or return false to abort.
    using PauseCheckFn = std::function<bool()>;

    explicit LlamaReranker(const LlamaBackendConfig & cfg);
    LlamaReranker(llama_model * borrowed_model, const LlamaBackendConfig & cfg);
    ~LlamaReranker();

    LlamaReranker(const LlamaReranker &) = delete;
    LlamaReranker & operator=(const LlamaReranker &) = delete;

    double load_ms() const { return load_ms_; }
    int32_t chunk_size() const { return chunk_size_; }
    bool is_encoder() const noexcept { return is_encoder_; }
    const std::string & model_arch() const noexcept { return model_arch_; }
    // Warm-up hook: encoder rerankers are stateless (no shared KV prefix), so this is a no-op.
    double prewarm(const std::string & instruction = kRerankDefaultInstruction);

    // Score P(yes) in [0, 1] for each doc given (query, instruction).
    // Uses shared-prefix KV cache (seq 0 -> llama_memory_seq_cp to seq 1..chunk_size) and
    // 2-row cls.output.weight ([yes, no]) + softmax without computing the 151k LM head.
    std::vector<float> score(
        const std::string & query,
        const std::vector<std::string> & docs,
        const std::string & instruction = kRerankDefaultInstruction,
        const PauseCheckFn & pause_check = nullptr,
        GpuPauseGate * gate = nullptr
    );

    void set_threads(int32_t n_threads, int32_t n_threads_batch);
    bool set_cpu_affinity(const std::vector<int32_t> & cpus, int32_t n_threads = 0);

private:
    void init_context(const LlamaBackendConfig & cfg);
    void clear_threadpool_locked();
    void sync_stream_priority_locked();
    std::vector<int32_t> tokenize_raw(const std::string & text, bool parse_special) const;
    std::vector<float> score_encoder(
        const std::string & query,
        const std::vector<std::string> & docs,
        const PauseCheckFn & pause_check,
        GpuPauseGate * gate
    );
    std::vector<float> score_shared_prefix(
        const std::vector<int32_t> & prefix_tokens,
        const std::vector<std::vector<int32_t>> & tails,
        const PauseCheckFn & pause_check,
        GpuPauseGate * gate
    );
    std::vector<float> score_full_fallback(
        const std::string & query,
        const std::vector<std::string> & docs,
        const std::string & instruction,
        const PauseCheckFn & pause_check,
        GpuPauseGate * gate
    );

    LlamaBackendConfig cfg_;
    llama_model * model_ = nullptr;
    bool own_model_ = false;
    bool is_encoder_ = false;
    std::string model_arch_;
    std::string encoder_sep_mid_;
    std::string encoder_rerank_tpl_;
    llama_context * ctx_ = nullptr;
    llama_batch_ext * batch_ = nullptr;
    ggml_threadpool * threadpool_ = nullptr;
    std::vector<int32_t> prefix_ids_;
    std::vector<int32_t> suffix_ids_;
    int32_t chunk_size_ = 8;
    int32_t max_len_ = 1024;
    int32_t applied_priority_level_ = 0;
    double load_ms_ = 0.0;
    mutable std::mutex mu_;
};

}  // namespace mk
