#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifndef LLAMA_REPLAY_TEST
#include <ggml-backend.h>
#include <llama.h>
#include <memory>
#endif

namespace {
constexpr int batch_size = 32;
constexpr int context_size = 1024;
constexpr int winner_count = 16;

struct Options {
    std::string model;
    std::vector<int32_t> prompt;
    std::vector<int32_t> forced;
};

std::vector<int32_t> token_ids(std::string_view text, size_t limit) {
    std::vector<int32_t> ids;
    while (true) {
        const auto comma = text.find(',');
        const auto field = text.substr(0, comma);
        int32_t id = 0;
        if (field.empty() || ids.size() == limit) {
            throw std::invalid_argument("invalid token list length");
        }
        auto parsed = std::from_chars(field.data(), field.data() + field.size(), id);
        if (parsed.ec != std::errc{} || parsed.ptr != field.data() + field.size()
            || field.front() == '-') {
            throw std::invalid_argument("invalid token ID");
        }
        ids.push_back(id);
        if (comma == std::string_view::npos) {
            return ids;
        }
        text.remove_prefix(comma + 1);
    }
}

Options parse(const std::vector<std::string_view> &args) {
    if (args.size() != 13 || args[0].empty() || args[1] != "--tokens"
        || args[3] != "--generate" || args[4] != "16"
        || args[5] != "--repeat" || args[6] != "1"
        || args[7] != "--warmup" || args[8] != "1"
        || args[9] != "--context" || args[10] != "1024" || args[11] != "--forced") {
        throw std::invalid_argument(
            "expected MODEL --tokens CSV --generate 16 --repeat 1 --warmup 1 "
            "--context 1024 --forced CSV");
    }
    Options result{std::string(args[0]),
                   token_ids(args[2], context_size - winner_count + 1),
                   token_ids(args[12], winner_count - 1)};
    if (result.forced.size() != winner_count - 1) {
        throw std::invalid_argument("expected exactly 15 forced IDs");
    }
    return result;
}

int32_t raw_argmax(const float *row, int32_t vocab) {
    if (row == nullptr || vocab <= 0) {
        throw std::runtime_error("missing logits");
    }
    int32_t winner = 0;
    for (int32_t id = 0; id < vocab; ++id) {
        if (!std::isfinite(row[id])) {
            throw std::runtime_error("nonfinite logits");
        }
        if (row[id] > row[winner]) {
            winner = id;
        }
    }
    return winner;
}

#ifndef LLAMA_REPLAY_TEST
struct Backend {
    Backend() { llama_backend_init(); }
    ~Backend() { llama_backend_free(); }
};

void decode(llama_context *ctx, llama_batch_ext *batch, const int32_t *tokens,
            int32_t count, int32_t start, bool output) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < count; ++i) {
        const auto index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos position = start + i;
        if (index < 0 || !llama_batch_ext_set_pos(batch, index, &position)
            || !llama_batch_ext_set_output_logits(batch, index, output && i == count - 1)) {
            throw std::runtime_error("failed to prepare decode batch");
        }
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        throw std::runtime_error("llama decode failed");
    }
    llama_synchronize(ctx);
}

void pass(llama_context *ctx, llama_batch_ext *batch, llama_memory_t memory,
          const Options &opts, int32_t vocab, bool warmup) {
    using Clock = std::chrono::steady_clock;
    llama_memory_clear(memory, true);
    llama_synchronize(ctx);
    std::array<int32_t, winner_count> winners{};
    auto prefill_start = Clock::now();
    const auto prompt_size = static_cast<int32_t>(opts.prompt.size());
    for (int32_t start = 0; start < prompt_size;) {
        const auto count = std::min(batch_size, prompt_size - start);
        decode(ctx, batch, opts.prompt.data() + start, count, start,
               start + count == prompt_size);
        start += count;
    }
    winners[0] = raw_argmax(llama_get_logits_ith(ctx, -1), vocab);
    auto decode_start = Clock::now();
    for (int32_t i = 0; i < winner_count - 1; ++i) {
        decode(ctx, batch, &opts.forced[i], 1, prompt_size + i, true);
        winners[i + 1] = raw_argmax(llama_get_logits_ith(ctx, -1), vocab);
    }
    auto decode_end = Clock::now();
    using Ns = std::chrono::nanoseconds;
    std::cout << "{\"warmup\":" << (warmup ? "true" : "false")
              << ",\"prefill_ns\":" << std::chrono::duration_cast<Ns>(decode_start - prefill_start).count()
              << ",\"decode_ns\":" << std::chrono::duration_cast<Ns>(decode_end - decode_start).count()
              << ",\"tokens\":[";
    for (size_t i = 0; i < winners.size(); ++i) {
        std::cout << (i == 0 ? "" : ",") << winners[i];
    }
    std::cout << "]}" << std::endl;
    if (!std::cout) {
        throw std::runtime_error("result write failed");
    }
}

void run(const Options &opts) {
    Backend backend;
    auto metal = ggml_backend_dev_by_name("MTL0");
    if (!metal) {
        throw std::runtime_error("Metal GPU unavailable");
    }
    const auto device_type = ggml_backend_dev_type(metal);
    if (device_type != GGML_BACKEND_DEVICE_TYPE_GPU && device_type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
        throw std::runtime_error("Metal GPU unavailable");
    }
    ggml_backend_dev_t devices[] = {metal, nullptr};
    auto model_params = llama_model_default_params();
    model_params.devices = devices;
    model_params.n_gpu_layers = -1;
    model_params.load_mode = LLAMA_LOAD_MODE_MMAP;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(opts.model.c_str(), model_params), llama_model_free);
    if (!model) {
        throw std::runtime_error("model load failed");
    }
    const int32_t vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    for (const auto *list : {&opts.prompt, &opts.forced}) {
        if (std::any_of(list->begin(), list->end(), [vocab](int32_t id) { return id >= vocab; })) {
            throw std::invalid_argument("token ID exceeds vocabulary");
        }
    }

    auto params = llama_context_default_params();
    params.n_ctx = context_size;
    params.n_batch = params.n_ubatch = batch_size;
    params.n_seq_max = 1;
    params.n_outputs_max = params.n_outputs_max_per_seq = 1;
    params.n_threads = params.n_threads_batch = 4;
    params.type_k = params.type_v = GGML_TYPE_F16;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.offload_kqv = params.op_offload = true;
    params.embeddings = false;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), params), llama_free);
    if (!ctx || llama_n_ctx(ctx.get()) != context_size
        || llama_n_ctx_seq(ctx.get()) != context_size || llama_n_seq_max(ctx.get()) != 1
        || llama_n_batch(ctx.get()) != batch_size || llama_n_ubatch(ctx.get()) != batch_size
        || llama_n_threads(ctx.get()) != 4 || llama_n_threads_batch(ctx.get()) != 4) {
        throw std::runtime_error("context controls rejected");
    }
    auto memory = llama_get_memory(ctx.get());
    if (!memory) {
        throw std::runtime_error("missing KV memory");
    }
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    if (!batch) {
        throw std::runtime_error("batch allocation failed");
    }
    pass(ctx.get(), batch.get(), memory, opts, vocab, true);
    pass(ctx.get(), batch.get(), memory, opts, vocab, false);
}
#endif
}

#ifndef LLAMA_REPLAY_TEST
int main(int argc, char **argv) {
    try {
        run(parse(std::vector<std::string_view>(argv + 1, argv + argc)));
    } catch (const std::exception &error) {
        std::cerr << "llama-replay: " << error.what() << '\n';
        return 1;
    }
}
#endif
