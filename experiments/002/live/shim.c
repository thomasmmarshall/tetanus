// Narrow bridge to the pinned llama.cpp C API. Python owns the phase policy.
#define _POSIX_C_SOURCE 200809L
#include <llama.h>
#include "output_policy.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

enum { STUDY_VOCAB = 151936, STUDY_LAYERS = 36 };

struct study_context {
    struct llama_context *ctx;
    struct llama_batch_ext *batch;
    llama_pos used;
    int32_t limit;
};

const char *study_version(void) { return llama_version(); }

void study_backend_init(void) { llama_backend_init(); }
void study_backend_free(void) { llama_backend_free(); }

struct llama_model *study_model_open(int fd, bool metal) {
    const int copy = dup(fd);
    if (copy < 0) return NULL;
    FILE *stream = fdopen(copy, "rb");
    if (!stream) {
        close(copy);
        return NULL;
    }

    struct llama_model_params params = llama_model_default_params();
    ggml_backend_dev_t devices[] = {NULL, NULL};
    if (metal && !(devices[0] = ggml_backend_dev_by_name("MTL0"))) {
        fclose(stream);
        return NULL;
    }
    params.devices = devices;
    params.n_gpu_layers = metal ? -1 : 0;
    params.load_mode = LLAMA_LOAD_MODE_MMAP;
    struct llama_model *model = llama_model_load_from_file_ptr(stream, params);
    fclose(stream);
    if (model && (llama_model_n_layer(model) != STUDY_LAYERS ||
                  llama_vocab_n_tokens(llama_model_get_vocab(model)) != STUDY_VOCAB)) {
        llama_model_free(model);
        return NULL;
    }
    return model;
}

void study_model_free(struct llama_model *model) { llama_model_free(model); }

struct llama_model *study_vocabulary_open(int fd) {
    const int copy = dup(fd);
    if (copy < 0) return NULL;
    FILE *stream = fdopen(copy, "rb");
    if (!stream) {
        close(copy);
        return NULL;
    }

    struct llama_model_params params = llama_model_default_params();
    ggml_backend_dev_t devices[] = {NULL};
    params.devices = devices;
    params.n_gpu_layers = 0;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    params.vocab_only = true;
    struct llama_model *model = llama_model_load_from_file_ptr(stream, params);
    fclose(stream);
    if (model && llama_vocab_n_tokens(llama_model_get_vocab(model)) != STUDY_VOCAB) {
        llama_model_free(model);
        return NULL;
    }
    return model;
}

// The pinned loader skips training-context hparams in vocabulary-only mode.
int32_t study_vocabulary_context_train(struct llama_model *model) {
    char text[16];
    const int32_t length = llama_model_meta_val_str(model, "qwen3.context_length", text, sizeof text);
    if (length <= 0 || (size_t) length >= sizeof text) return -1;
    int32_t value = 0;
    for (int32_t index = 0; index < length; ++index) {
        const int digit = text[index] - '0';
        if (digit < 0 || digit > 9 || value > (INT32_MAX - digit) / 10) return -1;
        value = value * 10 + digit;
    }
    return value;
}

void study_vocabulary_free(struct llama_model *model) { llama_model_free(model); }

const char *study_template(struct llama_model *model) {
    return llama_model_chat_template(model, NULL);
}

int32_t study_context_train(struct llama_model *model) {
    return llama_model_n_ctx_train(model);
}

static bool in_vocab(llama_token token) { return token >= 0 && token < STUDY_VOCAB; }

int32_t study_is_eog(struct llama_model *model, llama_token token) {
    if (!in_vocab(token)) return -1;
    return llama_vocab_is_eog(llama_model_get_vocab(model), token);
}

int32_t study_tokenize(struct llama_model *model, const char *text, int32_t length,
                      llama_token *out, int32_t capacity, bool add_special, bool parse_special) {
    return llama_tokenize(llama_model_get_vocab(model), text, length, out,
                          capacity, add_special, parse_special);
}

int32_t study_detokenize(struct llama_model *model, const llama_token *ids, int32_t count,
                        char *out, int32_t capacity) {
    for (int32_t index = 0; index < count; ++index) {
        if (!in_vocab(ids[index])) return INT32_MIN;
    }
    return llama_detokenize(llama_model_get_vocab(model), ids, count, out, capacity, false, true);
}

void study_context_free(struct study_context *run) {
    if (run->batch) llama_batch_ext_free(run->batch);
    if (run->ctx) llama_free(run->ctx);
    free(run);
}

struct study_context *study_context_open_batched(struct llama_model *model, int32_t limit,
                                                 int32_t batch, int32_t microbatch,
                                                 int32_t threads, bool metal) {
    if (microbatch <= 0 || microbatch > batch) return NULL;
    struct study_context *run = calloc(1, sizeof *run);
    if (!run) return NULL;
    run->limit = limit;
    struct llama_context_params params = llama_context_default_params();
    params.n_ctx = (uint32_t) limit;
    params.n_batch = (uint32_t) batch;
    params.n_ubatch = (uint32_t) microbatch;
    params.n_threads = params.n_threads_batch = threads;
    params.n_seq_max = 1;
    study_reserve_output(&params);
    params.type_k = params.type_v = GGML_TYPE_F16;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.offload_kqv = params.op_offload = metal;
    params.embeddings = false;
    run->ctx = llama_init_from_model(model, params);
    if (!run->ctx || llama_n_ctx(run->ctx) != (uint32_t) limit ||
        llama_n_ctx_seq(run->ctx) != (uint32_t) limit ||
        llama_n_batch(run->ctx) != (uint32_t) batch ||
        llama_n_ubatch(run->ctx) != (uint32_t) microbatch ||
        llama_n_seq_max(run->ctx) != 1 ||
        llama_n_threads(run->ctx) != threads || llama_n_threads_batch(run->ctx) != threads) {
        study_context_free(run);
        return NULL;
    }
    run->batch = llama_batch_ext_init(run->ctx);
    if (!run->batch) {
        study_context_free(run);
        return NULL;
    }
    return run;
}

uint32_t study_context_capacity(struct study_context *run) {
    return llama_n_ctx_seq(run->ctx);
}

bool study_append(struct study_context *run, const llama_token *tokens, int32_t count) {
    if (count <= 0 || count > run->limit - run->used) return false;
    const int32_t batch = (int32_t) llama_n_batch(run->ctx);
    for (int32_t start = 0; start < count;) {
        const int32_t left = count - start;
        const int32_t width = left < batch ? left : batch;
        llama_batch_ext_clear(run->batch);
        for (int32_t j = 0; j < width; ++j) {
            const llama_pos pos = run->used + start + j;
            const llama_token token = tokens[start + j];
            if (!in_vocab(token) ||
                llama_batch_ext_add_token(run->batch, 0, token) != j ||
                !llama_batch_ext_set_pos(run->batch, j, &pos) ||
                !llama_batch_ext_set_output_logits(run->batch, j, study_request_output(j, width))) return false;
        }
        if (llama_process(run->ctx, LLAMA_PROCESS_TYPE_DECODE, run->batch) != 0) return false;
        start += width;
    }
    run->used += count;
    return true;
}

llama_token study_greedy(struct study_context *run, const llama_token *allowed, int32_t count) {
    if (run->used <= 0 || run->used >= run->limit || count < 0) return -1;
    const float *logits = llama_get_logits_ith(run->ctx, -1);
    if (!logits) return -1;
    const struct llama_vocab *vocab = llama_model_get_vocab(llama_get_model(run->ctx));
    llama_token best = -1;
    const int32_t size = allowed ? count : STUDY_VOCAB;
    for (int32_t index = 0; index < size; ++index) {
        const llama_token token = allowed ? allowed[index] : index;
        if (!in_vocab(token)) return -1;
        if (!allowed && llama_vocab_is_eog(vocab, token)) continue;
        if (!isfinite(logits[token])) return -1;
        if (best < 0 || logits[token] > logits[best] ||
            (logits[token] == logits[best] && token < best)) best = token;
    }
    return best;
}
