// Minimal adapter for llama.cpp 1.2.0's public C interface. The Python driver
// verifies the pinned model first. Write token-major native float rows to stdout.
#include <llama.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAX_TOKENS = 16, VOCAB = 151936 };

int main(int argc, char **argv) {
    if (argc < 3 || argc > MAX_TOKENS + 2) return 2;
    const int count = argc - 2;
    const bool stepped = strcmp(argv[1], "step") == 0;
    if (!stepped && strcmp(argv[1], "full") != 0) return 2;
    llama_token ids[MAX_TOKENS];
    for (int i = 0; i < count; ++i) {
        char *end;
        long token = strtol(argv[i + 2], &end, 10);
        if (*end || end == argv[i + 2] || token < 0 || token >= VOCAB) return 2;
        ids[i] = (llama_token)token;
    }

    llama_backend_init();
    int result = 1;
    struct llama_context *ctx = NULL;
    struct llama_batch_ext *batch = NULL;
    struct llama_model_params mp = llama_model_default_params();
    // Zero GPU layers alone still initializes Metal during context creation.
    ggml_backend_dev_t no_devices[] = {NULL};
    mp.devices = no_devices;
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    struct llama_model *model = llama_model_load_from_file_ptr(stdin, mp);
    if (!model || llama_model_n_layer(model) != 28 ||
        llama_vocab_n_tokens(llama_model_get_vocab(model)) != VOCAB) goto done;

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.offload_kqv = cp.op_offload = false;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    ctx = llama_init_from_model(model, cp);
    if (!ctx) goto done;
    batch = llama_batch_ext_init(ctx);
    if (!batch) goto done;

    const int width = stepped ? 1 : count;
    for (int start = 0; start < count; start += width) {
        llama_batch_ext_clear(batch);
        for (int j = 0; j < width; ++j) {
            llama_pos pos = start + j;
            if (llama_batch_ext_add_token(batch, 0, ids[pos]) != j ||
                !llama_batch_ext_set_pos(batch, j, &pos) ||
                !llama_batch_ext_set_output_logits(batch, j, true)) goto done;
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) goto done;
        for (int j = 0; j < width; ++j) {
            const float *row = llama_get_logits_ith(ctx, j);
            if (!row || fwrite(row, sizeof(float), VOCAB, stdout) != VOCAB) goto done;
        }
    }
    result = fflush(stdout) == 0 ? 0 : 1;
done:
    if (batch) llama_batch_ext_free(batch);
    if (ctx) llama_free(ctx);
    if (model) llama_model_free(model);
    llama_backend_free();
    return result;
}
