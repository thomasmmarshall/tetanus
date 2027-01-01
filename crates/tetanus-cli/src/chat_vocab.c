// Private binary protocol on a full-duplex fd 1. stdin is the verified GGUF.
#define _POSIX_C_SOURCE 200809L
#include <llama.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { VOCAB = 151936, MAX_TEXT = 1 << 20 };

static int transfer(void *buf, size_t n, int sending) {
    unsigned char *p = buf;
    while (n) {
        ssize_t k = sending ? write(1, p, n) : read(1, p, n);
        if (k <= 0) return 0;
        n -= (size_t)k;
        p += k;
    }
    return 1;
}

static int serve(const struct llama_vocab *v) {
    if (llama_vocab_n_tokens(v) != VOCAB || !llama_vocab_is_eog(v, 151645)) return 1;
    static unsigned char ends[VOCAB];
    for (int i = 0; i < VOCAB; ++i) ends[i] = llama_vocab_is_eog(v, i);
    if (!transfer(ends, sizeof ends, 1)) return 1;

    uint32_t request;
    while (transfer(&request, sizeof request, 0)) {
        if (request == UINT32_MAX) return 0;
        if (request < VOCAB) {
            char piece[4096];
            int32_t n = llama_token_to_piece(v, request, piece, sizeof piece, 0, true);
            if (n < 0 || (size_t)n > sizeof piece || !transfer(&n, 4, 1) ||
                !transfer(piece, (size_t)n, 1)) return 1;
        } else {
            uint32_t len = request - VOCAB;
            static char text[MAX_TEXT];
            static llama_token ids[MAX_TEXT];
            if (!len || len > MAX_TEXT || !transfer(text, len, 0)) return 1;
            int32_t n = llama_tokenize(v, text, (int32_t)len, ids, MAX_TEXT, false, true);
            if (n <= 0 || n > MAX_TEXT || !transfer(&n, 4, 1) ||
                !transfer(ids, (size_t)n * sizeof *ids, 1)) return 1;
        }
    }
    return 1;
}

static void quiet(enum ggml_log_level level, const char *message, void *data) {
    (void)level; (void)message; (void)data;
}

int main(void) {
    if (strcmp(llama_version(), "1.2.0") || fseek(stdin, 0, SEEK_SET)) return 1;
    llama_log_set(quiet, NULL);
    struct llama_model_params params = llama_model_default_params();
    ggml_backend_dev_t devices[] = {NULL};
    params.devices = devices;
    params.n_gpu_layers = 0;
    params.vocab_only = true;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    struct llama_model *model = llama_model_load_from_file_ptr(stdin, params);
    if (!model) return 1;
    int result = serve(llama_model_get_vocab(model));
    llama_model_free(model);
    return result;
}
