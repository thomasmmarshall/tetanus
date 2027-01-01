// Study 002 uses a single sequence and consumes only the last full logits row.
#ifndef STUDY_OUTPUT_POLICY_H
#define STUDY_OUTPUT_POLICY_H

#include <stdbool.h>
#include <stdint.h>

static inline void study_reserve_output(struct llama_context_params *params) {
    params->n_outputs_max = 1;
    params->n_outputs_max_per_seq = 1;
}

static inline bool study_request_output(int32_t index, int32_t width) {
    return index == width - 1;
}

#endif
