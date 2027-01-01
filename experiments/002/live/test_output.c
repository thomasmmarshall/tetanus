// Exercise the same policy in CI without linking llama.cpp or opening weights.
#include <stdint.h>

struct llama_context_params {
    uint32_t n_outputs_max;
    uint32_t n_outputs_max_per_seq;
};

#include "output_policy.h"

int main(void) {
    for (uint32_t initial = 0; initial <= 512; initial += 512) {
        struct llama_context_params params = {initial, initial};
        study_reserve_output(&params);
        if (params.n_outputs_max != 1 || params.n_outputs_max_per_seq != 1) return 1;
    }
    for (int32_t width = 1; width <= 512; ++width) {
        int32_t selected = 0;
        for (int32_t j = 0; j < width; ++j) {
            if (study_request_output(j, width)) {
                if (j != width - 1) return 2;
                ++selected;
            }
        }
        if (selected != 1) return 3;
    }
    return 0;
}
