// One verified model per process, one fresh context per request.
#import <Foundation/Foundation.h>
#include <ggml-backend.h>
#include <llama.h>
#include <mach/mach.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <unistd.h>
#include <time.h>

static void require(bool success, const char *message) {
    if (!success) {
        fprintf(stderr, "E01: %s\n", message);
        exit(1);
    }
}

static uint64_t swapouts(void) {
    vm_statistics64_data_t stats;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    mach_port_t host = mach_host_self();
    kern_return_t result = host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&stats, &count);
    mach_port_deallocate(mach_task_self(), host);
    require(result == KERN_SUCCESS && count == HOST_VM_INFO64_COUNT, "cannot read swapouts");
    return stats.swapouts;
}

static int pressure(void) {
    int level;
    size_t size = sizeof(level);
    require(sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, NULL, 0) == 0
            && size == sizeof(level), "cannot read memory pressure");
    return level;
}

static int depth(struct llama_context *ctx) {
    llama_memory_t memory = llama_get_memory(ctx);
    llama_pos min = llama_memory_seq_pos_min(memory, 0);
    llama_pos max = llama_memory_seq_pos_max(memory, 0);
    require((min == -1 && max == -1) || (min == 0 && max >= 0), "unexpected cache range");
    return max + 1;
}

int main(int argc, char **argv) {
    if (argc == 2 && argv[1][0] == 'v') {
        puts(llama_version());
        return 0;
    }
    require(argc >= 9, "missing replay inputs");
    int requests = atoi(argv[1]);
    int context = atoi(argv[2]);
    int threads = atoi(argv[3]);
    int batch_limit = atoi(argv[4]);
    int microbatch_limit = atoi(argv[5]);
    int width = atoi(argv[6]);
    int count = argc - 8;
    FILE *gate = fdopen(atoi(argv[7]), "r");
    require(gate != NULL, "cannot open request gate");
    require(requests >= 1 && requests <= 6 && width > 0 && count <= 512 && count % width == 0, "invalid replay size");

    ggml_backend_load_all();
    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = -1;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    struct llama_model *model = llama_model_load_from_file_ptr(stdin, mp);
    require(model && llama_model_n_layer(model) == 28, "model initialization failed");
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = context;
    cp.n_batch = batch_limit;
    cp.n_ubatch = microbatch_limit;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    cp.offload_kqv = cp.op_offload = true;

    for (int request = 0; request < requests; ++request) {
        require(fgetc(gate) == 'g', "launcher stopped replay");
        fprintf(stderr, "\nE01 REQUEST %d\n", request);
        uint64_t before_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        int pressure_before = pressure();
        long thermal_before = NSProcessInfo.processInfo.thermalState;
        require(pressure_before == 1 && thermal_before <= 1, "pressure or thermal stop before request");
        uint64_t before = swapouts();
        struct llama_context *ctx = llama_init_from_model(model, cp);
        require(ctx != NULL, "context initialization failed");
        struct llama_batch_ext *batch = llama_batch_ext_init(ctx);
        require(batch != NULL, "batch initialization failed");
        printf("context %u %u %u %d %d\n", llama_n_ctx(ctx), llama_n_batch(ctx),
               llama_n_ubatch(ctx), llama_n_threads(ctx), llama_n_threads_batch(ctx));
        struct submitted {
            llama_token id;
            llama_pos pos;
            llama_seq_id sequence;
            bool logits;
        } rows[512];
        int before_depths[512], after_depths[512];
        uint64_t begin = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        for (int start = 0; start < count; start += width) {
            llama_batch_ext_clear(batch);
            before_depths[start] = depth(ctx);
            for (int j = 0; j < width; ++j) {
                int index = start + j;
                struct submitted *row = &rows[index];
                *row = (struct submitted){atoi(argv[8 + index]), index, 0, j == width - 1};
                require(row->id >= 0 && row->id < 32768 &&
                        llama_batch_ext_add_token(batch, row->sequence, row->id) == j &&
                        llama_batch_ext_set_pos(batch, j, &row->pos) &&
                        llama_batch_ext_set_output_logits(batch, j, row->logits), "batch assembly failed");
            }
            int result = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
            llama_synchronize(ctx);
            require(result == 0, "decode failed");
            after_depths[start] = depth(ctx);
        }
        uint64_t elapsed = clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - begin;
        for (int start = 0; start < count; start += width) {
            for (int j = 0; j < width; ++j) {
                const struct submitted *row = &rows[start + j];
                printf("token %d %d %d %d\n", row->id, row->pos, row->sequence, row->logits);
            }
            printf("batch %d %d\n", before_depths[start], after_depths[start]);
        }
        task_vm_info_data_t vm;
        mach_msg_type_number_t vm_count = TASK_VM_INFO_COUNT;
        require(task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &vm_count) == KERN_SUCCESS
                && vm_count >= TASK_VM_INFO_REV3_COUNT && vm.ledger_phys_footprint_peak > 0,
                "cannot read process peak physical footprint");
        llama_batch_ext_free(batch);
        llama_free(ctx);
        uint64_t after = swapouts();
        int pressure_after = pressure();
        long thermal_after = NSProcessInfo.processInfo.thermalState;
        uint64_t after_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        struct rusage usage;
        require(getrusage(RUSAGE_SELF, &usage) == 0, "cannot read peak RSS");
        printf("done %d %llu %llu %llu %lu %ld %llu %llu %d %d %ld %ld %d %llu %lld\n",
               request, elapsed, before, after, vm_kernel_page_size, usage.ru_maxrss,
               before_ns, after_ns, pressure_before, pressure_after, thermal_before, thermal_after, getpid(),
               vm.phys_footprint, vm.ledger_phys_footprint_peak);
        require(fflush(stderr) == 0 && fflush(stdout) == 0, "cannot flush receipt");
        require(pressure_after == 1 && thermal_after <= 1, "pressure or thermal stop after request");
    }
    fclose(gate);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
