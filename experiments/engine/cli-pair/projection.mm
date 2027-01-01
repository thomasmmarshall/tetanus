// Standalone physical Metal diagnostic. Uses no model or private inputs.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
struct Args { uint64_t stride; uint32_t blocks,rows,tokens,pad; };
static void require(bool ok) { if (!ok) abort(); }
int main() { @autoreleasepool {
    auto dev = MTLCreateSystemDefaultDevice();
    auto queue = [dev newCommandQueue];
    NSError *error = nil;
    auto src = [NSString stringWithContentsOfFile:@"crates/tetanus-cli/src/metal_decode/matvec.metal" encoding:NSUTF8StringEncoding error:&error];
    require(src != nil);
    src = [src stringByAppendingString:@"\nkernel void scan(device const uint4 *w [[buffer(0)]], device float *o [[buffer(2)]], constant DispatchShape &s [[buffer(3)]], uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) { uint4 a=0; for(uint i=lane;i<s.row_stride_bytes/16;i+=32) a ^= w[row*(s.row_stride_bytes/16)+i]; uint x=simd_sum(a.x+a.y+a.z+a.w); if(!lane)o[row]=float(x); }"];
    auto opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion2_4;
    opts.fastMathEnabled = NO;
    auto lib = [dev newLibraryWithSource:src options:opts error:&error];
    if (!lib) { NSLog(@"%@",error); return 1; }
    auto weights = [dev newBufferWithLength:255252480 options:MTLResourceStorageModeShared];
    auto input = [dev newBufferWithLength:6144*16*4 options:MTLResourceStorageModeShared];
    auto output = [dev newBufferWithLength:151936*4 options:MTLResourceStorageModeShared];
    require(weights && input && output);
    std::mt19937 rng(17);
    for (size_t i=0;i<weights.length/4;i++) ((uint32_t*)weights.contents)[i]=rng()&0x3f3f3f3f;
    for (size_t i=0;i<input.length/4;i++) ((float*)input.contents)[i]=float(int(rng()%101)-50)/50;
    puts("matrix,tokens,round,order,variant,dispatches,gpu_ns");
    struct Case {const char *name; unsigned rows,k,t,block,reps;};
    for (auto c : {Case{"gate4",6144,2048,16,144,12},Case{"down6",2048,6144,16,210,12},
                   Case{"gate4",6144,2048,1,144,12},Case{"down6",2048,6144,1,210,12},
                   Case{"head6",151936,2048,1,210,1}}) {
        auto name = c.t==1 ? (c.block==144?@"packed_q4k":@"packed_q6k") :
                             (c.block==144?@"packed_prompt_q4k_tile":@"packed_prompt_q6k_tile");
        auto p=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
        auto scan=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"scan"] error:&error];
        require(p && scan && p.threadExecutionWidth==32 && scan.threadExecutionWidth==32);
        unsigned stride=c.k/256*c.block;
        require(stride%16==0 && size_t(stride)*c.rows*c.reps<=weights.length);
        for (int r=-1;r<5;r++) {
            int order[]={0,1,2,3};
            std::shuffle(order,order+4,rng);
            for(int j=0;j<4;j++) @autoreleasepool {
                int v=order[j];
                auto cmd=[queue commandBuffer];
                auto enc=[cmd computeCommandEncoder];
                [enc setComputePipelineState:v==2?scan:p];
                [enc setBuffer:input offset:0 atIndex:1];
                [enc setBuffer:output offset:0 atIndex:2];
                Args a{v==1?0u:stride,c.k/256,c.rows,c.t,0};
                [enc setBytes:&a length:(c.t==1 || v==2 ? 16:24) atIndex:3];
                for(unsigned i=0;i<c.reps;i++){
                    [enc setBuffer:weights offset:size_t(stride)*c.rows*i atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(v==3?1:c.rows,v==2?1:(c.t+3)/4,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                }
                [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
                require(cmd.status==MTLCommandBufferStatusCompleted && cmd.GPUStartTime>0 && cmd.GPUEndTime>cmd.GPUStartTime);
                require(std::isfinite(((float*)output.contents)[0]));
                const char *names[]={"full","one_row","scan","one_group_row"};
                if(r>=0) printf("%s,%u,%d,%d,%s,%u,%.0f\n",c.name,c.t,r,j,names[v],c.reps,(cmd.GPUEndTime-cmd.GPUStartTime)*1e9);
            }
        }
    }
}}
