#include <chrono>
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
    src=[src stringByAppendingString:[NSString stringWithContentsOfFile:@"runs/mergedheads" encoding:NSUTF8StringEncoding error:&error]];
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
    id<MTLComputePipelineState> pipes[2];
    for(int i=0;i<2;i++) {
        pipes[i]=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithFormat:@"head_%d",i]] error:&error];
        require(pipes[i] && pipes[i].threadExecutionWidth==32);
    }
    auto packed=[dev newBufferWithLength:weights.length options:MTLResourceStorageModeShared];
    require(packed != nil);
    memcpy(packed.contents,weights.contents,weights.length);
    auto start=std::chrono::steady_clock::now();
    for(unsigned off=0;off<weights.length;off+=6720) {
        unsigned char temp[6720];
        auto data=(unsigned char*)packed.contents+off;
        memcpy(temp,data,6720);
        for(unsigned k=0;k<1680;k++)
            for(unsigned j=0;j<4;j++) data[4*k+j]=temp[j*1680+k];
    }
    fprintf(stderr,"interleave_ns %lld\n",(long long)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count());
    auto saved=[dev newBufferWithLength:151936*4 options:MTLResourceStorageModeShared];
    for(int r=-1;r<9;r++) {
        int order[]={0,1};
        if(r>=0) std::shuffle(order,order+2,rng);
        for(int j=0;j<2;j++) @autoreleasepool {
            int v=order[j];
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            [enc setComputePipelineState:pipes[v]];
            [enc setBuffer:input offset:0 atIndex:1];
            auto dest=r<0 && v==0 ? saved:output;
            memset(dest.contents,255,151936*4);
            [enc setBuffer:dest offset:0 atIndex:2];
            Args a{1680,8,0,0,0};
            [enc setBytes:&a length:16 atIndex:3];
            [enc setBuffer:(v?packed:weights) offset:0 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(151936/(8),1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
            require(cmd.status==MTLCommandBufferStatusCompleted && cmd.GPUStartTime>0 && cmd.GPUEndTime>cmd.GPUStartTime);
            for(int k=0;k<151936;k++)require(std::isfinite(((float*)dest.contents)[k]));
            require(memcmp(dest.contents,saved.contents,151936*4)==0);
            if(r>=0) printf("head6,1,%d,%d,%d,1,%.0f\n",r,j,v,(cmd.GPUEndTime-cmd.GPUStartTime)*1e9);
        }
    }
}}
