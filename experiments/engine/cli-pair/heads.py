from pathlib import Path
d=Path('crates/tetanus-cli/src/metal_decode')
s=(d/'matvec.metal').read_text()
s=s[s.index('static void q6k_lane_weights'):s.index('template<bool Q4K, uint Tokens>')]
short=s.replace('q6k_lane_weights','narrow').replace('uint4','ushort4').replace('int4','short4').replace('const uint first','const ushort first').replace('const uint second','const ushort second').replace('const uint high','const ushort high').replace('& 15;', '& ushort(15);').replace('& 3;', '& ushort(3);').replace('- 32;', '- short(32);')
import subprocess
orig=subprocess.check_output(['git','show','8a87d59:crates/tetanus-cli/src/metal_decode/head.metal'],text=True)
v4=orig.replace('two rows','four rows').replace('Both rows','All rows').replace('group * 4 + simd_group * 2','group * 8 + simd_group * 4').replace('float2','float4').replace('float second[8];','float second[8], third[8], fourth[8];').replace('        #pragma clang loop unroll(full)','''        q6k_lane_weights(second_row + 1680 + block * 210, lane, third);
        q6k_lane_weights(second_row + 3360 + block * 210, lane, fourth);
        #pragma clang loop unroll(full)''').replace('second[column_group])','second[column_group], third[column_group], fourth[column_group])').replace('    if (lane == 0)', '''    const float third_result = simd_sum(sums.z);
    const float fourth_result = simd_sum(sums.w);
    if (lane == 0)''').replace('output[row + 1] = second_result;', '''output[row + 1] = second_result;
        output[row + 2] = third_result;
        output[row + 3] = fourth_result;''')
src=''
for i,v in enumerate([orig,orig.replace('q6k_lane_weights','narrow'),v4,v4.replace('q6k_lane_weights','narrow')]):
 src+=v.replace('head_q6k','head_'+str(i))+'\n'
 Path('runs/head'+str(i)).write_text((short if i%2 else '')+v)
Path('runs/allheads').write_text(short+src)
p=Path('experiments/engine/cli-pair/projection.mm').read_text()
p=p[:p.index('    src = [src')]+'''    src=[src stringByAppendingString:[NSString stringWithContentsOfFile:@"runs/allheads" encoding:NSUTF8StringEncoding error:&error]];
''' +p[p.index('    auto opts'):]
p=p[:p.index('    struct Case')]+'''    id<MTLComputePipelineState> pipes[4];
    for(int i=0;i<4;i++) {
        pipes[i]=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:[NSString stringWithFormat:@"head_%d",i]] error:&error];
        require(pipes[i] && pipes[i].threadExecutionWidth==32);
    }
    auto saved=[dev newBufferWithLength:151936*4 options:MTLResourceStorageModeShared];
    for(int r=-1;r<9;r++) {
        int order[]={0,1,2,3};
        if(r>=0) std::shuffle(order,order+4,rng);
        for(int j=0;j<4;j++) @autoreleasepool {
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
            [enc setBuffer:weights offset:0 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(151936/(v<2?4:8),1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
            require(cmd.status==MTLCommandBufferStatusCompleted && cmd.GPUStartTime>0 && cmd.GPUEndTime>cmd.GPUStartTime);
            for(int k=0;k<151936;k++)require(std::isfinite(((float*)dest.contents)[k]));
            require(memcmp(dest.contents,saved.contents,151936*4)==0);
            if(r>=0) printf("head6,1,%d,%d,%d,1,%.0f\\n",r,j,v,(cmd.GPUEndTime-cmd.GPUStartTime)*1e9);
        }
    }
}}
'''
Path('runs/h.mm').write_text(p)
