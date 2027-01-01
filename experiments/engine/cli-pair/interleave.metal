// Four Q6_K rows are interleaved by byte. No change to codes or scales.
kernel void head_interleaved(
    device const uchar4 *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant DispatchShape &shape [[buffer(3)]],
    uint group [[threadgroup_position_in_grid]],
    uint sid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint pair = group * 2 + sid;
    device const uchar4 *base = weights + ulong(pair) * shape.row_stride_bytes;
    float4 sums = 0.0f;
    for (uint b=0; b<8; ++b) {
        device const uchar4 *block=base+b*210;
        const float4 d=float4(as_type<half4>(ushort4(block[208]) | (ushort4(block[209]) << 8)));
        #pragma clang loop unroll(full)
        for (uint r=0; r<2; ++r) {
            const ushort4 first=ushort4(block[r*64+lane]);
            const ushort4 second=ushort4(block[r*64+32+lane]);
            const ushort4 high=ushort4(block[128+r*32+lane]);
            #pragma clang loop unroll(full)
            for (uint g=0; g<4; ++g) {
                const ushort4 lo=((g%2 ? second:first) >> (4*(g/2))) & ushort(15);
                const ushort4 hi=(high >> (2*g)) & ushort(3);
                const short4 code=short4(lo | (hi << 4))-short(32);
                const char4 scales=as_type<char4>(block[192+8*r+2*g+lane/16]);
                const float x=input[b*256+r*128+g*32+lane];
                sums += ((d*float4(scales))*float4(code))*x;
            }
        }
    }
    const float4 y=float4(simd_sum(sums.x),simd_sum(sums.y),simd_sum(sums.z),simd_sum(sums.w));
    if (!lane) {
        output[4*pair]=y.x;
        output[4*pair+1]=y.y;
        output[4*pair+2]=y.z;
        output[4*pair+3]=y.w;
    }
}
