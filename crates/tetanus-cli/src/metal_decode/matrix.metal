// Exactly one 32-lane SIMD group. Each lane expands eight columns
// per weight row, then all lanes consume the same transposed stripe.
#include <metal_simdgroup_matrix>
template<bool Q4>
static void matrix_prompt(device const uchar *weights, device const float *input,
                          device float *output, constant PromptDispatchShape &shape,
                          uint2 tile, uint lane, threadgroup float *stripe) {
    const uint row = tile.x*8;
    const uint token = tile.y*16;
    const ulong columns = ulong(shape.blocks_per_row)*256;
    simdgroup_float8x8 a = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    simdgroup_float8x8 b = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    for (uint block=0; block<shape.blocks_per_row; ++block) {
        for (uint r=0; r<8; ++r) {
            device const uchar *p = weights + ulong(row+r)*shape.row_stride_bytes
                                   + ulong(block)*(Q4 ? 144 : 210);
            float decoded[8];
            if (Q4) q4k_lane_weights(p,lane,decoded);
            else q6k_lane_weights(p,lane,decoded);
            #pragma clang loop unroll(full)
            for (uint i=0; i<8; ++i) stripe[r*256+i*32+lane]=decoded[i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j=0; j<256; j+=8) {
            simdgroup_float8x8 w,x,y;
            device const float *start=input+token*columns+ulong(block)*256+j;
            simdgroup_load(w,stripe+j,256,ulong2(0),true);
            simdgroup_load(x,start,columns);
            simdgroup_load(y,start+8*columns,columns);
            simdgroup_multiply_accumulate(a,x,w,a);
            simdgroup_multiply_accumulate(b,y,w,b);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float *out=output+ulong(token)*shape.rows+row;
    simdgroup_store(a,out,shape.rows);
    simdgroup_store(b,out+8ul*shape.rows,shape.rows);
}

kernel void matrix_q4k(device const uchar *weights [[buffer(0)]],
                       device const float *input [[buffer(1)]],
                       device float *output [[buffer(2)]],
                       constant PromptDispatchShape &shape [[buffer(3)]],
                       uint2 tile [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float stripe[2048];
    matrix_prompt<true>(weights,input,output,shape,tile,lane,stripe);
}
kernel void matrix_q6k(device const uchar *weights [[buffer(0)]],
                       device const float *input [[buffer(1)]],
                       device float *output [[buffer(2)]],
                       constant PromptDispatchShape &shape [[buffer(3)]],
                       uint2 tile [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float stripe[2048];
    matrix_prompt<false>(weights,input,output,shape,tile,lane,stripe);
}
