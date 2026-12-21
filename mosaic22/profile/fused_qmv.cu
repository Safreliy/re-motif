// Read the existing XIX/XX bit planes and accumulate a matvec without a dense buffer.
__device__ __forceinline__ float from_bf16(unsigned short value) {
    return __uint_as_float((unsigned int)value << 16);
}

__device__ __forceinline__ unsigned short to_bf16(float value) {
    const unsigned int u = __float_as_uint(value);
    return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

extern "C" __global__ void qmv(
    const unsigned char* __restrict__ data,
    const unsigned short* __restrict__ scale,
    const unsigned short* __restrict__ input,
    unsigned short* __restrict__ output,
    int width, int rows, int bits, int stride
) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (row >= rows) {
        return;
    }
    const int groups = width / 128;
    const int packed_group_bytes = 16 * bits;
    const int packed_plane_bytes = 16 * stride;
    const int mask = (1 << stride) - 1;
    const float midpoint = (1 << (bits - 1)) - 0.5f;
    float sum = 0.0f;

    for (int group = 0; group < groups; ++group) {
        const float factor = from_bf16(scale[row * groups + group]);
        const unsigned char* packed = data + (row * groups + group) * packed_group_bytes;
        for (int col = lane; col < 128; col += 32) {
            const int position = col % packed_plane_bytes;
            const int shift = (col / packed_plane_bytes) * stride;
            unsigned int code = 0;
            for (int bit = 0; bit < bits; bit += stride) {
                const int byte = packed[(bit / stride) * packed_plane_bytes + position];
                code |= ((byte >> shift) & mask) << bit;
            }
            const float weight = from_bf16(to_bf16((float(code) - midpoint) * factor));
            sum = fmaf(weight, from_bf16(input[group * 128 + col]), sum);
        }
    }

    for (int hop = 16; hop; hop /= 2) {
        sum += __shfl_down_sync(0xffffffffu, sum, hop);
    }
    if (!lane) {
        output[row] = to_bf16(sum);
    }
}
