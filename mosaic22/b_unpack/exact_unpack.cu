// Reconstruct the frozen BF16 matrix. Matvec remains in torch.bmm.
extern "C" __global__ void exact_unpack(
    const unsigned char* __restrict__ data,
    const unsigned short* __restrict__ scales,
    unsigned short* __restrict__ output,
    int groups, int bits, int stride
) {
    const int group = blockIdx.x;
    const int column = threadIdx.x;
    if (group >= groups || column >= 128) {
        return;
    }
    const int plane_bytes = 16 * stride;
    const int offset = column % plane_bytes;
    const int shift = (column / plane_bytes) * stride;
    const int mask = (1 << stride) - 1;
    const unsigned char* packed = data + group * (16 * bits);
    unsigned int code = 0;
    for (int plane = 0; plane < bits; plane += stride) {
        const unsigned int digit = (packed[(plane / stride) * plane_bytes + offset] >> shift) & mask;
        code |= digit << plane;
    }
    // A code and its signed half-integer displacement are exactly representable in BF16.
    const float midpoint = (1 << (bits - 1)) - 0.5f;
    const float scale = __uint_as_float((unsigned int)scales[group] << 16);
    const unsigned int u = __float_as_uint(__fmul_rn(float(code) - midpoint, scale));
    output[group * 128 + column] = (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
