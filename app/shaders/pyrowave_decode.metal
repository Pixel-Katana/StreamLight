// PyroWave decoding in Metal (macOS). The bitstream and the arithmetic are those of
// pyrowave/pyrowave/bitstream/bitstream.md; the structure follows wavelet_dequant.comp and idwt.comp,
// Copyright (c) 2025 Hans-Kristian Arntzen, SPDX-License-Identifier: MIT.
// Driven by streaming/video/pyrowave/pyrowavemetal.mm.
#include <metal_stdlib>
using namespace metal;

// ── Coefficients ───────────────────────────────────────────────────────────────────────────────
struct DequantArgs
{
    uint blockOffset;       // index of the band's first 32x32 block
    uint blockStride;       // blocks per row
    uint slice;             // LL, HL, LH, HH
    uint payloadBytes;
};

// The stream comes from the network: nothing in it may send a read past the buffer.
static inline uint u8(device const uchar* payload, uint size, uint i)
{
    return i < size ? uint(payload[i]) : 0u;
}

static inline uint u16(device const uchar* payload, uint size, uint i)
{
    return u8(payload, size, i) | (u8(payload, size, i + 1) << 8);
}

// Bytes taken by the bit planes that a code word adds to the block's base ones, for the first
// `subblocks` 4x2 groups: two bits each, so the sum of the 2-bit fields.
static inline uint extraPlanes(uint code, uint subblocks)
{
    code &= (1u << (2 * subblocks)) - 1;
    return popcount(code & 0x5555u) + 2 * popcount(code & 0xaaaau);
}

// 128 threads, 8 coefficients (4x2) each, in the order the stream stores them.
kernel void pyrowave_dequant(texture2d_array<float, access::write> band [[texture(0)]],
                             device const uint* blockOffsets [[buffer(0)]],
                             device const uchar* payload [[buffer(1)]],
                             constant DequantArgs& args [[buffer(2)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint simdIndex [[simdgroup_index_in_threadgroup]],
                             uint simdSize [[threads_per_simdgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             threadgroup uint* blockCost [[threadgroup(0)]],
                             threadgroup uint* simdCount [[threadgroup(1)]])
{
    const uint index = simdIndex * simdSize + lane;
    const uint subblock = index & 7;
    const uint block = index >> 3;
    const uint2 coord = group * 32 + 8 * uint2(block & 3, block >> 2)
            + uint2((subblock >> 2) * 4, (subblock & 3) * 2);
    const uint2 size = uint2(band.get_width(), band.get_height());

    const uint offset = blockOffsets[args.blockOffset + group.y * args.blockStride + group.x];
    if (offset == ~0u) {
        for (uint i = 0; i < 8; i++) {
            const uint2 at = coord + uint2(i >> 1, i & 1);
            if (all(at < size)) {
                band.write(float4(0.0f), at, args.slice);
            }
        }
        return;
    }

    const uint bytes = args.payloadBytes;
    const uint start = offset * 4;
    const uint ballot = u16(payload, bytes, start);
    const uint quantCode = u8(payload, bytes, start + 4);
    const uint blocks = popcount(ballot);
    const uint codes = start + 8;
    const uint scales = codes + 2 * blocks;

    // Where the planes of each 8x8 block start, and the signs after all of them.
    if (index < 16) {
        uint cost = 0;
        if ((ballot >> index) & 1) {
            const uint n = popcount(ballot & ((1u << index) - 1));
            cost = extraPlanes(u16(payload, bytes, codes + 2 * n), 8)
                    + 8 * (u8(payload, bytes, scales + n) & 0xf);
        }
        blockCost[index] = cost;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint planeAt = scales + blocks;
    uint signAt = planeAt;
    for (uint i = 0; i < 16; i++) {
        planeAt += i < block ? blockCost[i] : 0;
        signAt += blockCost[i];
    }

    uint magnitude[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    uint significant = 0;
    float scale = 0.0f;
    if ((ballot >> block) & 1) {
        const uint n = popcount(ballot & ((1u << block) - 1));
        const uint code = u16(payload, bytes, codes + 2 * n);
        const uint q = u8(payload, bytes, scales + n);
        const uint base = q & 0xf;
        const uint planes = base + ((code >> (2 * subblock)) & 3);
        planeAt += extraPlanes(code, subblock) + base * subblock;
        for (uint p = 0; p < planes; p++) {
            const uint bits = u8(payload, bytes, planeAt + p);
            for (uint i = 0; i < 8; i++) {
                magnitude[i] = (magnitude[i] << 1) | ((bits >> i) & 1);
            }
        }
        for (uint i = 0; i < 8; i++) {
            significant += magnitude[i] != 0;
        }
        scale = ldexp(float(8 + (quantCode & 7)), 1 - int(quantCode >> 3)) * (float(q >> 4) / 8.0f + 0.25f);
    }

    // One sign bit per coefficient that is not zero, counted across the whole 32x32 block.
    const uint upTo = simd_prefix_inclusive_sum(significant);
    if (lane == simdSize - 1) {
        simdCount[simdIndex] = upTo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sign = upTo - significant;
    for (uint i = 0; i < simdIndex; i++) {
        sign += simdCount[i];
    }
    const uint signByte = signAt + (sign >> 3);
    uint signs = (u16(payload, bytes, signByte)) >> (sign & 7);

    for (uint i = 0; i < 8; i++) {
        float v = 0.0f;
        if (magnitude[i] != 0) {
            v = (float(magnitude[i]) + 0.5f) * scale;
            v = (signs & 1) ? -v : v;
            signs >>= 1;
        }
        const uint2 at = coord + uint2(i >> 1, i & 1);
        if (all(at < size)) {
            band.write(float4(v), at, args.slice);
        }
    }
}

// ── Inverse CDF 9/7 transform ──────────────────────────────────────────────────────────────────
constant bool k_Final [[function_constant(0)]];     // writes the picture rather than the next LL
constant bool k_TenBit [[function_constant(1)]];
constant bool k_SplitOutput = !k_Final;

constant int TILE = 32;
constant int APRON = 4;
constant int PADDED = TILE + 2 * APRON;

template <typename T>
static void lift(thread T* v)
{
    const float K = 1.230174104914001f;
    for (int i = 0; i < PADDED; i += 2) {
        v[i] *= K;
        v[i + 1] *= 1.0f / K;
    }
    for (int i = 2; i < PADDED - 1; i += 2) v[i] -= 0.443506852043971f * (v[i - 1] + v[i + 1]);
    for (int i = 3; i < PADDED - 2; i += 2) v[i] -= 0.882911075530934f * (v[i - 1] + v[i + 1]);
    for (int i = 4; i < PADDED - 3; i += 2) v[i] -= -0.052980118572961f * (v[i - 1] + v[i + 1]);
    for (int i = 5; i < PADDED - 4; i += 2) v[i] -= -1.586134342059924f * (v[i - 1] + v[i + 1]);
}

// Whole-sample mirroring at both edges. The clamp only serves tiles that hang over the edge, whose
// pixels past it are not written.
static inline int2 mirror(int2 p, int2 size)
{
    p = abs(p);
    p = select(p, 2 * (size - 1) - p, p >= size);
    return clamp(p, 0, size - 1);
}

template <typename T>
static inline T toPicture(T v)
{
    v = clamp(v + 0.5f, 0.0f, 1.0f);
    // 10 bits sit in the high end of the 16 of a P010 plane
    return k_TenBit ? rint(v * 1023.0f) * (64.0f / 65535.0f) : v;
}

// Where pixel (x, line) of a tile, apron included, comes from: the low bands hold the even pixels
// and the high ones the odd.
static inline uint3 source(uint2 group, int x, uint line, int2 size)
{
    const int2 p = mirror(int2(group) * TILE - APRON + int2(x, line), size);
    return uint3(uint2(p >> 1), uint((p.y & 1) * 2 + (p.x & 1)));
}

// Takes one of the tile's 40 rows, apron included, and gives back one of its 32 columns, in v from
// APRON on. The threads past the 32nd get none.
template <typename T>
static bool transform(thread T* v, threadgroup T* tile, uint line)
{
    lift(v);
    for (int x = 0; x < TILE; x++) {
        tile[line * TILE + x] = v[x + APRON];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (line >= uint(TILE)) {
        return false;
    }
    for (int y = 0; y < PADDED; y++) {
        v[y] = tile[y * TILE + line];
    }
    lift(v);
    return true;
}

kernel void pyrowave_idwt_luma(texture2d_array<float, access::read> bands [[texture(0)]],
                               texture2d<float, access::write> out [[texture(2)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint line [[thread_index_in_threadgroup]],
                               threadgroup float* tile [[threadgroup(0)]])
{
    const int2 full = 2 * int2(bands.get_width(), bands.get_height());
    const uint2 size = uint2(out.get_width(), out.get_height());
    float v[PADDED];
    for (int x = 0; x < PADDED; x++) {
        const uint3 from = source(group, x, line, full);
        v[x] = bands.read(from.xy, from.z).x;
    }
    if (!transform(v, tile, line)) {
        return;
    }
    for (int y = 0; y < TILE; y++) {
        const uint2 at = group * TILE + uint2(line, y);
        if (all(at < size)) {
            const float value = v[y + APRON];
            out.write(float4(k_Final ? toPicture(value) : value), at);
        }
    }
}

// Cb and Cr together: the picture keeps them interleaved in one plane.
kernel void pyrowave_idwt_chroma(texture2d_array<float, access::read> bandsCb [[texture(0)]],
                                 texture2d_array<float, access::read> bandsCr [[texture(1)]],
                                 texture2d<float, access::write> out [[texture(2)]],
                                 texture2d<float, access::write> outCr [[texture(3), function_constant(k_SplitOutput)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint line [[thread_index_in_threadgroup]],
                                 threadgroup float2* tile [[threadgroup(0)]])
{
    const int2 full = 2 * int2(bandsCb.get_width(), bandsCb.get_height());
    const uint2 size = uint2(out.get_width(), out.get_height());
    float2 v[PADDED];
    for (int x = 0; x < PADDED; x++) {
        const uint3 from = source(group, x, line, full);
        v[x] = float2(bandsCb.read(from.xy, from.z).x, bandsCr.read(from.xy, from.z).x);
    }
    if (!transform(v, tile, line)) {
        return;
    }
    for (int y = 0; y < TILE; y++) {
        const uint2 at = group * TILE + uint2(line, y);
        if (any(at >= size)) {
            continue;
        }
        const float2 value = v[y + APRON];
        if (k_Final) {
            out.write(float4(toPicture(value), 0.0f, 0.0f), at);
        }
        else {
            out.write(float4(value.x), at);
            outCr.write(float4(value.y), at);
        }
    }
}
