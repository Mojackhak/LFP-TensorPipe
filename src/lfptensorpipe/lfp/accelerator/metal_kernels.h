// Runtime-compiled Metal shaders for sampled power and overlapping windows.
// Each component stores a leading float and an independently accumulated
// residual. Explicit fma calls recover products rounded by the GPU.
#pragma once

constexpr char power_source[] = R"MSL(

#include <metal_stdlib>
using namespace metal;

struct Grid {
    uint samples, bins, taps, width, times, jobs;
};

inline void accumulate(thread float2 &hi, thread float2 &lo, float2 a, float2 residual) {
    float2 sum = hi + a;
    float2 z = sum - hi;
    lo += residual + ((hi - (sum - z)) + (a - z));
    hi = sum;
}

kernel void power(device const float2 *data [[buffer(0)]], device const float4 *waves [[buffer(1)]],
                  device const uint *positions [[buffer(2)]], device float2 *output [[buffer(3)]],
                  constant Grid &g [[buffer(4)]], device const uint2 *support [[buffer(5)]],
                  uint tid [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                  ushort lanes [[threads_per_simdgroup]]) {
    uint index = tid / lanes;
    if (index >= g.jobs)
        return;
    uint group = index / g.times;
    uint offset = (group / g.bins) * g.samples;
    uint bin = group % g.bins;
    uint filter = bin * g.taps * g.width;
    uint middle = positions[index % g.times] + (g.width - 1) / 2;
    uint low = max(support[bin].x, uint(max(0, int(middle + 1) - int(g.samples))));
    uint end = min(support[bin].y, middle + 1);
    float2 energy = 0.f, correction = 0.f;
    for (uint k = 0; k < g.taps; ++k) {
        float2 hi = 0.f, lo = 0.f;
        for (uint part = low; part < end; part += lanes * 32u) {
            uint stop = min(end, part + lanes * 32u);
            for (uint j = part + lane; j < stop; j += lanes) {
                float2 x = data[offset + middle - j];
                float4 w = waves[filter + k * g.width + j];
                float2 p = x.x * w.xy;
                float2 e = fma(float2(x.x), w.xy, -p) + x.x * w.zw + x.y * w.xy;
                accumulate(hi, lo, p, e);
            }
            // Keep the residual small over long, narrow-band wavelets.
            if (stop < end) {
                float2 next = hi + lo;
                float2 delta = next - hi;
                lo = (hi - (next - delta)) + (lo - delta);
                hi = next;
            }
        }
        for (ushort step = lanes / 2; step; step >>= 1) {
            float2 a = simd_shuffle_down(hi, step);
            float2 b = simd_shuffle_down(lo, step);
            accumulate(hi, lo, a, b);
        }
        if (lane == 0) {
            float2 p = hi * hi;
            accumulate(energy, correction, p, fma(hi, hi, -p) + (2.f * hi + lo) * lo);
        }
    }
    if (lane == 0) {
        float total = energy.x + energy.y;
        float z = total - energy.x;
        float error = (energy.x - (total - z)) + (energy.y - z);
        output[index] = float2(total, error + correction.x + correction.y);
    }
}
)MSL";

constexpr char median_source[] = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void median_time(device const ulong *input [[buffer(0)]],
                        device ulong *output [[buffer(1)]],
                        constant uint2 &shape [[buffer(2)]],
                        uint2 tid [[thread_position_in_grid]]) {
    const uint offset = tid.y * shape.x;
    const int radius = int(shape.y);
    const ulong sign = 1ul << 63;
    constexpr int center = 15;
    ulong v[32];
    // Negatives sort in reverse order. Pad unused slots with extreme keys
    // so that the middle observation always occupies the same sorted slot.
    #pragma clang loop unroll(full)
    for (int i = 0; i < 32; ++i) {
        const int t = clamp(int(tid.x) + i - center, 0, int(shape.x) - 1);
        const ulong raw = input[offset + t];
        const ulong key = raw ^ ((raw & sign) ? ~0ul : sign);
        v[i] = i < center - radius ? 0ul : (i > center + radius ? ~0ul : key);
    }
    // Bitonic sort. Each inner iteration compares one disjoint pair.
    #pragma clang loop unroll(full)
    for (uint width = 2; width <= 32; width *= 2) {
        #pragma clang loop unroll(full)
        for (uint gap = width / 2; gap; gap /= 2) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 16; ++i) {
                const uint a = i + (i & ~(gap - 1));
                const uint b = a + gap;
                const ulong lo = min(v[a], v[b]);
                const ulong hi = max(v[a], v[b]);
                v[a] = (a & width) ? hi : lo;
                v[b] = (a & width) ? lo : hi;
            }
        }
    }
    output[offset + tid.x] = v[center] ^ ((v[center] & sign) ? sign : ~0ul);
}
)MSL";

constexpr char connectivity_source[] = R"MSL(

#include <metal_stdlib>
using namespace metal;
typedef float4 Z;
// The first transform partitions each power-of-two row into a by b samples.
struct Shape {
    uint n, a, b, nsignals, samples, filters, width, tapers;
};
inline Z normalize_pair(float2 hi, float2 lo) {
    float2 sum = hi + lo;
    return Z(sum, (hi - sum) + lo);
}
inline Z plus_pair(Z a, Z b) {
    float2 h = a.xy + b.xy;
    float2 t = h - a.xy;
    float2 err = (a.xy - (h - t)) + (b.xy - t);
    return normalize_pair(h, err + (a.zw + b.zw));
}
inline Z times_pair(Z a, Z b) {
    float2 p = a.x * b.xy;
    float2 e = fma(a.xx, b.xy, -p) + (a.x * b.zw + a.z * b.xy);
    float2 w = float2(-b.y, b.x), u = float2(-b.w, b.z);
    float2 q = a.y * w;
    float2 r = fma(a.yy, w, -q) + (a.y * u + a.w * w);
    return plus_pair(Z(p, e), Z(q, r));
}
inline Z twiddle(device const Z *roots, uint k, bool inv) {
    Z t = roots[k];
    if (!inv)
        t.yw = -t.yw;
    return t;
}
// Stockham ping-pong between registers and threadgroup memory.
inline void block_fft(thread Z &x, thread Z &y, threadgroup Z *buf, device const Z *roots, uint n,
                      uint len, uint tid, bool inv) {
    for (uint step = 1; step < len; step <<= 1) {
        uint k = tid & (step - 1);
        Z product = times_pair(y, twiddle(roots, k * (n / (2 * step)), inv));
        uint address = 2 * tid - k;
        buf[address] = plus_pair(x, product);
        buf[address + step] = plus_pair(x, -product);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        x = buf[tid];
        y = buf[tid + len / 2];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
inline Z initial(device const Z *inputs, device const Z *waves, constant Shape &s, uint row,
                 uint i) {
    if (row < s.nsignals)
        return i < s.samples ? inputs[row * s.samples + i] : Z(0.);
    return i < s.width ? waves[(row - s.nsignals) * s.width + i] : Z(0.);
}
kernel void rows(device const Z *inputs [[buffer(0)]], device const Z *waves [[buffer(1)]],
                 device Z *temp [[buffer(2)]], device const Z *roots [[buffer(3)]],
                 constant Shape &s [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
                 uint tid [[thread_index_in_threadgroup]]) {
    threadgroup Z shared[256];
    uint row = group / s.b, j = group % s.b;
    Z x = initial(inputs, waves, s, row, tid * s.b + j);
    Z y = initial(inputs, waves, s, row, (tid + s.a / 2) * s.b + j);
    block_fft(x, y, shared, roots, s.n, s.a, tid, false);
    temp[group * s.a + tid] = times_pair(x, twiddle(roots, j * tid, false));
    temp[group * s.a + tid + s.a / 2] = times_pair(y, twiddle(roots, j * (tid + s.a / 2), false));
}
kernel void cols(device const Z *temp [[buffer(0)]], device Z *spec [[buffer(1)]],
                 device const Z *roots [[buffer(3)]], constant Shape &s [[buffer(4)]],
                 uint group [[threadgroup_position_in_grid]],
                 uint tid [[thread_index_in_threadgroup]]) {
    threadgroup Z shared[256];
    uint row = group / s.a, i = group % s.a;
    uint j = row * s.n + tid * s.a + i;
    Z x = temp[j], y = temp[j + s.n / 2];
    block_fft(x, y, shared, roots, s.n, s.b, tid, false);
    spec[group * s.b + tid] = x;
    spec[group * s.b + tid + s.b / 2] = y;
}
// One product per channel and wavelet. Start the inverse in the same pass.
kernel void product(device const Z *spec [[buffer(0)]], device Z *temp [[buffer(1)]],
                    device const Z *roots [[buffer(3)]], constant Shape &s [[buffer(4)]],
                    uint group [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup Z shared[256];
    uint row = group / s.a, i = group % s.a;
    uint k = i * s.b + tid, offset = s.b / 2;
    uint ch = row / s.filters * s.n + k, f = (s.nsignals + row % s.filters) * s.n + k;
    Z x = times_pair(spec[ch], spec[f]), y = times_pair(spec[ch + offset], spec[f + offset]);
    block_fft(x, y, shared, roots, s.n, s.b, tid, true);
    temp[group * s.b + tid] = times_pair(x, roots[i * tid]);
    temp[group * s.b + tid + offset] = times_pair(y, roots[i * (tid + offset)]);
}
kernel void result(device const Z *temp [[buffer(0)]], device Z *out [[buffer(1)]],
                   device const Z *roots [[buffer(3)]], constant Shape &s [[buffer(4)]],
                   uint group [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup Z shared[256];
    uint row = group / s.b, j = group % s.b;
    uint i = row * s.n + tid * s.b + j;
    Z x = temp[i], y = temp[i + s.n / 2];
    block_fft(x, y, shared, roots, s.n, s.a, tid, true);
    out[i] = x / float(s.n);
    out[i + s.n / 2] = y / float(s.n);
}
// One SIMD group per short run of neighboring windows, pair and wavelet.
struct Request {
    uint times, count, radius, mode, batch;
};
inline Z norm_pair(Z a, Z b) {
    float2 x = float2(a.x, b.x), y = float2(a.y, b.y);
    float2 xlow = float2(a.z, b.z), ylow = float2(a.w, b.w);
    float2 u = x * x, v = y * y;
    return plus_pair(Z(u, fma(x, x, -u) + 2.f * x * xlow), Z(v, fma(y, y, -v) + 2.f * y * ylow));
}
inline Z phase_pair(Z cross) {
    float inv = rsqrt(dot(cross.xy, cross.xy));
    float2 a = cross.xy * inv;
    float2 b = fma(cross.xy, float2(inv), -a) + cross.zw * inv;
    // Correct the reciprocal norm by a single Newton iteration.
    float2 p = a * a;
    float2 e = fma(a, a, -p) + 2.f * a * b;
    float diff = ((1.f - max(p.x, p.y)) - min(p.x, p.y)) - (e.x + e.y);
    return normalize_pair(a, b + (0.5f * diff) * a);
}
inline Z shuffle_add(Z z, ushort shift) {
    Z other = simd_shuffle_down(z, shift);
    return plus_pair(z, other);
}
kernel void moments(device const Z *coeff [[buffer(0)]], device const uint *at [[buffer(1)]],
                    device const uint2 *pairs [[buffer(2)]], device Z *out [[buffer(3)]],
                    constant Shape &s [[buffer(4)]], constant Request &q [[buffer(5)]],
                    uint tid [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                    ushort lanes [[threads_per_simdgroup]]) {
    // Reset the lane accumulators every few centers, including on large gaps.
    uint batch = q.batch;
    uint idx = tid / lanes;
    uint groups = (q.times + batch - 1) / batch;
    uint freq = idx / groups / q.count;
    uint pair = (idx / groups) % q.count;
    if (freq >= s.filters / s.tapers)
        return;
    uint first = (idx % groups) * batch;
    uint2 shift = (pairs[pair] * s.filters + freq * s.tapers) * s.n;
    uint n = 2 * q.radius + 1;
    Z p_sum = 0.f, c_sum = 0.f, h_sum = 0.f, w_sum = 0.f;
    int uncertain = 0;
    uint prev = at[first] + (s.width - 1) / 2;
    for (uint time = first; time < min(first + batch, q.times); time++) {
        uint center = at[time] + (s.width - 1) / 2;
        uint left = min(prev, center) - q.radius, right = max(prev, center) - q.radius;
        uint advance = right - left;
        bool fresh = time == first || advance >= n;
        if (fresh) {
            p_sum = c_sum = h_sum = w_sum = 0.f;
            uncertain = 0;
        }
        uint work = fresh ? n : advance * 2;
        for (uint u = lane; u < work; u += lanes) {
            bool entered = u >= advance;
            uint sample =
                fresh ? center - q.radius + u : (entered ? left + n + u - advance : left + u);
            // Remove the departing edge and add the entering edge. A reverse
            // pass visits sample centers in descending order.
            float factor = (fresh || entered == (center >= prev)) ? 1.f : -1.f;
            Z p = 0.f, c = 0.f;
            for (uint k = 0; k < s.tapers; k++) {
                uint offset = sample + k * s.n;
                Z x = coeff[shift.x + offset], y = coeff[shift.y + offset];
                y.yw = -y.yw;
                p = plus_pair(p, norm_pair(x, y));
                c = plus_pair(c, times_pair(x, y));
            }
            p_sum = plus_pair(p_sum, p * factor);
            c_sum = plus_pair(c_sum, c * factor);
            if (q.mode == 2) {
                h_sum = plus_pair(h_sum, phase_pair(c) * factor);
                float signum = sign(c.y);
                w_sum = plus_pair(w_sum, Z(abs(c.y), signum, c.w * signum, 0.f) * factor);
                if (abs(c.y) <= 2.3e-16f * float(s.n) * sqrt(p.x * p.y))
                    uncertain += int(factor);
            }
        }
        prev = center;
        Z power = p_sum, cross = c_sum, phase = h_sum, weights = w_sum;
        for (ushort stride = lanes / 2; stride; stride >>= 1) {
            power = shuffle_add(power, stride);
            cross = shuffle_add(cross, stride);
            if (q.mode == 2) {
                phase = shuffle_add(phase, stride);
                weights = shuffle_add(weights, stride);
            }
        }
        int check = simd_sum(uncertain);
        if (lane == 0) {
            uint offset =
                ((time * q.count + pair) * (s.filters / s.tapers) + freq) * (q.mode == 2 ? 4 : 2);
            out[offset] = power;
            out[offset + 1] = cross;
            if (q.mode == 2) {
                out[offset + 2] = phase;
                weights.w = check ? 1.f : 0.f;
                out[offset + 3] = weights;
            }
        }
    }
}
)MSL";
