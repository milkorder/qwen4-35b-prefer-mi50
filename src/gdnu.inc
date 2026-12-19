// gdnu.inc - speed session 102 (2026-12-17): env GDNU=1. Decode GDN delta recurrence (n == 1, GDN_LDS != 0, GDN_RS = 4 -> k_gdn_delta_lds with
// R = 32 threads per block, grid G_NH * 4; PROF=2 gdn_delta ~41 us per call for 2 MB state read + 2 MB written ~ 100 GB/s).
// k_gdn_delta_lds's ISA: the state-row copy "for i < 128: r[i] = g[i]" (each thread its own 512-B row) runs as a load -> wait -> LDS-write loop
// (4 dwordx4 per iteration, 8 serial round trips, each instruction touching 32 rows 512 B apart), and the K / Q copy "for i = jl; i < 128; i += 32"
// as another 4 serial round trips per token.
// k_gdn_delta_lu: the block's 32 rows are contiguous (16 KB), so they are copied with coalesced float4 loads, 16 issued before any LDS write
// (2 batches), into the same LDS layout (row stride 129); K / Q: all 8 loads issued first. The final state write is the same coalesced pattern
// from LDS after a barrier. Every value is copied unchanged and the math between (r * eg, vdot_f32, fmaf update, vdot_f32 * scale, g_expf,
// mut handling) is k_gdn_delta_lds's code on the same LDS arrays -> bit-identical. Heads h0 .. h0 + G_NH - 1 (tensor split) unchanged.
static int G_GDNU = 0;
__global__ __launch_bounds__(32) void k_gdn_delta_lu(const float *qkn, const float *csil, const float *beta, const float *gate, int n, float *state, float *attn, float scale, int mut, int h0) {
    __shared__ float sm[32 * 129 + 256]; float *K = sm + 32 * 129, *Q = K + 128;
    const int hd = h0 + blockIdx.x / 4, jl = threadIdx.x, rb0 = (blockIdx.x % 4) * 32, j = rb0 + jl;
    float4 *g4 = (float4 *)(state + (size_t)hd * 16384 + (size_t)rb0 * 128); float *r = sm + jl * 129;
#pragma unroll
    for (int hb = 0; hb < 2; hb++) { float4 v[16];
#pragma unroll
        for (int k = 0; k < 16; k++) v[k] = g4[(hb * 16 + k) * 32 + jl];
#pragma unroll
        for (int k = 0; k < 16; k++) { const int f = ((hb * 16 + k) * 32 + jl) * 4; float *d = sm + (f >> 7) * 129 + (f & 127);
            d[0] = v[k].x; d[1] = v[k].y; d[2] = v[k].z; d[3] = v[k].w; } }
    __syncthreads();
    for (int t = 0; t < n; t++) {
        const float *qd = qkn + (size_t)t * 4096 + (hd % 16) * 128, *kd = qkn + (size_t)t * 4096 + 2048 + (hd % 16) * 128, *vd = csil + (size_t)t * 8192 + 4096 + hd * 128;
        { float kv[4], qv[4];
#pragma unroll
          for (int k = 0; k < 4; k++) { kv[k] = kd[jl + 32 * k]; qv[k] = qd[jl + 32 * k]; }
#pragma unroll
          for (int k = 0; k < 4; k++) { K[jl + 32 * k] = kv[k]; Q[jl + 32 * k] = qv[k]; } }
        __syncthreads();
        float bv = beta[t * 32 + hd], eg = mut == 2 ? 1.0f : g_expf(gate[t * 32 + hd]);
        for (int i = 0; i < 128; i++) r[i] = r[i] * eg;
        float d = (vd[j] - vdot_f32(128, r, K)) * bv;
        for (int i = 0; i < 128; i++) r[i] = fmaf(K[i], d, r[i]);
        attn[(size_t)t * 4096 + hd * 128 + j] = vdot_f32(128, r, Q) * scale;
        __syncthreads();
    }
    __syncthreads();
#pragma unroll 8
    for (int k = 0; k < 32; k++) { const int f = (k * 32 + jl) * 4; const float *s = sm + (f >> 7) * 129 + (f & 127);
        g4[k * 32 + jl] = make_float4(s[0], s[1], s[2], s[3]); }
}

// Session 152: Full-wave64 register-resident GDN delta recurrence + inline verify snapshots (NV=3 or NV=4).
// Grid: dim3(G_NH * 16), Block: dim3(64). Each wave64 handles 8 rows (r_local = tid>>3, lane8 = tid&7, 16 floats = 4x float4 per lane).
// Drops VGPRs 167 -> ~36, LDS 17.5 KiB -> 1 KiB (K+Q only), Occupancy 1 -> 6+ waves/SIMD, 100% active 64 lanes, coalesced float4 I/O!
template <int NV>
__global__ __launch_bounds__(64) void k_gdn_delta_lu_vsnap(const float *qkn, const float *csil, const float *beta, const float *gate, float *state, float *snap0, float *snap1, float *snap2, float *attn, float scale, int mut, int h0) {
    __shared__ float K[128], Q[128];
    const int tid = threadIdx.x, r_local = tid >> 3, l8 = tid & 7;
    const int hd = h0 + (blockIdx.x >> 4), rb0 = (blockIdx.x & 15) * 8, j = rb0 + r_local;
    const size_t off = (size_t)hd * 16384 + (size_t)j * 128;
    float4 *g4 = (float4 *)(state + off);
    float4 *s0 = (float4 *)(snap0 + off);
    float4 *s1 = (float4 *)(snap1 + off);
    float4 *s2 = snap2 ? (float4 *)(snap2 + off) : nullptr;

    float4 rv[4];
#pragma unroll
    for (int k = 0; k < 4; k++) rv[k] = g4[k * 8 + l8];

    for (int t = 0; t < NV; t++) {
        if (t > 0) __syncthreads();
        const float *qd = qkn + (size_t)t * 4096 + (hd % 16) * 128;
        const float *kd = qkn + (size_t)t * 4096 + 2048 + (hd % 16) * 128;
        const float *vd = csil + (size_t)t * 8192 + 4096 + hd * 128;
        K[tid] = kd[tid]; K[tid + 64] = kd[tid + 64];
        Q[tid] = qd[tid]; Q[tid + 64] = qd[tid + 64];
        __syncthreads();

        const float bv = beta[t * 32 + hd];
        const float eg = (mut == 2) ? 1.0f : g_expf(gate[t * 32 + hd]);

        float rk = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int i0 = (k * 8 + l8) * 4;
            rv[k].x *= eg; rv[k].y *= eg; rv[k].z *= eg; rv[k].w *= eg;
            rk = fmaf(rv[k].x, K[i0], rk);
            rk = fmaf(rv[k].y, K[i0 + 1], rk);
            rk = fmaf(rv[k].z, K[i0 + 2], rk);
            rk = fmaf(rv[k].w, K[i0 + 3], rk);
        }
        rk += __shfl_xor(rk, 4);
        rk += __shfl_xor(rk, 2);
        rk += __shfl_xor(rk, 1);

        const float d = (vd[j] - rk) * bv;
        float rq = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const int i0 = (k * 8 + l8) * 4;
            rv[k].x = fmaf(K[i0],     d, rv[k].x);
            rv[k].y = fmaf(K[i0 + 1], d, rv[k].y);
            rv[k].z = fmaf(K[i0 + 2], d, rv[k].z);
            rv[k].w = fmaf(K[i0 + 3], d, rv[k].w);
            rq = fmaf(rv[k].x, Q[i0], rq);
            rq = fmaf(rv[k].y, Q[i0 + 1], rq);
            rq = fmaf(rv[k].z, Q[i0 + 2], rq);
            rq = fmaf(rv[k].w, Q[i0 + 3], rq);
        }
        rq += __shfl_xor(rq, 4);
        rq += __shfl_xor(rq, 2);
        rq += __shfl_xor(rq, 1);
        if (l8 == 0) attn[(size_t)t * 4096 + hd * 128 + j] = rq * scale;

        float4 *dst = (t == 0) ? s0 : (t == 1) ? s1 : (NV == 4 && t == 2) ? s2 : g4;
#pragma unroll
        for (int k = 0; k < 4; k++) dst[k * 8 + l8] = rv[k];
    }
}
