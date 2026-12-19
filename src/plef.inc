// plef.inc - session 23. PLEF=1 = tiled BF16 PLE projections (below). The mmap gather tried first gave no gain and is off unless PLEF=2.
// plef.inc - speed session 23 (2026-12-16): PLE table gather, env PLEF=1 (0 = 16 preads of 72 B per token).
// ple_batched read the 16 n-gram rows of every token with 16 small pread() syscalls (72 B each) from shard 2.
// PLEF=1 maps shard 2 read-only once (mmap, MAP_SHARED) and copies the same 72 bytes per row with memcpy: same bytes, so bit-identical.
// If mmap fails, or PLEF != 1, the old pread loop runs. Decode (ple_tok, n == 1) is unchanged.
// PROF host timers (std::chrono, printed at exit) split PLE host time: gather, upload, and the GPU wait before the gather.
#include <sys/mman.h>
static int G_PLEF = 0; static const uint8_t *PLE_MAP = nullptr; static size_t PLE_MAP_LEN = 0;
static double PLEH_WAIT = 0, PLEH_READ = 0, PLEH_UP = 0; static long PLEH_CALLS = 0, PLEH_ROWS = 0;
static inline double ple_now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void ple_map_init() {
    if (G_PLEF != 2) return; const GTensor &tt = MD.T("per_layer_token_embd.weight"); const GFile &gf = MD.f[tt.shard - 1];
    const size_t len = (size_t)lseek(gf.fd, 0, SEEK_END); void *m = mmap(nullptr, len, PROT_READ, MAP_SHARED, gf.fd, 0);
    if (m == MAP_FAILED) { fprintf(stderr, "PLEF: mmap failed, using pread\n"); return; }
    PLE_MAP = (const uint8_t *)m; PLE_MAP_LEN = len; printf("PLEF=1: PLE table shard mapped read-only (%zu bytes)\n", len);
}
static void ple_host_print() { if (!G_PROF || !PLEH_CALLS) return;
    printf("PROF PLE host: %ld chunk calls, %ld rows: wait for earlier GPU work %.4f s, table gather %.4f s, upload %.4f s (PLEF=%d, mapped=%d)\n",
        PLEH_CALLS, PLEH_ROWS, PLEH_WAIT, PLEH_READ, PLEH_UP, G_PLEF, PLE_MAP ? 1 : 0); }
// ---- session 23b: tiled BF16 PLE projections. k_mm_bf16 runs one 64-thread block per (output row, token) and uses only 8 of its threads.
// k_mm_bf16_t: one 256-thread block per (output row, 32 tokens); thread group g = 8 lanes computes token blockIdx.y*32+g exactly as k_mm_bf16 does:
// lane l sums fmaf(w, bf16r(x), a) over i = l, l+8, ... in that order, then hsum8 of the 8 lane sums by lane 0. Same ops, same order -> bit-identical.
// The weight row is read once per block into LDS (bf16) instead of once per token.
__global__ __launch_bounds__(256) void k_mm_bf16_t(const uint16_t *W, int N, int K, const float *X, int T, float *out) {
    const int n = blockIdx.x, tid = threadIdx.x, g = tid >> 3, l = tid & 7, t = blockIdx.y * 32 + g;
    __shared__ uint16_t WS[2048]; __shared__ float S[32][8];
    const uint16_t *wb = W + (size_t)n * K;
    for (int i = tid; i < K; i += 256) WS[i] = i < 2048 ? wb[i] : 0;
    __syncthreads();
    if (t < T) { const float *x = X + (size_t)t * K; float a = 0;
        for (int i = 0; i < K; i += 8) { float w = __uint_as_float((unsigned)WS[i + l] << 16); float xv = bf16r(x[i + l]); a = fmaf(w, xv, a); }
        S[g][l] = a; }
    __syncthreads();
    if (l == 0 && t < T) out[(size_t)t * N + n] = hsum8(S[g]);
}
