// pleb.inc - speed step (h), 2026-12-16 session 10: PLE (layer 1) batched over the chunk tokens. Env PLEB=1 (needs BATCH>1); n==1 keeps ple_tok.
// Host side: the same 16 preads per token as ple_tok, gathered into one host buffer and uploaded once per chunk.
// Device side: copies of the per-token kernels with the token moved into the grid; the conv (history across tokens) loops over tokens inside the kernel,
// one thread per channel, history kept and written back once. Same float ops in the same order -> bit-identical.
static int G_PLEB = 0;
#include "plef.inc"   // session 23
static uint8_t *PB_raw; static float *PB_emb, *PB_key, *PB_val, *PB_kn, *PB_qn, *PB_gate, *PB_gated, *PB_normd, *PB_co;
static size_t pleb_bytes(int ch) { return (G_PLEB && ch > 1) ? (size_t)ch * (16 * 72 + (2048 + 8192 + 2048 + 8192 + 8192 + 4 + 8192 + 8192 + 8192) * 4) : 0; }
static void alloc_pleb(int ch) { size_t c = ch; PB_raw = dal<uint8_t>(c * 16 * 72); PB_emb = dal<float>(c * 2048); PB_key = dal<float>(c * 8192); PB_val = dal<float>(c * 2048);
    PB_kn = dal<float>(c * 8192); PB_qn = dal<float>(c * 8192); PB_gate = dal<float>(c * 4); PB_gated = dal<float>(c * 8192); PB_normd = dal<float>(c * 8192); PB_co = dal<float>(c * 8192); }
__global__ void k_iq4nl_rows_b(const uint8_t *raw, size_t rb, int K, int nrows, float *out) {   // = k_iq4nl_rows, block -> token blockIdx.x / 16, row blockIdx.x % 16
    const int t = blockIdx.x / 16, r = blockIdx.x % 16; raw += (size_t)t * 16 * rb; out += (size_t)t * 2048;
    const uint8_t *b = raw + (size_t)r * rb; float *o = out + (size_t)r * K;
    for (int e = threadIdx.x; e < K; e += blockDim.x) { const uint8_t *bb = b + (e / 32) * 18; int j = e % 32; float d = h2f(rd16(bb));
        int q = j < 16 ? (bb[2 + j] & 0x0F) : (bb[2 + j - 16] >> 4); o[e] = d * (float)KV_IQ4NL[q]; }
}
__global__ void k_ple_gate_b(const float *kn, const float *qn, float *gate, float invsq) {
    const size_t t = blockIdx.x; kn += t * 8192; qn += t * 8192; gate += t * 4;
    int s = threadIdx.x; if (s >= 4) return; double sd = 0; for (int i = 0; i < 2048; i++) sd += (double)(kn[s * 2048 + i] * qn[s * 2048 + i]);
    float sv = (float)sd * invsq; float a = fabsf(sv); a = (a < 1e-6f) ? 1e-6f : a; float mag = sqrtf(a); float sg = sv > 0 ? 1.0f : (sv < 0 ? -1.0f : 0.0f); gate[s] = sigm(sg * mag);
}
__global__ void k_ple_gated_b(const float *val, const float *gate, float *gated) {
    const size_t t = blockIdx.y; int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < 8192) gated[t * 8192 + i] = val[t * 2048 + i % 2048] * gate[t * 4 + i / 2048];
}
__global__ void k_ple_conv_b(const float *normd, int n, float *hist, const uint16_t *wc, float *co, int mut) {
    int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= 8192) return; float pad[10]; for (int r = 0; r < 9; r++) pad[r] = hist[(size_t)r * 8192 + c];
    for (int t = 0; t < n; t++) {
        pad[9] = normd[(size_t)t * 8192 + c];
        double sd = 0; for (int k = 0; k < 4; k++) { float w = h2f(wc[(size_t)c * 4 + k]); int row = mut == 13 ? 6 + k : 3 * k; sd += (double)(w * pad[row]); }
        co[(size_t)t * 8192 + c] = silu_s((float)sd); for (int r = 0; r < 9; r++) pad[r] = pad[r + 1];
    }
    for (int r = 0; r < 9; r++) hist[(size_t)r * 8192 + c] = pad[r];
}
__global__ void k_ple_add_b(float *hidden, const float *gated, const float *co) {
    const size_t t = blockIdx.y; int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < 8192) { size_t o = t * 8192 + i; hidden[o] = hidden[o] + (gated[o] + co[o]); }
}
static uint8_t *PB_hpin = nullptr;
static void ple_batched_host(int p0, int n, const int *toks) {
    const GTensor &tt = MD.T("per_layer_token_embd.weight"); const GFile &gf = MD.f[tt.shard - 1]; const size_t rb = 72;
    const size_t nbytes = (size_t)n * 16 * rb;
    const bool use_pin = (G_STR != 0 && n <= 4);
    std::vector<uint8_t> raw;
    uint8_t *dst = nullptr;
    if (use_pin) {
        if (!PB_hpin) CK(hipHostMalloc(&PB_hpin, 4 * 16 * rb));
        dst = PB_hpin;
    } else {
        raw.resize(nbytes);
        dst = raw.data();
    }
    const double hw = G_PROF ? ple_now() : 0; if (G_PROF) CK(hipDeviceSynchronize()); const double h0 = G_PROF ? ple_now() : 0;
    for (int t = 0; t < n; t++) { uint64_t rows[16]; ple_rows(toks, p0 + t, rows);
        if (PLE_MAP) { for (int h = 0; h < 16; h++) { const size_t off = (size_t)(tt.abs_off + rows[h] * rb);
                if (off + rb > PLE_MAP_LEN) { fprintf(stderr, "PLEF: row past end of shard\n"); exit(5); }
                memcpy(dst + ((size_t)t * 16 + h) * rb, PLE_MAP + off, rb); } }
        else for (int h = 0; h < 16; h++) if (pread(gf.fd, dst + ((size_t)t * 16 + h) * rb, rb, tt.abs_off + rows[h] * rb) != (ssize_t)rb) { perror("pread ple"); exit(5); } }
    const double h1 = G_PROF ? ple_now() : 0;
    if (use_pin) CK(hipMemcpyAsync(PB_raw, PB_hpin, nbytes, hipMemcpyHostToDevice, G_STR));
    else CK(hipMemcpy(PB_raw, raw.data(), nbytes, hipMemcpyHostToDevice));
    if (G_PROF) { const double h2 = ple_now(); PLEH_WAIT += h0 - hw; PLEH_CALLS++; PLEH_ROWS += 16 * n; PLEH_READ += h1 - h0; PLEH_UP += h2 - h1; }
    pp_lap(PP_PLEHOST);
}
static void ple_batched_gpu(float *R, int n) {
    std::string p = LP(1); const size_t rb = 72;
    hipLaunchKernelGGL(k_iq4nl_rows_b, dim3(16 * n), dim3(128), 0, 0, PB_raw, rb, 128, 16, PB_emb);
    if (G_PLEF == 1) { for (int which = 0; which < 2; which++) { DW &w = getW(p + (which ? "ple_value.weight" : "ple_key.weight"));
            if (G_BF16B == 2 && w.t->type == 30 && w.K <= 2048 && w.N != 1 && w.N % 16 == 0 && w.K % 64 == 0) hipLaunchKernelGGL(k_mm_bf16_t16, dim3(w.N / 16, (n + 31) / 32), dim3(256), 0, 0, (const uint16_t *)w.d, w.N, w.K, PB_emb, n, which ? PB_val : PB_key); else   // session 119
            if (G_BF16B == 1 && w.t->type == 30 && w.K <= 2048 && w.N != 1 && w.N % 4 == 0 && w.K % 8 == 0) hipLaunchKernelGGL(k_mm_bf16_t4, dim3(w.N / 4, (n + 31) / 32), dim3(256), 0, 0, (const uint16_t *)w.d, w.N, w.K, PB_emb, n, which ? PB_val : PB_key); else   // session 89
            if (w.t->type == 30 && w.K <= 2048 && w.N != 1) hipLaunchKernelGGL(k_mm_bf16_t, dim3(w.N, (n + 31) / 32), dim3(256), 0, 0, (const uint16_t *)w.d, w.N, w.K, PB_emb, n, which ? PB_val : PB_key);
            else glin_bf16_b(p + (which ? "ple_value.weight" : "ple_key.weight"), PB_emb, which ? PB_val : PB_key, n); } }
    else { glin_bf16_b(p + "ple_key.weight", PB_emb, PB_key, n); glin_bf16_b(p + "ple_value.weight", PB_emb, PB_val, n); }
    pp_lap(PP_PLEPROJ);
    hipLaunchKernelGGL(k_rms2_bt, dim3(4 * n), dim3(256), 0, 0, PB_key, 2048, FW(p + "ple_norm_key.weight"), 2048, PB_kn, 2048, 2048, 1e-6f, 4, 4, 8192, 8192);
    hipLaunchKernelGGL(k_rms2_bt, dim3(4 * n), dim3(256), 0, 0, R, 2048, FW(p + "ple_norm_query.weight"), 2048, PB_qn, 2048, 2048, 1e-6f, 4, 4, 8192, 8192);
    hipLaunchKernelGGL(k_ple_gate_b, dim3(n), dim3(64), 0, 0, PB_kn, PB_qn, PB_gate, 1.0f / sqrtf(2048.0f));
    hipLaunchKernelGGL(k_ple_gated_b, dim3(32, n), dim3(256), 0, 0, PB_val, PB_gate, PB_gated);
    hipLaunchKernelGGL(k_rms2_bt, dim3(4 * n), dim3(256), 0, 0, PB_gated, 2048, FW(p + "ple_norm_conv.weight"), 2048, PB_normd, 2048, 2048, 1e-6f, 4, 4, 8192, 8192);
    pp_lap(PP_PLENORM);
    if (G_MTP_VSNAP && (n == 3 || n == 4)) {
        for (int t = 0; t < n; t++) {
            hipLaunchKernelGGL(k_ple_conv, dim3(32), dim3(256), 0, 0, PB_normd + (size_t)t * 8192, PLE_HIST, (const uint16_t *)getW(p + "ple_conv1d.weight").d, PB_co + (size_t)t * 8192, G_MUT);
            if (t < n - 1) CK(hipMemcpyAsync(mtp_snap_ple(t), PLE_HIST, 9 * 8192 * 4, hipMemcpyDeviceToDevice, G_STR));
        }
    } else
    hipLaunchKernelGGL(k_ple_conv_b, dim3(32), dim3(256), 0, 0, PB_normd, n, PLE_HIST, (const uint16_t *)getW(p + "ple_conv1d.weight").d, PB_co, G_MUT);
    pp_lap(PP_PLECONV);
    hipLaunchKernelGGL(k_ple_add_b, dim3(32, n), dim3(256), 0, 0, R, PB_gated, PB_co);
    CK(hipGetLastError());
}
static void ple_batched(float *R, int p0, int n, const int *toks) { ple_batched_host(p0, n, toks); ple_batched_gpu(R, n); }
