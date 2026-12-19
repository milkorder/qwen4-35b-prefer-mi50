// moutf.inc - speed session 27 (2026-12-16): mixer_out combine in prefill. The attention/GDN output combine into the 4-stream residual
// was still a per-token loop (one k_hc_combine launch per chunk token). MOUTF=1 (prefill BATCH>1 only) launches the session-11 batched
// k_hc_combine_b once (grid 32 x n, token = blockIdx.y): same elementwise ops per element (blk * w + res, w = [2*]sigm(inj[s])) -> bit-identical.
static int G_MOUTF = 0;
