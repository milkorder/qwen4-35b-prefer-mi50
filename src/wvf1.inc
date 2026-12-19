// wvf1.inc - speed session 36 (2026-12-16): decode (n == 1) weighted V, env WVF1=1 (needs WVPF=1).
// attn_batched gated the session-22 kernel k_att_chunk_w to n > 1, so decode still ran k_att_chunk_b: per (head, chunk) block, all 256 threads
// (one per value dim) repeat the same online-softmax update (M, S, g_expf) for every kept cell -> 256x redundant exp work on one dependent chain
// (grows with context: 1.22 ms/token at 512, 4.56 at 4k).
// WVF1=1 lets decode use k_att_chunk_w unchanged: same grid (A_NH x 6 x 1, head range A_H0 / A_NH unchanged), same outputs, and the same
// per-cell expressions and order as the serial loop (see wvpf.inc; proven 0/40 in session 22 per token) -> bit-identical.
static int G_WVF1 = 0;
