// attsf1.inc - speed session 37 (2026-12-16): decode (n == 1) KQ scores, env ATTSF1 (1 = k_att_scores_t<4>, 2 = k_att_scores_t<2>).
// attn_batched gated the session-19 kernel k_att_scores_t (ATTSF) to n > 1, so decode still ran k_att_scores_b: one thread per (head, cell),
// each thread reading its 512-byte K row with 2-byte loads, and the 16 heads re-reading the same K rows (8 heads share one KV head).
// k_att_scores_t<HP>: one thread per cell, HP heads of the same KV head per block (Q staged in LDS), K row read once with 16-byte loads.
// Same per-head expression: a[j][l] = fmaf(k, q, a[j][l]) over b = 0, 32, ..., 224, same pairwise tail, same * kq_scale, + 0.0f -> bit-identical.
// Head range A_H0 / A_NH: the same divisibility guard as prefill (A_H0 % HP == 0 && A_NH % HP == 0), else the old kernel.
static int G_ATTSF1 = 0;
