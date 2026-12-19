// hcuw.inc - speed session 46 (2026-12-16): decode hc up (hc_*_up, Q8_0 256 -> 8192) in hc_fast1, env HCUW=1.
// k_mv_q8_0f with K = 256 (nb = 8): one wave per row, 4 rows per block (2048 blocks); the 64 lanes compute the 64 dword dots of the row into
// LDS, barrier, then lanes 0..7 each run an 8-step chain acc_l = fmaf(D[b], (float)S[b][l], acc_l) (b = 0..7), barrier, hsum8.
// Exact order per row = 8 chains over the dword index l, each over the blocks in order, then hsum8 (NOT a per-block dot then a sum of 8).
// HCUW=1 uses the session-32 kernel k_mv_q8_0r8 (minf.inc): one wave = 8 rows x 8 chain lanes, lane (row, l) runs chain l itself with the same
// s / D expressions in the same block order, same hsum8; no LDS, no barriers -> bit-identical (shown 0/40 in session 32). For N = 8192 that is
// 256 blocks of 256 threads (32 rows per block); S32's slowdown came from 512-row matvecs (too few blocks), which this does not use.
static int G_HCUW = 0;
// session 47 (2026-12-16): HCUW=2 = HCUW=1 (hc up) plus decode glin Q8_0 matvecs with N >= 4096 via the same k_mv_q8_0r8:
// qkv_gate (K 2048 -> N 12288, 384 blocks) and attn_q (K 2048 -> N 8192, 256 blocks). Not included: shared_down (K 512, N 2048), gdn_out / attn_o (N 2048).
// k_mv_q8_0r8 loops over nb = K / 32 blocks (K = 2048 -> 64), no K-dependent LDS; same 8 per-lane chains in block order + hsum8 as k_mv_q8_0f.
