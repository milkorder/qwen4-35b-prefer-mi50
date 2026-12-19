// q8qd.inc - speed session 39 (2026-12-16): decode (n == 1) reuse of the Q8_0 quantised activation, env Q8QD=1.
// Shared inputs in decode: GDN mixer_in attn_qkv_gate + ssm_beta_alpha (B_mixed1), attention mixer_in attn_q/k/v (B_mixed1),
// shared expert ffn_gate_shexp + ffn_up_shexp (B_mixed2) = 90 redundant quantisations per token (30 + 20 + 40).
// glin (Q8_0): if the last writer of ACT_D0 / ACT_Q was a glin Q8_0 quantisation of the same pointer x with the same nx, skip the
// quantisation and run the same matvec on the same bytes -> bit-identical. The cache is cleared at the start of every layer_span call
// and at every other writer of ACT_Q: hc_fast1 (k_hcf_rmsq, k_hcf_postq), experts_fast1 and glin's Q8_K path (k_quant_q8_K / k_e_quant8k
// write ACT_Q), plus glin with nslot != 1 or ids (slot layout).
// PROFQ=1: a lap after each decode Q8_0 matvec ("q8_0_matvec(1tok,PROFQ)") so the matvec time is separated from the next glin's
// pre-lap bucket ("pre_glin_other"); per-matvec names are not split (the total over the Q8_0 matvecs is exact).
static int G_Q8QD = 0; static const float *Q8QD_X = nullptr; static int Q8QD_NX = 0;
static inline void q8qd_clear() { Q8QD_X = nullptr; }
