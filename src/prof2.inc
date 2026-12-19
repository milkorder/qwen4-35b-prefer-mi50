// prof2.inc - speed session 65 (2026-12-17): whole-token decode profiler without per-layer syncs, env PROF=2 (PROF=0 / PROF=1 unchanged).
// PROF=1 waited for the GPU at every layer (run_span per-layer hipDeviceSynchronize x2, pp_end hipEventSynchronize per layer, plus syncs
// around the head), so each layer started with the GPU idle while the host built names / looked up weights / launched; that idle time was
// booked to the first laps of the layer (mostly hc_rms of HC1). PROF=2: decode (BATCH path) only; after embed an event starts the step,
// every pp_lap records an event into a big pool (created once), no device sync between layers; pp_end only counts. After the step's
// blocking logits copy (GPU done) the events are read once and every interval is added to its part. hc rms is split into HC1 (attn) and
// HC2 (ffn) calls. Events are recorded on the same stream, so the sum of intervals = GPU time from after embed to the end of the head.
static const int P2_MAX = 16384, P2_MAXS = 80;
static hipEvent_t *P2_EV = nullptr; static int P2_NE = 0, P2_ID[16384], P2_HCSEL = 0, P2_NS = 0, P2_E0[P2_MAXS], P2_E1[P2_MAXS], P2_OVERFLOW = 0;
static bool P2_ON = false; static long P2_LT[2]; static double P2_WALL = 0, P2_HOSTGAP = 0;
static const int P2_HCRMS1 = PP_N, P2_HCRMS2 = PP_N + 1, P2_HEAD = PP_N + 2, P2_NP = PP_N + 3;
static double P2_T[P2_NP]; static long P2_C[P2_NP];
static void p2_begin_step() { if (G_PROF != 2) return;
    if (!P2_EV) { P2_EV = new hipEvent_t[P2_MAX]; for (int i = 0; i < P2_MAX; i++) CK(hipEventCreate(&P2_EV[i])); }
    P2_NE = 0; P2_ON = true; CK(hipEventRecord(P2_EV[P2_NE++], 0)); if (P2_NS < P2_MAXS) P2_E0[P2_NS] = 0; }
static void p2_lap(int part) { if (!P2_ON || P2_NE >= P2_MAX) { if (P2_ON) P2_OVERFLOW++; return; } P2_ID[P2_NE] = part; CK(hipEventRecord(P2_EV[P2_NE++], 0)); }
static void p2_end_step() { if (!P2_ON) return; p2_lap(P2_HEAD); if (P2_NS < P2_MAXS) P2_E1[P2_NS] = P2_NE - 1; P2_NS++; P2_ON = false;
    for (int i = 1; i < P2_NE; i++) { float ms = 0; CK(hipEventElapsedTime(&ms, P2_EV[i - 1], P2_EV[i])); P2_T[P2_ID[i]] += ms / 1e3; P2_C[P2_ID[i]]++; } }
static const char *p2_name(int p) { return p == P2_HCRMS1 ? "hc_attn_rms(+quant)" : p == P2_HCRMS2 ? "hc_ffn_rms(+quant)" : p == P2_HEAD ? "head(output hc mix + lm head)" : PP_NAMES[p]; }
static void p2_print() { if (G_PROF != 2 || !P2_NS) return; double sum = 0; for (int p = 0; p < P2_NP; p++) sum += P2_T[p];
    printf("PROF2 decode steps %d: event span after embed -> end of head %.3f ms/step (laps summed %.3f); wall decode (step incl. logits copy + top5) %.3f ms/step; host gap layers->head %.3f ms/step; overflow laps %d\n",
        P2_NS, 1e3 * sum / P2_NS, 1e3 * sum / P2_NS, 1e3 * P2_WALL / P2_NS, 1e3 * P2_HOSTGAP / P2_NS, P2_OVERFLOW);
    printf("PROF2   %-36s %10s %7s %12s %10s\n", "part", "ms/step", "% step", "calls/step", "us/call");
    for (int p = 0; p < P2_NP; p++) if (P2_T[p] > 0) printf("PROF2   %-36s %10.3f %6.1f%% %12.2f %10.2f\n", p2_name(p), 1e3 * P2_T[p] / P2_NS, 100 * P2_T[p] / sum, (double)P2_C[p] / P2_NS, 1e6 * P2_T[p] / P2_C[p]);
    for (int s = 0; s < P2_NS && s < P2_MAXS; s++) { if (s >= 8 && s != P2_NS - 1) continue; double t = 0; for (int i = P2_E0[s] + 1; i <= P2_E1[s]; i++) { float ms = 0; CK(hipEventElapsedTime(&ms, P2_EV[i - 1], P2_EV[i])); t += ms; }
        printf("PROF2   step %d: %.3f ms, %d laps\n", s + 1, t, P2_E1[s] - P2_E0[s]); } }
