// serve.inc - Session 181: Strata v0.2.x --serve line protocol, <|im_end|>/EOS stop, and exact CPU sampling
// Protocol (stdout = SERVE_OUT, all diagnostics redirected to stderr):
//   Startup:  INFO engine=q35e_s181 max_context=<NCTX> mtp=<0|1>
//             READY <NCTX> stop
//   Request:  GEN <max_new> [key=val ...] <id1>,<id2>,...,<idN>
//   Progress: PP <done> <total> <elapsed_ms> <tok_s>
//   Tokens:   T <id>
//   Finish:   DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <drafts_accepted> <drafts_offered> <reused>
//   Errors:   ERR <message>
//   Control:  STOP (interrupt active GEN), QUIT / EOF (clean exit)
#include <poll.h>
#include <random>
#include <cmath>
#include <algorithm>
#include <unordered_map>
#include <sstream>

static FILE *SERVE_OUT = nullptr;

static inline bool is_qwen4_eos(int tok) {
    return tok == 248046 || tok == 248044; // <|im_end|>, <|endoftext|>
}

struct ServeSampling {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    float min_p = 0.0f;
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    int penalty_last_n = 64;
    uint64_t seed = 0;
    bool ignore_eos = false;
    bool prefill_only = false;

    bool is_pure_greedy() const {
        return temperature <= 0.0f &&
               penalty_repeat == 1.0f &&
               penalty_freq == 0.0f &&
               penalty_present == 0.0f;
    }
};

struct ServeStdin {
    std::string buf;
    bool eof = false;
    bool quit_pending = false;

    bool fill_once(int timeout_ms) {
        if (eof) return false;
        struct pollfd pfd;
        pfd.fd = STDIN_FILENO;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int rc = poll(&pfd, 1, timeout_ms);
        if (rc <= 0) return false;
        char tmp[65536];
        ssize_t n = read(STDIN_FILENO, tmp, sizeof(tmp));
        if (n <= 0) {
            if (n == 0) eof = true;
            return false;
        }
        buf.append(tmp, (size_t)n);
        return true;
    }

    bool read_line(std::string &out) {
        while (true) {
            size_t nl = buf.find('\n');
            if (nl != std::string::npos) {
                out = buf.substr(0, nl);
                if (!out.empty() && out.back() == '\r') out.pop_back();
                buf.erase(0, nl + 1);
                return true;
            }
            if (eof) {
                if (!buf.empty()) {
                    out = buf;
                    if (!out.empty() && out.back() == '\r') out.pop_back();
                    buf.clear();
                    return true;
                }
                return false;
            }
            fill_once(-1);
        }
    }

    bool check_stop() {
        while (fill_once(0)) {}
        while (true) {
            size_t nl = buf.find('\n');
            if (nl == std::string::npos) break;
            std::string line = buf.substr(0, nl);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "STOP") {
                buf.erase(0, nl + 1);
                return true;
            }
            if (line == "QUIT") {
                buf.erase(0, nl + 1);
                quit_pending = true;
                return true;
            }
            break;
        }
        return false;
    }
};

static int serve_sample_token_n(float *logits, int V, const std::vector<int> &history, int n_hist,
                                const ServeSampling &sp, std::mt19937_64 &rng) {
    if (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f) {
        if (n_hist > (int)history.size()) n_hist = (int)history.size();
        int n_win = sp.penalty_last_n > 0 ? std::min(n_hist, sp.penalty_last_n) : n_hist;
        std::unordered_map<int, int> counts;
        counts.reserve((size_t)n_win + 8);
        for (int i = n_hist - n_win; i < n_hist; i++) {
            int tid = history[i];
            if (tid >= 0 && tid < V) counts[tid]++;
        }
        for (const auto &kv : counts) {
            int tid = kv.first;
            int cnt = kv.second;
            float l = logits[tid];
            if (sp.penalty_repeat != 1.0f) {
                l = (l > 0.0f) ? (l / sp.penalty_repeat) : (l * sp.penalty_repeat);
            }
            l -= sp.penalty_freq * (float)cnt + sp.penalty_present;
            logits[tid] = l;
        }
    }

    if (sp.temperature <= 0.0f) {
        int best_i = 0;
        float best_v = logits[0];
        for (int i = 1; i < V; i++) {
            if (logits[i] > best_v) { best_v = logits[i]; best_i = i; }
        }
        return best_i;
    }

    const float inv_t = 1.0f / sp.temperature;
    int K = (sp.top_k > 0 && sp.top_k < V) ? sp.top_k : V;

    std::vector<std::pair<float, int>> cand;
    if (K <= 256) {
        cand.reserve((size_t)K + 1);
        float min_in = -1e30f;
        for (int i = 0; i < V; i++) {
            float v = logits[i];
            if ((int)cand.size() < K) {
                cand.push_back({v, i});
                if ((int)cand.size() == K) {
                    std::sort(cand.begin(), cand.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
                    min_in = cand.back().first;
                }
            } else if (v > min_in) {
                cand.back() = {v, i};
                for (int j = K - 1; j > 0 && cand[j].first > cand[j - 1].first; j--) {
                    std::swap(cand[j], cand[j - 1]);
                }
                min_in = cand.back().first;
            }
        }
        if ((int)cand.size() < K) {
            std::sort(cand.begin(), cand.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
        }
    } else {
        cand.resize((size_t)V);
        for (int i = 0; i < V; i++) cand[i] = {logits[i], i};
        if (K < V) {
            std::nth_element(cand.begin(), cand.begin() + K, cand.end(),
                             [](const auto &a, const auto &b) { return a.first > b.first; });
            cand.resize((size_t)K);
        }
        std::sort(cand.begin(), cand.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    }

    float max_l = cand[0].first;
    double sum = 0.0;
    std::vector<double> probs(cand.size());
    for (size_t i = 0; i < cand.size(); i++) {
        double p = std::exp((double)(cand[i].first - max_l) * (double)inv_t);
        probs[i] = p;
        sum += p;
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) return cand[0].second;
    for (size_t i = 0; i < probs.size(); i++) probs[i] /= sum;

    size_t keep = probs.size();
    if (sp.min_p > 0.0f) {
        double thresh = (double)sp.min_p * probs[0];
        keep = 1;
        while (keep < probs.size() && probs[keep] >= thresh) keep++;
    }

    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double cum = 0.0;
        size_t tp_keep = 0;
        for (size_t i = 0; i < keep; i++) {
            cum += probs[i];
            tp_keep = i + 1;
            if (cum >= (double)sp.top_p) break;
        }
        keep = std::max<size_t>(1, tp_keep);
    }

    double renorm = 0.0;
    for (size_t i = 0; i < keep; i++) renorm += probs[i];
    std::uniform_real_distribution<double> dist(0.0, renorm);
    double r = dist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < keep; i++) {
        acc += probs[i];
        if (r <= acc) return cand[i].second;
    }
    return cand[keep - 1].second;
}

static inline int serve_sample_token(float *logits, int V, const std::vector<int> &history,
                                     const ServeSampling &sp, std::mt19937_64 &rng) {
    return serve_sample_token_n(logits, V, history, (int)history.size(), sp, rng);
}

static void serve_mtp_catchup_chunk(const std::vector<int> &toks, int c, int m, const float *R_serve) {
    const int ch = std::min(MTP_CATCH_CHUNK, BATCH > 1 ? BATCH : 1);
    for (int off = 0; off < m; off += ch) {
        const int mm = std::min(ch, m - off);
        const int gpos = c + off;
        if (ch <= 1) {
            const float *h_in = (gpos == 0) ? MTP_ZERO_H : (R_serve + (size_t)off * 8192);
            mtp_step(toks[gpos], h_in, gpos, nullptr, nullptr);
        } else if (q5kf_on()) {
            const float *h_base = (gpos == 0) ? (R_serve + 8192) : (R_serve + (size_t)off * 8192);
            mtp_eh_batch(toks.data() + gpos, h_base, gpos == 0 ? 1 : 0, mm, MTP_CHUNK_R);
            if (b40kv_on()) layer_span_kv_only(40, MTP_CHUNK_R, gpos, mm);
            else layer_span(40, MTP_CHUNK_R, gpos, mm, nullptr);
        } else {
            for (int t = 0; t < mm; t++) {
                const int p = gpos + t;
                const float *h_in = (p == 0) ? MTP_ZERO_H : (R_serve + (size_t)(off + t) * 8192);
                mtp_eh_one(toks[p], h_in, MTP_CHUNK_R + (size_t)t * 8192);
            }
            if (b40kv_on()) layer_span_kv_only(40, MTP_CHUNK_R, gpos, mm);
            else layer_span(40, MTP_CHUNK_R, gpos, mm, nullptr);
        }
    }
}


// Session 183: Host-RAM multi-turn KV + GDN/PLE prefix cache (0 B extra GPU VRAM)
// Env: PREFIX_CACHE=1 (default, 0 to disable for A/B)
//      PREFIX_CACHE_SLOTS=16 (default max slots in host RAM, ~63.125 MiB/slot)
//      PREFIX_CACHE_LOG=1 (optional stderr timing breakdown for save/restore)
struct PrefixCkpt {
    std::vector<int> tokens;
    std::vector<float> state;   // 30 GDN (conv+ssm) + PLE_HIST = MTP_SNAP_FLOATS floats (63.09375 MiB)
    std::vector<float> r_last;  // trunk residual after token P-1 = 8192 floats (32 KiB, for blk.40)
    bool b40_valid = false;
    uint64_t last_used = 0;
};

static void serve_state_save_host(std::vector<float> &dst) {
    dst.resize(MTP_SNAP_FLOATS);
    if (G_MTP == 1 && MTP_SNAP != nullptr) {
        mtp_snap_save(0);
        CK(hipMemcpy(dst.data(), MTP_SNAP, MTP_SNAP_FLOATS * sizeof(float), hipMemcpyDeviceToHost));
    } else {
        size_t off = 0;
        for (int il = 0; il < 40; il++) {
            if (!is_recr(il)) continue;
            CK(hipMemcpy(dst.data() + off, ST[il].conv, 3 * 8192 * sizeof(float), hipMemcpyDeviceToHost));
            off += 3 * 8192;
            CK(hipMemcpy(dst.data() + off, ST[il].ssm, 32 * 16384 * sizeof(float), hipMemcpyDeviceToHost));
            off += 32 * 16384;
        }
        CK(hipMemcpy(dst.data() + off, PLE_HIST, 9 * 8192 * sizeof(float), hipMemcpyDeviceToHost));
    }
}

static void serve_state_restore_host(const std::vector<float> &src) {
    if (G_MTP == 1 && MTP_SNAP != nullptr) {
        CK(hipMemcpy(MTP_SNAP, src.data(), MTP_SNAP_FLOATS * sizeof(float), hipMemcpyHostToDevice));
        mtp_snap_restore(0);
    } else {
        size_t off = 0;
        for (int il = 0; il < 40; il++) {
            if (!is_recr(il)) continue;
            CK(hipMemcpy(ST[il].conv, src.data() + off, 3 * 8192 * sizeof(float), hipMemcpyHostToDevice));
            off += 3 * 8192;
            CK(hipMemcpy(ST[il].ssm, src.data() + off, 32 * 16384 * sizeof(float), hipMemcpyHostToDevice));
            off += 32 * 16384;
        }
        CK(hipMemcpy(PLE_HIST, src.data() + off, 9 * 8192 * sizeof(float), hipMemcpyHostToDevice));
    }
}

static double prefix_cache_save(std::vector<PrefixCkpt> &ring, int max_slots, uint64_t &lru_tick,
                                const std::vector<int> &toks, int len, const float *R_gpu,
                                bool b40_valid, bool log_on) {
    if (max_slots <= 0 || len <= 0 || len > (int)toks.size()) return 0.0;
    for (auto &slot : ring) {
        if ((int)slot.tokens.size() == len &&
            std::memcmp(slot.tokens.data(), toks.data(), (size_t)len * sizeof(int)) == 0) {
            slot.last_used = ++lru_tick;
            if (b40_valid && !slot.b40_valid) slot.b40_valid = true;
            return 0.0;
        }
    }
    double t0 = now_s();
    PrefixCkpt *slot = nullptr;
    if ((int)ring.size() < max_slots) {
        ring.emplace_back();
        slot = &ring.back();
    } else {
        size_t best_i = 0;
        for (size_t i = 1; i < ring.size(); i++) {
            if (ring[i].last_used < ring[best_i].last_used) best_i = i;
        }
        slot = &ring[best_i];
    }
    slot->tokens.assign(toks.begin(), toks.begin() + len);
    serve_state_save_host(slot->state);
    slot->r_last.resize(8192);
    CK(hipMemcpy(slot->r_last.data(), R_gpu, 8192 * sizeof(float), hipMemcpyDeviceToHost));
    slot->b40_valid = b40_valid;
    slot->last_used = ++lru_tick;
    double ms = (now_s() - t0) * 1e3;
    if (log_on) {
        fprintf(stderr, "[prefix_cache] save len=%d b40=%d slots=%zu/%d save_ms=%.2f\n",
                len, b40_valid ? 1 : 0, ring.size(), max_slots, ms);
    }
    return ms;
}

static int mode_serve() {
    FILE *out = SERVE_OUT ? SERVE_OUT : stdout;
    const int pchunk = std::max(1, BATCH);
    float *R_serve = dal<float>((size_t)(pchunk + 1) * 8192);
    std::vector<float> lg(248320);
    load_globals();
    if (G_MTP == 1) {
        mtp_graph_prepare(mtp_ndraft() + 1, MTP_R_VER, true);
    }
    CK(hipDeviceSynchronize());

    const bool prefix_cache_on = getenv("PREFIX_CACHE") ? (atoi(getenv("PREFIX_CACHE")) != 0) : true;
    const int prefix_cache_slots = getenv("PREFIX_CACHE_SLOTS") ? std::max(0, atoi(getenv("PREFIX_CACHE_SLOTS"))) : 16;
    const bool prefix_cache_log = getenv("PREFIX_CACHE_LOG") && atoi(getenv("PREFIX_CACHE_LOG")) != 0;
    std::vector<PrefixCkpt> pcache_ring;
    std::vector<int> kv_tokens;
    int b40_kv_len = 0;
    uint64_t pcache_lru = 0;

    const bool mtp_sampled_on = getenv("MTP_SAMPLED") ? (atoi(getenv("MTP_SAMPLED")) != 0) : true;
    std::vector<float> lg3;
    fprintf(out, "INFO engine=q35e_s184 max_context=%d mtp=%d\n", NCTX, G_MTP == 1 ? 1 : 0);
    fprintf(out, "READY %d stop\n", NCTX);
    fflush(out);

    ServeStdin sin;
    std::string line;
    while (!sin.quit_pending && sin.read_line(line)) {
        if (line.empty() || line == "STOP") continue;
        if (line == "QUIT") break;

        if (line.rfind("GEN ", 0) != 0) {
            fprintf(out, "ERR unsupported command\n");
            fflush(out);
            continue;
        }

        std::istringstream iss(line);
        std::string cmd, tok_word;
        int max_new = 0;
        iss >> cmd >> max_new;
        if (max_new < 0) max_new = 0;

        ServeSampling sp;
        std::string ids_str;
        while (iss >> tok_word) {
            size_t eq = tok_word.find('=');
            if (eq != std::string::npos) {
                std::string k = tok_word.substr(0, eq);
                std::string v = tok_word.substr(eq + 1);
                if (k == "temperature") sp.temperature = std::stof(v);
                else if (k == "top_p") sp.top_p = std::stof(v);
                else if (k == "top_k") sp.top_k = std::stoi(v);
                else if (k == "min_p") sp.min_p = std::stof(v);
                else if (k == "penalty_repeat" || k == "repeat_penalty") sp.penalty_repeat = std::stof(v);
                else if (k == "penalty_freq") sp.penalty_freq = std::stof(v);
                else if (k == "penalty_present") sp.penalty_present = std::stof(v);
                else if (k == "penalty_last_n") sp.penalty_last_n = std::stoi(v);
                else if (k == "seed") sp.seed = std::stoull(v);
                else if (k == "ignore_eos") sp.ignore_eos = (std::stoi(v) != 0);
                else if (k == "prefill") sp.prefill_only = (std::stoi(v) != 0);
            } else {
                ids_str = tok_word;
            }
        }

        std::vector<int> toks;
        if (!ids_str.empty()) {
            size_t pos = 0;
            while (pos < ids_str.size()) {
                size_t comma = ids_str.find(',', pos);
                std::string part = (comma == std::string::npos) ? ids_str.substr(pos) : ids_str.substr(pos, comma - pos);
                if (!part.empty()) toks.push_back(std::stoi(part));
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        }

        const int P = (int)toks.size();
        if (P <= 0) {
            fprintf(out, "ERR empty prompt\n");
            fflush(out);
            continue;
        }
        if (P >= NCTX) {
            fprintf(out, "ERR prompt length %d exceeds max_context %d\n", P, NCTX);
            fflush(out);
            continue;
        }
        if (P + max_new > NCTX) {
            max_new = NCTX - P;
        }

        const bool is_greedy = sp.is_pure_greedy();
        const bool use_mtp = (G_MTP == 1) && (is_greedy || mtp_sampled_on) && !sp.prefill_only && max_new > 0;
        uint64_t seed = sp.seed;
        if (seed == 0) {
            std::random_device rd;
            seed = ((uint64_t)rd() << 32) ^ (uint64_t)rd() ^ (uint64_t)(now_s() * 1e6);
        }
        std::mt19937_64 rng(seed);

        // 0. Prefix cache lookup (0 B extra VRAM; host-RAM GDN/PLE checkpoints + live GPU KV)
        double t_pf0 = now_s();
        int reused = 0;
        PrefixCkpt *best_ckpt = nullptr;
        if (prefix_cache_on && prefix_cache_slots > 0 && !pcache_ring.empty() && !kv_tokens.empty()) {
            int lcp = 0;
            int lim = std::min((int)kv_tokens.size(), P - 1);
            while (lcp < lim && kv_tokens[lcp] == toks[lcp]) lcp++;
            int l_max = use_mtp ? std::min(lcp, b40_kv_len) : lcp;
            for (auto &slot : pcache_ring) {
                int slen = (int)slot.tokens.size();
                if (slen <= 0 || slen > l_max || slen <= reused) continue;
                if (use_mtp && !slot.b40_valid) continue;
                if (std::memcmp(slot.tokens.data(), toks.data(), (size_t)slen * sizeof(int)) == 0) {
                    reused = slen;
                    best_ckpt = &slot;
                }
            }
        }
        if (best_ckpt != nullptr && reused > 0) {
            double t_res0 = now_s();
            best_ckpt->last_used = ++pcache_lru;
            serve_state_restore_host(best_ckpt->state);
            CK(hipMemcpy(R_serve, best_ckpt->r_last.data(), 8192 * sizeof(float), hipMemcpyHostToDevice));
            CK(hipDeviceSynchronize());
            double res_ms = (now_s() - t_res0) * 1e3;
            kv_tokens.resize((size_t)reused);
            b40_kv_len = std::min(b40_kv_len, reused);
            if (prefix_cache_log) {
                fprintf(stderr, "[prefix_cache] hit reused=%d/%d (new=%d) restore_ms=%.2f\n",
                        reused, P, P - reused, res_ms);
            }
            fprintf(out, "RESUME %d\n", reused);
            fflush(out);
        } else {
            reused = 0;
            reset_all();
            kv_tokens.clear();
            b40_kv_len = 0;
            if (prefix_cache_log && prefix_cache_on) {
                fprintf(stderr, "[prefix_cache] miss reused=0/%d\n", P);
            }
        }

        // Detect trailing <think> (248068) in the last 8 prompt tokens so we also checkpoint right before it
        // (catches exact prefix boundary when next turn strips <think>...</think> from assistant history).
        // Keep both sides of the split >= 5 tokens so prefill never drops into n<=4 MTP-verify kernels
        // (sn3 / 48-way k_att_fa_dec_sk), preserving 100% bit-exactness vs uncached prefill.
        int think_ckpt_pos = -1;
        if (prefix_cache_on && prefix_cache_slots > 0 && (P - reused) >= 10) {
            for (int i = std::max(reused + 5, P - 8); i < P; i++) {
                if (toks[i] == 248068) {
                    int pos = std::min(i, P - 5);
                    int rem = (pos - reused) % pchunk;
                    if (rem > 0 && rem < 5) pos -= rem;
                    if (pos >= reused + 5 && P - pos >= 5) think_ckpt_pos = pos;
                    break;
                }
            }
        }

        // 1. Chunked prefill of suffix [reused..P-1] with PP progress lines + STOP checks
        bool stopped = false;
        for (int c = reused; c < P; ) {
            int m = std::min(pchunk, P - c);
            if (think_ckpt_pos > c && c + m > think_ckpt_pos) {
                m = think_ckpt_pos - c;
            }
            run_span(toks, c, c + m, R_serve + 8192);
            if (use_mtp) {
                serve_mtp_catchup_chunk(toks, c, m, R_serve);
            }
            CK(hipMemcpyAsync(R_serve, R_serve + (size_t)m * 8192, 8192 * 4, hipMemcpyDeviceToDevice));
            CK(hipDeviceSynchronize());
            c += m;
            kv_tokens.insert(kv_tokens.end(), toks.begin() + (c - m), toks.begin() + c);
            if (use_mtp) b40_kv_len = c;
            if (c == think_ckpt_pos) {
                prefix_cache_save(pcache_ring, prefix_cache_slots, pcache_lru, toks, c, R_serve, use_mtp, prefix_cache_log);
            }
            double dt_pf = now_s() - t_pf0;
            int newly_done = c - reused;
            double rate = dt_pf > 0.0 ? (double)newly_done / dt_pf : 0.0;
            fprintf(out, "PP %d %d %.2f %.2f\n", c, P, dt_pf * 1e3, rate);
            fflush(out);
            if (sin.check_stop()) {
                stopped = true;
                break;
            }
        }
        double prompt_ms = (now_s() - t_pf0) * 1e3;

        if (stopped) {
            fprintf(out, "DONE 0 %d %.2f 0.00 stop 0 0 %d\n", P, prompt_ms, reused);
            fflush(out);
            continue;
        }

        // Save end-of-prefill checkpoint
        if (prefix_cache_on && prefix_cache_slots > 0) {
            prefix_cache_save(pcache_ring, prefix_cache_slots, pcache_lru, toks, P, R_serve, use_mtp, prefix_cache_log);
        }

        if (sp.prefill_only || max_new == 0) {
            fprintf(out, "DONE 0 %d %.2f 0.00 length 0 0 %d\n", P, prompt_ms, reused);
            fflush(out);
            continue;
        }

        // 2. First generated token from final prompt residual (now at R_serve[0])
        double t_dec0 = now_s();
        head(R_serve, O_logits);
        CK(hipMemcpy(lg.data(), O_logits, lg.size() * 4, hipMemcpyDeviceToHost));
        bool nonfinite = false;
        for (int i = 0; i < 64; i++) {
            if (!std::isfinite(lg[i])) { nonfinite = true; break; }
        }
        if (nonfinite) {
            fprintf(out, "DONE 0 %d %.2f %.2f nonfinite 0 0 %d\n", P, prompt_ms, (now_s() - t_dec0) * 1e3, reused);
            fflush(out);
            continue;
        }

        int cur_tok = serve_sample_token(lg.data(), 248320, toks, sp, rng);
        int emitted = 1;
        const char *finish = "length";
        int n_draft_tot = 0, n_draft_acc = 0;

        fprintf(out, "T %d\n", cur_tok);
        fflush(out);

        if (!sp.ignore_eos && is_qwen4_eos(cur_tok)) {
            finish = "eos";
        } else if (emitted < max_new) {
            int cur_pos = P;
            if (use_mtp) {
                CK(hipMemcpyAsync(MTP_H_PEND, R_serve, 8192 * 4, hipMemcpyDeviceToDevice));
                const int ND = mtp_ndraft();
                const int NV = ND + 1;
                const bool use_gext = mtp_graph_on(NV) && MTP_G_READY && MTP_G_EXT;
                if (use_gext) {
                    CK(hipEventRecord(MTP_GEV0, 0));
                    CK(hipStreamWaitEvent(MTP_GSTR, MTP_GEV0, 0));
                }

                while (emitted < max_new) {
                    if (sin.check_stop()) {
                        finish = "stop";
                        break;
                    }
                    const int rem = max_new - emitted;
                    if (rem == 1 || cur_pos + NV > NCTX) {
                        if (use_gext) CK(hipStreamSynchronize(MTP_GSTR));
                        toks.push_back(cur_tok);
                        run_span(toks, cur_pos, cur_pos + 1, MTP_R_VER);
                        head(MTP_R_VER, O_logits);
                        CK(hipMemcpy(lg.data(), O_logits, lg.size() * 4, hipMemcpyDeviceToHost));
                        int next_tok = serve_sample_token(lg.data(), 248320, toks, sp, rng);
                        fprintf(out, "T %d\n", next_tok);
                        fflush(out);
                        emitted++;
                        cur_pos++;
                        cur_tok = next_tok;
                        if (!sp.ignore_eos && is_qwen4_eos(next_tok)) {
                            finish = "eos";
                            break;
                        }
                        continue;
                    }

                    // 3a. Draft ND tokens
                    int d[3] = {0, 0, 0};
                    if (use_gext) {
                        int tok_in = cur_tok;
                        G_STR = MTP_GSTR;
                        for (int k = 0; k < ND; k++) {
                            mtp_te_h2d_one(tok_in, MTP_GSTR);
                            CK(hipGraphLaunch(MTP_G_D_PRE[k], MTP_GSTR));
                            layer_span_attn_mid(40, cur_pos + k, 1);
                            CK(hipGraphLaunch(MTP_G_D_POST[k & 1], MTP_GSTR));
                            CK(hipMemcpyAsync(&d[k], MTP_TOP5_ID, sizeof(int), hipMemcpyDeviceToHost, MTP_GSTR));
                            CK(hipStreamSynchronize(MTP_GSTR));
                            tok_in = d[k];
                        }
                        G_STR = 0;
                    } else {
                        const float *h_in = MTP_H_PEND;
                        int tok_in = cur_tok;
                        for (int k = 0; k < ND; k++) {
                            float *h_out = (k & 1) ? MTP_H2 : MTP_H1;
                            mtp_step(tok_in, h_in, cur_pos + k, h_out, nullptr);
                            d[k] = mtp_draft_head_argmax(h_out);
                            tok_in = d[k];
                            h_in = h_out;
                        }
                    }

                    // 3b + 3c. Verify [cur_tok, d[0..ND-1]]
                    int vtok[4] = { cur_tok, d[0], d[1], d[2] };
                    for (int k = 0; k < NV; k++) toks.push_back(vtok[k]);
                    int n_acc = 0;
                    int out_tok[4] = {0, 0, 0, 0};
                    int out_id[4][5]; float out_v[4][5];

                    if (is_greedy) {
                        if (use_gext) {
                            G_MTP_VSNAP = 1;
                            mtp_verify_run_gstr(toks, cur_pos, NV, MTP_R_VER);
                            G_MTP_VSNAP = 0;
                            CK(hipMemcpyAsync(&out_id[0][0], MTP_TOP5_ID, NV * 5 * sizeof(int), hipMemcpyDeviceToHost, MTP_GSTR));
                            CK(hipMemcpyAsync(&out_v[0][0], MTP_TOP5_V, NV * 5 * sizeof(float), hipMemcpyDeviceToHost, MTP_GSTR));
                            CK(hipStreamSynchronize(MTP_GSTR));
                            out_tok[0] = out_id[0][0];
                            for (int k = 0; k < ND; k++) {
                                if (out_tok[k] == d[k]) {
                                    n_acc = k + 1;
                                    out_tok[k + 1] = out_id[k + 1][0];
                                } else break;
                            }
                        } else {
                            G_MTP_VSNAP = 1;
                            mtp_verify_run(toks, cur_pos, NV, MTP_R_VER);
                            G_MTP_VSNAP = 0;
                            if (sn3_on(NV) && getW("output.weight").t->type == 14) {
                                head_sn(MTP_R_VER, NV, out_id, out_v);
                                out_tok[0] = out_id[0][0];
                                for (int k = 0; k < ND; k++) {
                                    if (out_tok[k] == d[k]) {
                                        n_acc = k + 1;
                                        out_tok[k + 1] = out_id[k + 1][0];
                                    } else break;
                                }
                            } else {
                                for (int k = 0; k <= ND; k++) {
                                    head(MTP_R_VER + (size_t)k * 8192, O_logits);
                                    CK(hipMemcpy(lg.data(), O_logits, lg.size() * 4, hipMemcpyDeviceToHost));
                                    mtp_top5(lg.data(), 248320, out_id[k], out_v[k]);
                                    out_tok[k] = out_id[k][0];
                                    if (k < ND && out_tok[k] == d[k]) n_acc = k + 1;
                                    else break;
                                }
                            }
                        }
                    } else {
                        // Session 184: Exact sampled target verification (greedy draft + exact target-sample match)
                        if (lg3.size() < (size_t)NV * 248320) lg3.resize((size_t)NV * 248320);
                        if (use_gext && MTP_GEXEC_11_LOGITS != nullptr) {
                            G_MTP_VSNAP = 1;
                            mtp_verify_run_gstr_sampled(toks, cur_pos, NV, MTP_R_VER);
                            G_MTP_VSNAP = 0;
                            CK(hipMemcpyAsync(lg3.data(), MTP_LOGITS3, (size_t)NV * 248320 * sizeof(float), hipMemcpyDeviceToHost, MTP_GSTR));
                            CK(hipStreamSynchronize(MTP_GSTR));
                        } else {
                            G_MTP_VSNAP = 1;
                            mtp_verify_run(toks, cur_pos, NV, MTP_R_VER);
                            G_MTP_VSNAP = 0;
                            if (sn3_on(NV) && getW("output.weight").t->type == 14) {
                                head_sn_logits(MTP_R_VER, NV, lg3.data());
                            } else {
                                for (int k = 0; k <= ND; k++) {
                                    head(MTP_R_VER + (size_t)k * 8192, O_logits);
                                    CK(hipMemcpy(lg3.data() + (size_t)k * 248320, O_logits, 248320 * sizeof(float), hipMemcpyDeviceToHost));
                                }
                            }
                        }
                        for (int k = 0; k <= ND; k++) {
                            out_tok[k] = serve_sample_token_n(lg3.data() + (size_t)k * 248320, 248320, toks, cur_pos + k + 1, sp, rng);
                            if (k < ND && out_tok[k] == d[k] && (sp.ignore_eos || !is_qwen4_eos(out_tok[k]))) {
                                n_acc = k + 1;
                            } else {
                                break;
                            }
                        }
                    }

                    const int n_emit = std::min(n_acc + 1, max_new - emitted);
                    bool hit_eos = false;
                    int n_keep = n_emit - 1;
                    for (int k = 0; k < n_emit; k++) {
                        if (!sp.ignore_eos && is_qwen4_eos(out_tok[k])) {
                            n_keep = k;
                            hit_eos = true;
                            finish = "eos";
                            break;
                        }
                    }

                    // 3d + 3e. Rollback + sync blk.40 to exact n_keep (clean prefix even on mid-round EOS)
                    if (use_gext) {
                        G_STR = MTP_GSTR;
                        if (n_keep < ND) mtp_snap_restore(n_keep);
                        toks.resize((size_t)(cur_pos + n_keep + 1));
                        CK(hipMemcpyAsync(MTP_H_PEND, MTP_R_VER + (size_t)n_keep * 8192, 8192 * 4, hipMemcpyDeviceToDevice, MTP_GSTR));
                        if (n_keep >= 1) {
                            if (n_keep == 1) mtp_te_h2d_one(vtok[1], MTP_GSTR);
                            else mtp_te_h2d_batch(vtok + 1, n_keep, MTP_GSTR);
                            CK(hipGraphLaunch(MTP_G_SYNC_PRE[n_keep - 1], MTP_GSTR));
                            if (b40skv_on()) layer_span_kv_only(40, n_keep == 1 ? MTP_RES : MTP_CHUNK_R, cur_pos + 1, n_keep);
                            else {
                                layer_span_attn_mid(40, cur_pos + 1, n_keep);
                                CK(hipGraphLaunch(MTP_G_SYNC_POST[n_keep - 1], MTP_GSTR));
                            }
                        }
                        G_STR = 0;
                    } else {
                        if (n_keep < ND) mtp_snap_restore(n_keep);
                        toks.resize((size_t)(cur_pos + n_keep + 1));
                        CK(hipMemcpyAsync(MTP_H_PEND, MTP_R_VER + (size_t)n_keep * 8192, 8192 * 4, hipMemcpyDeviceToDevice));
                        if (n_keep >= 2 && q5kf_on() && BATCH > 1) {
                            mtp_eh_batch(vtok + 1, MTP_R_VER, 0, n_keep, MTP_CHUNK_R);
                            if (b40skv_on()) layer_span_kv_only(40, MTP_CHUNK_R, cur_pos + 1, n_keep);
                            else layer_span(40, MTP_CHUNK_R, cur_pos + 1, n_keep, nullptr);
                        } else if (n_keep == 1) {
                            if (b40skv_on()) { mtp_eh_one(vtok[1], MTP_R_VER, MTP_RES); layer_span_kv_only(40, MTP_RES, cur_pos + 1, 1); }
                            else mtp_step(vtok[1], MTP_R_VER, cur_pos + 1, nullptr, nullptr);
                        }
                    }

                    n_draft_tot += ND;
                    n_draft_acc += n_acc;

                    for (int k = 0; k <= n_keep; k++) {
                        fprintf(out, "T %d\n", out_tok[k]);
                        emitted++;
                    }
                    fflush(out);
                    cur_pos += n_keep + 1;
                    if (hit_eos) break;
                    cur_tok = out_tok[n_keep];
                }

                if (use_gext) CK(hipStreamSynchronize(MTP_GSTR));
            } else {
                // Non-MTP or sampled single-token decode
                while (emitted < max_new) {
                    if (sin.check_stop()) {
                        finish = "stop";
                        break;
                    }
                    toks.push_back(cur_tok);
                    run_span(toks, cur_pos, cur_pos + 1, R_serve);
                    head(R_serve, O_logits);
                    CK(hipMemcpy(lg.data(), O_logits, lg.size() * 4, hipMemcpyDeviceToHost));
                    int next_tok = serve_sample_token(lg.data(), 248320, toks, sp, rng);
                    fprintf(out, "T %d\n", next_tok);
                    fflush(out);
                    emitted++;
                    cur_pos++;
                    cur_tok = next_tok;
                    if (!sp.ignore_eos && is_qwen4_eos(next_tok)) {
                        finish = "eos";
                        break;
                    }
                }
            }
        }

        double decode_ms = (now_s() - t_dec0) * 1e3;

        // Sync live KV tracker and save end-of-generation checkpoint (for exact multi-turn continuation)
        const int L_end = (int)toks.size();
        if (L_end > (int)kv_tokens.size()) {
            kv_tokens.insert(kv_tokens.end(), toks.begin() + kv_tokens.size(), toks.end());
            if (use_mtp) b40_kv_len = L_end;
        }
        if (prefix_cache_on && prefix_cache_slots > 0 && L_end > P) {
            const float *r_end_gpu = use_mtp ? MTP_H_PEND : R_serve;
            prefix_cache_save(pcache_ring, prefix_cache_slots, pcache_lru, toks, L_end, r_end_gpu, use_mtp, prefix_cache_log);
        }

        fprintf(out, "DONE %d %d %.2f %.2f %s %d %d %d\n",
                emitted, P, prompt_ms, decode_ms, finish, n_draft_acc, n_draft_tot, reused);
        fflush(out);
    }
    return 0;
}
