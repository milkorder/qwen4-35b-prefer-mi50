# Qwen4-35B Prefer MI50

**A from-scratch C++/HIP engine for one cheap 2018 AMD card (MI50 32 GB) that beat llama.cpp by nearly 3 minutes on a real coding job.**

No llama.cpp fork. No accuracy hacks. Built in 4 days for **Qwen4-35B-A3B (`UD-Q4_K_XL`)** on a single **`gfx906` MI50 at 180 W**.

## The headlines (all verified, Dec 18, 2026)

- **1.42× faster on a real multi-turn OpenCode Rust job:** Finished in **424 s** vs llama.cpp's **601 s** (`-177 s`, `-29.5%` wall time). Both passed **77/77** `cargo test` checks in one pass. **0** tool-call errors across 40 calls.
- **76.3 tok/s decode at 82,446 tokens of context:** Averaged **77.5 tok/s** over the whole 36-turn job (vs llama.cpp's 71.6 tok/s) and barely slowed down past 82k tokens.
- **1,263 tok/s prefill on a 180 W Vega 20 card:** Beats llama.cpp (`build-906`, HIP + MTP `n=2`) by **+21.7%** at 512 tokens (`1,263` vs `1,038`) and **+11.0%** at 4k (`1,180` vs `1,063`). Cold 4k decode hits **102.6 tok/s** vs `96.2`.
- **Zero-VRAM prefix cache that reused 97.3% of prompt tokens:** 35/35 follow-up turns hit CPU-RAM checkpoints (`~5.8 ms` average restore, `0 B` GPU VRAM).
- **MTP speculative decoding that stays on during sampling:** At `temp=1.0, top_p=0.95, top_k=20`, decode jumped from `57.7 → 75.8 tok/s` at 4k and `43.9 → 72.5 tok/s` at 48k.
- **5.53× faster long-context decode past 32k:** Parallel GPU radix top-k (`k_topk_radix`, 23 VGPRs, 0 extra VRAM) took 48k decode from `14.2 → 78.5 tok/s` (64k runs at `846.6` pp / `71.5` dec).
- **Same accuracy as llama.cpp — proved, not guessed:** Within `±1σ` on PPL and KL divergence (prose + Rust, 16,376 tokens), **324/324** bit-exact decode checks, and **77/77** real Rust tests.

## Scoreboard vs llama.cpp (`build-906`, HIP + MTP `n=2`, MI50 180 W)

| Metric | llama.cpp | **Qwen4-35B Prefer MI50** |
|---|---:|---:|
| OpenCode Rust job (wall time, 77/77 tests) | 601 s | **424 s (-29.5%)** |
| OpenCode avg decode / Turn 36 @ 82k ctx | 71.6 tok/s / – | **77.5 / 76.3 tok/s** |
| Cold 512 prefill (greedy, MTP `n=2`) | 1,038 tok/s | **1,263 tok/s (+21.7%)** |
| Cold 4k prefill / decode | 1,063 / 96.2 | **1,180 / 102.6 tok/s** |
| Cold 512 decode (time per round) | 105.6 (24.6 ms) | 102.1 (**23.2 ms**) |
| Max context in 32 GB (MTP on) | 262k (`q8_0` KV) | 237k (`fp16` KV; 286k MTP off) |

## What's under the hood

- Custom `gfx906` Wave64 `sdot4` integer prefill kernels (`Q8_0`, `Q4_K`/`Q5_K`)
- Fused decode MoE gate+up+SwiGLU kernel + HIP graphs
- Persistent 180-block `Q6_K` LM head (60 CUs × 3 blocks) with weight prefetch
- Parallel GPU radix top-k (`k_topk_radix`) + sampled MTP (`MTP_SAMPLED=1`) + 16-slot CPU-RAM KV/GDN prefix cache (`PREFIX_CACHE=1`)

## The honest catches

- **One model, one GPU:** Qwen4-35B-A3B (`qwen4exp` GGUF, Unsloth `UD-Q4_K_XL`) on AMD Radeon Instinct MI50 32 GB (`gfx906`) only. Use `HIP_VISIBLE_DEVICES` on multi-GPU boxes.
- **No standalone HTTP server:** `--serve` speaks Strata's stdin/stdout line protocol (`server.py` wraps it for OpenAI `/v1/chat/completions`, not included). CLI `gen` takes raw token IDs (no built-in tokenizer).
- **237k max context with MTP** (`fp16` KV vs llama.cpp's 262k `q8_0`; 286k with MTP off), and cold 512-token decode is 3.5 tok/s slower because MTP accepted fewer guesses on that short prompt despite 5.6% faster rounds.
- **One run per setup** on the OpenCode head-to-head.

## Build & run (ROCm 7.14, 0 errors / 0 warnings)

```bash
make
RESIDENT=1 MTP=1 ./qwen4-35b-prefer-mi50 --serve \
  /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  --ctx 131072
```

CLI greedy smoke test (raw token IDs):
```bash
RESIDENT=1 MTP=1 TOKENS=prompt.ids NGEN=64 ./qwen4-35b-prefer-mi50 gen \
  /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  /path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
```

The model comes as two shard files, and the engine needs both. `prompt.ids` is a file of token IDs (a line starting with `TOKENS` followed by the IDs, or plain IDs). `NGEN` is how many tokens to generate.

## License & credits

MIT License (see `LICENSE`). The perplexity/KL verification helper in `src/q35e.hip` is adapted from MIT-licensed `llama.cpp`.
