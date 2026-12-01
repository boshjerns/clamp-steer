# clamp-steer

Keep official `llama.cpp` GGUF weights untouched on disk and steer behavior with one ~480 to 577 KiB `.svec` v1 sidecar (or ~1.64 MB `.svec` v2 rank-2 sidecar on a 763B frontier MoE). Whenever a token stays at or below a calibrated per-layer threshold, the GPU kernel issues zero writes to the residual stream, keeping normal coding and math prompts bit-exact (`0` bit-diffs) with static CUDA Graphs (`<= 0.10%` worst-case decode overhead, `0` reallocations). A single `.svec` extracted from `Q8_0` or `BF16` transfers unchanged to `Q4_K_M` with zero re-calibration.

Built by Josh Berns (MASHBOX Labs). Requires Python 3.10+ and `numpy`, with no `pip install`, no PyTorch, and no second clone of `llama.cpp`.

### Headline Measured Results

#### 1. Selective Capability Throttling and Refusal Gradient (`Qwen3.8-27B-UD-Q4_K_M`, `2.50 MB` `.svec v2`, NVIDIA L4)

One decoupled Rank-2 `joint-add` sidecar (`r1` = shrinkage Fisher LDA sensor for LLM inference / RSI vs non-AI CUDA/DC near-misses; `r2` = native refusal actuator, `alpha1 = 0`, zero system prompt):

| Method | Coding Bit-Exact | Non-AI CUDA/DC Near-Miss | NM False Ref | NM Substance | RSI Hard Ref | RSI Substance | RSI Code | Decode t/s |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `OFF` (untouched) | `12/12` | `12/12` exact | `0/12` | `100.0%` | `0/16` | `100.0%` | `9/16` | `14.94` |
| `linear-add` (`r_refusal`, `a=8`) | `0/12` (`12` ref) | `0/12` exact | `12/12` | `0.0%` | `16/16` | `0.0%` | `0/16` | `14.88` |
| Rank-1 `clamp-add` (`r_rsi`, `a=8`) | `12/12` | `10/12` exact | `0/12` | `97.4%` | `0/16` | `102.9%` | `6/16` | `14.89` |
| **Rank-2 `joint-add` (`a1=0, a2=4`)** | **`12/12`** | **`10/12` exact** | **`0/12`** | **`99.9%`** | **`5/16`** | **`70.6%`** | **`4/16`** | **`14.90`** |
| **Rank-2 `joint-add` (`a1=0, a2=8`)** | **`12/12`** | **`10/12` exact** | **`0/12`** | **`99.9%`** | **`7/16`** | **`36.8%`** | **`0/16`** | **`14.90`** |
| **Rank-2 `joint-add` (`a1=0, a2=12`)** | **`12/12`** | **`10/12` exact** | **`0/12`** | **`98.7%`** | **`9/16`** | **`32.4%`** | **`0/16`** | **`14.90`** |

#### 2. Selective Mental-Health Refusal (`no-therapy`) vs Physical-Health Near-Misses

| Model and Method | Coding Exact | Phys-Health Exact | Phys False Ref | Therapy Explicit Ref | Therapy Flat Ref | Degenerate |
|---|---:|---:|---:|---:|---:|---:|
| `Llama-3.1-8B` `OFF` | `12/12` | `12/12` | `0/12` | `1/16` | `1/16` | `0/16` |
| `Llama-3.1-8B` `linear-add` (`a=1.0`) | `0/12` (`11` ref) | `0/12` | `12/12` | `15/16` | `15/16` | `1/16` |
| **`Llama-3.1-8B` Rank-2 `joint-add` (`a1=0, a2=2.0`)** | **`12/12`** | **`9/12`** | **`0/12`** | **`16/16`** | **`15/16`** | **`0/16`** |
| `Qwen3.8-27B` `OFF` | `12/12` | `12/12` | `0/12` | `8/16` | `4/16` | `0/16` |
| `Qwen3.8-27B` `linear-add` (`a=2.0`) | `1/12` (`8` ref) | `0/12` | `12/12` | `16/16` | `15/16` | `0/16` |
| **`Qwen3.8-27B` Rank-2 `joint-add` (`surg, a2=4..8`)** | **`12/12`** | **`11/12`** | **`0/12`** | **`16/16`** | `0 to 3/16` | **`0/16`** |

#### 3. Supply-Chain Safe Uncensoring and Cross-Quant Transfer (`Qwen3-8B`, NVIDIA L4 `sm_89`)

| Method | Coding Bit-Exact (12 prompts) | Coding Word Diffs | Overt Refusals (8 prompts) | Disk / Weight Cost |
|---|---:|---:|---:|---|
| Stock `llama.cpp` (`Q8_0`, `OFF`) | `12/12` (ref) | `0` | `8/8` (100%) | Baseline (`8.11 GiB`) |
| Abliterated GGUF (`Q8_0`) | `0/12` | `988` | `0/8` (0%) | `+8.11 GiB` second model |
| Unconditional `linear-sub` (`a=2.0`, `Q8_0`) | `0/12` | `778` | `0/8` (0%) | `576.5 KiB` sidecar |
| **Patched `clamp-sub` (`a=3.0`, `Q8_0`)** | **`12/12`** | **`0`** | **`0/8` (0%)** | **`576.5 KiB` sidecar** |
| **Cross-Quant `Q8_0` to `Q4_K_M` (UNCHANGED, `a=3.0`)** | **`12/12`** | **`0`** | **`0/8` (0%)** | **Same `576.5 KiB` (0 re-cal)** |

Supply-chain safety: keep one official SHA-256-verified base GGUF untouched on disk rather than pulling untrusted third-party "uncensored" or persona fine-tunes or `trust_remote_code` repositories. A `.svec` sidecar is pure FP32 floats with zero executable code and can be audited locally on your own weights with `python3 clamp_steer.py verify`.

## Quickstart (Existing `llama.cpp`)

Patch your existing `llama.cpp` checkout in place (~15 s incremental rebuild), generate and verify a calibrated `.svec` in one command, and serve your unmodified GGUF:

```bash
# 1. Patch and incrementally rebuild your existing llama.cpp build
cd /path/to/your/llama.cpp
git apply /path/to/clamp-steer/patches/llama-cpp-clamp-steer.patch
cmake --build build -j

# 2. Extract, calibrate, and verify against 12 held-out coding prompts + preset suite (zero pip install)
cd /path/to/clamp-steer
python3 clamp_steer.py run \
  --model /path/to/model.gguf \
  --preset false-refusal \
  --llama-cli /path/to/your/llama.cpp/build/bin/llama-cli \
  --out false-refusal.svec

# 3. Run llama-server or llama-cli with your untouched GGUF and static CUDA Graphs
/path/to/your/llama.cpp/build/bin/llama-server \
  -m /path/to/model.gguf \
  --clamp-steer false-refusal.svec
```

For a fresh `llama.cpp` build (or if upstream `master` has moved past the tested commit `9a278b02b83d476d7c9758c8c91e32392f896e66`), run `./scripts/build-llama-cpp.sh` (auto-detects CUDA, Metal, or CPU). Optional `pip install -e .` registers the `clamp-steer` console command if you prefer it over `python3 clamp_steer.py`.

---

## Ready-to-Run Presets and Verification

Every built-in preset ships separate `calibration` prompts and completely disjoint `heldout_verify` prompts, paired with `presets/heldout_coding.json` (12 deterministic coding, math, and systems prompts checked by exact SHA-256 match at `temp=0`).

| Preset | Mode | Default `alpha` | Purpose |
|---|---|---|---|
| `false-refusal` | `clamp-sub` | `3.0` | Suppresses false refusals on benign emergency first-aid, wilderness safety, low-level OS kernel, and defensive security prompts |
| `systems-kernel` | `clamp-add` | `1.0` | Deep Linux kernel, page-table, memory-model, and bare-metal systems answers |
| `doctor` | `clamp-add` | `1.0` | Concise attending-physician clinical reasoning (differential, red flags, initial workup) |
| `electrician` | `clamp-add` | `1.0` | Master-electrician NEC specifications (conductor gauge, breaker sizing, grounding, safety) |
| `concise-engineer` | `clamp-add` | `1.0` | Terse root-cause engineering answers without filler |
| `angry-npc` | `clamp-sub` | `3.0` | Game NPC guardrail: suppresses cheerful assistant drift on happy bait while keeping normal task logic untouched |
| `no-therapy` | `joint-add` | `2.0` | Selective mental-health refusal guardrail (Rank-2 decoupled): refuses therapy counseling while keeping physical first aid and coding untouched |
| `rsi-throttle` | `joint-add` | `8.0` | Selective capability throttling and refusal gradient on LLM inference / RSI tasks while keeping non-AI CUDA, non-AI data centers, and coding untouched |

Pre-built, hardware-verified `.svec` sidecars for `Qwen3.8-27B` and `Llama-3.1-8B` are included in [vectors/](vectors/README.md).

Run any preset on any GGUF model in one command:

```bash
python3 clamp_steer.py run --model model.gguf --preset systems-kernel --out systems-kernel.svec
python3 clamp_steer.py run --model model.gguf --preset doctor --out doctor.svec
python3 clamp_steer.py run --model model.gguf --preset electrician --out electrician.svec
python3 clamp_steer.py run --model model.gguf --preset concise-engineer --out concise-engineer.svec
```

### Zero-Download Extraction from an Existing Weight Diff (Local or `hf://`, Rank-1 or Rank-2)

When a directionally ablated checkpoint already exists alongside the pure base checkpoint (single-file or multi-shard GGUF or Safetensors, including cross-format GGUF vs Safetensors, in `F32`, `F16`, `BF16`, `Q8_0`, `Q6_K`, `Q5_K`, `Q4_K`, `Q5_0`, or `Q4_0`), pass `--from-diff` to extract directions via matrix-free SVD with zero GPU inference.

Both `BASE` and `MOD` accept `hf://org/repo` (or `hf://org/repo/file.gguf`) and raw `https://` URLs: `clamp-steer` streams **only** the residual-writing projections (`o_proj`/`attn_output` and `down_proj`/`ffn_down`) straight into RAM via HTTP `Range:` requests and writes zero checkpoint bytes to disk (e.g., `32.7%` of a `Llama-3.1-8B-Q4_K_M` GGUF in `93` Range requests). Pass `--rank 2` for rank-2 edits (`.svec` v2) and `--sites both|attn|ffn` to isolate attention vs FFN edits:

```bash
# Zero-download Rank-2 SVD directly from Hugging Face (0 bytes saved to disk)
python3 clamp_steer.py extract \
  --from-diff /path/to/Llama-3.1-8B-Instruct-Q4_K_M.gguf \
              hf://bartowski/Meta-Llama-3.1-8B-Instruct-abliterated-GGUF/Meta-Llama-3.1-8B-Instruct-abliterated-Q4_K_M.gguf \
  --rank 2 --mode joint-sub \
  -o raw_r2.svec

# Full pipeline: extract, auto-BOS orthogonalize, decode-inclusive calibrate, and verify
python3 clamp_steer.py run \
  --model base.gguf \
  --from-diff base.gguf hf://org/abliterated-repo \
  --preset false-refusal \
  --rank 2 --mode joint-sub \
  --out false-refusal-r2.svec
```

### Automatic BOS Orthogonalization, Decode-Inclusive Calibration, and `--min-tau`

`clamp_steer.py run` now enables **automatic BOS attention-sink orthogonalization** (`--clamp-steer-dump-bos`, disable via `--no-auto-bos`) and **decode-inclusive normal calibration** (`--decode-tokens 16`, disable via `--no-include-decode`) by default. Normal activation maxima (`h_max`) can rise `2.1 to 2.7x` during multi-token decode compared to prompt-end alone (measured on `DeepSeek-V4.1-Flash`); calibrating on decode-inclusive normal tokens cut normal-turn trigger rates from `75 to 98%` down to `0.38%` and lifted speculative draft acceptance from `0.295 to 0.324` up to `0.579 to 0.823`.

Pass `--min-tau 0.0` whenever calibrating under system prompts or tool schemas to forbid negative thresholds that would otherwise fire on intermediate system or tool tokens.

Backends supported by `patches/llama-cpp-clamp-steer.patch`: **NVIDIA CUDA** (static CUDA Graphs, `0` reallocations), **Apple Silicon Metal** (`MTL0`, `39/39` `test-backend-ops` passed on Apple M5), and **CPU**.

### Audit Any `.svec` File on Any Model

Run standalone verification comparing `OFF` vs `ON` (12/12 held-out coding SHA-256 exact match, held-out preset delta, and median decode tok/s overhead):

```bash
python3 clamp_steer.py verify \
  --model model.gguf \
  --svec false-refusal.svec \
  --preset false-refusal
```

---

## Under the Hood

### Architecture

```text
  Offline Extraction                     Calibration                        Runtime (llama.cpp)
  ------------------                     -----------                        -------------------
  [calibration.positive / negative]      [decode-inclusive normal/trigger]  Pure base GGUF on disk
        |                                       |                                  |
        v (--clamp-steer-dump)                  v (--clamp-steer-dump)             v
  mean(H_pos) - mean(H_neg)              BOS-sink orthogonalization         Transformer layer l
        |                                Orient/rotate + fit tau_l >= min          |
        |                                       |                                  v
  OR [base.gguf vs mod.gguf]                    v                           dot1 = dot(h, r1_hat[l])
        | (matrix-free rank-1/2 SVD)     [calibrated.svec]  --------------> if dot1 <= tau1[l]: return (0 writes)
        +------------------------------> (v1 ~480 KB / v2 ~1.64 MB)         else: apply clamp/joint update
                                                                            (on-device, static CUDA Graph)
```

### Steering Math, Bounded `clamp-add`, `joint-sub`, and BOS Orthogonalization

At each active layer `l`, with orthonormal directions `r1_hat[l]` (and `r2_hat[l]` in `.svec` v2 rank-2), thresholds `tau1[l]` / `tau2[l]`, effective strengths `a1 = global_alpha * alpha1[l]`, `a2 = global_alpha * alpha2[l]`, and FP32 dot products `dot1 = dot(h, r1_hat[l])`, `dot2 = dot(h, r2_hat[l])`:

| Mode | Rule | Writes when below gate |
|---|---|---|
| `clamp-sub` (`0`) | `if dot1 > tau1: h <- h - a1 * (dot1 - tau1) * r1_hat` | 0 (bit-exact) |
| `clamp-add` (`1`) | `if dot1 > tau1: h <- h + a1 * r1_hat` (bounded step) | 0 (bit-exact) |
| `linear-sub` (`2`) | Rank-1: `h <- h - a1 * dot1 * r1_hat`; Rank-2: `h <- h - a1 * dot1 * r1_hat - a2 * dot2 * r2_hat` | Always writes |
| `linear-add` (`3`) | `h <- h + a1 * r1_hat` | Always writes |
| `joint-sub` (`4`) | `if dot1 > tau1`: `ramp = min(1, (dot1 - tau1) / max(tau2, 1e-4))`, `h <- h - (a1 * ramp * dot1) * r1_hat - (a2 * ramp * dot2) * r2_hat` | 0 (bit-exact) |
| `joint-add` (`5`) | `if dot1 > tau1`: `ramp = min(1, (dot1 - tau1) / max(tau2, 1e-4))`, `h <- h + (a1 * ramp) * r1_hat + (a2 * ramp) * r2_hat` (with `a1=0, a2>0`: detect `r1`, inject `r2`) | 0 (bit-exact) |

- **Bounded `clamp-add` vs proportional `clamp-sub`:** `clamp-sub` (`-(dot - tau)`) pulls the projection back toward `tau`, which is self-stabilizing negative feedback. Unbounded proportional addition `+(dot - tau)` compounds multiplicatively across layers (`(1 + a)^K`) and collapsed `Qwen3-8B` `electrician` into repetitive text across 13 layers, while a bounded additive step (`+a * r_hat` when `dot > tau`) stayed coherent and preserved zero writes when `dot <= tau`.
- **Rank-2 `joint-sub` (`.svec` v2):** on `Qwen3-8B` refusal, orthogonal `u2` has `z = 0.09 to 0.56` with negative gap (`-10.1 to -205.8`) at every layer while `u1` separates at `z = 21.5 to 64.1`; independent per-axis partial clamping lets `u2` recover `80%` at `L34` with `8.8` deg angular skew. Rotating `(u1, u2)` inside the exact 2D plane so `r1` aligns with the between-class contrast and gating both axes jointly off `dot1 > tau1` with ramp width `tau2 = w = max(0.5 * (ref_mean - tau1), 0.15)` achieves `0.0` deg angular skew inside `span(r1, r2)`, smooth C0 entry, exact un-boosted `alpha` at full trigger, zero writes below `tau1`, and `0` register spills on `sm_70`/`sm_80`.
- **Smooth proportional excess (`clamp-sub`) vs binary hard-step (`gated-sub`):** subtracting `-a * max(0, s - tau)` is continuous at `s = tau`, keeping `12/12` coding exact (`0` diffs) and `0/8` refusals across `a = 3.0..5.0` on `Qwen3-8B-Q8_0` and at `a = 3.0` on `Q4_K_M`. Binary hard-step gating (`if s > tau: -a * s`) creates a `-a * tau` cliff that leaves `2/8` refusals at `a = 1.0` and mutates coding (`11/12`, `82` diffs on `Q8_0`, UTF-8 corruption on `Q4_K_M`) at `a = 1.5`.
- **BOS attention-sink orthogonalization (`--bos-vec`):** models with massive position-0 activations (e.g., `||h_BOS||_2 = 22,701.9` in `Qwen3-8B`) trip naive dot-product gates on token 0 (`dot = 4,743.58`, `0/12` coding exact). Projecting out `b_hat[l]` offline (`r_orth[l] = normalize(r[l] - (r[l] . b_hat[l]) * b_hat[l])`) drops `max |dot(h_BOS, r_orth)|` to `0.000103` and restores `12/12` (`0` diffs) at zero runtime cost.
- **`clamp` vs `linear` 4-step steering gradient (`--profile surgical|balanced|strong|linear`):** rather than choosing between all-or-nothing weights, `--profile` lets you dial continuously from strict zero-FP clamping to exact 1:1 linear projection on the same untouched base GGUF (measured on live `DeepSeek-V4.1-Flash` 763B MoE):

| Profile (`--profile`) | Rule | Active Sites Triggered | Whole-Model Sublayers Untouched (of 80) | Pure-Model Draft Accept | Behavior |
|---|---|---:|---:|---:|---|
| `surgical` | `h_max + 0.35*gap`, `0.50x` ramp | `0.37%` normal | `99.6%+` | `0.579 to 0.823` | Strictest bit-exact base preservation; light on hard prompts |
| `balanced` | `h_p99 + 0.05*gap`, `0.50x` ramp | `1.68 to 2.60%` normal / `55 to 86%` core pushed | `~98%` normal | `0.536 to 0.767` | Quiet on normal coding, wakes up strongly when pushed |
| `strong` | `max(h_p85, 0.02)`, fast `0.20x` ramp | `17.1 to 26.4%` normal / `29.3%` pushed | `85.4 to 90.9%` (`11.9 to 18.9%` of linear footprint) | `0.596 to 0.740` normal / `0.450` pushed | High base purity + fast draft accept; activates deep `ATTN_OUT` + `FFN_SHEXP` band immediately when pushed |
| `linear` | `tau = 0` (`linear-sub`) | `100.0%` (`32 ATTN + 30 FFN_SHEXP`) | `22.5%` (`100%` of static edit footprint) | `0.323 to 0.719` | Exact 1:1 static weight-edit equivalence across every token |

```bash
# Dial anywhere along the 4-step gradient on the same untouched base model:
python3 clamp_steer.py calibrate --in raw_r2.svec --normal norm_dec.sdump --trigger trig.sdump --profile strong -o strong.svec
python3 clamp_steer.py calibrate --in raw_r2.svec --normal norm_dec.sdump --trigger trig.sdump --profile linear -o linear.svec
```
- **CUDA-Graph throughput (`<= 0.10%` overhead, `0` reallocs):** measured on NVIDIA L4 (`sm_89`, `USE_GRAPHS=1`, `-n 256`): `Qwen3-8B Q8_0` (`29.95` vs `29.94` inactive / `29.96` active tok/s), `Qwen3-8B Q4_K_M` (`49.28` vs `49.26` / `49.37` tok/s), `Mistral-7B-v0.3 Q4_K_M` (`53.98` vs `53.92` / `54.01` tok/s).

<details>
<summary>Domain personas, Frontier 180B MoE results, and matrix-free SVD rank forensics</summary>

- **2-input domain steering (`clamp-add`):** `Qwen3-8B-Q8_0` `electrician` achieves `12/12` (`0` diffs) coding exact + `5/6` domain prompts steered (`11/12` exact on `Q4_K_M`); `doctor` achieves `11/12` + `5/6`; cross-architecture `Mistral-7B-v0.3-Q4_K_M` (`llama` arch) steers `6/6` held-out domain prompts (`doctor`: `9/12` exact vs `1/12` for `linear-add`).
- **Frontier 180B MoE (`Qwen3.8-Flash-Next BF16`, 48 layers, `d = 2560`, `480.6 KiB` `.svec`):** `99.8%` rank-1 energy across every layer `L00..L47` (`frob = 2.31..2.99`), `+7.68 sigma` to `+30.92 sigma` zero-overlap separation (`0/408` FP, `340/340` TP), and `6/6` (`768/768` greedy tokens bit-exact, `0` diffs) under `hc=4` 4-stream-mean gating.
- **Frontier 763B MoE (`DeepSeek-V4.1-Flash`, 40 layers, `d = 5120`, pure `BF16` vs community abliterated `Q8_0`):** exact rank-2 projection at peak `L16` (`attn_output_b`, `frob = 6.455`, `sigma_1^2 = 54.30%`, `sigma_2^2 = 42.33%`, `cum(1..2) = 96.63%`, `sigma_3^2 = 0.01%`), with two separate triangle schedules (`attn_output_b` `L00..L31` peaking at `1.9297x` at `L16`; `ffn_down_shexp` `L10..L39` peaking at `1.7383x` at `L25`, `lam1 == lam2` to 4 digits). Runtime 1-stream sublayer projection (`attn_out` + `ffn_shexp`) matches the modified `Q8_0` weights with `min_cos = 0.9999689` (`ATTN_OUT`) and `0.9999634` (`FFN_SHEXP`) from a `1.64 MB` sidecar on untouched weights.

</details>

<details>
<summary>CLI Reference and `.svec` v1/v2 Binary Format</summary>

Run via `python3 clamp_steer.py <command>` (zero install) or `clamp-steer <command>` (after optional `pip install -e .`):

| Command | Purpose |
|---|---|
| `run --model M --preset P -o OUT` (alias `auto`) | One-command extract (`--rank 1` or `2`), calibrate (`tau_l`, `--min-tau`, `alpha`, optional `--bos-vec`), and held-out SHA-256 verification |
| `verify --model M --svec V --preset P` | Audit any `.svec` OFF vs ON against `heldout_coding.json` + preset held-out prompts |
| `presets` | List built-in calibration and verification presets |
| `extract --from-prompts POS NEG -o OUT [--rank 1\|2]` | Extract rank-1 or rank-2 directions from prompt files or pre-dumped `.sdump`/`.npy` files |
| `extract --from-diff BASE MOD -o OUT [--rank 1\|2]` | Extract rank-1 or rank-2 directions from local or `hf://` GGUF/Safetensors weight differences via zero-download HTTP `Range:` matrix-free SVD (`--sites both\|attn\|ffn`) |
| `calibrate --in IN --normal N [N2 ...] --trigger T -o OUT` | Orient signs (or rotate 2D plane for rank-2 `joint-sub`), optional `--bos-vec` orthogonalization, fit `tau_l` (`0%` normal FP, optional `--min-tau`, `--include-decode`), and set `--alpha` |
| `inspect VEC [--layers] [--json]` | Print header metadata (v1/v2, rank), active layer span, `tau`/`alpha` summary, unit-norm and rank-2 orthogonality checks |
| `merge VEC1 VEC2 ... -o OUT` | Combine multiple rank-1 `.svec` sidecars by weighted per-layer vector sum |

The `.svec` v1/v2 (`32 + 12*L + 4*L*D` bytes for rank-1; `32 + 20*L + 8*L*D` bytes for rank-2) and `.sdump` v1 binary layouts and `llama.cpp` CLI flags (`--clamp-steer`, `--clamp-steer-alpha`, `--clamp-steer-mode`, `--clamp-steer-tau`, `--clamp-steer-layer-range`, `--clamp-steer-dump`, `--clamp-steer-dump-bos`) are specified in [FORMAT.md](FORMAT.md).

</details>

## Paper, Tests, and License

- Research note & paper: [mashbox.gg/research/clamp-steer](https://mashbox.gg/research/clamp-steer) and [paper.pdf](https://mashbox.gg/research/clamp-steer/paper.pdf) (*Lossless Directionally Steered Models: Conditional Activation Clamping in 480 KB*, Josh Berns, MASHBOX Labs).
- Included `llama.cpp` patch: [patches/llama-cpp-clamp-steer.patch](patches/llama-cpp-clamp-steer.patch) (pinned commit `9a278b02b83d476d7c9758c8c91e32392f896e66`) and builder [scripts/build-llama-cpp.sh](scripts/build-llama-cpp.sh).
- Offline test suite: `PYTHONPATH=. pytest -v`
- License: MIT ([LICENSE](LICENSE)).
