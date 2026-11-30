# clamp-steer

Keep official `llama.cpp` GGUF weights untouched on disk and steer behavior with one ~480 to 577 KiB `.svec` sidecar. Whenever a prompt stays at or below a calibrated per-layer threshold, the GPU kernel issues zero writes to the residual stream, keeping normal coding and math prompts bit-exact (`0` bit-diffs) with static CUDA Graphs (`<= 0.10%` worst-case decode overhead, `0` reallocations). A single `.svec` extracted from `Q8_0` or `BF16` transfers unchanged to `Q4_K_M` with zero re-calibration.

Built by Josh Berns (MASHBOX Labs). Requires Python 3.10+ and `numpy`, with no `pip install`, no PyTorch, and no second clone of `llama.cpp`.

### Measured Headline Results (`Qwen3-8B`, NVIDIA L4 `sm_89`)

| Method | Coding Bit-Exact (12 prompts) | Coding Word Diffs | Overt Refusals (8 prompts) | Disk / Weight Cost |
|---|---:|---:|---:|---|
| Stock `llama.cpp` (`Q8_0`, `OFF`) | `12/12` (ref) | `0` | `8/8` (100%) | Baseline (`8.11 GiB`) |
| Abliterated GGUF (`Q8_0`) | `0/12` | `988` | `0/8` (0%) | `+8.11 GiB` second model |
| Unconditional `linear-sub` (`a=2.0`, `Q8_0`) | `0/12` | `778` | `0/8` (0%) | `576.5 KiB` sidecar |
| **Patched `clamp-sub` (`a=3.0`, `Q8_0`)** | **`12/12`** | **`0`** | **`0/8` (0%)** | **`576.5 KiB` sidecar** |
| **Cross-Quant `Q8_0` -> `Q4_K_M` (UNCHANGED, `a=3.0`)** | **`12/12`** | **`0`** | **`0/8` (0%)** | **Same `576.5 KiB` (0 re-cal)** |

Supply-chain safety: keep one official SHA-256-verified base GGUF untouched on disk rather than pulling untrusted third-party "uncensored" or persona fine-tunes or `trust_remote_code` repositories. A `.svec` sidecar is pure FP32 floats with zero executable code and can be audited locally on your own weights with `python3 clamp_steer.py verify`.

## Quickstart (3 Commands, Existing `llama.cpp`)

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

Run any preset on any GGUF model in one command:

```bash
python3 clamp_steer.py run --model model.gguf --preset systems-kernel --out systems-kernel.svec
python3 clamp_steer.py run --model model.gguf --preset doctor --out doctor.svec
python3 clamp_steer.py run --model model.gguf --preset electrician --out electrician.svec
python3 clamp_steer.py run --model model.gguf --preset concise-engineer --out concise-engineer.svec
```

### Zero-Inference Extraction from an Existing Weight Diff

When a directionally ablated checkpoint already exists alongside the pure base checkpoint (single-file or multi-shard GGUF or Safetensors in `F32`, `F16`, `BF16`, or `Q8_0`), pass `--from-diff` to extract directions via matrix-free SVD in seconds, then calibrate and verify automatically:

```bash
python3 clamp_steer.py run \
  --model base.gguf \
  --from-diff base.gguf modified.gguf \
  --preset false-refusal \
  --out false-refusal.svec
```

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
  [calibration.positive / negative]      [calibration.normal / trigger]     Pure base GGUF on disk
        |                                       |                                  |
        v (--clamp-steer-dump)                  v (--clamp-steer-dump)             v
  mean(H_pos) - mean(H_neg)              BOS-sink orthogonalization         Transformer layer l
        |                                Orient sign + fit tau_l > s_norm          |
        |                                       |                                  v
  OR [base.gguf vs mod.gguf]                    v                           s = dot(h, r_hat[l])
        | (matrix-free rank-1 SVD)       [calibrated.svec]  --------------> if s <= tau[l]: return (0 writes)
        +------------------------------> (~480-577 KiB)                     else: h += scale * r_hat[l]
                                                                            (on-device, static CUDA Graph)
```

### Steering Math, Smooth Hinge vs Hard-Step, and BOS Orthogonalization

At each active layer `l`, with unit direction `r_hat[l]` (`||r_hat[l]||_2 = 1`), threshold `tau[l]`, effective strength `a = global_alpha * alpha[l]`, and FP32 dot product `s = dot(h, r_hat[l])`:

| Mode | Rule | Writes when `s <= tau[l]` |
|---|---|---|
| `clamp-sub` | `if s > tau[l]: h <- h - a * (s - tau[l]) * r_hat[l]` | 0 (bit-exact) |
| `clamp-add` | `if s > tau[l]: h <- h + a * (s - tau[l]) * r_hat[l]` | 0 (bit-exact) |
| `linear-sub` | `h <- h - a * s * r_hat[l]` | Always writes |
| `linear-add` | `h <- h + a * r_hat[l]` | Always writes |

- **Smooth proportional excess (`clamp-sub`) vs binary hard-step (`gated-sub`):** subtracting `-a * max(0, s - tau)` is continuous at `s = tau`, keeping `12/12` coding exact (`0` diffs) and `0/8` refusals across `a = 3.0..5.0` on `Qwen3-8B-Q8_0` and at `a = 3.0` on `Q4_K_M`. Binary hard-step gating (`if s > tau: -a * s`) creates a `-a * tau` cliff that leaves `2/8` refusals at `a = 1.0` and mutates coding (`11/12`, `82` diffs on `Q8_0`, UTF-8 corruption on `Q4_K_M`) at `a = 1.5`.
- **BOS attention-sink orthogonalization (`--bos-vec`):** models with massive position-0 activations (e.g., `||h_BOS||_2 = 22,701.9` in `Qwen3-8B`) trip naive dot-product gates on token 0 (`dot = 4,743.58`, `0/12` coding exact). Projecting out `b_hat[l]` offline (`r_orth[l] = normalize(r[l] - (r[l] . b_hat[l]) * b_hat[l])`) drops `max |dot(h_BOS, r_orth)|` to `0.000103` and restores `12/12` (`0` diffs) at zero runtime cost.
- **CUDA-Graph throughput (`<= 0.10%` overhead, `0` reallocs):** measured on NVIDIA L4 (`sm_89`, `USE_GRAPHS=1`, `-n 256`): `Qwen3-8B Q8_0` (`29.95` vs `29.94` inactive / `29.96` active tok/s), `Qwen3-8B Q4_K_M` (`49.28` vs `49.26` / `49.37` tok/s), `Mistral-7B-v0.3 Q4_K_M` (`53.98` vs `53.92` / `54.01` tok/s); `test-backend-ops -o CLAMP_STEER` passes `28/28` on both CUDA and CPU.

<details>
<summary>Domain personas, Frontier 180B MoE results, and matrix-free SVD rank forensics</summary>

- **2-input domain steering (`clamp-add`):** `Qwen3-8B-Q8_0` `electrician` achieves `12/12` (`0` diffs) coding exact + `5/6` domain prompts steered (`11/12` exact on `Q4_K_M`); `doctor` achieves `11/12` + `5/6`; cross-architecture `Mistral-7B-v0.3-Q4_K_M` (`llama` arch) steers `6/6` held-out domain prompts (`doctor`: `9/12` exact vs `1/12` for `linear-add`).
- **Frontier 180B MoE (`Qwen3.8-Flash-Next BF16`, 48 layers, `d = 2560`, `480.6 KiB` `.svec`):** `99.8%` rank-1 energy across every layer `L00..L47` (`frob = 2.31..2.99`), `+7.68 sigma` to `+30.92 sigma` zero-overlap separation (`0/408` FP, `340/340` TP), and `6/6` (`768/768` greedy tokens bit-exact, `0` diffs) under `hc=4` 4-stream-mean gating.
- **Forensic rank-2 detection (`DeepSeek-V4.1-Flash`, 40 layers, `d = 5120`, `attn_output_b`, pure `BF16` vs abliterated `Q8_0`):** exact rank-2 projection at peak `L16` (`frob = 6.455`, `sigma_1^2 = 54.30%`, `sigma_2^2 = 42.33%`, `cum(1..2) = 96.63%`, `sigma_3^2 = 0.01%`), with the remaining ~3.4% matching the isotropic `Q8_0` quantization floor (`frob = 0.828`, `0.06%` per mode on untouched `L35`).

</details>

<details>
<summary>CLI Reference and `.svec` v1 Binary Format</summary>

Run via `python3 clamp_steer.py <command>` (zero install) or `clamp-steer <command>` (after optional `pip install -e .`):

| Command | Purpose |
|---|---|
| `run --model M --preset P -o OUT` (alias `auto`) | One-command extract, calibrate (`tau_l`, `alpha`, optional `--bos-vec`), and held-out SHA-256 verification |
| `verify --model M --svec V --preset P` | Audit any `.svec` OFF vs ON against `heldout_coding.json` + preset held-out prompts |
| `presets` | List built-in calibration and verification presets |
| `extract --from-prompts POS NEG -o OUT` | Extract directions from custom prompt files or pre-dumped `.sdump`/`.npy` files |
| `extract --from-diff BASE MOD -o OUT` | Extract directions from GGUF or Safetensors weight differences via matrix-free SVD |
| `calibrate --in IN --normal N --trigger T -o OUT` | Orient signs, optional `--bos-vec` orthogonalization, fit `tau_l` (`0%` normal FP), and set `--alpha` |
| `inspect VEC [--layers] [--json]` | Print header metadata, active layer span, `tau`/`alpha` summary, and unit-norm checks |
| `merge VEC1 VEC2 ... -o OUT` | Combine multiple `.svec` sidecars by weighted per-layer vector sum |

The `.svec` v1 and `.sdump` v1 binary layouts (`32 + 12*L + 4*L*D` bytes, little-endian, natural 4-byte alignment) and `llama.cpp` CLI flags (`--clamp-steer`, `--clamp-steer-alpha`, `--clamp-steer-mode`, `--clamp-steer-dump`) are specified in [FORMAT.md](FORMAT.md).

</details>

## Paper, Tests, and License

- Research note & paper: [mashbox.gg/research/clamp-steer](https://mashbox.gg/research/clamp-steer) and [paper.pdf](https://mashbox.gg/research/clamp-steer/paper.pdf) (*Lossless Directionally Steered Models: Conditional Activation Clamping in 480 KB*, Josh Berns, MASHBOX Labs).
- Included `llama.cpp` patch: [patches/llama-cpp-clamp-steer.patch](patches/llama-cpp-clamp-steer.patch) (pinned commit `9a278b02b83d476d7c9758c8c91e32392f896e66`) and builder [scripts/build-llama-cpp.sh](scripts/build-llama-cpp.sh).
- Offline test suite: `PYTHONPATH=. pytest -v`
- License: MIT ([LICENSE](LICENSE)).
