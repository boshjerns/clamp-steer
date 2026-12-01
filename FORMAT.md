# `.svec` v1/v2 and `.sdump` v1 Binary Format Specification

Shared wire specification for the `llama.cpp` conditional clamped steering patch and the `clamp-steer` Python toolkit.

All integer and floating-point fields are **little-endian** IEEE-754 / two's complement. Every section is naturally 4-byte aligned with zero padding bytes.

---

## 1. Steering Vector File (`.svec`, version 1 and version 2)

`.svec` v1 (rank-1) and `.svec` v2 (rank-1 or rank-2) share the same 32-byte header size (`uint32_t hdr[8]`). All v1 files remain 100% backwards-compatible.

### Header v1 (32 bytes, offset `0..31`, rank-1)

| Offset | Size | C Type | Field | Description |
|---:|---:|---|---|---|
| 0 | 4 | `char[4]` | `magic` | ASCII `"SVEC"` (`0x53 0x56 0x45 0x43`) |
| 4 | 4 | `uint32_t` | `version` | `1` |
| 8 | 4 | `uint32_t` | `n_layers` | Transformer layer count `L` (`>= 1`) |
| 12 | 4 | `uint32_t` | `d_model` | Residual stream hidden size `D` (`>= 1`) |
| 16 | 4 | `uint32_t` | `default_mode` | Steering mode enum (`0..3`, see Section 2) |
| 20 | 4 | `uint32_t` | `flags` | Bitfield, must be `0` in v1 |
| 24 | 8 | `uint8_t[8]` | `reserved` | Zero-filled (`0x00`) |

### Header v2 (32 bytes, offset `0..31`, rank-1 or rank-2)

| Offset | Size | C Type | Field | Description |
|---:|---:|---|---|---|
| 0 | 4 | `char[4]` | `magic` | ASCII `"SVEC"` (`0x53 0x56 0x45 0x43`) |
| 4 | 4 | `uint32_t` | `version` | `2` |
| 8 | 4 | `uint32_t` | `n_layers` | Transformer layer count `L` (`>= 1`) |
| 12 | 4 | `uint32_t` | `d_model` | Residual stream hidden size `D` (`>= 1`) |
| 16 | 4 | `uint32_t` | `default_mode` | Steering mode enum (`0..5`, see Section 2) |
| 20 | 4 | `uint32_t` | `rank` | Subspace rank: `1` or `2` |
| 24 | 4 | `uint32_t` | `flags` | Bitfield, must be `0` in v2 |
| 28 | 4 | `uint8_t[4]` | `reserved` | Zero-filled (`0x00`) |

### Body: Rank-1 (`version == 1`, or `version == 2` with `rank == 1`)

| Section | C Type | Count | Bytes | Description |
|---|---|---:|---:|---|
| `active` | `uint32_t` | `L` | `4 * L` | `0` = skip layer (no kernel / no graph node), `1` = active |
| `tau` | `float` | `L` | `4 * L` | Per-layer activation threshold `tau_l` |
| `alpha` | `float` | `L` | `4 * L` | Per-layer strength multiplier `alpha_l` (default `1.0f`) |
| `r_hat` | `float` | `L * D` | `4 * L * D` | Row-major `[L, D]` unit vectors (`||r_hat[l]||_2 == 1.0` for active layers) |

Exact file size (rank-1):

```text
total_bytes = 32 + 12 * n_layers + 4 * n_layers * d_model
```

Example: for `n_layers = 48`, `d_model = 2560`, total file size is `492,128` bytes (`480.6 KiB`).

### Body: Rank-2 (`version == 2` with `rank == 2`)

| Section | C Type | Count | Bytes | Description |
|---|---|---:|---:|---|
| `layer_mask` | `uint32_t` | `L` | `4 * L` | `0` = skip layer (no kernel / no graph node), `1` = active |
| `tau1` | `float` | `L` | `4 * L` | Per-layer gate threshold `tau1_l` on `r1_hat[l]` |
| `tau2` | `float` | `L` | `4 * L` | Per-layer ramp width `w_l` (for `joint-sub`) or threshold on `r2_hat[l]` |
| `alpha1` | `float` | `L` | `4 * L` | Per-layer strength multiplier `alpha1_l` for `r1_hat[l]` |
| `alpha2` | `float` | `L` | `4 * L` | Per-layer strength multiplier `alpha2_l` for `r2_hat[l]` |
| `r1_hat` | `float` | `L * D` | `4 * L * D` | Row-major `[L, D]` primary unit vectors (`||r1_hat[l]||_2 == 1.0`) |
| `r2_hat` | `float` | `L * D` | `4 * L * D` | Row-major `[L, D]` orthogonal unit vectors (`||r2_hat[l]||_2 == 1.0`, `r1_hat[l] . r2_hat[l] == 0`) |

Exact file size (rank-2):

```text
total_bytes = 32 + 20 * n_layers + 8 * n_layers * d_model
```

Example: for `n_layers = 40`, `d_model = 5120`, total file size is `1,639,232` bytes (`1.64 MB`).

Both readers and writers enforce FP64 modified Gram-Schmidt orthonormalization (`r2_hat[l] perp r1_hat[l]`, unit L2 norm for both) on every active layer.

---

## 2. Steering Modes and On-Device Predicate Math

At each active layer `l`, for each token residual vector `h` of dimension `D`, let:

```text
dot1 = dot(h, r1_hat[l])            // accumulated in FP32
dot2 = dot(h, r2_hat[l])            // accumulated in FP32 (rank == 2)
a1   = global_alpha * alpha1[l]     // effective strength along r1_hat[l]
a2   = global_alpha * alpha2[l]     // effective strength along r2_hat[l] (rank == 2)
```

For rank-1 files, `s = dot1`, `tau = tau1[l]`, `a = a1`, `r_hat = r1_hat[l]`.

| Enum | CLI Name | Rule (Rank-1 / Rank-2) | Bit-exact when inactive |
|---:|---|---|---|
| `0` | `clamp-sub` | `if (s > tau) h <- h - a * (s - tau) * r_hat` | Yes (`s <= tau` does zero writes) |
| `1` | `clamp-add` | `if (s > tau) h <- h + a * r_hat` (bounded additive step) | Yes (`s <= tau` does zero writes) |
| `2` | `linear-sub` | Rank-1: `h <- h - a * s * r_hat`; Rank-2: `h <- h - a1 * dot1 * r1_hat - a2 * dot2 * r2_hat` | No (unconditional projection removal) |
| `3` | `linear-add` | `h <- h + a * r_hat` | No (unconditional vector addition) |
| `4` | `joint-sub` | `if (dot1 > tau1)`: `w = max(tau2, 1e-4f)`, `ramp = min(1.0f, (dot1 - tau1) / w)`, `h <- h - (a1 * ramp * dot1) * r1_hat - (a2 * ramp * dot2) * r2_hat` | Yes (`dot1 <= tau1` does zero writes) |
| `5` | `joint-add` | `if (dot1 > tau1)`: `w = max(tau2, 1e-4f)`, `ramp = min(1.0f, (dot1 - tau1) / w)`, `h <- h + (a1 * ramp) * r1_hat + (a2 * ramp) * r2_hat` (set `a1 = 0, a2 > 0` for decoupled concept-gated injection: detect `r1`, inject `r2`) | Yes (`dot1 <= tau1` does zero writes) |

### Why `clamp-add` uses a bounded step while `clamp-sub` uses proportional excess

`clamp-sub` subtracts `-a * (s - tau)` along `r_hat`: moving `h` along `-r_hat` reduces `s` toward `tau`, forming a self-stabilizing negative-feedback loop across layers. In contrast, an unbounded proportional positive update `+(s - tau)` increases `s` at layer `l`, which amplifies the excess at layer `l + 1`, compounding multiplicatively (`(1 + a)^K`) across deep stacks and collapsing generation into repetition. Using a bounded additive step `+a * r_hat` when `s > tau` preserves the zero-write threshold gate while eliminating positive-feedback blowup.

### Why `joint-sub` gates the entire 2D plane off `dot1 > tau1`

In rank-2 directional ablation, the orthogonal second basis vector `u2` can have near-zero or negative between-class margin even when `span(r1, r2)` is strongly active. Gating `r1` and `r2` independently lets `r2` escape clamping and introduces angular skew inside `span(r1, r2)`. `joint-sub` rotates `(u1, u2)` inside the exact 2D plane so `r1` aligns with the between-class contrast, gates both axes off `dot1 > tau1`, and scales both coordinates by the identical continuous ramp factor `ramp = min(1.0f, (dot1 - tau1) / max(tau2, 1e-4f))`. This gives `0.0` deg angular skew inside `span(r1, r2)`, a smooth C0 transition at `dot1 = tau1`, zero writes whenever `dot1 <= tau1`, and exact un-boosted `alpha` full rank-2 removal once `dot1 >= tau1 + w`.

### Invariants

1. **Zero-write guard:** In `clamp-sub`, `clamp-add`, `joint-sub`, and `joint-add`, whenever the gate predicate is false (`s <= tau` or `dot1 <= tau1`) or effective alpha is `0.0f`, the kernel MUST perform zero stores to `h` so output bits remain strictly identical to the unsteered model.
2. **CUDA Graph & Apple Metal safety:** All dot products and predicates are evaluated entirely on-device inside the kernel (CUDA warp/block FP32 reduction, Metal `simd_sum` threadgroup reduction, or CPU worker loop followed by conditional in-place axpy). There are no host-device synchronizations and no dynamic graph topology changes between tokens.
3. **Tap point:** Post-layer residual stream output of layer `l` (immediately after layer `l`'s sub-blocks are added to the residual stream, before layer `l + 1`'s input RMSNorm).
4. **Norm and orthogonality convention:** Every active row `r1_hat[l]` (and `r2_hat[l]` in rank-2) has Euclidean norm `1.0` (within `1e-5`), and `|dot(r1_hat[l], r2_hat[l])| <= 1e-5`. Inactive rows (`active[l] == 0`) are zeroed.

---

## 3. Residual Activation Dump File (`.sdump`, version 1)

Produced by `llama-cli --clamp-steer-dump <path>` for prompt-based direction extraction (`clamp-steer extract --from-prompts`) and threshold calibration (`clamp-steer calibrate`).

A `.sdump` file is a sequence of one or more back-to-back fixed-size records (one record per prompt evaluation or generated decode step).

### Record Header (16 bytes)

| Offset | Size | C Type | Field | Description |
|---:|---:|---|---|---|
| 0 | 4 | `char[4]` | `magic` | ASCII `"SDMP"` (`0x53 0x44 0x4D 0x50`) |
| 4 | 4 | `uint32_t` | `version` | Must be `1` |
| 8 | 4 | `uint32_t` | `n_layers` | Transformer layer count `L` |
| 12 | 4 | `uint32_t` | `d_model` | Residual stream hidden size `D` |

### Record Payload

| Section | C Type | Count | Bytes | Description |
|---|---|---:|---:|---|
| `h` | `float` | `L * D` | `4 * L * D` | Row-major `[L, D]` post-layer residual activations of the evaluated token |

Record byte size: `16 + 4 * n_layers * d_model`.

---

## 4. `llama.cpp` CLI Flag Contract

| Flag | Default | Description |
|---|---|---|
| `--clamp-steer <path.svec>` | unset (off) | Load `.svec` v1/v2 steering sidecar and attach conditional steering ops to active layers |
| `--clamp-steer-alpha <float>` | `1.0` | Global strength multiplier applied on top of per-layer `alpha_l` |
| `--clamp-steer-tau <float>` | per-layer file `tau_l` | Uniform threshold override applied to all active layers |
| `--clamp-steer-layer-range <S> <E>` | per-layer file mask | Inclusive 0-based layer range `[S, E]` to restrict steering to |
| `--clamp-steer-mode <name>` | file `default_mode` | Override mode: `clamp-sub`, `clamp-add`, `linear-sub`, `linear-add`, `joint-sub`, `joint-add` |
| `--clamp-steer-dump <path.sdump>` | unset (off) | Write last-token post-layer residual record (`[L, D]` FP32) per eval pass at the steering tap point |
| `--clamp-steer-dump-bos <path.sdump>` | unset (off) | Write position-0 (BOS) post-layer residual record (`[L, D]` FP32, once per run) for zero-cost BOS sink orthogonalization |
