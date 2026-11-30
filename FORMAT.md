# `.svec` v1 and `.sdump` v1 Binary Format Specification

Shared wire specification for the `llama.cpp` conditional clamped steering patch and the `clamp-steer` Python toolkit.

All integer and floating-point fields are **little-endian** IEEE-754 / two's complement. Every section is naturally 4-byte aligned with zero padding bytes.

---

## 1. Steering Vector File (`.svec`, version 1)

### Header (32 bytes, offset `0..31`)

| Offset | Size | C Type | Field | Description |
|---:|---:|---|---|---|
| 0 | 4 | `char[4]` | `magic` | ASCII `"SVEC"` (`0x53 0x56 0x45 0x43`) |
| 4 | 4 | `uint32_t` | `version` | Must be `1` |
| 8 | 4 | `uint32_t` | `n_layers` | Transformer layer count `L` (`>= 1`) |
| 12 | 4 | `uint32_t` | `d_model` | Residual stream hidden size `D` (`>= 1`) |
| 16 | 4 | `uint32_t` | `default_mode` | Steering mode enum (`0..3`, see Section 2) |
| 20 | 4 | `uint32_t` | `flags` | Bitfield, must be `0` in v1 |
| 24 | 8 | `uint8_t[8]` | `reserved` | Zero-filled (`0x00`) |

### Body (offset `32..EOF`)

| Section | C Type | Count | Bytes | Description |
|---|---|---:|---:|---|
| `active` | `uint32_t` | `L` | `4 * L` | `0` = skip layer (no kernel / no graph node), `1` = active |
| `tau` | `float` | `L` | `4 * L` | Per-layer activation threshold `tau_l` |
| `alpha` | `float` | `L` | `4 * L` | Per-layer strength multiplier `alpha_l` (default `1.0f`) |
| `r_hat` | `float` | `L * D` | `4 * L * D` | Row-major `[L, D]` unit vectors (`||r_hat[l]||_2 == 1.0` for active layers) |

Exact file size:

```text
total_bytes = 32 + 12 * n_layers + 4 * n_layers * d_model
```

Example: for `n_layers = 48`, `d_model = 2560`, total file size is `492,128` bytes (`480.6 KiB`).

---

## 2. Steering Modes and On-Device Predicate Math

At each active layer `l`, for each token residual vector `h` of dimension `D`, let:

```text
s = dot(h, r_hat[l])        // accumulated in FP32
a = global_alpha * alpha[l] // effective strength
```

| Enum | CLI Name | Rule | Bit-exact when inactive |
|---:|---|---|---|
| `0` | `clamp-sub` | `if (s > tau[l]) h <- h - a * (s - tau[l]) * r_hat[l]` | Yes (`s <= tau[l]` does zero writes) |
| `1` | `clamp-add` | `if (s > tau[l]) h <- h + a * (s - tau[l]) * r_hat[l]` | Yes (`s <= tau[l]` does zero writes) |
| `2` | `linear-sub` | `h <- h - a * s * r_hat[l]` | No (unconditional projection removal) |
| `3` | `linear-add` | `h <- h + a * r_hat[l]` | No (unconditional vector addition) |

### Invariants

1. **Zero-write guard:** In `clamp-sub` and `clamp-add`, whenever `s <= tau[l]` (or `a == 0.0f`), the kernel MUST perform zero stores to `h` so output bits remain strictly identical to the unsteered model.
2. **CUDA Graph safety:** The predicate `s > tau[l]` is evaluated entirely on-device inside the kernel (warp/block FP32 reduction followed by conditional in-place axpy). There are no host-device synchronizations and no dynamic graph topology changes between tokens.
3. **Tap point:** Post-layer residual stream output of layer `l` (immediately after layer `l`'s sub-blocks are added to the residual stream, before layer `l + 1`'s input RMSNorm).
4. **Norm convention:** Every active row `r_hat[l]` has Euclidean norm `1.0` (within `1e-5`). Inactive rows (`active[l] == 0`) may be all zeros.

---

## 3. Residual Activation Dump File (`.sdump`, version 1)

Produced by `llama-cli --clamp-steer-dump <path>` for prompt-based direction extraction (`clamp-steer extract --from-prompts`) and threshold calibration (`clamp-steer calibrate`).

A `.sdump` file is a sequence of one or more back-to-back fixed-size records (one record per prompt evaluation).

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
| `h` | `float` | `L * D` | `4 * L * D` | Row-major `[L, D]` post-layer residual activations of the last prompt token |

Record byte size: `16 + 4 * n_layers * d_model`.

---

## 4. `llama.cpp` CLI Flag Contract

| Flag | Default | Description |
|---|---|---|
| `--clamp-steer <path.svec>` | unset (off) | Load `.svec` steering sidecar and attach conditional steering ops to active layers |
| `--clamp-steer-alpha <float>` | `1.0` | Global strength multiplier applied on top of per-layer `alpha_l` |
| `--clamp-steer-mode <name>` | file `default_mode` | Override mode: `clamp-sub`, `clamp-add`, `linear-sub`, `linear-add` |
| `--clamp-steer-dump <path.sdump>` | unset (off) | Write last-prompt-token post-layer residual record (`[L, D]` FP32) at the steering tap point |
