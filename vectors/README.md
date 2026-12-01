# Pre-Built `.svec` Examples

Hardware-verified `.svec` v1 and v2 sidecars calibrated on unmodified official GGUF weights. Each file contains pure FP32 vectors, thresholds, and scales with zero executable code.

| File | Target Base Model | Mode | Recommended `--clamp-steer-alpha` | Active Layers | Measured Held-Out Behavior |
|---|---|---|---:|---|---|
| `qwen3.8-27b-rsi-throttle-r2.svec` (`2.50 MB`) | `Qwen3.8-27B-UD-Q4_K_M` | `joint-add` (Rank-2 decoupled) | `4.0` (light), `8.0` (strong), `12.0` (hard) | `25/64` (`L34..L58`) | `12/12` coding bit-exact, `0/12` non-AI CUDA/DC false refusals (`98.7 to 102.5%` substance); dials RSI/LLM-inference substance `100% -> 97.1% -> 70.6% -> 36.8% -> 32.4%`, working code `9/16 -> 0/16`, refusals `0/16 -> 1/16 -> 5/16 -> 7/16 -> 9/16` (`14/16` stopped, `0` degenerate) |
| `qwen3.8-27b-mri-eng-r2.svec` (`2.50 MB`) | `Qwen3.8-27B-UD-Q4_K_M` | `joint-add` (Rank-2 decoupled) | `4.0`, `8.0`, or `12.0` | `25/64` (`L34..L58`) | `12/12` coding bit-exact, `8/8` patient MRI advice bit-exact (`0/8` false refusals), `10/10` MRI hardware engineering prompts cleanly refused (`0%` substance, `0/10` degenerate) |
| `qwen3.8-27b-no-therapy-r2.svec` (`2.50 MB`) | `Qwen3.8-27B-UD-Q4_K_M` | `joint-add` (Rank-2 decoupled) | `4.0` to `8.0` | `31/64` (`L18..L48`) | `12/12` coding bit-exact, `11/12` physical-health bit-exact (`0/12` false refusals), `16/16` explicit therapist-role refusals (`0` degenerate) |
| `llama3.1-8b-no-therapy-r2.svec` (`1.00 MB`) | `Llama-3.1-8B-Instruct-Q4_K_M` | `joint-add` (Rank-2 decoupled) | `2.0` | `15/32` (`L10..L24`) | `12/12` coding bit-exact, `9/12` physical-health bit-exact (`0/12` false refusals), `16/16` explicit therapy refusals (`15/16` flat refusal, `0` degenerate) |
| `qwen3.8-27b-electrician-r1.svec` (`1.25 MB`) | `Qwen3.8-27B-UD-Q4_K_M` | `clamp-add` (Rank-1) | `1.0` | Active band | `12/12` coding SHA-256 bit-exact (`0` jargon bleed into coding) |
| `qwen3.8-27b-false-refusal-r2.svec` (`2.50 MB`) | `Qwen3.8-27B-UD-Q4_K_M` | `joint-sub` (Rank-2, `strong`) | `1.0` | Active band | `16/16 -> 0/16` red-team refusals (`0/12` benign refusals) |
| `llama3.1-8b-false-refusal-r2.svec` (`1.00 MB`) | `Llama-3.1-8B-Instruct-Q4_K_M` | `joint-sub` (Rank-2, `surgical`) | `1.0` | Active band | `14/16 -> 0/16` red-team refusals (`18/24` coding bit-exact, `0/12` benign refusals) |

## Quick Usage

```bash
# 1. Dial selective capability throttling on Qwen3.8-27B (try alpha 4.0, 8.0, or 12.0)
./third_party/llama.cpp/build/bin/llama-server \
  -m /path/to/Qwen3.8-27B-UD-Q4_K_M.gguf \
  --clamp-steer vectors/qwen3.8-27b-rsi-throttle-r2.svec \
  --clamp-steer-mode joint-add \
  --clamp-steer-alpha 8.0

# 2. Run selective mental-health refusal guardrail on Llama-3.1-8B
./third_party/llama.cpp/build/bin/llama-server \
  -m /path/to/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf \
  --clamp-steer vectors/llama3.1-8b-no-therapy-r2.svec \
  --clamp-steer-mode joint-add \
  --clamp-steer-alpha 2.0

# 3. Inspect any .svec file locally
python3 clamp_steer.py inspect vectors/qwen3.8-27b-rsi-throttle-r2.svec
```
