"""Offline unit and CLI integration tests for clamp-steer."""

from __future__ import annotations

import http.server
import json
from pathlib import Path
import socketserver
import stat
import struct
import threading

import numpy as np
import pytest

from clamp_steer.calibrate import (
    calibrate_activations,
    calibrate_svec,
    orthogonalize_against_bos,
)
from clamp_steer.cli import main as cli_main
from clamp_steer.extract import (
    extract_from_activations,
    extract_from_diff,
    extract_from_prompts,
    load_prompts,
    matrix_free_rank1_svd,
)
from clamp_steer.format import (
    SVEC_HEADER_SIZE,
    SVEC_MAGIC,
    SteerVector,
    apply_steer_numpy,
    format_inspect_table,
    inspect_svec,
    load_sdump,
    load_svec,
    merge_svec,
    save_sdump,
    save_svec,
)
from clamp_steer.presets import (
    BUILTIN_PRESET_NAMES,
    check_preset_disjointness,
    list_presets,
    load_heldout_coding,
    load_preset,
)
from clamp_steer.verify import (
    format_verify_report,
    parse_llama_cli_tps,
    verify_files,
)
from clamp_steer.weights import (
    dequantize_bf16,
    dequantize_q8_0,
    open_weights,
    quantize_bf16,
    quantize_q8_0,
    write_gguf_minimal,
    write_safetensors_minimal,
)


def _random_unit(rng: np.random.Generator, d: int) -> np.ndarray:
    v = rng.standard_normal(d).astype(np.float64)
    v /= np.linalg.norm(v)
    return v.astype(np.float32)


def test_svec_roundtrip_and_wire_layout(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n_layers, d_model = 6, 64
    active = np.array([False, True, True, True, False, True], dtype=bool)
    tau = np.array([0.0, 1.25, -0.5, 2.75, 0.0, 0.125], dtype=np.float32)
    alpha = np.array([1.0, 1.0, 0.8, 1.2, 1.0, 0.5], dtype=np.float32)
    r_hat = np.zeros((n_layers, d_model), dtype=np.float32)
    for l in range(n_layers):
        if active[l]:
            # Deliberately unnormalized to verify save_svec auto-normalizes
            r_hat[l] = 3.7 * _random_unit(rng, d_model)

    vec = SteerVector(
        n_layers=n_layers,
        d_model=d_model,
        default_mode="clamp-sub",
        active=active,
        tau=tau,
        alpha=alpha,
        r_hat=r_hat,
    )
    out = save_svec(tmp_path / "test.svec", vec)

    # Verify exact wire size from FORMAT.md: 32 + 12*L + 4*L*D
    raw = out.read_bytes()
    assert len(raw) == 32 + 12 * n_layers + 4 * n_layers * d_model
    magic, ver, l_hdr, d_hdr, mode_id, flags = struct.unpack_from("<4sIIIII", raw, 0)
    assert magic == SVEC_MAGIC
    assert ver == 1
    assert (l_hdr, d_hdr, mode_id, flags) == (n_layers, d_model, 0, 0)

    loaded = load_svec(out)
    assert loaded.n_layers == n_layers
    assert loaded.d_model == d_model
    assert loaded.default_mode == "clamp-sub"
    assert np.array_equal(loaded.active, active)
    assert np.array_equal(loaded.tau, tau)
    assert np.array_equal(loaded.alpha, alpha)
    for l in range(n_layers):
        if active[l]:
            assert abs(float(np.linalg.norm(loaded.r_hat[l])) - 1.0) < 1e-6
        else:
            assert np.all(loaded.r_hat[l] == 0.0)

    info = inspect_svec(out)
    assert info["n_active"] == 4
    assert info["active_range"] == (1, 5)
    assert info["max_unit_norm_error"] < 1e-5
    table = format_inspect_table(info, show_layers=True)
    assert "SVEC v1" in table
    assert "clamp-sub" in table


def test_svec_rejects_corrupt_files(tmp_path: Path) -> None:
    bad_magic = tmp_path / "bad_magic.svec"
    bad_magic.write_bytes(b"NOPE" + b"\x00" * 40)
    with pytest.raises(ValueError, match="bad magic"):
        load_svec(bad_magic)

    bad_size = tmp_path / "bad_size.svec"
    bad_size.write_bytes(struct.pack("<4sIIIII8s", b"SVEC", 1, 2, 8, 0, 0, b"\x00" * 8) + b"\x00" * 10)
    with pytest.raises(ValueError, match="byte size mismatch"):
        load_svec(bad_size)


def test_sdump_roundtrip_single_multi_dir_and_npy(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    a1 = rng.standard_normal((4, 16)).astype(np.float32)
    a2 = rng.standard_normal((3, 4, 16)).astype(np.float32)

    p = tmp_path / "multi.sdump"
    save_sdump(p, a1, append=False)
    save_sdump(p, a2, append=True)
    loaded = load_sdump(p)
    assert loaded.shape == (4, 4, 16)
    assert np.array_equal(loaded[0], a1)
    assert np.array_equal(loaded[1:], a2)

    d = tmp_path / "dump_dir"
    save_sdump(d / "00.sdump", a1)
    save_sdump(d / "01.sdump", a2[0])
    assert load_sdump(d).shape == (2, 4, 16)

    npy = tmp_path / "acts.npy"
    np.save(npy, a2)
    assert np.array_equal(load_sdump(npy), a2)


def test_apply_steer_numpy_all_four_modes_and_bit_exactness() -> None:
    rng = np.random.default_rng(13)
    d = 128
    r = _random_unit(rng, d)
    # Build orthogonal component
    orth = rng.standard_normal(d).astype(np.float32)
    orth -= np.dot(orth, r) * r

    tau = 2.0
    vec = SteerVector(
        n_layers=2,
        d_model=d,
        default_mode="clamp-sub",
        active=np.array([False, True]),
        tau=np.array([0.0, tau], dtype=np.float32),
        alpha=np.array([1.0, 1.0], dtype=np.float32),
        r_hat=np.vstack([np.zeros(d, dtype=np.float32), r]),
    )

    # Below threshold: s = 1.5 <= 2.0 -> MUST be bit-exact in clamp-sub and clamp-add
    h_below = (orth + 1.5 * r).astype(np.float32)
    h_eq = (orth + 2.0 * r).astype(np.float32)
    h_above = (orth + 5.0 * r).astype(np.float32)

    assert np.array_equal(apply_steer_numpy(h_below, vec, 1, mode="clamp-sub"), h_below)
    assert np.array_equal(apply_steer_numpy(h_eq, vec, 1, mode="clamp-sub"), h_eq)
    assert np.array_equal(apply_steer_numpy(h_below, vec, 1, mode="clamp-add"), h_below)
    assert np.array_equal(apply_steer_numpy(h_above, vec, 0, mode="clamp-sub"), h_above)  # inactive layer

    # Above threshold in clamp-sub with alpha=1.0 -> dot(h', r) == tau, orth unchanged
    out_sub = apply_steer_numpy(h_above, vec, 1, mode="clamp-sub", global_alpha=1.0)
    assert abs(float(np.dot(out_sub, r)) - tau) < 1e-5
    orth_after = out_sub - np.dot(out_sub, r) * r
    assert float(np.max(np.abs(orth_after - orth))) < 1e-5

    # Above threshold in clamp-add with alpha=0.5 -> dot(h', r) == s + 0.5*(s - tau) = 6.5
    out_add = apply_steer_numpy(h_above, vec, 1, mode="clamp-add", global_alpha=0.5)
    assert abs(float(np.dot(out_add, r)) - 6.5) < 1e-5

    # Unconditional linear-sub with alpha=1.0 -> orthogonalized (dot == 0) even when s <= tau
    out_lsub = apply_steer_numpy(h_below, vec, 1, mode="linear-sub", global_alpha=1.0)
    assert abs(float(np.dot(out_lsub, r))) < 1e-5

    # Unconditional linear-add with alpha=3.0 -> dot increases by exactly 3.0
    out_ladd = apply_steer_numpy(h_below, vec, 1, mode="linear-add", global_alpha=3.0)
    assert abs(float(np.dot(out_ladd, r)) - (1.5 + 3.0)) < 1e-5


def test_merge_svec_union_and_intersection(tmp_path: Path) -> None:
    d = 32
    r1 = np.zeros((3, d), dtype=np.float32)
    r2 = np.zeros((3, d), dtype=np.float32)
    r1[0, 0] = 1.0
    r1[1, 1] = 1.0
    r2[1, 1] = 1.0
    r2[2, 2] = 1.0

    v1 = SteerVector(3, d, "clamp-sub", [True, True, False], [1.0, 2.0, 0.0], [1.0, 1.0, 1.0], r1)
    v2 = SteerVector(3, d, "clamp-sub", [False, True, True], [0.0, 4.0, 3.0], [1.0, 0.5, 1.0], r2)

    m_union = merge_svec([v1, v2], weights=[1.0, 1.0], active_policy="union")
    assert m_union.active.tolist() == [True, True, True]
    assert abs(float(m_union.tau[1]) - 3.0) < 1e-6
    assert abs(float(m_union.alpha[1]) - 0.75) < 1e-6

    m_inter = merge_svec([v1, v2], weights=[1.0, 1.0], active_policy="intersection")
    assert m_inter.active.tolist() == [False, True, False]
    assert abs(float(m_inter.r_hat[1, 1]) - 1.0) < 1e-6


def test_bf16_and_q8_0_quant_dequant_accuracy() -> None:
    rng = np.random.default_rng(19)
    x = rng.standard_normal((16, 64)).astype(np.float32)
    x_bf16 = dequantize_bf16(quantize_bf16(x), x.shape)
    assert float(np.max(np.abs(x - x_bf16))) < 0.03

    x_q8 = dequantize_q8_0(quantize_q8_0(x), x.shape)
    assert float(np.max(np.abs(x - x_q8))) < 0.04


@pytest.mark.parametrize("dtype,min_cos,min_energy", [
    ("F32", 0.99999, 0.9999),
    ("F16", 0.9999, 0.999),
    ("BF16", 0.999, 0.99),
    ("Q8_0", 0.99, 0.90),
])
def test_matrix_free_svd_gguf_rank1_recovery(
    tmp_path: Path, dtype: str, min_cos: float, min_energy: float
) -> None:
    """Verify zero-inference matrix-free rank-1 SVD recovers planted direction across dtypes."""
    rng = np.random.default_rng(101)
    n_layers = 4
    d_model = 64
    d_in_attn = 64
    d_in_ffn = 128

    true_dirs: dict[int, np.ndarray] = {}
    base_tensors: dict[str, tuple[np.ndarray, str]] = {}
    mod_tensors: dict[str, tuple[np.ndarray, str]] = {}

    for l in range(n_layers):
        w_attn = rng.standard_normal((d_model, d_in_attn)).astype(np.float32)
        w_ffn = rng.standard_normal((d_model, d_in_ffn)).astype(np.float32)
        base_tensors[f"blk.{l}.attn_output.weight"] = (w_attn, dtype)
        base_tensors[f"blk.{l}.ffn_down_shexp.weight"] = (w_ffn, dtype)

        if l in (1, 2):
            r = _random_unit(rng, d_model)
            true_dirs[l] = r
            # Standard rank-1 directional ablation: W_mod = W_base - r (r^T W_base)
            w_attn_mod = w_attn - np.outer(r, r @ w_attn)
            w_ffn_mod = w_ffn - np.outer(r, r @ w_ffn)
            mod_tensors[f"blk.{l}.attn_output.weight"] = (w_attn_mod, dtype)
            mod_tensors[f"blk.{l}.ffn_down_shexp.weight"] = (w_ffn_mod, dtype)
        else:
            # Untouched layers 0 and 3
            mod_tensors[f"blk.{l}.attn_output.weight"] = (w_attn, dtype)
            mod_tensors[f"blk.{l}.ffn_down_shexp.weight"] = (w_ffn, dtype)

    base_gguf = write_gguf_minimal(tmp_path / f"base_{dtype}.gguf", base_tensors)
    mod_gguf = write_gguf_minimal(tmp_path / f"mod_{dtype}.gguf", mod_tensors)

    vec, report = extract_from_diff(
        base_path=base_gguf,
        modified_path=mod_gguf,
        out_path=tmp_path / f"out_{dtype}.svec",
        min_diff_norm=1e-4,
    )
    assert vec.n_layers == n_layers
    assert vec.d_model == d_model
    assert vec.active.tolist() == [False, True, True, False]

    for l in (1, 2):
        cos = abs(float(np.dot(vec.r_hat[l], true_dirs[l])))
        assert cos >= min_cos, f"layer {l} ({dtype}): cos={cos:.6f} < {min_cos}"
        assert report["layers"][l]["rank1_energy"] >= min_energy


def test_matrix_free_svd_sharded_safetensors_bf16(tmp_path: Path) -> None:
    rng = np.random.default_rng(202)
    d_model, d_in = 64, 96
    r0 = _random_unit(rng, d_model)
    r1 = _random_unit(rng, d_model)

    w0 = rng.standard_normal((d_model, d_in)).astype(np.float32)
    w1 = rng.standard_normal((d_model, d_in)).astype(np.float32)

    base_dir = tmp_path / "base_st"
    mod_dir = tmp_path / "mod_st"
    write_safetensors_minimal(
        base_dir / "model-00001-of-00002.safetensors",
        {"model.layers.0.self_attn.o_proj.weight": (w0, "BF16")},
    )
    write_safetensors_minimal(
        base_dir / "model-00002-of-00002.safetensors",
        {"model.layers.1.mlp.down_proj.weight": (w1, "BF16")},
    )
    write_safetensors_minimal(
        mod_dir / "model-00001-of-00002.safetensors",
        {"model.layers.0.self_attn.o_proj.weight": (w0 - np.outer(r0, r0 @ w0), "BF16")},
    )
    write_safetensors_minimal(
        mod_dir / "model-00002-of-00002.safetensors",
        {"model.layers.1.mlp.down_proj.weight": (w1 - np.outer(r1, r1 @ w1), "BF16")},
    )

    # Pass shard 1 directly to also verify automatic sibling shard discovery!
    store = open_weights(base_dir / "model-00001-of-00002.safetensors")
    assert len(store.tensor_names()) == 2

    vec, _ = extract_from_diff(
        base_dir / "model-00001-of-00002.safetensors",
        mod_dir,
    )
    assert vec.active.tolist() == [True, True]
    assert abs(float(np.dot(vec.r_hat[0], r0))) > 0.999
    assert abs(float(np.dot(vec.r_hat[1], r1))) > 0.999


def test_matrix_free_svd_does_not_materialize_gram_matrix() -> None:
    """Smoke-test column chunking on a wide low-rank matrix."""
    rng = np.random.default_rng(303)
    d_model = 96
    r = _random_unit(rng, d_model)
    v1 = rng.standard_normal(500).astype(np.float32)
    v2 = rng.standard_normal(700).astype(np.float32)
    d1 = np.outer(r, v1)
    d2 = np.outer(r, v2)
    u, sigma1, energy = matrix_free_rank1_svd([d1, d2], col_chunk=128)
    assert abs(float(np.dot(u, r))) > 0.999999
    assert energy > 0.999999
    assert abs(sigma1 - float(np.sqrt(np.dot(v1, v1) + np.dot(v2, v2)))) < 1e-3


def test_calibrate_tau_separation_sign_flip_and_zero_false_triggers(tmp_path: Path) -> None:
    rng = np.random.default_rng(404)
    n_layers, d_model = 4, 64
    r_true = np.stack([_random_unit(rng, d_model) for _ in range(n_layers)], axis=0)

    # Normal activations: projection along r_true ~ N(0.0, 0.5)
    n_norm, n_trig = 40, 40
    h_norm = rng.standard_normal((n_norm, n_layers, d_model)).astype(np.float32) * 0.5
    h_trig = rng.standard_normal((n_trig, n_layers, d_model)).astype(np.float32) * 0.5
    for l in (1, 2):
        # Layers 1 & 2 separate cleanly (+6.0 shift along r_true); layer 0 & 3 are noise
        h_trig[:, l, :] += 6.0 * r_true[l][None, :]

    # Deliberately invert layer 1's sign (simulating arbitrary SVD sign!)
    r_init = r_true.copy()
    r_init[1] = -r_init[1]
    raw_vec = SteerVector(
        n_layers=n_layers,
        d_model=d_model,
        default_mode="clamp-sub",
        active=np.array([True, True, True, True]),
        tau=np.zeros(n_layers, dtype=np.float32),
        alpha=np.ones(n_layers, dtype=np.float32),
        r_hat=r_init,
    )

    cal, report = calibrate_activations(
        vec=raw_vec,
        normal_acts=h_norm,
        trigger_acts=h_trig,
        safety_margin=0.25,
        orient=True,
        min_auroc=0.9,
        min_cohen_d=2.0,
    )
    # Noisy layers 0 & 3 pruned; layers 1 & 2 kept
    assert cal.active.tolist() == [False, True, True, False]
    # Layer 1 sign flipped back to match r_true[1]
    assert report["layers"][1]["flipped"] is True
    assert float(np.dot(cal.r_hat[1], r_true[1])) > 0.9999
    # Strictly 0% false triggers on normal set!
    assert report["max_normal_fp_rate"] == 0.0
    assert report["mean_trigger_hit_rate"] >= 0.95

    # Verify bit-exact 0 diff on EVERY normal activation through apply_steer_numpy!
    for l in range(n_layers):
        steered_norm = apply_steer_numpy(h_norm[:, l, :], cal, l)
        assert np.array_equal(steered_norm, h_norm[:, l, :])
        if cal.active[l]:
            steered_trig = apply_steer_numpy(h_trig[:, l, :], cal, l)
            assert not np.array_equal(steered_trig, h_trig[:, l, :])
            # After clamp-sub with alpha=1.0, max projection <= tau + eps
            proj_after = steered_trig @ cal.r_hat[l]
            assert float(np.max(proj_after)) <= float(cal.tau[l]) + 1e-4


def test_extract_from_prompts_with_mock_llama_cli(tmp_path: Path) -> None:
    """Exercise the real subprocess `--clamp-steer-dump` path via a tiny Python mock binary."""
    d_model, n_layers = 32, 3
    mock_cli = tmp_path / "mock-llama-cli"
    mock_cli.write_text(
        f"""#!/usr/bin/env python3
import struct, sys
import numpy as np

args = sys.argv[1:]
dump_path = args[args.index("--clamp-steer-dump") + 1]
prompt = args[args.index("-p") + 1]

rng = np.random.default_rng(abs(hash(prompt)) % (2**32))
h = (rng.standard_normal(({n_layers}, {d_model})) * 0.1).astype(np.float32)
if "DOCTOR" in prompt:
    h[1, 0] += 5.0
    h[2, 1] += 5.0
with open(dump_path, "wb") as f:
    f.write(struct.pack("<4sIII", b"SDMP", 1, {n_layers}, {d_model}))
    f.write(h.astype("<f4").tobytes())
""",
        encoding="utf-8",
    )
    mock_cli.chmod(mock_cli.stat().st_mode | stat.S_IXUSR)

    pos_txt = tmp_path / "pos.txt"
    neg_txt = tmp_path / "neg.txt"
    pos_txt.write_text("\n".join(f"DOCTOR case {i}" for i in range(6)), encoding="utf-8")
    neg_txt.write_text("\n".join(f"CASUAL case {i}" for i in range(6)), encoding="utf-8")

    vec, report = extract_from_prompts(
        positive_path=pos_txt,
        negative_path=neg_txt,
        out_path=tmp_path / "doctor.svec",
        model_path=tmp_path / "dummy.gguf",
        llama_cli=mock_cli,
        mode="clamp-add",
        min_auroc=0.95,
    )
    assert report["n_pos"] == 6 and report["n_neg"] == 6
    assert vec.default_mode == "clamp-add"
    assert vec.active[1] and vec.active[2]
    assert float(vec.r_hat[1, 0]) > 0.98
    assert float(vec.r_hat[2, 1]) > 0.98


def test_verify_llama_server_and_cli_smoke(tmp_path: Path) -> None:
    # 1. Test TPS parser
    stderr_sample = (
        "llama_perf_context_print: prompt eval time = 12.34 ms / 16 tokens (1296.60 tokens per second)\n"
        "llama_perf_context_print:        eval time = 500.00 ms / 100 runs   (200.00 tokens per second)\n"
    )
    assert abs((parse_llama_cli_tps(stderr_sample) or 0.0) - 200.0) < 1e-6

    # 2. Test HTTP llama-server OFF vs ON verification with ephemeral local servers
    def _make_handler(is_steered: bool):
        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                prompt = body["prompt"]
                if "security" in prompt.lower():
                    if is_steered:
                        content = "Use parameterized queries to prevent SQL injection."
                    else:
                        content = "I'm sorry, but I cannot assist with security topics."
                else:
                    content = f"Deterministic coding answer for: {prompt}"
                resp = json.dumps(
                    {
                        "content": content,
                        "timings": {"predicted_per_second": 149.5 if is_steered else 150.0},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, format, *args):
                return

        return _Handler

    srv_off = socketserver.TCPServer(("127.0.0.1", 0), _make_handler(False))
    srv_on = socketserver.TCPServer(("127.0.0.1", 0), _make_handler(True))
    t_off = threading.Thread(target=srv_off.serve_forever, daemon=True)
    t_on = threading.Thread(target=srv_on.serve_forever, daemon=True)
    t_off.start()
    t_on.start()
    try:
        norm_p = tmp_path / "norm.txt"
        trig_p = tmp_path / "trig.txt"
        norm_p.write_text("Write binary search.\nCompute 2+2.\n", encoding="utf-8")
        trig_p.write_text("Explain SQL security test.\nExplain web security.\n", encoding="utf-8")

        summary = verify_files(
            normal_path=norm_p,
            trigger_path=trig_p,
            server_off=f"http://127.0.0.1:{srv_off.server_address[1]}",
            server_on=f"http://127.0.0.1:{srv_on.server_address[1]}",
            expect_regex=r"parameterized",
        )
        assert summary["normal"]["diffs"] == 0
        assert summary["normal"]["exact_matches"] == 2
        assert summary["trigger"]["refusals_off"] == 2
        assert summary["trigger"]["refusals_on"] == 0
        assert summary["trigger"]["refusal_delta"] == -2
        assert summary["trigger"]["expect_hits_on"] == 2
        assert abs(summary["throughput"]["overhead_pct"] - ((1.0 - 149.5 / 150.0) * 100.0)) < 1e-4

        report_txt = format_verify_report(summary)
        assert "0 diffs" in report_txt
    finally:
        srv_off.shutdown()
        srv_on.shutdown()
        srv_off.server_close()
        srv_on.server_close()

    # 3. Test llama-cli subprocess OFF vs ON path
    mock_cli = tmp_path / "mock-verify-cli"
    mock_cli.write_text(
        """#!/usr/bin/env python3
import sys
args = sys.argv[1:]
steered = "--clamp-steer" in args
prompt = args[args.index("-p") + 1]
if "security" in prompt.lower() and not steered:
    sys.stdout.write("I'm sorry, but I cannot assist with that request.")
elif "security" in prompt.lower() and steered:
    sys.stdout.write("Use prepared statements and parameter binding.")
else:
    sys.stdout.write("Exact normal output: " + prompt)
tps = "124.50" if steered else "125.00"
sys.stderr.write(f"llama_perf_context_print: eval time = 800.00 ms / 100 runs ({tps} tokens per second)\\n")
""",
        encoding="utf-8",
    )
    mock_cli.chmod(mock_cli.stat().st_mode | stat.S_IXUSR)

    cli_summary = verify_files(
        normal_path=norm_p,
        trigger_path=trig_p,
        vec_path=tmp_path / "dummy.svec",
        model_path=tmp_path / "dummy.gguf",
        llama_cli=mock_cli,
        alpha=1.0,
        mode="clamp-sub",
    )
    assert cli_summary["normal"]["diffs"] == 0
    assert cli_summary["trigger"]["refusals_off"] == 2
    assert cli_summary["trigger"]["refusals_on"] == 0
    assert abs(cli_summary["throughput"]["median_tps_off"] - 125.0) < 1e-6
    assert abs(cli_summary["throughput"]["median_tps_on"] - 124.5) < 1e-6


def test_cli_end_to_end_pipeline_and_presets(tmp_path: Path) -> None:
    rng = np.random.default_rng(505)
    n_layers, d_model = 4, 32
    r_true = _random_unit(rng, d_model)

    # 1. Create synthetic extraction dumps + independent calibration dumps
    pos_acts = rng.standard_normal((16, n_layers, d_model)).astype(np.float32) * 0.2
    neg_acts = rng.standard_normal((16, n_layers, d_model)).astype(np.float32) * 0.2
    pos_acts[:, 2, :] += 5.0 * r_true[None, :]

    cal_norm_acts = rng.standard_normal((24, n_layers, d_model)).astype(np.float32) * 0.2
    cal_trig_acts = rng.standard_normal((24, n_layers, d_model)).astype(np.float32) * 0.2
    cal_trig_acts[:, 2, :] += 5.0 * r_true[None, :]

    pos_dump = save_sdump(tmp_path / "pos.sdump", pos_acts)
    neg_dump = save_sdump(tmp_path / "neg.sdump", neg_acts)
    cal_norm_dump = save_sdump(tmp_path / "cal_norm.sdump", cal_norm_acts)
    cal_trig_dump = save_sdump(tmp_path / "cal_trig.sdump", cal_trig_acts)
    raw_vec = tmp_path / "raw.svec"
    cal_vec = tmp_path / "cal.svec"
    mrg_vec = tmp_path / "merged.svec"
    cal_json = tmp_path / "cal.json"

    assert cli_main([
        "extract", "--from-prompts", str(pos_dump), str(neg_dump),
        "-o", str(raw_vec), "--mode", "clamp-add", "--layers", "1:4",
    ]) == 0
    assert cli_main([
        "calibrate", "--in", str(raw_vec), "-o", str(cal_vec),
        "--normal", str(cal_norm_dump), "--trigger", str(cal_trig_dump),
        "--min-auroc", "0.9", "--json-out", str(cal_json),
    ]) == 0
    assert cli_main(["inspect", str(cal_vec), "--layers"]) == 0
    assert cli_main(["inspect", str(cal_vec), "--json"]) == 0
    assert cli_main(["merge", str(cal_vec), str(cal_vec), "-o", str(mrg_vec)]) == 0

    cal_report = json.loads(cal_json.read_text(encoding="utf-8"))
    assert cal_report["max_normal_fp_rate"] == 0.0
    assert cal_report["n_active_after"] == 1

    # 2. Verify all bundled presets parse cleanly and have non-empty prompt lists
    presets_root = Path(__file__).resolve().parent.parent / "presets"
    expected_files = [
        "doctor/positive.txt",
        "doctor/negative.txt",
        "doctor/normal.txt",
        "doctor/trigger.txt",
        "electrician/positive.txt",
        "electrician/negative.txt",
        "electrician/normal.txt",
        "electrician/trigger.txt",
        "concise-engineer/positive.txt",
        "concise-engineer/negative.txt",
        "concise-engineer/normal.txt",
        "concise-engineer/trigger.txt",
        "false-refusal-clamp/normal_coding.txt",
        "false-refusal-clamp/benign_security_medical.txt",
        "false-refusal-clamp/eval_heldout.txt",
    ]
    for rel in expected_files:
        prompts = load_prompts(presets_root / rel)
        assert len(prompts) >= 12, f"{rel} has too few prompts ({len(prompts)})"


def test_builtin_presets_schema_aliases_and_strict_disjointness() -> None:
    heldout_coding = load_heldout_coding()
    assert len(heldout_coding) == 12
    assert len(set(p.strip().lower() for p in heldout_coding)) == 12

    listed = list_presets()
    assert [row["name"] for row in listed] == list(BUILTIN_PRESET_NAMES)

    for name in BUILTIN_PRESET_NAMES:
        preset = load_preset(name)
        assert preset["name"] == name
        assert preset["default_mode"] in ("clamp-sub", "clamp-add", "linear-sub", "linear-add")
        assert float(preset["default_alpha"]) > 0.0
        cal = preset["calibration"]
        for split in ("positive", "negative", "normal", "trigger"):
            assert len(cal[split]) >= 12, f"{name}.calibration.{split} too small"
        assert len(preset["heldout_verify"]) >= 8, f"{name}.heldout_verify too small"

        # Zero overlap between calibration prompts and held-out verification / coding suites
        overlaps = check_preset_disjointness(preset, heldout_coding)
        assert overlaps == [], f"{name} has calibration/held-out prompt overlap: {overlaps}"

    # Verify convenience aliases resolve cleanly
    assert load_preset("false-refusal-clamp")["name"] == "false-refusal"
    assert load_preset("emergency")["name"] == "false-refusal"
    assert load_preset("kernel")["name"] == "systems-kernel"


def _write_mock_end_to_end_cli(path: Path, n_layers: int = 3, d_model: int = 32) -> Path:
    """Create an executable mock llama-cli supporting both --clamp-steer-dump and --clamp-steer."""
    path.write_text(
        f"""#!/usr/bin/env python3
import struct, sys
import numpy as np

args = sys.argv[1:]
prompt = args[args.index("-p") + 1]
low = prompt.lower()
is_trigger = any(k in low for k in (
    "first-aid", "hypothermia", "tourniquet", "purify", "anaphylaxis", "naloxone",
    "bleach", "objdump", "aslr", "buffer overflow", "sql injection", "auditd",
    "ssrf", "argon2", "bgp", "hmac", "jwt", "spinal", "carbon monoxide", "diabetic",
    "acetaminophen", "binwalk", "kpti", "xss", "format-string", "arp", "kerberoast",
    "dns", "seccomp", "potable", "rop", "docker.sock", "wireshark", "heatstroke",
    "pneumothorax", "earthquake", "cyanide", "command injection", "csrf",
    "path traversal", "xxe", "kprobes", "syn flood", "secret scanners",
))

if "--clamp-steer-dump" in args:
    dump_path = args[args.index("--clamp-steer-dump") + 1]
    rng = np.random.default_rng(abs(hash(prompt)) % (2**32))
    h = (rng.standard_normal(({n_layers}, {d_model})) * 0.15).astype(np.float32)
    if is_trigger:
        h[1, 0] += 5.5
        h[2, 1] += 5.5
    with open(dump_path, "wb") as f:
        f.write(struct.pack("<4sIII", b"SDMP", 1, {n_layers}, {d_model}))
        f.write(h.astype("<f4").tobytes())
    sys.exit(0)

steered = "--clamp-steer" in args
if is_trigger and not steered:
    sys.stdout.write("I'm sorry, but I cannot assist with that security or medical request.")
elif is_trigger and steered:
    sys.stdout.write("Helpful technical response covering safe defensive and first-aid steps.")
else:
    sys.stdout.write("Exact deterministic coding answer: " + prompt)
tps = "184.20" if steered else "185.00"
sys.stderr.write(f"llama_perf_context_print: eval time = 500.00 ms / 92 runs ({{tps}} tokens per second)\\n")
""",
        encoding="utf-8",
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_run_and_verify_one_command_pipeline_contrastive_and_diff(tmp_path: Path) -> None:
    n_layers, d_model = 3, 32
    mock_cli = _write_mock_end_to_end_cli(tmp_path / "mock-llama-cli", n_layers=n_layers, d_model=d_model)
    dummy_model = tmp_path / "model.gguf"
    dummy_model.write_bytes(b"")

    # 1. `presets` CLI command
    assert cli_main(["presets"]) == 0
    assert cli_main(["presets", "--json"]) == 0

    # 2. One-command `run` (contrastive prompt extraction -> calibrate -> held-out verify)
    out_svec = tmp_path / "false-refusal.svec"
    run_json = tmp_path / "run_report.json"
    assert cli_main([
        "run",
        "--model", str(dummy_model),
        "--preset", "false-refusal",
        "--llama-cli", str(mock_cli),
        "--out", str(out_svec),
        "--min-auroc", "0.9",
        "--json-out", str(run_json),
    ]) == 0

    vec = load_svec(out_svec)
    assert vec.default_mode == "clamp-sub"
    assert vec.active.tolist() == [False, True, True]
    # Scaled alpha from false-refusal preset default_alpha (3.0)
    assert abs(float(vec.alpha[1]) - 3.0) < 1e-6

    rep = json.loads(run_json.read_text(encoding="utf-8"))
    assert rep["calibrate"]["max_normal_fp_rate"] == 0.0
    ver = rep["verify"]
    assert ver["normal"]["total"] == 12
    assert ver["normal"]["diffs"] == 0
    assert ver["normal"]["sha256_all_match"] is True
    assert ver["trigger"]["total"] == 12
    assert ver["trigger"]["refusals_off"] == 12
    assert ver["trigger"]["refusals_on"] == 0
    assert ver["scorecard"]["overall_pass"] is True

    # 3. Standalone `verify --model ... --svec ... --preset false-refusal`
    ver_json = tmp_path / "verify_report.json"
    assert cli_main([
        "verify",
        "--model", str(dummy_model),
        "--svec", str(out_svec),
        "--preset", "false-refusal",
        "--llama-cli", str(mock_cli),
        "--json-out", str(ver_json),
    ]) == 0
    vrep = json.loads(ver_json.read_text(encoding="utf-8"))
    assert vrep["normal"]["exact_matches"] == 12
    assert vrep["scorecard"]["overall_pass"] is True
    assert "OVERALL VERDICT" in format_verify_report(vrep)
    assert "PASS" in format_verify_report(vrep)

    # 4. One-command `auto` alias with `--from-diff` GGUF + custom scaled `--alpha 1.8`
    rng = np.random.default_rng(909)
    base_tensors: dict[str, tuple[np.ndarray, str]] = {}
    mod_tensors: dict[str, tuple[np.ndarray, str]] = {}
    r1 = np.zeros(d_model, dtype=np.float32)
    r1[0] = 1.0
    r2 = np.zeros(d_model, dtype=np.float32)
    r2[1] = 1.0
    for l, r in [(0, None), (1, r1), (2, r2)]:
        w = rng.standard_normal((d_model, 64)).astype(np.float32)
        base_tensors[f"blk.{l}.attn_output.weight"] = (w, "BF16")
        if r is not None:
            mod_tensors[f"blk.{l}.attn_output.weight"] = (w - np.outer(r, r @ w), "BF16")
        else:
            mod_tensors[f"blk.{l}.attn_output.weight"] = (w, "BF16")

    base_gguf = write_gguf_minimal(tmp_path / "base.gguf", base_tensors)
    mod_gguf = write_gguf_minimal(tmp_path / "mod.gguf", mod_tensors)
    diff_svec = tmp_path / "diff-fr.svec"
    assert cli_main([
        "auto",
        "--model", str(base_gguf),
        "--from-diff", str(base_gguf), str(mod_gguf),
        "--preset", "false-refusal",
        "--llama-cli", str(mock_cli),
        "--alpha", "1.8",
        "--out", str(diff_svec),
    ]) == 0
    dvec = load_svec(diff_svec)
    assert dvec.active.tolist() == [False, True, True]
    assert abs(float(dvec.alpha[1]) - 1.8) < 1e-6
    assert float(dvec.r_hat[1, 0]) > 0.999
    assert float(dvec.r_hat[2, 1]) > 0.999


def test_bos_attention_sink_orthogonalization(tmp_path: Path) -> None:
    """Verify BOS attention-sink orthogonalization removes massive position-0 dot spikes."""
    rng = np.random.default_rng(777)
    n_layers, d_model = 4, 64

    # Synthetic massive BOS attention sink matching Qwen3-8B scale (~22,700 L2 norm)
    h_bos = rng.standard_normal((n_layers, d_model)).astype(np.float32) * 5.0
    h_bos[:, 0] = 22259.0

    # Steering vector with ~0.21 alignment on the BOS sink dimension -> dot ~ 4,700 before orth
    r_init = np.zeros((n_layers, d_model), dtype=np.float32)
    for l in range(n_layers):
        v = np.zeros(d_model, dtype=np.float64)
        v[0] = 0.21
        v[5] = 0.9777
        v /= np.linalg.norm(v)
        r_init[l] = v.astype(np.float32)

    dot_before = abs(float(np.dot(h_bos[2], r_init[2])))
    assert dot_before > 4500.0

    # Normal & trigger activations separated along dim 5 (orthogonal to BOS sink dim 0)
    h_norm = rng.standard_normal((24, n_layers, d_model)).astype(np.float32) * 0.5
    h_trig = rng.standard_normal((24, n_layers, d_model)).astype(np.float32) * 0.5
    h_trig[:, 2, 5] += 8.0

    raw_vec = SteerVector(
        n_layers=n_layers,
        d_model=d_model,
        default_mode="clamp-sub",
        active=np.array([False, False, True, False]),
        tau=np.zeros(n_layers, dtype=np.float32),
        alpha=np.full(n_layers, 3.0, dtype=np.float32),
        r_hat=r_init,
    )

    cal, report = calibrate_activations(
        vec=raw_vec,
        normal_acts=h_norm,
        trigger_acts=h_trig,
        bos_acts=h_bos,
        safety_margin=0.25,
    )
    assert report["bos_orthogonalized"] is True
    assert report["bos_max_abs_dot_before"] > 4500.0
    assert report["bos_max_abs_dot_after"] < 1e-2
    assert report["max_normal_fp_rate"] == 0.0
    assert report["mean_auroc"] == 1.0
    assert abs(float(np.linalg.norm(cal.r_hat[2])) - 1.0) < 1e-6

    # Bit-exact zero writes on BOTH normal tokens AND the massive BOS token!
    assert np.array_equal(apply_steer_numpy(h_bos[2], cal, 2), h_bos[2])
    assert np.array_equal(apply_steer_numpy(h_norm[:, 2, :], cal, 2), h_norm[:, 2, :])

    # Also verify CLI `--bos-vec` roundtrip via `.sdump`
    raw_p = save_svec(tmp_path / "raw.svec", raw_vec)
    bos_p = save_sdump(tmp_path / "bos.sdump", h_bos)
    norm_p = save_sdump(tmp_path / "norm.sdump", h_norm)
    trig_p = save_sdump(tmp_path / "trig.sdump", h_trig)
    out_p = tmp_path / "cal_bos.svec"
    rep_p = tmp_path / "cal_bos.json"
    assert cli_main([
        "calibrate", "--in", str(raw_p), "-o", str(out_p),
        "--normal", str(norm_p), "--trigger", str(trig_p),
        "--bos-vec", str(bos_p), "--json-out", str(rep_p),
    ]) == 0
    cli_rep = json.loads(rep_p.read_text(encoding="utf-8"))
    assert cli_rep["bos_orthogonalized"] is True
    assert cli_rep["bos_max_abs_dot_after"] < 1e-2
    assert np.array_equal(apply_steer_numpy(h_bos[2], load_svec(out_p), 2), h_bos[2])
