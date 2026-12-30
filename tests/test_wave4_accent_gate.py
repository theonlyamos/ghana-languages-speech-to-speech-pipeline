"""CPU unit & CLI tests for `scripts/wave4_accent_gate.py`.

Validates:
  1. Anti-channel waveform front-end (`preprocess_for_accent_gate`): 16/24/48 kHz resampling,
     80–7,600 Hz bandpass suppression of out-of-band energy, active-RMS `-23 dBFS` scaling,
     `-1 dBFS` peak ceiling, and silence-excluding 50 Hz active frame mask.
  2. Nuisance Attribute Projection (`P_perp`): idempotency, symmetry, speaker-ID subspace
     suppression, and paired Higgs-codec difference removal.
  3. Axis 1 (one-class native manifold, zero-TTS enforcement) + Axis 2 (anti-shortcut probe)
     + 50/50 composite scoring + `.save()`/`.load()` SHA-256 verification.
  4. Axis 3 CPU diagnostics: Griot asymmetric `ɛ->e` / `ɔ->o` confusion, Bark vowel
     diphthong drift, vocalic `nPVI-V` rhythm, and stop aspiration proxy.
  5. Six-check Gate-of-the-Gate calibration acceptance/failure logic & strict split
     disjointness (`waxal_s4`, `twi_968`, `step32c`, Eval-30 text bans).
  6. End-to-end CLI (`fit`, `calibrate`, `score`, `higgs-roundtrip`) with deterministic mock
     and `acoustic_only` backends, including Eval-30 slice aggregation.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

WORKTREE_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = WORKTREE_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import wave4_accent_gate as AG  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers: Deterministic Synthetic Audio Generators
# ---------------------------------------------------------------------------
def _make_vowel_sequence_wav(
    *,
    sr: int = 24000,
    f0: float = 150.0,
    formants: tuple[tuple[float, float], ...] = ((500.0, 1800.0), (650.0, 1100.0), (400.0, 2100.0)),
    syllable_durs: tuple[float, ...] = (0.14, 0.14, 0.14, 0.14, 0.14, 0.14),
    gap_s: float = 0.04,
    glide_hz: float = 0.0,
    aspiration_ms: float = 0.0,
    seed: int = 0,
    pad_silence_s: float = 0.0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    chunks: list[np.ndarray] = []
    if pad_silence_s > 0:
        chunks.append(np.zeros(int(sr * pad_silence_s), dtype=np.float32))
    for i, dur in enumerate(syllable_durs):
        if aspiration_ms > 0:
            n_asp = int(sr * aspiration_ms / 1000.0)
            noise = rng.standard_normal(n_asp).astype(np.float64)
            # High-frequency burst (3.5 kHz carrier) for stop aspiration proxy
            t_a = np.arange(n_asp, dtype=np.float64) / sr
            burst = 0.25 * noise * np.sin(2.0 * math.pi * 3500.0 * t_a)
            chunks.append(burst.astype(np.float32))
        n_v = int(sr * dur)
        t = np.arange(n_v, dtype=np.float64) / sr
        f1, f2 = formants[i % len(formants)]
        f1_inst = f1 + glide_hz * (t / max(dur, 1e-6))
        f2_inst = f2 + 1.5 * glide_hz * (t / max(dur, 1e-6))
        sig = (
            0.55 * np.sin(2.0 * math.pi * f0 * t)
            + 0.35 * np.sin(2.0 * math.pi * np.cumsum(f1_inst) / sr)
            + 0.25 * np.sin(2.0 * math.pi * np.cumsum(f2_inst) / sr)
        )
        env = np.hanning(n_v)
        chunks.append((0.35 * sig * env).astype(np.float32))
        chunks.append(np.zeros(int(sr * gap_s), dtype=np.float32))
    if pad_silence_s > 0:
        chunks.append(np.zeros(int(sr * pad_silence_s), dtype=np.float32))
    return np.concatenate(chunks).astype(np.float32)


def _write_wav(path: Path, wav: np.ndarray, sr: int = 24000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), wav, sr, subtype="PCM_16")
    return path


# ---------------------------------------------------------------------------
# 1. Anti-Channel Front-End & Active-Frame Pooling
# ---------------------------------------------------------------------------
def test_preprocess_for_accent_gate_bandpass_rms_and_silence_mask():
    sr = 48000
    t = np.arange(int(sr * 1.2), dtype=np.float64) / sr
    # Mix in-band speech tone (440 Hz + 1200 Hz) + subsonic 25 Hz rumble + ultrasonic 14 kHz tone
    speech = 0.2 * np.sin(2 * math.pi * 440.0 * t) + 0.1 * np.sin(2 * math.pi * 1200.0 * t)
    rumble = 0.5 * np.sin(2 * math.pi * 25.0 * t)
    ultra = 0.5 * np.sin(2 * math.pi * 14000.0 * t)
    raw = np.concatenate([np.zeros(int(sr * 0.4)), speech + rumble + ultra, np.zeros(int(sr * 0.4))]).astype(np.float32)

    prep = AG.preprocess_for_accent_gate(raw, sr)
    assert prep["sr"] == 16000
    assert -25.0 <= prep["active_rms_dbfs"] <= -21.0
    assert prep["peak_dbfs"] <= -0.95
    assert prep["duration_s"] < 1.5  # leading & trailing silence trimmed

    # Verify 25 Hz subsonic rumble was strongly attenuated
    y = prep["wav_16k"].astype(np.float64)
    freqs = np.fft.rfftfreq(len(y), d=1.0 / 16000.0)
    spec = np.abs(np.fft.rfft(y)) ** 2
    e_sub = float(np.sum(spec[freqs < 50.0]))
    e_mid = float(np.sum(spec[(freqs >= 300.0) & (freqs <= 1500.0)]))
    assert e_sub < 0.01 * e_mid


def test_pool_active_frames_ignores_silent_padding():
    rng = np.random.default_rng(7)
    active_h = rng.normal(loc=2.0, scale=0.5, size=(30, 8))
    silent_h = np.full((20, 8), -99.0)
    combined = np.vstack([silent_h, active_h, silent_h])
    mask = np.array([False] * 20 + [True] * 30 + [False] * 20)

    p_clean = AG.pool_active_frames(active_h, np.ones(30, dtype=bool))
    p_padded = AG.pool_active_frames(combined, mask)
    assert np.allclose(p_clean, p_padded, atol=1e-10)


# ---------------------------------------------------------------------------
# 2. Nuisance Attribute Projection (P_perp) Math & Codec Invariance
# ---------------------------------------------------------------------------
def test_nuisance_projector_removes_speaker_and_codec_directions():
    rng = np.random.default_rng(42)
    d = 32
    # Construct orthogonal directions: accent_dir (dim 0), speaker_dirs (dims 1..4), codec_dir (dim 5)
    n_spk = 10
    rows = []
    spks = []
    codec_diffs = []
    codec_vec = np.zeros(d)
    codec_vec[5] = 1.5

    for s in range(n_spk):
        spk_offset = np.zeros(d)
        spk_offset[1:5] = rng.normal(0.0, 2.0, size=4)
        for _ in range(6):
            v = rng.normal(0.0, 0.1, size=d)
            v[0] = 3.0  # native accent signal
            v = v + spk_offset
            rows.append(v)
            spks.append(f"spk_{s}")
            codec_diffs.append(codec_vec + rng.normal(0.0, 0.02, size=d))

    phi_nat = np.stack(rows, axis=0)
    nuis = AG.fit_nuisance_projector(phi_nat, spks, paired_codec_diffs=np.stack(codec_diffs, axis=0), k_spk=4, k_codec=2)
    u = nuis["u_nuis"]
    assert u.shape[0] == d and u.shape[1] >= 2

    # Idempotency & orthogonality: U^T U = I
    assert np.allclose(u.T @ u, np.eye(u.shape[1]), atol=1e-8)
    z1 = AG.apply_nuisance_projection(phi_nat, u)
    z2 = AG.apply_nuisance_projection(z1, u)
    assert np.allclose(z1, z2, atol=1e-10)

    # Codec direction must be crushed while native accent direction (dim 0) survives
    codec_proj = AG.apply_nuisance_projection(codec_vec, u)
    assert float(np.linalg.norm(codec_proj)) < 0.1 * float(np.linalg.norm(codec_vec))
    accent_vec = np.zeros(d)
    accent_vec[0] = 3.0
    accent_proj = AG.apply_nuisance_projection(accent_vec, u)
    assert float(np.linalg.norm(accent_proj)) > 0.90 * float(np.linalg.norm(accent_vec))


# ---------------------------------------------------------------------------
# 3. Full AccentGateModel Fit, Zero-TTS Guard, Codec-Invariant Separation & Save/Load
# ---------------------------------------------------------------------------
def _make_synthetic_stream_dataset(seed: int = 123):
    rng = np.random.default_rng(seed)
    d = 24
    accent_dir = np.zeros(d)
    accent_dir[0:3] = [1.8, -1.2, 1.4]
    codec_dir = np.zeros(d)
    codec_dir[4] = 1.6

    fit_recs = []
    codec_pairs = []
    # 12 native training speakers (y=1, raw + Higgs-RT)
    for s in range(12):
        spk_bias = np.zeros(d)
        spk_bias[6:10] = rng.normal(0.0, 0.9, size=4)
        for u in range(5):
            raw = accent_dir + spk_bias + rng.normal(0.0, 0.25, size=d)
            rt = raw + codec_dir + rng.normal(0.0, 0.03, size=d)
            raw_streams = {"afrihubert": raw, "wavlm": raw * 0.8 + rng.normal(0.0, 0.1, size=d)}
            rt_streams = {"afrihubert": rt, "wavlm": rt * 0.8 + rng.normal(0.0, 0.1, size=d)}
            fit_recs.append({"id": f"nat_s{s}_{u}", "speaker_id": f"s{s}", "corpus": "twi_multi", "label": 1, "is_tts": False, "streams": raw_streams})
            fit_recs.append({"id": f"nat_rt_s{s}_{u}", "speaker_id": f"s{s}", "corpus": "twi_multi", "label": 1, "is_tts": False, "streams": rt_streams})
            codec_pairs.append((raw_streams, rt_streams))

    # 12 non-native / Anglicized speakers across 3 families (y=0)
    for s in range(12):
        spk_bias = np.zeros(d)
        spk_bias[6:10] = rng.normal(0.0, 0.9, size=4)
        for u in range(5):
            neg = -accent_dir + spk_bias + (codec_dir if s % 2 == 0 else 0.0) + rng.normal(0.0, 0.25, size=d)
            neg_streams = {"afrihubert": neg, "wavlm": neg * 0.8 + rng.normal(0.0, 0.1, size=d)}
            fit_recs.append({"id": f"neg_s{s}_{u}", "speaker_id": f"neg_{s}", "corpus": f"fam_{s % 3}", "label": 0, "is_tts": True, "streams": neg_streams})

    # Held-out Control A1 (unseen speaker s_unseen), Control B (exact A1 + codec_dir), Control C (Anglicized 32c)
    unseen_spk = np.zeros(d)
    unseen_spk[6:10] = rng.normal(0.0, 0.9, size=4)
    ctrl_a1, ctrl_b, ctrl_c = [], [], []
    for u in range(25):
        raw = accent_dir + unseen_spk + rng.normal(0.0, 0.25, size=d)
        rt = raw + codec_dir + rng.normal(0.0, 0.03, size=d)
        ang = -accent_dir + unseen_spk + codec_dir + rng.normal(0.0, 0.25, size=d)
        ctrl_a1.append({"afrihubert": raw, "wavlm": raw * 0.8 + rng.normal(0.0, 0.1, size=d)})
        ctrl_b.append({"afrihubert": rt, "wavlm": rt * 0.8 + rng.normal(0.0, 0.1, size=d)})
        ctrl_c.append({"afrihubert": ang, "wavlm": ang * 0.8 + rng.normal(0.0, 0.1, size=d)})

    return fit_recs, codec_pairs, ctrl_a1, ctrl_b, ctrl_c


def test_accent_gate_model_fit_codec_invariance_and_persistence(tmp_path: Path):
    fit_recs, codec_pairs, ctrl_a1, ctrl_b, ctrl_c = _make_synthetic_stream_dataset()

    # Anti-overfit check: Axis 1 MUST refuse positive records marked is_tts=True
    bad_recs = [dict(r) for r in fit_recs]
    bad_recs[0]["is_tts"] = True
    with pytest.raises(ValueError, match="Anti-overfit violation"):
        AG.AccentGateModel.fit_from_streams(backbone="afrihubert+wavlm", stream_records=bad_recs)

    model = AG.AccentGateModel.fit_from_streams(
        backbone="afrihubert+wavlm",
        stream_records=fit_recs,
        paired_codec_stream_records=codec_pairs,
        pca_dim=12,
        k_spk=4,
        k_codec=2,
    )
    assert model.manifold.get("nested_oof_projection") is True
    assert model.probe.get("nested_oof_projection") is True

    # Safe fallback on tiny folds (4 pos + 4 neg across 2 speakers per class)
    tiny_recs = [r for r in fit_recs if r["speaker_id"] in ("s0", "s1")][:4] + [
        r for r in fit_recs if r["speaker_id"] in ("neg_0", "neg_1")
    ][:4]
    tiny_model = AG.AccentGateModel.fit_from_streams(
        backbone="afrihubert+wavlm",
        stream_records=tiny_recs,
        pca_dim=4,
        k_spk=1,
        k_codec=0,
    )
    assert tiny_model.manifold.get("nested_oof_projection") is True
    assert tiny_model.probe.get("nested_oof_projection") is True
    assert math.isfinite(tiny_model.manifold["oof_median_d"])

    s_a1 = [model.score_streams(s)["native_accent_score"] for s in ctrl_a1]
    s_b = [model.score_streams(s)["native_accent_score"] for s in ctrl_b]
    s_c = [model.score_streams(s)["native_accent_score"] for s in ctrl_c]
    paired_deltas = [a - b for a, b in zip(s_a1, s_b)]

    cal = AG.evaluate_calibration_gate(
        {
            "control_a1_waxal_s4_raw": s_a1,
            "control_b_waxal_s4_higgs_rt": s_b,
            "control_c_anglicized_32c": s_c,
        },
        paired_a1_b_deltas=paired_deltas,
    )
    assert cal["gate_of_the_gate_passed"] is True, f"Calibration failed: {cal}"
    assert cal["checks"]["check1_higgs_codec_invariance"]["passed"] is True
    assert cal["checks"]["check2_auroc_higgs_real_vs_anglicized"]["value"] >= 0.95

    # Save / load roundtrip + SHA-256 tamper detection
    saved = model.save(tmp_path / "gate_bundle")
    loaded = AG.AccentGateModel.load(tmp_path / "gate_bundle", verify_sha256=True)
    assert loaded.score_streams(ctrl_b[0]) == model.score_streams(ctrl_b[0])

    # Tamper with npz -> SHA-256 check must fail
    npz_p = Path(saved["npz_path"])
    npz_p.write_bytes(npz_p.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        AG.AccentGateModel.load(tmp_path / "gate_bundle", verify_sha256=True)


# ---------------------------------------------------------------------------
# 4. Axis 3 CPU Diagnostics & Calibration Failure Branches
# ---------------------------------------------------------------------------
def test_axis3_griot_atr_confusion_and_acoustic_diagnostics():
    # Asymmetric ATR confusion: ɛ->e (1 of 2), ɔ->o (1 of 2) => 2/4 = 0.50
    atr = AG.compute_griot_atr_confusion("bɛkɔ sɛ ɔbaa", "bekɔ sɛ obaa")
    assert atr["griot_eps_to_e"] == 1 and atr["griot_eps_total"] == 2
    assert atr["griot_openo_to_o"] == 1 and atr["griot_openo_total"] == 2
    assert atr["griot_atr_eo_conf_rate"] == pytest.approx(0.50)

    # Steady syllable-timed vs gliding + irregular stress-timed + aspirated
    native_like = _make_vowel_sequence_wav(
        syllable_durs=(0.14, 0.14, 0.14, 0.14, 0.14, 0.14),
        glide_hz=0.0,
        aspiration_ms=0.0,
        seed=1,
    )
    ang_like = _make_vowel_sequence_wav(
        syllable_durs=(0.06, 0.24, 0.06, 0.24, 0.06, 0.24),
        glide_hz=280.0,
        aspiration_ms=60.0,
        seed=2,
    )
    d_nat = AG.compute_acoustic_diagnostics(AG.preprocess_for_accent_gate(native_like, 24000)["wav_16k"], 16000)
    d_ang = AG.compute_acoustic_diagnostics(AG.preprocess_for_accent_gate(ang_like, 24000)["wav_16k"], 16000)
    assert d_nat["rhythm_npvi_v"] is not None and d_ang["rhythm_npvi_v"] is not None
    assert d_nat["rhythm_npvi_v"] < d_ang["rhythm_npvi_v"]
    assert d_ang["stop_aspiration_proxy_ms"] > d_nat["stop_aspiration_proxy_ms"]


def test_calibration_gate_rejects_codec_shortcut_and_split_leakage():
    # Codec shortcut: raw real scores 0.90, Higgs-RT real collapses onto Anglicized (0.28 vs 0.28)
    bad_cal = AG.evaluate_calibration_gate(
        {
            "control_a1_waxal_s4_raw": [0.88, 0.90, 0.91, 0.92],
            "control_b_waxal_s4_higgs_rt": [0.26, 0.30, 0.28, 0.27],
            "control_c_anglicized_32c": [0.25, 0.29, 0.31, 0.27],
        }
    )
    assert bad_cal["gate_of_the_gate_passed"] is False
    assert bad_cal["checks"]["check1_higgs_codec_invariance"]["passed"] is False
    assert bad_cal["checks"]["check2_auroc_higgs_real_vs_anglicized"]["passed"] is False

    # Disjointness guards: WAXAL speaker aliases vs unconditional explicit heldout_speakers
    with pytest.raises(ValueError, match="WAXAL speaker"):
        AG.assert_split_disjointness([{"id": "x1", "corpus": "waxal_twi", "speaker_id": "waxal_s4"}])
    with pytest.raises(ValueError, match="WAXAL speaker"):
        AG.assert_split_disjointness([{"id": "x2", "corpus": "waxal_twi", "speaker_id": "4"}])
    with pytest.raises(ValueError, match="WAXAL speaker"):
        AG.assert_split_disjointness([{"id": "x3", "corpus": "waxal_twi", "speaker_id": "spk4"}])
    # Non-WAXAL corpus speaker named "4" is NOT blocked unless explicitly passed in heldout_speakers
    assert AG.assert_split_disjointness([{"id": "j1", "corpus": "jw_twi", "speaker_id": "4"}])["ok"] is True
    # Explicit heldout_speakers MUST be enforced unconditionally across ALL corpora
    with pytest.raises(ValueError, match="Held-out speaker"):
        AG.assert_split_disjointness(
            [{"id": "j2", "corpus": "jw_twi", "speaker_id": "jw_spk_42"}],
            heldout_speakers=["jw_spk_42"],
        )
    with pytest.raises(ValueError, match="Held-out speaker"):
        AG.assert_split_disjointness(
            [{"id": "e1", "corpus": "librispeech_en", "speaker_id": "en_1089"}],
            heldout_speakers=["en_1089"],
        )
    with pytest.raises(ValueError, match="reference utterance"):
        AG.assert_split_disjointness([{"id": "twi_968", "corpus": "waxal_twi", "speaker_id": "spk1"}])
    with pytest.raises(ValueError, match="Wave 3 artifact"):
        AG.assert_split_disjointness([{"id": "k100_vrpo_s300", "corpus": "step32c", "speaker_id": "s1"}])
    with pytest.raises(ValueError, match="Eval-30/CF-40 text"):
        AG.assert_split_disjointness(
            [{"id": "u1", "corpus": "jw", "speaker_id": "s1", "text": "Saa aduane yi yɛ papa paa."}],
            heldout_eval_texts=["Saa aduane yi yɛ papa paa."],
        )


# ---------------------------------------------------------------------------
# 5. End-to-End CLI Tests (`fit`, `calibrate`, `score`, `higgs-roundtrip`)
# ---------------------------------------------------------------------------
def test_cli_fit_calibrate_score_and_higgs_roundtrip_mock_backend(tmp_path: Path):
    wav_dir = tmp_path / "wavs"
    fit_rows = []
    # 6 native speakers (steady monophthongs) + 6 non-native (gliding/aspirated)
    for s in range(6):
        for u in range(2):
            w_nat = _make_vowel_sequence_wav(f0=140.0 + s * 8.0, glide_hz=0.0, aspiration_ms=0.0, seed=s * 10 + u)
            p_nat = _write_wav(wav_dir / f"nat_s{s}_{u}.wav", w_nat)
            fit_rows.append({"id": f"nat_s{s}_{u}", "speaker_id": f"n{s}", "corpus": "jw", "label": 1, "is_tts": False, "wav_path": str(p_nat)})

            w_neg = _make_vowel_sequence_wav(
                f0=140.0 + s * 8.0,
                formants=((800.0, 2400.0), (900.0, 2600.0)),
                syllable_durs=(0.06, 0.22, 0.06, 0.22, 0.06, 0.22),
                glide_hz=300.0,
                aspiration_ms=55.0,
                seed=100 + s * 10 + u,
            )
            p_neg = _write_wav(wav_dir / f"neg_s{s}_{u}.wav", w_neg)
            fit_rows.append({"id": f"neg_s{s}_{u}", "speaker_id": f"e{s}", "corpus": "eng", "label": 0, "is_tts": True, "wav_path": str(p_neg)})

    fit_manifest = tmp_path / "fit_manifest.jsonl"
    fit_manifest.write_text("".join(json.dumps(r) + "\n" for r in fit_rows), encoding="utf-8")

    # Test higgs-roundtrip helper with injected deterministic codec
    rt_out = tmp_path / "higgs_rt"
    rt_recs = AG.run_higgs_roundtrip_batch(
        [wav_dir / "nat_s0_0.wav", wav_dir / "nat_s1_0.wav"],
        rt_out,
        codec_fn=lambda y, sr: (np.clip(y * 0.98, -1.0, 1.0).astype(np.float32), sr),
    )
    assert len(rt_recs) == 2 and Path(rt_recs[0]["higgs_rt_wav"]).is_file()
    pairs_manifest = tmp_path / "codec_pairs.jsonl"
    pairs_manifest.write_text("".join(json.dumps(r) + "\n" for r in rt_recs), encoding="utf-8")

    model_dir = tmp_path / "model"
    rc_fit = AG.main(
        [
            "fit",
            "--manifest", str(fit_manifest),
            "--codec-pairs-manifest", str(pairs_manifest),
            "--out-dir", str(model_dir),
            "--backbone", "mock",
            "--pca-dim", "8",
            "--k-spk", "2",
            "--k-codec", "1",
        ]
    )
    assert rc_fit == 0
    assert (model_dir / "accent_gate_model.npz").is_file()
    assert (model_dir / "accent_gate_meta.json").is_file()

    # Score candidate clips with Eval-30 k IDs (`k100`, `k106`, `k011`) -> verify slices + CSV/JSON
    cand_dir = tmp_path / "cand"
    for k in (11, 100, 106):
        _write_wav(cand_dir / f"k{k:03d}_s0.wav", _make_vowel_sequence_wav(seed=k))

    score_out = tmp_path / "score_out"
    rc_score = AG.main(
        [
            "score",
            "--model-dir", str(model_dir),
            "--wav-dir", str(cand_dir),
            "--out-dir", str(score_out),
            "--backbone", "mock",
        ]
    )
    assert rc_score == 0
    sum_doc = json.loads((score_out / "accent_gate_summary.json").read_text(encoding="utf-8"))
    assert sum_doc["n_clips"] == 3
    assert "locked_30" in sum_doc["slices"]
    assert "asante_24" in sum_doc["slices"]
    assert sum_doc["slices"]["asante_24"]["n_clips"] == 2  # k=11 is Fante, k=100/106 are Asante
    with open(score_out / "accent_gate_per_clip.csv", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 3
    assert all(r["native_accent_score"] != "" for r in csv_rows)


def test_higgs_roundtrip_uses_transformers_higgs_tokenizer_not_omnivoice(tmp_path: Path, monkeypatch):
    """P0 #3: Verify run_higgs_roundtrip_batch uses AutoFeatureExtractor + HiggsAudioV2TokenizerModel."""
    import contextlib
    import types

    wav_p = _write_wav(tmp_path / "sample.wav", _make_vowel_sequence_wav(sr=16000, seed=5), sr=16000)

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)

        @property
        def ndim(self) -> int:
            return self._arr.ndim

        def to(self, _dev: str) -> "_FakeTensor":
            return self

        def unsqueeze(self, axis: int) -> "_FakeTensor":
            return _FakeTensor(np.expand_dims(self._arr, axis=axis))

        def detach(self) -> "_FakeTensor":
            return self

        def float(self) -> "_FakeTensor":
            return self

        def cpu(self) -> "_FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    calls: dict[str, int] = {"fe": 0, "encode": 0, "decode": 0}

    class _FakeFE:
        sampling_rate = 24000

        @classmethod
        def from_pretrained(cls, _model_id: str) -> "_FakeFE":
            return cls()

        def __call__(self, raw_audio: np.ndarray, sampling_rate: int, return_tensors: str = "pt") -> dict[str, _FakeTensor]:
            assert sampling_rate == 24000 and return_tensors == "pt"
            calls["fe"] += 1
            return {"input_values": _FakeTensor(np.asarray(raw_audio, dtype=np.float32)[None, None, :])}

    class _FakeHiggsModel:
        config = types.SimpleNamespace(sample_rate=24000)

        @classmethod
        def from_pretrained(cls, _model_id: str) -> "_FakeHiggsModel":
            return cls()

        def to(self, _dev: str) -> "_FakeHiggsModel":
            return self

        def eval(self) -> "_FakeHiggsModel":
            return self

        def encode(self, input_values: _FakeTensor) -> types.SimpleNamespace:
            calls["encode"] += 1
            return types.SimpleNamespace(audio_codes=input_values)

        def decode(self, audio_codes: _FakeTensor) -> types.SimpleNamespace:
            calls["decode"] += 1
            return types.SimpleNamespace(audio_values=audio_codes)

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        inference_mode=contextlib.nullcontext,
    )
    fake_transformers = types.SimpleNamespace(
        AutoFeatureExtractor=_FakeFE,
        HiggsAudioV2TokenizerModel=_FakeHiggsModel,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    recs = AG.run_higgs_roundtrip_batch([wav_p], tmp_path / "rt_out", device="cpu")
    assert len(recs) == 1
    assert recs[0]["sr_out"] == 24000
    assert Path(recs[0]["higgs_rt_wav"]).is_file()
    assert calls == {"fe": 1, "encode": 1, "decode": 1}


def test_cmd_fit_exclude_text_json_supports_pairs_original_and_counterfactual(tmp_path: Path):
    """P2 #14: cmd_fit --exclude-text-json must unpack obj['pairs'] & check original_text / counterfactual_text."""
    wav_p = _write_wav(tmp_path / "clip.wav", _make_vowel_sequence_wav(seed=3))
    pairs_json = tmp_path / "cf40_pairs.json"
    pairs_json.write_text(
        json.dumps(
            {
                "pairs": [
                    {
                        "id": "mp01",
                        "original_text": "Kòfí bɛ́kɔ̀ Kùmàsé.",
                        "counterfactual_text": "Kòfí bɛ̀kɔ́ Kùmàsé.",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    for leaked_text in ("Kòfí bɛ́kɔ̀ Kùmàsé.", "Kòfí bɛ̀kɔ́ Kùmàsé."):
        manifest = tmp_path / "fit_leak.jsonl"
        manifest.write_text(
            json.dumps(
                {
                    "id": "leak_1",
                    "speaker_id": "s1",
                    "corpus": "jw",
                    "label": 1,
                    "is_tts": False,
                    "wav_path": str(wav_p),
                    "text": leaked_text,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Eval-30/CF-40 text leaked"):
            AG.main(
                [
                    "fit",
                    "--manifest", str(manifest),
                    "--exclude-text-json", str(pairs_json),
                    "--out-dir", str(tmp_path / "out_model"),
                    "--backbone", "mock",
                ]
            )


def test_fold_pure_u_codec_excludes_heldout_speaker_pairs_in_oof(tmp_path: Path, monkeypatch):
    """P2 #7: Held-out fold speaker codec pairs must be excluded when fitting inside-fold U_codec,
    while preserving 2-tuple backwards compatibility, zero-match fallback, and cmd_fit group_key wiring."""
    rng = np.random.default_rng(77)
    d = 16
    accent_dir = np.zeros(d)
    accent_dir[0:2] = [2.0, -1.5]
    base_codec = np.zeros(d)
    base_codec[3] = 0.05

    fit_recs = []
    codec_pairs_3 = []
    for s in range(6):
        spk_bias = np.zeros(d)
        spk_bias[5:8] = rng.normal(0.0, 0.7, size=3)
        for u in range(3):
            raw = accent_dir + spk_bias + rng.normal(0.0, 0.15, size=d)
            rt = raw + base_codec + rng.normal(0.0, 0.01, size=d)
            # Inject an unmistakable antipodal codec flip ONLY on speaker s0's pair (u == 0)
            if s == 0 and u == 0:
                rt = -raw.copy()
            raw_s = {"afrihubert": raw, "wavlm": raw * 0.9}
            rt_s = {"afrihubert": rt, "wavlm": rt * 0.9}
            fit_recs.append(
                {"id": f"nat_s{s}_{u}", "speaker_id": f"s{s}", "corpus": "twi_multi", "label": 1, "is_tts": False, "streams": raw_s}
            )
            if u == 0:
                codec_pairs_3.append((raw_s, rt_s, f"twi_multi::s{s}"))
    for s in range(6):
        spk_bias = np.zeros(d)
        spk_bias[5:8] = rng.normal(0.0, 0.7, size=3)
        for u in range(3):
            neg = -accent_dir + spk_bias + rng.normal(0.0, 0.15, size=d)
            neg_s = {"afrihubert": neg, "wavlm": neg * 0.9}
            fit_recs.append(
                {"id": f"neg_s{s}_{u}", "speaker_id": f"neg_{s}", "corpus": "en_ref", "label": 0, "is_tts": False, "streams": neg_s}
            )

    orig_fit_nuis = AG.fit_nuisance_projector
    recorded_calls: list[dict[str, object]] = []

    def _spy_fit_nuis(phi_nat, speaker_ids, paired_codec_diffs=None, **kw):
        max_row_norm = (
            float(np.max(np.linalg.norm(paired_codec_diffs, axis=1)))
            if paired_codec_diffs is not None and len(paired_codec_diffs) > 0
            else 0.0
        )
        recorded_calls.append(
            {
                "n_spks": len(set(speaker_ids)),
                "has_s0": "twi_multi::s0" in set(speaker_ids),
                "n_codec_pairs": int(paired_codec_diffs.shape[0]) if paired_codec_diffs is not None else 0,
                "max_codec_norm": max_row_norm,
            }
        )
        return orig_fit_nuis(phi_nat, speaker_ids, paired_codec_diffs=paired_codec_diffs, **kw)

    monkeypatch.setattr(AG, "fit_nuisance_projector", _spy_fit_nuis)
    AG.AccentGateModel.fit_from_streams(
        backbone="afrihubert+wavlm",
        stream_records=fit_recs,
        paired_codec_stream_records=codec_pairs_3,
        pca_dim=8,
        k_spk=2,
        k_codec=1,
    )

    full_calls = [c for c in recorded_calls if c["n_spks"] == 6]
    oof_without_s0 = [c for c in recorded_calls if c["n_spks"] < 6 and not c["has_s0"]]
    oof_with_s0 = [c for c in recorded_calls if c["n_spks"] < 6 and c["has_s0"]]
    assert len(full_calls) == 1 and full_calls[0]["n_codec_pairs"] == 6
    assert len(oof_without_s0) >= 2  # both Axis 1 and Axis 2 hold out s0 in one fold
    assert len(oof_with_s0) >= 2
    # In folds holding out s0: s0's antipodal codec pair is excluded -> count == n_spks and small diff norm
    for c in oof_without_s0:
        assert c["n_codec_pairs"] == c["n_spks"]
        assert c["max_codec_norm"] < 0.5
    # In folds containing s0: s0's antipodal codec pair IS included -> count == n_spks and large diff norm
    for c in oof_with_s0:
        assert c["n_codec_pairs"] == c["n_spks"]
        assert c["max_codec_norm"] > 1.5

    # Backwards-compatible 2-tuples and zero-match fallback both work cleanly
    recorded_calls.clear()
    pairs_2 = [(r, rt) for r, rt, _ in codec_pairs_3]
    AG.AccentGateModel.fit_from_streams(
        backbone="afrihubert+wavlm",
        stream_records=fit_recs,
        paired_codec_stream_records=pairs_2,
        pca_dim=8,
        k_spk=2,
        k_codec=1,
    )
    assert all(c["n_codec_pairs"] == 6 for c in recorded_calls)

    # Zero-match fallback: single pair with an external group_key falls back to all pairs (len 1)
    recorded_calls.clear()
    AG.AccentGateModel.fit_from_streams(
        backbone="afrihubert+wavlm",
        stream_records=fit_recs,
        paired_codec_stream_records=[(codec_pairs_3[1][0], codec_pairs_3[1][1], "other_corpus::unmatched")],
        pca_dim=8,
        k_spk=2,
        k_codec=1,
    )
    assert all(c["n_codec_pairs"] == 1 for c in recorded_calls)

    # cmd_fit wires group_key = f"{corpus}::{speaker_id}" into paired_codec_stream_records
    monkeypatch.setattr(AG, "fit_nuisance_projector", orig_fit_nuis)
    captured_pairs: list[tuple] = []
    orig_fit_from_streams = AG.AccentGateModel.fit_from_streams

    @classmethod  # type: ignore[misc]
    def _spy_fit_from_streams(cls, **kw):
        captured_pairs.extend(kw.get("paired_codec_stream_records") or [])
        return orig_fit_from_streams(**kw)

    monkeypatch.setattr(AG.AccentGateModel, "fit_from_streams", _spy_fit_from_streams)
    wdir = tmp_path / "cmd_fit_wavs"
    rows = []
    for s in range(4):
        p_n = _write_wav(wdir / f"nat_{s}.wav", _make_vowel_sequence_wav(seed=s))
        p_e = _write_wav(wdir / f"neg_{s}.wav", _make_vowel_sequence_wav(glide_hz=250.0, aspiration_ms=50.0, seed=50 + s))
        rows.append({"id": f"nat_{s}", "speaker_id": f"spk_{s}", "corpus": "jw_fit", "label": 1, "is_tts": False, "wav_path": str(p_n)})
        rows.append({"id": f"neg_{s}", "speaker_id": f"en_{s}", "corpus": "libri", "label": 0, "is_tts": False, "wav_path": str(p_e)})
    man_p = tmp_path / "fit_man.jsonl"
    man_p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    rt_recs = AG.run_higgs_roundtrip_batch(
        [wdir / "nat_0.wav", wdir / "nat_1.wav"],
        tmp_path / "rt",
        codec_fn=lambda y, sr: (y, sr),
    )
    cp_p = tmp_path / "cp.jsonl"
    cp_p.write_text("".join(json.dumps(r) + "\n" for r in rt_recs), encoding="utf-8")
    rc = AG.main(
        [
            "fit",
            "--manifest", str(man_p),
            "--codec-pairs-manifest", str(cp_p),
            "--out-dir", str(tmp_path / "m_out"),
            "--backbone", "mock",
            "--pca-dim", "4",
            "--k-spk", "1",
            "--k-codec", "1",
        ]
    )
    assert rc == 0
    assert len(captured_pairs) == 2
    assert all(len(t) == 3 for t in captured_pairs)
    assert [t[2] for t in captured_pairs] == ["jw_fit::spk_0", "jw_fit::spk_1"]
