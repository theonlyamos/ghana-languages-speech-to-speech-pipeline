"""CPU unit + end-to-end smoke tests for Stage 3 Wave 2 Step 2.2
(`scripts/wave2_byt5_diacritizer.py` and `stage3_wave2_step22_byt5_colab.ipynb`).

Run:
  pytest tests/test_wave2_byt5_diacritizer.py
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import nbformat
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import wave2_byt5_diacritizer as D  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers: load real minimal_pairs_40.json (disk or stage3-wave0-probes ref)
# ---------------------------------------------------------------------------
def _load_minimal_pairs_40() -> list[dict]:
    on_disk = REPO_ROOT / "results" / "stage3_eval_v2" / "minimal_pairs_40.json"
    if on_disk.is_file():
        return json.loads(on_disk.read_text(encoding="utf-8"))
    proc = subprocess.run(
        ["git", "show", "stage3-wave0-probes:results/stage3_eval_v2/minimal_pairs_40.json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return json.loads(proc.stdout)
    # Fallback minimal fixture covering all 4 linguistic categories
    return [
        {
            "id": "mp_01",
            "pair_group": "lex_01_papa_good_father",
            "category": "lexical_minimal_pair",
            "twi_text": "Saa aduane yi yɛ papa paa.",
            "target_word": "papa",
            "expected_tone_pattern": "H.H",
            "contrast_partner_id": "mp_02",
        },
        {
            "id": "mp_02",
            "pair_group": "lex_01_papa_good_father",
            "category": "lexical_minimal_pair",
            "twi_text": "Me papa kɔɔ afuom anɔpa yi.",
            "target_word": "papa",
            "expected_tone_pattern": "L.L",
            "contrast_partner_id": "mp_01",
        },
        {
            "id": "mp_17",
            "pair_group": "gram_01_da_hab_stat",
            "category": "grammatical_aspect",
            "twi_text": "Ama da ha da biara.",
            "target_word": "da",
            "expected_tone_pattern": "H",
            "contrast_partner_id": "mp_18",
        },
        {
            "id": "mp_18",
            "pair_group": "gram_01_da_hab_stat",
            "category": "grammatical_aspect",
            "twi_text": "Ama da ha seesei ara.",
            "target_word": "da",
            "expected_tone_pattern": "L",
            "contrast_partner_id": "mp_17",
        },
        {
            "id": "mp_31",
            "pair_group": "neg_03_onko_opt_neg",
            "category": "negation_polarity",
            "twi_text": "Ma ɔnkɔ fie ntɛm.",
            "target_word": "ɔnkɔ",
            "expected_tone_pattern": "L.L.H",
            "contrast_partner_id": "mp_32",
        },
        {
            "id": "mp_32",
            "pair_group": "neg_03_onko_opt_neg",
            "category": "negation_polarity",
            "twi_text": "Ɔnkɔ fie anwummerɛ yi.",
            "target_word": "ɔnkɔ",
            "expected_tone_pattern": "L.H.L",
            "contrast_partner_id": "mp_31",
        },
        {
            "id": "mp_37",
            "pair_group": "ds_02_associative_dan",
            "category": "downstep_terracing",
            "twi_text": "Kofi dan no si bepɔ no so.",
            "target_word": "Kofi dan",
            "expected_tone_pattern": "H.H.!H",
            "contrast_partner_id": "mp_38",
        },
        {
            "id": "mp_38",
            "pair_group": "ds_02_associative_dan",
            "category": "downstep_terracing",
            "twi_text": "Ɛdan kɛseɛ no si bepɔ no so.",
            "target_word": "Ɛdan kɛseɛ",
            "expected_tone_pattern": "L.H.L.H",
            "contrast_partner_id": "mp_37",
        },
    ]


def _oracle_predict_for_minimal_pairs(items: list[dict]) -> list[D.ProjectionResult]:
    """Build an exact oracle PredictionResult for every minimal-pair item."""
    out: list[D.ProjectionResult] = []
    for item in items:
        text = str(item["twi_text"])
        target = str(item["target_word"])
        exp = [tok.strip() for tok in str(item["expected_tone_pattern"]).split(".") if tok.strip()]
        tbu_pos = D.find_akan_tbu_positions(text)
        tones = ["L"] * len(tbu_pos)

        span_s, span_e = D._find_target_span(text, target)
        span_tbu_indices = [k for k, pos in enumerate(tbu_pos) if span_s <= pos < span_e]
        vowel_tbu_indices = [
            k
            for k in span_tbu_indices
            if not (
                text[tbu_pos[k]] in D.AKAN_NASALS
                and tbu_pos[k] > span_s
                and text[tbu_pos[k] - 1] in D.AKAN_VOWELS
            )
        ]

        if len(span_tbu_indices) == len(exp):
            for k, t in zip(span_tbu_indices, exp):
                tones[k] = t
        elif len(vowel_tbu_indices) == len(exp):
            for k, t in zip(vowel_tbu_indices, exp):
                tones[k] = t
            # Give coda nasals the tone of their preceding vowel
            for k in span_tbu_indices:
                if k not in vowel_tbu_indices and k > 0:
                    tones[k] = "H" if tones[k - 1] == "!H" else tones[k - 1]
        else:
            # Multi-word phrase contour: map expected contour across vowel nuclei in order
            for i, k in enumerate(vowel_tbu_indices):
                exp_idx = min(len(exp) - 1, int(i * len(exp) / max(1, len(vowel_tbu_indices))))
                tones[k] = exp[exp_idx]
            for k in span_tbu_indices:
                if k not in vowel_tbu_indices and k > 0:
                    tones[k] = "H" if tones[k - 1] == "!H" else tones[k - 1]

        toned_uni = D.apply_surface_tones(text, tones, style="unicode", strict=True)
        out.append(D.project_tones_onto_base_text(text, toned_uni, style="unicode", enforce_phonology=True))
    return out


# ---------------------------------------------------------------------------
# 1. Speaker-Disjoint Splitting & Step 2.1 Schema Loading Tests
# ---------------------------------------------------------------------------
def test_speaker_disjoint_splitting_zero_overlap_and_deterministic():
    records = D.build_synthetic_step21_dataset(n_speakers=10)
    splits1, meta1 = D.assign_speaker_disjoint_splits(records, val_ratio=0.2, test_ratio=0.2, seed=42)
    splits2, meta2 = D.assign_speaker_disjoint_splits(records, val_ratio=0.2, test_ratio=0.2, seed=42)

    assert meta1["is_speaker_disjoint"] is True
    assert meta1["speaker_overlaps"] == {}
    assert len(splits1["train"]) > 0
    assert len(splits1["val"]) > 0
    assert len(splits1["test"]) > 0
    assert sum(len(v) for v in splits1.values()) == len(records)

    # Exact speaker-set disjointness check
    tr = {r["speaker_id"] for r in splits1["train"]}
    va = {r["speaker_id"] for r in splits1["val"]}
    te = {r["speaker_id"] for r in splits1["test"]}
    assert tr.isdisjoint(va)
    assert tr.isdisjoint(te)
    assert va.isdisjoint(te)

    # Deterministic given same seed
    assert meta1["speakers"] == meta2["speakers"]
    assert [r["id"] for r in splits1["test"]] == [r["id"] for r in splits2["test"]]


def test_existing_split_respected_only_when_disjoint():
    records = D.build_synthetic_step21_dataset(n_speakers=6)
    # Assign valid speaker-disjoint splits
    for r in records:
        if r["speaker_id"] in ("spk_00", "spk_01", "spk_02", "spk_03"):
            r["split"] = "train"
        elif r["speaker_id"] == "spk_04":
            r["split"] = "dev"  # alias for val
        else:
            r["split"] = "test"
    splits_ok, meta_ok = D.assign_speaker_disjoint_splits(records, respect_existing_split=True)
    assert meta_ok["split_mode"] == "existing_verified_disjoint"
    assert meta_ok["speakers"]["val"] == ["spk_04"]
    assert meta_ok["speakers"]["test"] == ["spk_05"]

    # Now inject speaker leakage (spk_00 in both train and test) -> must auto-repair!
    records[0]["split"] = "test"
    check_leaky = D.verify_speaker_disjoint_splits(
        {
            "train": [r for r in records if r["split"] == "train"],
            "test": [r for r in records if r["split"] == "test"],
        }
    )
    assert check_leaky["is_speaker_disjoint"] is False
    assert "spk_00" in check_leaky["speaker_overlaps"]["test&train"]

    repaired, meta_rep = D.assign_speaker_disjoint_splits(records, respect_existing_split=True, seed=7)
    assert meta_rep["is_speaker_disjoint"] is True
    assert meta_rep["split_mode"] == "assigned_speaker_disjoint"
    assert sum(len(v) for v in repaired.values()) == len(records)


def test_load_step21_jsonl_confidence_filtering(tmp_path: Path):
    records = D.build_synthetic_step21_dataset(n_speakers=4)
    records[0]["mean_confidence"] = 0.20
    records[1]["mean_confidence"] = 0.95
    jsonl_path = tmp_path / "step21.jsonl"
    D.write_jsonl_atomic(jsonl_path, records)

    kept, stats = D.load_step21_jsonl(jsonl_path, min_confidence=0.65)
    assert stats["total_read"] == len(records)
    assert stats["filtered_low_confidence"] >= 1
    assert all(r["mean_confidence"] >= 0.65 for r in kept)
    assert all(set(D.STEP21_REQUIRED_FIELDS).issubset(r.keys()) for r in kept)


# ---------------------------------------------------------------------------
# 2. Base-Text Preservation & Deterministic TBU-Projection Guard Tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text,tones",
    [
        ("Saa aduane yi yɛ papa paa.", ["H", "L", "L", "L", "L", "H", "H", "H", "H", "H", "H", "L"]),
        ("Kofi dan no si bepɔ no so.", ["H", "H", "!H", "H", "H", "H", "L", "H", "H", "H"]),
        ("Mmofra nyinaa pɛ ɔdɔ ne asomdwoeɛ.", ["L", "H", "L", "H", "L", "H", "H", "L", "H", "L", "L", "H", "L", "H", "L", "H", "L"]),
        ("Ɛdan kɛseɛ no wɔ Ɔhene nsam.", ["L", "H", "H", "L", "H", "H", "H", "L", "L", "H", "L", "H", "H", "H"]),
    ],
)
def test_tone_extraction_roundtrip_unicode_and_ascii(text: str, tones: list[str]):
    tbu_n = len(D.find_akan_tbu_positions(text))
    tones_fit = tones[:tbu_n]
    tones_fit, _ = D.enforce_akan_tone_phonology(tones_fit)

    uni = D.apply_surface_tones(text, tones_fit, style="unicode", strict=True)
    asc = D.apply_surface_tones(text, tones_fit, style="ascii", strict=True)

    b_uni, _ = D.extract_tones_per_base_char(uni, style="unicode")
    b_asc, _ = D.extract_tones_per_base_char(asc, style="ascii")
    assert "".join(b_uni) == text
    assert "".join(b_asc) == text
    assert D.extract_tbu_tones(uni, text, style="unicode") == tones_fit
    assert D.extract_tbu_tones(asc, text, style="ascii") == tones_fit

    proj = D.project_tones_onto_base_text(text, uni, style="unicode")
    assert proj.raw_base_preserved is True
    assert proj.raw_eps_openo_preserved is True
    assert proj.guarded_base_preserved is True
    assert proj.tbu_tones == tones_fit
    assert proj.guard_modified is False


def test_tbu_projection_guard_preserves_epsilon_open_o_and_recovers_tones():
    untoned = "Ama tɔ borɔdeɛ wɔ Ɛdan kɛseɛ mu."
    # Simulate a ByT5 hallucination that replaces `ɔ`->`o`, `ɛ`->`e`, `Ɛ`->`E`, and drops `.`
    hallucinated_raw = "Àmá tó bòródeé wó Èdán kèseé mù"
    proj = D.project_tones_onto_base_text(untoned, hallucinated_raw, style="unicode")

    assert proj.raw_base_preserved is False
    assert proj.raw_eps_openo_preserved is False
    assert proj.guarded_base_preserved is True
    assert proj.guard_modified is True
    # Exact Twi orthography (ɛ, Ɛ, ɔ, trailing period) MUST be 100% preserved
    assert D.strip_surface_tones(proj.guarded_unicode, style="unicode") == untoned
    assert D.strip_surface_tones(proj.guarded_ascii, style="ascii") == untoned
    assert "ɔ́" in proj.guarded_unicode  # tone from `ó` projected onto `ɔ`
    assert "Ɛ̀" in proj.guarded_unicode  # tone from `È` projected onto `Ɛ`
    assert "ɛ̀" in proj.guarded_unicode  # tone from `è` projected onto `ɛ`
    assert proj.guarded_unicode.endswith(".")


def test_tbu_projection_guard_handles_truncation_insertions_stray_marks_and_illegal_downstep():
    untoned = "Ɔhene dan foforɔ no yɛ fɛ paa."
    # Truncated + inserted junk word + illegal utterance-initial !H + stray mark on consonant `f́`
    bad_raw = "Ɔ́ꜜhèné XXX f́òfòrò"
    proj = D.project_tones_onto_base_text(untoned, bad_raw, style="unicode", enforce_phonology=True)

    assert proj.guarded_base_preserved is True
    assert D.strip_surface_tones(proj.guarded_unicode, style="unicode") == untoned
    assert D.strip_surface_tones(proj.guarded_ascii, style="ascii") == untoned
    # Utterance-initial !H must be repaired to H
    assert proj.tbu_tones[0] == "H"
    assert proj.n_phonology_repaired >= 1
    assert len(proj.tbu_tones) == len(D.find_akan_tbu_positions(untoned))


# ---------------------------------------------------------------------------
# 3. Syllable DER-Tone & Kill-Gate 2.2 Evaluator Tests
# ---------------------------------------------------------------------------
def test_compute_syllable_der_tone_exact_counts_and_binary_hl():
    text = "Kofi dan no si bepɔ."
    gold_tones = ["H", "H", "!H", "H", "H", "H", "L", "H"]
    assert len(gold_tones) == len(D.find_akan_tbu_positions(text))

    # Predict 2 errors: index 2 (`!H` -> `H`, binary H/L agrees) and index 6 (`L` -> `H`, binary disagrees)
    pred_tones = ["H", "H", "H", "H", "H", "H", "H", "H"]
    pred_uni = D.apply_surface_tones(text, pred_tones, style="unicode", strict=True)
    proj = D.project_tones_onto_base_text(text, pred_uni, style="unicode")

    gold_rec = {
        "id": "u1",
        "speaker_id": "unseen_spk_1",
        "source": "waxal_twi",
        "untoned_text": text,
        "tbu_tones": gold_tones,
    }
    res = D.compute_syllable_der_tone([gold_rec], [proj])
    assert res["total_tbus"] == 8
    assert res["total_tone_errors"] == 2
    assert res["der_tone"] == pytest.approx(2 / 8)
    assert res["der_tone_pct"] == pytest.approx(25.0)
    assert res["binary_hl_der"] == pytest.approx(1 / 8)
    assert res["guarded_base_preservation_rate"] == 1.0
    assert res["confusion_matrix"]["!H"]["H"] == 1
    assert res["confusion_matrix"]["L"]["H"] == 1


def test_kill_gate_22_pass_fail_and_speaker_leakage_detection():
    records = D.build_synthetic_step21_dataset(n_speakers=4)
    test_recs = [r for r in records if r["speaker_id"] == "spk_03"]
    train_spks = ["spk_00", "spk_01", "spk_02"]

    # Perfect predictor -> PASS
    perfect_report = D.evaluate_kill_gate_22(
        test_recs,
        lambda texts: [
            D.project_tones_onto_base_text(r["untoned_text"], r["toned_unicode"], style="unicode")
            for r in test_recs
        ],
        train_speakers=train_spks,
    )
    assert perfect_report["gates"]["der_tone_pass_15pct"] is True
    assert perfect_report["gates"]["der_tone_pass_12pct"] is True
    assert perfect_report["gates"]["base_text_preservation_100pct"] is True
    assert perfect_report["gates"]["unseen_speakers_verified"] is True
    assert perfect_report["gates"]["overall_kill_gate_22_pass"] is True
    md = D.format_kill_gate_summary_md(perfect_report)
    assert "PASS" in md and "Unseen-speaker syllable DER-tone" in md

    # Speaker leakage -> FAIL
    leaky_report = D.evaluate_kill_gate_22(
        test_recs,
        lambda texts: [
            D.project_tones_onto_base_text(r["untoned_text"], r["toned_unicode"], style="unicode")
            for r in test_recs
        ],
        train_speakers=["spk_00", "spk_03"],
    )
    assert leaky_report["gates"]["unseen_speakers_verified"] is False
    assert leaky_report["gates"]["speaker_overlap_with_train"] == ["spk_03"]
    assert leaky_report["gates"]["overall_kill_gate_22_pass"] is False


# ---------------------------------------------------------------------------
# 4. Minimal-Pair Disambiguation Evaluator Tests (`minimal_pairs_40.json`)
# ---------------------------------------------------------------------------
def test_minimal_pairs_evaluator_oracle_vs_monotone_vs_context_blind():
    mp_items = _load_minimal_pairs_40()
    assert len(mp_items) in (8, 40)

    # 1. Oracle predictor achieves 100% item exact and 100% pair disambiguation
    oracle_res = D.evaluate_minimal_pairs(mp_items, lambda _texts: _oracle_predict_for_minimal_pairs(mp_items))
    assert oracle_res["item_exact_accuracy"] == 1.0
    assert oracle_res["pair_disambiguation_accuracy"] == 1.0
    assert oracle_res["guarded_base_preservation_rate"] == 1.0
    if len(mp_items) == 40:
        assert oracle_res["n_pairs"] == 20
        assert set(oracle_res["by_category"].keys()) == {
            "lexical_minimal_pair",
            "grammatical_aspect",
            "negation_polarity",
            "downstep_terracing",
        }

    # 2. Constant all-L predictor achieves 0% pair disambiguation (cannot distinguish contexts)
    def all_low_predict(texts):
        out = []
        for t in texts:
            tones = ["L"] * len(D.find_akan_tbu_positions(t))
            out.append(D.project_tones_onto_base_text(t, D.apply_surface_tones(t, tones, style="unicode")))
        return out

    low_res = D.evaluate_minimal_pairs(mp_items, all_low_predict)
    assert low_res["pair_disambiguation_accuracy"] == 0.0
    assert low_res["guarded_base_preservation_rate"] == 1.0

    # 3. Context-blind lexicon lookup (`papa` always H.H) fails lex_01_papa_good_father
    papa_pair = [m for m in mp_items if m["pair_group"] == "lex_01_papa_good_father"]
    assert len(papa_pair) == 2

    def static_papa_predict(texts):
        out = []
        for t in texts:
            tones = ["H"] * len(D.find_akan_tbu_positions(t))
            out.append(D.project_tones_onto_base_text(t, D.apply_surface_tones(t, tones, style="unicode")))
        return out

    papa_res = D.evaluate_minimal_pairs(papa_pair, static_papa_predict)
    assert papa_res["pairs"][0]["distinct_predictions"] is False
    assert papa_res["pairs"][0]["disambiguated"] is False


# ---------------------------------------------------------------------------
# 5. Confidence-Weighted Loss, Precision Safety & Backup/Restore Tests
# ---------------------------------------------------------------------------
def test_confidence_weighted_loss_and_precision_guard():
    torch = pytest.importorskip("torch")

    # fp16 must be rejected for ByT5; bf16 on CPU must safely fall back to fp32
    with pytest.raises(ValueError, match="fp16"):
        D.resolve_device_and_precision("cpu", "fp16")
    dev, dtype, use_amp = D.resolve_device_and_precision("cpu", "bf16")
    assert dev.type == "cpu"
    assert dtype == torch.float32
    assert use_amp is False

    # Confidence weighting puts higher weight on high-confidence example
    logits = torch.zeros(2, 3, 5, dtype=torch.float32)
    logits[0, :, 1] = 10.0  # low loss on example 0
    logits[1, :, 2] = 10.0  # high loss on example 1 (label is 1)
    labels = torch.tensor([[1, 1, -100], [1, 1, -100]], dtype=torch.long)

    loss_high_on_err = D.compute_confidence_weighted_seq2seq_loss(
        logits, labels, torch.tensor([0.1, 1.0])
    )
    loss_low_on_err = D.compute_confidence_weighted_seq2seq_loss(
        logits, labels, torch.tensor([1.0, 0.1])
    )
    assert float(loss_high_on_err) > float(loss_low_on_err) * 3.0


def test_rotating_backup_and_restore(tmp_path: Path):
    ckpt = tmp_path / "run" / "checkpoint-step-0000100"
    ckpt.mkdir(parents=True)
    (ckpt / "checkpoint_meta.json").write_text(json.dumps({"global_step": 100, "complete": True}))
    (ckpt / "trainer_state.pt").write_bytes(b"stub")

    bdir = tmp_path / "drive_backups"
    tar_a = D.backup_dir_rotating_tar(ckpt, bdir, slot="a")
    assert tar_a.is_file()

    # Write a corrupt newer slot b -> restore must skip corrupt b and recover valid a
    corrupt_b = bdir / "ckpt_backup_b.tar"
    corrupt_b.write_bytes(b"not a valid tar")

    restored_root = tmp_path / "restored_run"
    used_tar = D.restore_latest_backup_tar(bdir, restored_root)
    assert used_tar == tar_a
    assert (restored_root / "checkpoint-step-0000100" / "checkpoint_meta.json").is_file()


# ---------------------------------------------------------------------------
# 6. Batch JSONL Inference (Step 2.3) & Full Offline CPU Smoke Test
# ---------------------------------------------------------------------------
def test_batch_jsonl_inference_and_resume(tmp_path: Path):
    in_jsonl = tmp_path / "step23_in.jsonl"
    out_jsonl = tmp_path / "step23_out.jsonl"
    rows = [
        {"id": "w1", "speaker_id": "s1", "text": "Saa aduane yi yɛ papa paa."},
        {"id": "w2", "speaker_id": "s1", "text": "Ama tɔ borɔdeɛ wɔ dwa so."},
        {"id": "w3", "speaker_id": "s2", "text": "Kofi dan no si bepɔ no so."},
    ]
    D.write_jsonl_atomic(in_jsonl, rows)

    # First run processes first 2 rows (simulate partial prior run)
    D.write_jsonl_atomic(in_jsonl.with_name("partial.jsonl"), rows[:2])

    def fake_predict(texts):
        return [
            D.project_tones_onto_base_text(t, t.replace("ɛ", "e").replace("ɔ", "o"), style="unicode")
            for t in texts
        ]

    stats1 = D.run_batch_jsonl_inference(
        in_jsonl.with_name("partial.jsonl"), out_jsonl, fake_predict, batch_size=2, resume=False
    )
    assert stats1["newly_diacritized_rows"] == 2
    assert stats1["guarded_base_preservation_rate"] == 1.0

    # Resume on full 3-row manifest -> only w3 is newly diacritized
    stats2 = D.run_batch_jsonl_inference(in_jsonl, out_jsonl, fake_predict, batch_size=2, resume=True)
    assert stats2["resumed_existing_rows"] == 2
    assert stats2["newly_diacritized_rows"] == 1
    assert stats2["total_output_rows"] == 3
    assert stats2["guarded_base_preservation_rate"] == 1.0

    out_rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [r["id"] for r in out_rows] == ["w1", "w2", "w3"]
    for orig, out_r in zip(rows, out_rows):
        assert out_r["speaker_id"] == orig["speaker_id"]
        assert out_r["untoned_text"] == orig["text"]
        assert out_r["toned_text"] == out_r["toned_unicode"]
        assert out_r["tone_sequence"] == out_r["tbu_tones"]
        assert out_r["tone_style"] == "unicode"
        assert D.strip_surface_tones(out_r["toned_unicode"], style="unicode") == orig["text"]
        assert D.strip_surface_tones(out_r["toned_ascii"], style="ascii") == orig["text"]
        assert out_r["base_text_preserved_guarded"] is True


def test_end_to_end_cpu_smoke_test_and_cli(tmp_path: Path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")

    smoke_dir = tmp_path / "smoke"
    res = D.run_smoke_test(out_dir=smoke_dir)
    assert res["ok"] is True
    assert res["phase1_step"] == 2
    assert res["phase2_step"] == 4
    assert res["resumed_from"] is not None
    assert res["speaker_disjoint"] is True
    assert res["guarded_base_preservation_rate"] == 1.0
    assert res["infer_stats"]["guarded_base_preservation_rate"] == 1.0

    # Also test `eval` and `infer` CLI subcommands on the smoke-trained best_model
    best_model_dir = smoke_dir / "run" / "best_model"
    eval_out = tmp_path / "cli_eval.json"
    rc_eval = D.main(
        [
            "eval",
            "--model-dir",
            str(best_model_dir),
            "--eval-jsonl",
            str(smoke_dir / "step21_synth.jsonl"),
            "--split",
            "all",
            "--output-json",
            str(eval_out),
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--batch-size",
            "8",
        ]
    )
    assert rc_eval == 0
    eval_payload = json.loads(eval_out.read_text(encoding="utf-8"))
    assert eval_payload["der_metrics"]["guarded_base_preservation_rate"] == 1.0

    infer_out = tmp_path / "cli_infer.jsonl"
    rc_infer = D.main(
        [
            "infer",
            "--model-dir",
            str(best_model_dir),
            "--input-jsonl",
            str(smoke_dir / "step23_in.jsonl"),
            "--output-jsonl",
            str(infer_out),
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--batch-size",
            "4",
        ]
    )
    assert rc_infer == 0
    assert infer_out.is_file()
    out_lines = [json.loads(l) for l in infer_out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(out_lines) == 2
    assert all(r["base_text_preserved_guarded"] is True for r in out_lines)


# ---------------------------------------------------------------------------
# 6b. Step 2.2 v2 Unit Tests (Per-TBU Masking, Zero-Leakage, WAXAL, !H, High-Conf DER)
# ---------------------------------------------------------------------------
class _MockByT5Tokenizer:
    """Minimal ByT5-compatible byte tokenizer (`token_id = byte + 3`, pad=0, eos=1)."""

    pad_token_id = 0
    eos_token_id = 1
    unk_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [b + 3 for b in text.encode("utf-8")]
        if add_special_tokens:
            ids.append(self.eos_token_id)
        return ids


def test_tbu_confidence_masking():
    tok = _MockByT5Tokenizer()

    # Includes onset nasal `M`/`m`, precomposed `á`, and decomposed `ɛ`/`ɔ` + acute/grave/downstep `ꜜ`
    untoned = "Me papa ɛ ɔ ɛ."
    tones = ["H", "H", "L", "H", "L", "!H"]
    assert len(tones) == len(D.find_akan_tbu_positions(untoned))
    target_uni = D.apply_surface_tones(untoned, tones, style="unicode", strict=True)
    # TBU confidences:
    # 0 (`e` in Me): 0.98 (high -> unmasked)
    # 1 (`a` in pa-): 0.60 (low -> masked)
    # 2 (`a` in -pa): 0.95 (high -> unmasked)
    # 3 (`ɛ́`): 0.70 (low -> combining acute masked, base `ɛ` unmasked)
    # 4 (`ɔ̀`): 0.97 (high -> both base `ɔ` and combining grave unmasked)
    # 5 (`ɛ́ꜜ`): 0.50 (low -> combining acute + downstep `ꜜ` masked, base `ɛ` unmasked)
    confs = [0.98, 0.60, 0.95, 0.70, 0.97, 0.50]

    raw_ids = tok.encode(target_uni, add_special_tokens=True)
    padded_labels = raw_ids + [-100, -100]  # EOS at len(raw_ids) - 1, then pad (-100)

    masked, n_masked, n_total = D._mask_tbu_diacritic_bytes(
        padded_labels,
        target_uni,
        tones,
        confs,
        tok,
        mask_threshold=0.90,
        weight_mode="mask",
        style="unicode",
    )

    assert 0 < n_masked < n_total
    # EOS must NEVER be masked
    eos_idx = len(raw_ids) - 1
    assert masked[eos_idx] == tok.eos_token_id
    # Trailing pad stays -100
    assert masked[eos_idx + 1 :] == [-100, -100]

    # Exact byte-level checks on base characters and diacritics
    target_bytes = target_uni.encode("utf-8")
    # `M` (byte 0) is an onset nasal consonant -> NEVER masked
    assert masked[0] == ord("M") + 3
    # High-conf `é` (TBU 0) -> completely unmasked
    e_acute_start = target_bytes.index("é".encode("utf-8"))
    assert masked[e_acute_start : e_acute_start + 2] == [b + 3 for b in "é".encode("utf-8")]
    # Low-conf `ɛ́` (TBU 3): base `ɛ` unmasked, combining acute `\u0301` masked to -100
    eps_acute_bytes = ("ɛ" + D.COMBINING_ACUTE).encode("utf-8")
    eps_acute_pos = target_bytes.index(eps_acute_bytes)
    assert masked[eps_acute_pos : eps_acute_pos + 2] == [b + 3 for b in "ɛ".encode("utf-8")]
    assert masked[eps_acute_pos + 2 : eps_acute_pos + 4] == [-100, -100]
    # High-conf `ɔ̀` (TBU 4): both base `ɔ` and combining grave `\u0300` unmasked
    openo_grave_bytes = ("ɔ" + D.COMBINING_GRAVE).encode("utf-8")
    openo_grave_pos = target_bytes.index(openo_grave_bytes)
    assert masked[openo_grave_pos : openo_grave_pos + 4] == [b + 3 for b in openo_grave_bytes]
    # Low-conf `ɛ́ꜜ` (TBU 5): base `ɛ` unmasked, combining acute (2B) + downstep `ꜜ` (3B) masked
    eps_ds_bytes = ("ɛ" + D.COMBINING_ACUTE + D.DOWNSTEP_SIGN).encode("utf-8")
    eps_ds_pos = target_bytes.index(eps_ds_bytes)
    assert masked[eps_ds_pos : eps_ds_pos + 2] == [b + 3 for b in "ɛ".encode("utf-8")]
    assert masked[eps_ds_pos + 2 : eps_ds_pos + 7] == [-100] * 5
    # Trailing `.` before EOS unmasked
    assert masked[eos_idx - 1] == ord(".") + 3

    # ASCII style: only `:H`/`:L`/`:!H` tags masked, base `ɛ`/`ɔ`/`a` unmasked
    target_asc = D.apply_surface_tones(untoned, tones, style="ascii", strict=True)
    asc_ids = tok.encode(target_asc, add_special_tokens=True)
    masked_asc, n_masked_asc, n_total_asc = D._mask_tbu_diacritic_bytes(
        asc_ids,
        target_asc,
        tones,
        confs,
        tok,
        mask_threshold=0.90,
        weight_mode="mask",
        style="ascii",
    )
    assert n_masked_asc == len(":H") + len(":H") + len(":!H")  # TBUs 1, 3, 5
    assert n_total_asc == sum(len(f":{t}") for t in tones)
    assert masked_asc[-1] == tok.eos_token_id
    # Base `ɛ` before `:!H` stays unmasked
    asc_bytes = target_asc.encode("utf-8")
    eps_ds_asc_pos = asc_bytes.index("ɛ:!H".encode("utf-8"))
    assert masked_asc[eps_ds_asc_pos : eps_ds_asc_pos + 2] == [b + 3 for b in "ɛ".encode("utf-8")]
    assert masked_asc[eps_ds_asc_pos + 2 : eps_ds_asc_pos + 5] == [-100, -100, -100]

    # Truncated sequence must never mask EOS
    trunc_labels = raw_ids[: eps_ds_pos + 4] + [tok.eos_token_id]
    masked_trunc, _, _ = D._mask_tbu_diacritic_bytes(
        trunc_labels,
        target_uni,
        tones,
        confs,
        tok,
        mask_threshold=0.90,
        weight_mode="mask",
        style="unicode",
    )
    assert masked_trunc[-1] == tok.eos_token_id

    # Disabled mode is a no-op
    noop_labels, noop_m, noop_t = D._mask_tbu_diacritic_bytes(
        padded_labels,
        target_uni,
        tones,
        confs,
        tok,
        mask_threshold=0.90,
        weight_mode="none",
        style="unicode",
    )
    assert noop_labels == padded_labels
    assert (noop_m, noop_t) == (0, 0)

    # Also verify with real torch.Tensor + ByT5Tokenizer when installed (e.g. on Colab)
    try:
        import torch
        from transformers import ByT5Tokenizer
    except ImportError:
        return

    real_tok = ByT5Tokenizer()
    enc = real_tok(text_target=[target_uni], return_tensors="pt")["input_ids"][0]
    real_masked, real_n_masked, real_n_total = D._mask_tbu_diacritic_bytes(
        enc,
        target_uni,
        tones,
        confs,
        real_tok,
        mask_threshold=0.90,
        weight_mode="mask",
        style="unicode",
    )
    assert isinstance(real_masked, torch.Tensor)
    assert real_n_masked == n_masked
    assert real_n_total == n_total
    assert int(real_masked[-1].item()) == real_tok.eos_token_id


def test_tbu_confidence_masking_downstep_threshold():
    tok = _MockByT5Tokenizer()

    # TBUs: 0=`e` (H), 1=`ɛ` (!H, conf=0.65 -> unmasked), 2=`ɔ` (L, conf=0.80 -> masked),
    #       3=`ɛ` (H, conf=0.80 -> masked), 4=`ɔ` (!H, conf=0.55 -> masked)
    untoned = "Me ɛ ɔ ɛ ɔ."
    tones = ["H", "!H", "L", "H", "!H"]
    assert len(tones) == len(D.find_akan_tbu_positions(untoned))
    target_uni = D.apply_surface_tones(untoned, tones, style="unicode", strict=True)
    confs = [0.95, 0.65, 0.80, 0.80, 0.55]

    raw_ids = tok.encode(target_uni, add_special_tokens=True)
    masked, n_masked, n_total = D._mask_tbu_diacritic_bytes(
        raw_ids,
        target_uni,
        tones,
        confs,
        tok,
        mask_threshold=0.90,
        downstep_mask_threshold=0.60,
        weight_mode="mask",
        style="unicode",
    )

    # Spans for each TBU in UTF-8 bytes
    spans = D._find_tbu_diacritic_byte_spans(target_uni, style="unicode")
    assert len(spans) == 5

    # TBU 0 (`é`, H, conf=0.95 >= 0.90): NOT masked
    for s, e in spans[0]:
        assert all(tid != -100 for tid in masked[s:e])
    # TBU 1 (`ɛ́ꜜ`, !H, conf=0.65 >= 0.60): NOT masked despite < 0.90
    for s, e in spans[1]:
        assert all(tid != -100 for tid in masked[s:e])
    # TBU 2 (`ɔ̀`, L, conf=0.80 < 0.90): MASKED
    for s, e in spans[2]:
        assert all(tid == -100 for tid in masked[s:e])
    # TBU 3 (`ɛ́`, H, conf=0.80 < 0.90): MASKED
    for s, e in spans[3]:
        assert all(tid == -100 for tid in masked[s:e])
    # TBU 4 (`ɔ́ꜜ`, !H, conf=0.55 < 0.60): MASKED
    for s, e in spans[4]:
        assert all(tid == -100 for tid in masked[s:e])

    expected_masked = sum(e - s for idx in (2, 3, 4) for s, e in spans[idx])
    expected_total = sum(e - s for sp in spans for s, e in sp)
    assert n_masked == expected_masked
    assert n_total == expected_total
    assert masked[-1] == tok.eos_token_id


def test_tbu_confidence_masking_downstep_none_fallback():
    tok = _MockByT5Tokenizer()

    # When downstep_mask_threshold=None, !H must fall back to mask_threshold (0.90)
    untoned = "Me ɛ ɔ."
    tones = ["H", "!H", "!H"]
    assert len(tones) == len(D.find_akan_tbu_positions(untoned))
    target_uni = D.apply_surface_tones(untoned, tones, style="unicode", strict=True)
    # TBU 0 (H, 0.95 -> unmasked), TBU 1 (!H, 0.65 < 0.90 -> masked), TBU 2 (!H, 0.92 >= 0.90 -> unmasked)
    confs = [0.95, 0.65, 0.92]

    raw_ids = tok.encode(target_uni, add_special_tokens=True)
    masked, n_masked, n_total = D._mask_tbu_diacritic_bytes(
        raw_ids,
        target_uni,
        tones,
        confs,
        tok,
        mask_threshold=0.90,
        downstep_mask_threshold=None,
        weight_mode="mask",
        style="unicode",
    )

    spans = D._find_tbu_diacritic_byte_spans(target_uni, style="unicode")
    assert len(spans) == 3
    for s, e in spans[0]:
        assert all(tid != -100 for tid in masked[s:e])
    for s, e in spans[1]:
        assert all(tid == -100 for tid in masked[s:e])
    for s, e in spans[2]:
        assert all(tid != -100 for tid in masked[s:e])

    expected_masked = sum(e - s for s, e in spans[1])
    expected_total = sum(e - s for sp in spans for s, e in sp)
    assert n_masked == expected_masked
    assert n_total == expected_total
    assert masked[-1] == tok.eos_token_id


def test_lexicon_zero_leakage(tmp_path: Path):
    mp_items = _load_minimal_pairs_40()
    mp_path = tmp_path / "minimal_pairs_40.json"
    mp_path.write_text(json.dumps(mp_items, ensure_ascii=False), encoding="utf-8")

    eval30_items = [
        {"id": "e1", "text": "Nnipa nnan bi gyinagyina baabi."},
    ]
    eval30_path = tmp_path / "eval_sentences_30.json"
    eval30_path.write_text(json.dumps(eval30_items, ensure_ascii=False), encoding="utf-8")

    # Build lexicon entries containing overlapping minimal-pair target words (`papa`, `da`),
    # a case/tone variant (`Pápá`), and a clean non-overlapping entry (`asomdwoeɛ`)
    entries = [
        {"orthography": "papa", "tone_sequence": ["H", "H"], "dialect": "Asante"},
        {"orthography": "da", "tone_sequence": ["L"], "dialect": "Asante"},
        {"orthography": "PAPA", "tone_sequence": ["L", "L"], "dialect": "Asante"},
        {"orthography": "asomdwoeɛ", "tone_sequence": ["L", "H", "L", "H", "L", "H"], "dialect": "Asante"},
    ]
    lex_records = D._build_lexicon_training_examples(entries, upsample=2)
    # Also add a record matching an eval_30 sentence (case-varied)
    lex_records.append(
        {
            "id": "e30_dup",
            "speaker_id": "lexicon_wiktionary",
            "source": "wiktionary_akan",
            "untoned_text": "  nnipa nnan bi gyinagyina baabi. ",
            "toned_unicode": "nnipa nnan bi gyinagyina baabi.",
            "toned_ascii": "nnipa nnan bi gyinagyina baabi.",
            "tbu_tones": [],
            "mean_confidence": 1.0,
            "tbu_confidences": [],
            "split": "train",
        }
    )

    excluded = D._load_exclude_texts([mp_path, eval30_path], include_target_words=True)
    kept, n_excluded = D._filter_zero_leakage(lex_records, excluded)

    # `papa` (x2), `da` (x2), `PAPA` (x2), and eval_30 sentence (x1) all excluded
    assert n_excluded == 7
    assert len(kept) == 2
    assert all(r["untoned_text"] == "asomdwoeɛ" for r in kept)

    # If real Wiktionary lexicon exists in repo, verify zero overlap after filtering
    real_lex = REPO_ROOT / "results" / "stage3_tone_distill" / "wiktionary_akan_tones.json"
    if real_lex.is_file():
        real_entries = D._load_wiktionary_lexicon(real_lex)
        real_recs = D._build_lexicon_training_examples(real_entries, upsample=1)
        real_kept, real_n_excl = D._filter_zero_leakage(real_recs, excluded)
        assert real_n_excl > 0
        kept_norms = {D._normalize_exclude_text(r["untoned_text"]) for r in real_kept}
        mp_targets = {D._normalize_exclude_text(m["target_word"]) for m in mp_items}
        mp_texts = {D._normalize_exclude_text(m["twi_text"]) for m in mp_items}
        assert kept_norms.isdisjoint(mp_targets)
        assert kept_norms.isdisjoint(mp_texts)


def test_grammatical_tone_zero_leakage():
    mp_items = _load_minimal_pairs_40()
    gram_recs = D._generate_grammatical_tone_examples()
    assert len(gram_recs) >= 10
    for rec in gram_recs:
        tbu_n = len(D.find_akan_tbu_positions(rec["untoned_text"]))
        assert len(rec["tbu_tones"]) == tbu_n
        assert len(rec["tbu_confidences"]) == tbu_n
        assert all(c == 1.0 for c in rec["tbu_confidences"])

    # Inject a grammatical example whose text overlaps minimal_pairs_40 (with case/whitespace variation)
    overlap_text = mp_items[0]["twi_text"]
    injected = dict(gram_recs[0])
    injected["id"] = "gram_leak_test"
    injected["untoned_text"] = f"  {overlap_text.upper()}  "

    exclude_set = D._extract_exclude_texts_from_items(mp_items, include_target_words=True)
    kept, n_excluded = D._filter_zero_leakage(gram_recs + [injected], exclude_set)

    assert n_excluded >= 1
    assert all(r["id"] != "gram_leak_test" for r in kept)
    kept_norms = {D._normalize_exclude_text(r["untoned_text"]) for r in kept}
    mp_texts = {D._normalize_exclude_text(m["twi_text"]) for m in mp_items}
    assert kept_norms.isdisjoint(mp_texts)


def test_waxal_upsample_train_only():
    records = D.build_synthetic_step21_dataset(n_speakers=10)
    splits, meta = D.assign_speaker_disjoint_splits(records, val_ratio=0.2, test_ratio=0.2, seed=42)
    assert meta["is_speaker_disjoint"] is True

    val_before = list(splits["val"])
    test_before = list(splits["test"])
    train_waxal_before = sum(1 for r in splits["train"] if r["source"] == "waxal_twi")
    train_non_waxal_before = sum(1 for r in splits["train"] if r["source"] != "waxal_twi")
    assert train_waxal_before > 0

    # Upsample factor 1 is a no-op
    noop_train, n_orig_noop = D._upsample_waxal(splits["train"], 1)
    assert len(noop_train) == len(splits["train"])
    assert n_orig_noop == 0

    # Upsample factor 5 multiplies ONLY waxal_twi in train; val and test untouched
    up_train, n_orig = D._upsample_waxal(splits["train"], 5)
    assert n_orig == train_waxal_before
    train_waxal_after = sum(1 for r in up_train if r["source"] == "waxal_twi")
    train_non_waxal_after = sum(1 for r in up_train if r["source"] != "waxal_twi")
    assert train_waxal_after == train_waxal_before * 5
    assert train_non_waxal_after == train_non_waxal_before
    assert splits["val"] == val_before
    assert splits["test"] == test_before

    # Speaker disjointness remains strictly intact after upsampling
    check = D.verify_speaker_disjoint_splits(
        {"train": up_train, "val": splits["val"], "test": splits["test"]}
    )
    assert check["is_speaker_disjoint"] is True


def test_downstep_h_precision_recall_f1():
    text = "Kofi dan no si bepɔ."
    # 8 TBUs: o, i, a, n, o, i, e, ɔ
    # Gold has 3 `!H` (indices 2, 4, 6); Pred has 3 `!H` (indices 2, 4 = TP; index 5 = FP; index 6 = FN)
    gold_tones = ["H", "H", "!H", "H", "!H", "H", "!H", "H"]
    pred_tones = ["H", "H", "!H", "H", "!H", "!H", "H", "H"]
    assert len(gold_tones) == len(D.find_akan_tbu_positions(text))

    pred_uni = D.apply_surface_tones(text, pred_tones, style="unicode", strict=True)
    proj = D.project_tones_onto_base_text(text, pred_uni, style="unicode", enforce_phonology=True)
    assert proj.tbu_tones == pred_tones

    gold_rec = {
        "id": "ds_test_1",
        "speaker_id": "unseen_spk_ds",
        "source": "waxal_twi",
        "untoned_text": text,
        "tbu_tones": gold_tones,
    }
    res = D.compute_syllable_der_tone([gold_rec], [proj])
    ds = res["downstep_h"]
    assert ds["gold_count"] == 3
    assert ds["pred_count"] == 3
    assert ds["tp"] == 2
    assert ds["fp"] == 1
    assert ds["fn"] == 1
    assert ds["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert ds["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert ds["f1"] == pytest.approx(2 / 3, abs=1e-4)

    # Zero-prediction edge case: precision=0, recall=0, f1=0 (no ZeroDivisionError)
    all_h_uni = D.apply_surface_tones(text, ["H"] * 8, style="unicode", strict=True)
    proj_zero = D.project_tones_onto_base_text(text, all_h_uni, style="unicode")
    res_zero = D.compute_syllable_der_tone([gold_rec], [proj_zero])
    assert res_zero["downstep_h"]["tp"] == 0
    assert res_zero["downstep_h"]["fn"] == 3
    assert res_zero["downstep_h"]["precision"] == 0.0
    assert res_zero["downstep_h"]["recall"] == 0.0
    assert res_zero["downstep_h"]["f1"] == 0.0


def test_der_tone_high_conf():
    text = "Kofi dan no si bepɔ."
    gold_tones = ["H", "H", "!H", "H", "H", "H", "L", "H"]
    # 4 high-conf TBUs (>= 0.95): indices 0, 1, 3, 7 -> 1 error (index 7)
    # 4 low-conf TBUs (< 0.95): indices 2, 4, 5, 6 -> 3 errors (indices 2, 4, 6)
    tbu_confs = [0.99, 0.95, 0.94, 0.97, 0.60, 0.80, 0.50, 0.96]
    pred_tones = ["H", "H", "H", "H", "L", "H", "H", "L"]

    pred_uni = D.apply_surface_tones(text, pred_tones, style="unicode", strict=True)
    proj = D.project_tones_onto_base_text(text, pred_uni, style="unicode")

    raw_rec = {
        "id": "hc_1",
        "speaker_id": "unseen_spk_hc",
        "source": "waxal_twi",
        "untoned_text": text,
        "toned_unicode": D.apply_surface_tones(text, gold_tones, style="unicode", strict=True),
        "toned_ascii": D.apply_surface_tones(text, gold_tones, style="ascii", strict=True),
        "tbu_tones": gold_tones,
        "tbu_confidences": tbu_confs,
        "mean_confidence": sum(tbu_confs) / len(tbu_confs),
        "split": "test",
    }
    norm_rec = D.normalize_step21_record(raw_rec)
    assert norm_rec["tbu_confidences"] == tbu_confs

    res = D.compute_syllable_der_tone([norm_rec], [proj])
    assert res["total_tbus"] == 8
    assert res["total_tone_errors"] == 4
    assert res["der_tone"] == pytest.approx(4 / 8)
    assert res["high_conf_tbus"] == 4
    assert res["high_conf_errors"] == 1
    assert res["der_tone_high_conf"] == pytest.approx(1 / 4)
    assert res["der_tone_high_conf_pct"] == pytest.approx(25.0)


# ---------------------------------------------------------------------------
# 7. Colab Notebook Schema, Syntax & Contract Validation
# ---------------------------------------------------------------------------
def test_colab_notebook_valid_schema_syntax_and_contracts():
    nb_path = REPO_ROOT / "stage3_wave2_step22_byt5_colab.ipynb"
    assert nb_path.is_file()
    nb = nbformat.read(str(nb_path), as_version=4)
    nbformat.validate(nb)

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 6
    full_code = "\n\n".join(c.source for c in code_cells)

    # Every code cell must parse cleanly as valid Python 3.13 syntax and avoid interactive prompts
    for idx, cell in enumerate(code_cells):
        tree = ast.parse(cell.source, filename=f"cell_{idx}")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name != "getpass" for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "getpass"
            elif isinstance(node, ast.Attribute):
                if isinstance(node.value, ast.Name) and node.value.id == "userdata":
                    assert node.attr != "get"

    # Verify key Colab contracts from brief (including Step 2.2 v2 isolation & flags)
    assert "wave2_tone/byt5_v2" in full_code
    assert "step21_extractor_v2/tone_corpus.jsonl" in full_code
    assert "/content/runs/wave2_byt5_v2" in full_code
    assert "--tbu-conf-mask-threshold" in full_code
    assert "--tbu-conf-mask-threshold-downstep" in full_code
    assert "TBU_CONF_MASK_THRESHOLD_DOWNSTEP = 0.60" in full_code
    assert "--tbu-conf-weight-mode" in full_code
    assert "--waxal-upsample" in full_code
    assert "--lexicon-path" in full_code
    assert "--lexicon-upsample" in full_code
    assert "--include-grammatical-tone-mix" in full_code
    assert "--exclude-texts-json" in full_code
    assert "der_tone_high_conf_pct" in full_code
    assert "google/byt5-small" in full_code
    assert "BACKUP_INTERVAL_MINUTES = 30.0" in full_code
    assert "EPOCHS = 5" in full_code
    assert "EVAL_STEPS = 1000" in full_code
    assert "SAVE_STEPS = 1000" in full_code
    assert "CU_CAP = 45.0" in full_code
    assert "EVAL_CU_RESERVE = 3.0" in full_code
    assert "torch_constraints.txt" in full_code
    assert nb.metadata.get("colab", {}).get("gpuType") == "A100"
