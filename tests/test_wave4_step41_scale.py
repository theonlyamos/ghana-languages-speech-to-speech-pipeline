"""CPU unit & notebook contract tests for Wave 4 Step 4.1 (Arm A Scale + Griot ATR Join).

Covers without GPU or Google Drive:
  1. Resume-safe shard-by-shard `jw_twi` ingestion, 4-source zero-leakage filtering
     (WAXAL aka-test, Eval-30, Eval-220, `minimal_pairs_40.json` `twi_text`), `EXCLUDED_WAXAL_REF_IDS`,
     digit/Fante/duration filtering, dot-free WebDataset safe IDs, `_DONE.json` markers,
     Step 4.0 shard `0..3` read-only reuse + `.lst` relocation, and 24-shard manifest combination.
  2. Balanced OmniVoice `data_config.json` integer repeats `(waxal=3, jw=2)` (~19.8% WAXAL share),
     Step 4.1 Full-SFT `train_config.json` (`use_lora=False`, `steps=2000`, `save_steps=500`,
     `keep_last_n_checkpoints=4`, `lr=1.5e-5` cosine, `warmup_ratio=0.05`), and Step 4.0 back-compat.
  3. Arm A atomic tokenizer invariants (`151676->151679`, `transformers 5.x` special-token
     preservation) & `RuleDurationEstimator` atomic-tag stripping patch.
  4. `wave4_accent_gate.py` `--griot-transcripts` CSV/TSV/JSON/JSONL join into `cmd_score` and
     `score_wav` (winner/slot-0 priority, key precedence, backward compatibility when omitted).
  5. Adaptive Stage-3B CF-40 ranker, unified `step41_summary.json/.md` (`s400` vs `s500..s2000`),
     and matched 7-clip 24 kHz ear-check WAV archive + Top-2 shortlist triplet exporter.
  6. `stage3_wave4_step41_arm_a_scale_colab.ipynb` nbformat v4 schema, A100 metadata, AST compile,
     verbatim real-argparse CLI flag compliance, isolated-exec 14 read-only Drive root guards,
     `CU_CAP=18.0`, SHA-256 anti-aliasing, cached AGv2 reuse, and `try/finally` `runtime.unassign()`.
"""
from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import sys
from pathlib import Path
from typing import Any

import nbformat
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

WORKTREE_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = WORKTREE_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import wave2_tone_tagger as W2TT  # noqa: E402
import wave2_toned_tts as W2  # noqa: E402
import wave3_score_batch as W3S  # noqa: E402
import wave4_accent_gate as W4G  # noqa: E402
import wave4_accent_probe as W4P  # noqa: E402
import wave4_step41_scale as W4S  # noqa: E402

NB_STEP41_NAME = "stage3_wave4_step41_arm_a_scale_colab.ipynb"

EXPECTED_14_RO_SUFFIXES = (
    "wave4_accent/step40_probe",
    "wave3_rl/step32c_vrpo",
    "wave3_rl/step32_vrpo",
    "wave3_rl/step31_verifier_raft",
    "wave3_rl/step30_bo8_gate",
    "wave2_tone/tts_v22_adapt400",
    "wave2_tone/tts_v2_sweetspot",
    "wave2_tone/tts_v2_exposure",
    "wave2_tone/tts_oracle_probe",
    "wave2_tone/tone_tagger_v3",
    "wave2_tone/step21_extractor_v2",
    "wave1_omnivoice",
    "round1",
    "refs",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _wav_bytes_24k(duration_s: float = 2.0, freq_hz: float = 180.0, sr: int = 24000) -> bytes:
    t = np.arange(int(round(duration_s * sr)), dtype=np.float64) / float(sr)
    y = (0.25 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _write_wav(path: Path, duration_s: float = 1.2, sr: int = 24000, freq_hz: float = 180.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(round(duration_s * sr)), dtype=np.float64) / float(sr)
    y = (0.2 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)
    sf.write(str(path), y, sr, subtype="PCM_16")
    return path


def _make_mock_extracted_shard(shard_dir: Path, shard_tag: str, n_clips: int = 4, secs: float = 12.5) -> None:
    (shard_dir / "audios").mkdir(parents=True, exist_ok=True)
    (shard_dir / "txts").mkdir(parents=True, exist_ok=True)
    tar_p = shard_dir / "audios" / "shard-000000.tar"
    txt_p = shard_dir / "txts" / "shard-000000.jsonl"
    tar_p.write_bytes(b"MOCK_TAR_BYTES_" + shard_tag.encode("utf-8"))
    rows = [
        {
            "id": f"{shard_tag}_{i}",
            "text": "Kɔ<|L|>fi<|H|> bɛ<|H|>kɔ<|L|>.",
            "language_id": "twi-asante",
            "duration": secs / float(n_clips),
        }
        for i in range(n_clips)
    ]
    txt_p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


# ---------------------------------------------------------------------------
# 1. Shard Caching, Resumption, Zero-Leakage Filtering & Step 4.0 Reuse
# ---------------------------------------------------------------------------
def test_shard_range_safe_ids_zero_leakage_and_resume_caching(tmp_path: Path):
    # Exact 24-shard range (00000..00023-of-00054)
    rng = W4S.jw_shard_range(0, 23)
    assert len(rng) == 24
    assert rng[0] == (0, "data/train-00000-of-00054.parquet")
    assert rng[-1] == (23, "data/train-00023-of-00054.parquet")
    with pytest.raises(ValueError):
        W4S.jw_shard_range(0, 54)
    with pytest.raises(ValueError):
        W4S.jw_shard_range(10, 5)

    # P3 WebDataset hardening: dots stripped cleanly
    assert "." not in W4S.sanitize_webdataset_id("jw.clip.001/a b")
    assert W4S.sanitize_webdataset_id("jw.clip.001/a b") == "jw_clip_001_a_b"
    assert W4S.sanitize_webdataset_id("...") == "clip"

    # Build synthetic jw_twi parquet covering ALL filter & 4-source leakage cases
    wav_2s = _wav_bytes_24k(2.0)
    wav_short = _wav_bytes_24k(0.4)
    eval30_first = json.loads(W4P.DEFAULT_EVAL30_PATH.read_text(encoding="utf-8"))[0]
    eval30_txt = str(eval30_first.get("text") or eval30_first.get("twi_text"))
    mp40_doc = json.loads(W4P.DEFAULT_CF40_PATH.read_text(encoding="utf-8"))
    mp40_items = mp40_doc["pairs"] if isinstance(mp40_doc, dict) else mp40_doc
    mp40_txt = str(mp40_items[0]["twi_text"])
    waxal_test_file = tmp_path / "waxal_test.txt"
    waxal_leak_txt = "Mekɔɔ Kumase anɔpa yi kɔtɔɔ aduane dɛdɛ bi."
    waxal_test_file.write_text(waxal_leak_txt + "\n", encoding="utf-8")

    table = pa.table(
        {
            "id": [
                "good.clip.1",
                "good.clip.1",  # duplicate ID -> deduplicated dot-free
                "twi_968",  # EXCLUDED_WAXAL_REF_IDS
                "bad_qc",
                "bad_digit",
                "bad_dur_meta",
                "bad_dur_actual",
                "leak_eval30",
                "leak_mp40",
                "leak_waxal_test",
            ],
            "speaker_id": ["spk1", "spk2", "spk3", "spk4", "spk5", "spk6", "spk7", "spk8", "spk9", "spk10"],
            "text": [
                "Kɔfi bɛkɔ sukuu anɔpa yi.",
                "Ɔbaa no tɔɔ aduane wɔ dwa so.",
                "Kwame bɛba fie ntɛm.",
                "Yɛbɛkɔ fie nnɛ anwummere.",
                "Me wɔ nneɛma 4 wɔ fie.",
                "Aduane yi yɛ dɛ paa.",
                "Aduane yi yɛ dɛ paa.",
                eval30_txt,
                mp40_txt,
                waxal_leak_txt,
            ],
            "qc_pass": [True, True, True, False, True, True, True, True, True, True],
            "duration": [2.0, 2.0, 2.0, 2.0, 2.0, 0.5, 2.0, 2.0, 2.0, 2.0],
            "audio": [
                {"bytes": wav_2s},
                {"bytes": wav_2s},
                {"bytes": wav_2s},
                {"bytes": wav_2s},
                {"bytes": wav_2s},
                {"bytes": wav_2s},
                {"bytes": wav_short},  # actual audio < 1.0s
                {"bytes": wav_2s},
                {"bytes": wav_2s},
                {"bytes": wav_2s},
            ],
        }
    )
    pq_path = tmp_path / "train-00004-of-00054.parquet"
    pq.write_table(table, str(pq_path))

    excl = W4P.build_wave4_exclusion_index(
        waxal_test_file=waxal_test_file,
        eval_30_path=W4P.DEFAULT_EVAL30_PATH,
        eval_220_path=W4P.DEFAULT_EVAL220_PATH,
        cf40_path=W4P.DEFAULT_CF40_PATH,
        load_waxal_test=False,
    )
    shard4_dir = tmp_path / "jw_shards" / "shard_00004"
    stats = W4S.prepare_single_jw_shard(
        parquet_path=pq_path,
        shard_idx=4,
        out_shard_dir=shard4_dir,
        excl=excl,
        max_workers=2,
    )
    assert stats["kept_clips"] == 2
    assert stats["unique_speakers"] == 2
    assert stats["drop_counts"]["excluded_ref_id"] == 1
    assert stats["drop_counts"]["qc_fail"] == 1
    assert stats["drop_counts"]["contains_digits"] == 1
    assert stats["drop_counts"]["duration_out_of_range"] == 1
    assert stats["drop_counts"]["duration_actual_out_of_range"] == 1
    assert any("minimal_pairs_40" in k for k in stats["drop_counts"])
    assert any("eval_sentences_30" in k for k in stats["drop_counts"])
    assert any("waxal" in k for k in stats["drop_counts"])

    untoned_rows = [
        json.loads(ln)
        for ln in (shard4_dir / "untoned.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(untoned_rows) == 2
    assert all("." not in r["id"] for r in untoned_rows)
    assert len({r["id"] for r in untoned_rows}) == 2
    assert Path(untoned_rows[0]["audio_path"]).is_file()

    # Convert V3 tagged JSONL -> OmniVoice atomic input JSONL
    v3_jsonl = shard4_dir / "v3_tagged.jsonl"
    v3_rows = [
        {**untoned_rows[0], "toned_unicode": "Kɔ̀fí bɛ́kɔ̀ sùkúù ànɔ̀pá yí."},
        {**untoned_rows[1], "toned_unicode": "Ɔ̀báà nó tɔ̀ɔ̀ àdùàné wɔ̀ dwá só."},
    ]
    v3_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in v3_rows), encoding="utf-8")
    atomic_in = shard4_dir / "atomic_input.jsonl"
    atom_res = W4S.build_shard_atomic_jsonl(v3_jsonl, atomic_in)
    assert atom_res["n_rows"] == 2
    assert atom_res["language_id"] == "twi-asante"
    assert atom_res["atomic_h_count"] > 0 and atom_res["atomic_l_count"] > 0
    atom_recs = [json.loads(ln) for ln in atomic_in.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert all(r["language_id"] == "twi-asante" and "<|H|>" in r["text"] for r in atom_recs)

    # Mock Higgs extraction output -> finalize_shard_done_marker cleans temp FLACs and writes _DONE.json
    _make_mock_extracted_shard(shard4_dir, "s04", n_clips=2, secs=4.0)
    assert (shard4_dir / "tmp_flac_24k").is_dir()
    assert W4S.is_shard_done(shard4_dir) is False
    marker = W4S.finalize_shard_done_marker(
        shard4_dir,
        shard_idx=4,
        cleanup_flac_dir=shard4_dir / "tmp_flac_24k",
    )
    assert marker["status"] == "ok" and marker["cleaned_temp_flacs"] is True
    assert not (shard4_dir / "tmp_flac_24k").exists()
    assert W4S.is_shard_done(shard4_dir) is True

    # Resume check: cmd_prepare_jw_shard skips already-done shard without even reading parquet
    rc_skip = W4S.main(
        [
            "prepare-jw-shard",
            "--shard-idx", "4",
            "--parquet-file", str(tmp_path / "nonexistent.parquet"),
            "--shard-out-dir", str(shard4_dir),
            "--no-exclude-waxal-test",
        ]
    )
    assert rc_skip == 0

    # Step 4.0 read-only shard 0..3 reuse + path relocation from stale /content/wave4_step40_accent_probe/
    step40_ro = tmp_path / "readonly_step40" / "shared_data" / "jw_tokens" / "train"
    _make_mock_extracted_shard(step40_ro, "step40", n_clips=6, secs=18.0)
    stale_lst = "/content/wave4_step40_accent_probe/jw_tokens/train/audios/shard-000000.tar /content/wave4_step40_accent_probe/jw_tokens/train/txts/shard-000000.jsonl 6 18.000\n"
    (step40_ro / "data_v3_2cl_atomic.lst").write_text(stale_lst, encoding="utf-8")

    reuse_dir = tmp_path / "jw_shards" / "shard_00000_00003_step40_reuse"
    reuse_marker = W4S.import_step40_reused_shards(step40_ro, reuse_dir)
    assert reuse_marker["source"] == "step40_reuse"
    assert reuse_marker["n_clips"] == 6
    assert W4S.is_shard_done(reuse_dir) is True
    # Source Step 4.0 .lst remained strictly untouched
    assert (step40_ro / "data_v3_2cl_atomic.lst").read_text(encoding="utf-8") == stale_lst
    # Relocated .lst points inside reuse_dir
    reloc_line = (reuse_dir / "data_v3_2cl_atomic.lst").read_text(encoding="utf-8").strip()
    assert str(reuse_dir.resolve().as_posix()) in reloc_line

    # Combine completed shards into local-SSD combined .lst
    comb_lst = tmp_path / "jw_twi_24shards_atomic_combined.lst"
    comb = W4S.combine_shard_manifests([reuse_dir, shard4_dir], comb_lst)
    assert comb["n_shard_dirs"] == 2
    assert comb["n_tar_shards"] == 2
    assert comb["total_clips"] == 8
    assert len(comb_lst.read_text(encoding="utf-8").strip().splitlines()) == 2

    # Incomplete shard dir fails loudly
    bad_dir = tmp_path / "jw_shards" / "shard_00005"
    bad_dir.mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        W4S.combine_shard_manifests([reuse_dir, bad_dir], comb_lst)


# ---------------------------------------------------------------------------
# 2. Data Config Repeat Weights, Full-SFT Config & Step 4.0 Compatibility
# ---------------------------------------------------------------------------
def test_step41_configs_repeat_weights_and_step40_backcompat(tmp_path: Path):
    tc, dc = W4S.build_step41_arm_a_configs(
        init_checkpoint_dir="/content/init",
        output_dir="/content/run",
        waxal_train_lst="/content/waxal.lst",
        jw_train_lst="/content/jw_24.lst",
        dev_lst="/content/dev.lst",
        resume_from_checkpoint="/content/run/checkpoint-1000",
    )
    assert tc["use_lora"] is False
    assert tc["steps"] == 2000
    assert tc["save_steps"] == 500
    assert tc["eval_steps"] == 500
    assert tc["keep_last_n_checkpoints"] == 4
    assert tc["learning_rate"] == pytest.approx(1.5e-5)
    assert tc["lr_scheduler_type"] == "cosine"
    assert tc["warmup_ratio"] == pytest.approx(0.05)
    assert tc["batch_tokens"] == 8192
    assert tc["gradient_accumulation_steps"] == 1
    assert tc["resume_from_checkpoint"] == "/content/run/checkpoint-1000"

    assert len(dc["train"]) == 2
    assert dc["train"][0]["name"] == "waxal_twi_atomic_v3_2cl"
    assert dc["train"][0]["repeat"] == 3 and isinstance(dc["train"][0]["repeat"], int)
    assert dc["train"][0]["manifest_path"] == ["/content/waxal.lst"]
    assert dc["train"][1]["name"] == "jw_twi_24shards_atomic_v3_2cl"
    assert dc["train"][1]["repeat"] == 2 and isinstance(dc["train"][1]["repeat"], int)
    assert dc["train"][1]["manifest_path"] == ["/content/jw_24.lst"]
    assert all("weight" not in entry for entry in dc["train"])

    # Mixture share math matches spec (~19.8% WAXAL audio/token batch share)
    mix = W4S.estimate_mixture_share(waxal_hours=9.96, jw_hours=60.62, waxal_repeat=3, jw_repeat=2)
    assert 0.19 <= mix["waxal_batch_share"] <= 0.21

    # Invalid repeat / keep_last_n rejected
    with pytest.raises(ValueError):
        W4S.build_step41_arm_a_configs(
            init_checkpoint_dir="/tmp/i",
            output_dir="/tmp/o",
            waxal_train_lst="/tmp/w.lst",
            jw_train_lst="/tmp/j.lst",
            waxal_repeat=1.5,  # type: ignore[arg-type]
        )
    with pytest.raises(AssertionError):
        W4S.build_step41_arm_a_configs(
            init_checkpoint_dir="/tmp/i",
            output_dir="/tmp/o",
            waxal_train_lst="/tmp/w.lst",
            jw_train_lst="/tmp/j.lst",
            keep_last_n_checkpoints=2,
        )

    # Step 4.0 defaults strictly preserved
    tc40, dc40 = W4P.build_arm_a_train_config(
        init_checkpoint_dir="/tmp/i",
        output_dir="/tmp/o",
        waxal_train_lst="/tmp/w.lst",
        jw_train_lst="/tmp/j.lst",
    )
    assert tc40["steps"] == 400 and tc40["keep_last_n_checkpoints"] == 2 and tc40["warmup_ratio"] == pytest.approx(0.08)
    assert "resume_from_checkpoint" not in tc40
    assert dc40["train"][0]["repeat"] == 1 and dc40["train"][1]["repeat"] == 1

    # CLI roundtrip
    cfg_dir = tmp_path / "cfg"
    rc = W4S.main(
        [
            "build-step41-config",
            "--init-ckpt", "/tmp/i",
            "--train-out-dir", "/tmp/o",
            "--waxal-train-lst", "/tmp/w.lst",
            "--jw-train-lst", "/tmp/j.lst",
            "--config-out-dir", str(cfg_dir),
        ]
    )
    assert rc == 0
    assert json.loads((cfg_dir / "train_config.json").read_text(encoding="utf-8"))["keep_last_n_checkpoints"] == 4
    assert json.loads((cfg_dir / "data_config.json").read_text(encoding="utf-8"))["train"][0]["repeat"] == 3


# ---------------------------------------------------------------------------
# 3. Tokenizer Invariants (transformers 5.x special-token preservation) & Duration Patch
# ---------------------------------------------------------------------------
class _Transformers5MockTokenizer:
    """Simulates Qwen2Tokenizer in transformers 5.x where replace_extra_special_tokens=False
    is required to preserve OmniVoice's 7 control tokens."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        chars = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZɛƐ .,?!'-")
        for idx, ch in enumerate(chars):
            self._vocab[ch] = idx
        self._vocab["ɔ"] = W4P.OMNIVOICE_LOWER_OPEN_O_ID
        base = W4P.OMNIVOICE_BASE_VOCAB_SIZE - len(W4P.OMNIVOICE_CONTROL_TOKENS)
        for i, ctrl in enumerate(W4P.OMNIVOICE_CONTROL_TOKENS):
            self._vocab[ctrl] = base + i
        used_ids = set(self._vocab.values())
        for i in range(W4P.OMNIVOICE_BASE_VOCAB_SIZE):
            if i not in used_ids:
                self._vocab[f"tok_{i}"] = i
        self._id_to_tok = {v: k for k, v in self._vocab.items()}
        self.all_special_tokens: list[str] = list(W4P.OMNIVOICE_CONTROL_TOKENS)

    def __len__(self) -> int:
        return len(self._vocab)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def add_special_tokens(
        self,
        special_tokens_dict: dict[str, Any],
        replace_extra_special_tokens: bool = True,
    ) -> int:
        new_toks = list(special_tokens_dict.get("extra_special_tokens") or [])
        if replace_extra_special_tokens:
            # Simulates transformers 5.x footgun overwriting existing special tokens
            self.all_special_tokens = []
        added = 0
        for tok in new_toks:
            if tok not in self._vocab:
                tid = len(self._vocab)
                self._vocab[tok] = tid
                self._id_to_tok[tid] = tok
                added += 1
            if tok not in self.all_special_tokens:
                self.all_special_tokens.append(tok)
        return added

    def add_tokens(self, tokens: list[Any]) -> int:
        added = 0
        for t in tokens:
            s = getattr(t, "content", str(t))
            if s not in self._vocab:
                tid = len(self._vocab)
                self._vocab[s] = tid
                self._id_to_tok[tid] = s
                added += 1
        return added

    def convert_tokens_to_ids(self, tok: str) -> int:
        return int(self._vocab.get(tok, -1))

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self._id_to_tok[int(i)] for i in ids]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        i = 0
        while i < len(text):
            if text.startswith(W4P.ATOMIC_H, i):
                out.append(self._vocab[W4P.ATOMIC_H])
                i += len(W4P.ATOMIC_H)
            elif text.startswith(W4P.ATOMIC_L, i):
                out.append(self._vocab[W4P.ATOMIC_L])
                i += len(W4P.ATOMIC_L)
            else:
                out.append(self._vocab[text[i]])
                i += 1
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        sp = set(self.all_special_tokens)
        return "".join(
            self._id_to_tok[int(i)]
            for i in ids
            if not (skip_special_tokens and self._id_to_tok[int(i)] in sp)
        )


def test_arm_a_atomic_tokenizer_invariants_and_duration_patch():
    tok = _Transformers5MockTokenizer()
    assert len(tok) == W4P.OMNIVOICE_BASE_VOCAB_SIZE
    W4P.register_arm_a_atomic_tokens(tok)
    assert len(tok) == W4P.ARM_A_VOCAB_SIZE
    assert tok.convert_tokens_to_ids(W4P.ATOMIC_H) == 151676
    assert tok.convert_tokens_to_ids(W4P.ATOMIC_L) == 151677
    assert tok.convert_tokens_to_ids(W4P.ATOMIC_OPEN_O_UPPER) == 151678
    for ctrl in W4P.OMNIVOICE_CONTROL_TOKENS:
        assert ctrl in tok.all_special_tokens
    assert W4P.ATOMIC_OPEN_O_UPPER not in tok.all_special_tokens

    audit = W4P.assert_arm_a_tokenizer_invariants(
        tok,
        ["Ɔ<|L|>ba<|H|>a no<|H|> bɛ<|H|>kɔ<|L|> fie."],
        ref_text_atomic="Kɔ<|L|>fi<|H|> bɛ<|H|>kɔ<|L|>.",
        label="step41_unit",
    )
    assert audit["passed"] is True
    assert audit["upper_open_o_occurrences"] == 1
    assert audit["split_byte_tokens"] == 0 and audit["mid_word_mn_splits"] == 0

    class _DummyEstimator:
        def calculate_total_weight(self, text: str) -> int:
            return len(text)

    est = _DummyEstimator()
    W4P.patch_rule_duration_estimator_for_atomic(est)
    W4P.patch_rule_duration_estimator_for_atomic(est)  # idempotent
    assert est.calculate_total_weight("Ɔ<|L|>ba<|H|>a no<|H|>") == est.calculate_total_weight("Ɔbaa no")


# ---------------------------------------------------------------------------
# 4. Griot ASR Transcript Join (`griot_atr_eo_conf_rate`) & Back-Compat
# ---------------------------------------------------------------------------
def test_accent_gate_griot_transcripts_csv_json_join_and_backcompat(tmp_path: Path):
    wdir = tmp_path / "wavs"
    w1 = _write_wav(wdir / "k100_s0.wav", duration_s=1.0, sr=16000)
    w2 = _write_wav(wdir / "k106_s0.wav", duration_s=1.0, sr=16000)

    # Eval-30 score manifest WITHOUT hyp_griot (exact Step 4.0 shape)
    manifest_p = tmp_path / "eval30_score_manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "jobs": [
                    {
                        "job_id": "k100_s0",
                        "prompt_id": "k100",
                        "k": 100,
                        "wav_path": str(w1),
                        "untoned_text": "Mekɔɔ fie bɛtɔɔ ɛmo",  # 4 ɔ + 2 ɛ = 6 ATR vowels
                    },
                    {
                        "job_id": "k106_s0",
                        "prompt_id": "k106",
                        "k": 106,
                        "wav_path": str(w2),
                        "untoned_text": "Kɔfi bɛkɔ",  # 2 ɔ + 1 ɛ = 3 ATR vowels
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    # 1. Backward compatibility: omitting --griot-transcripts leaves griot_atr_eo_conf_rate null (n=0)
    out_legacy = tmp_path / "out_legacy"
    rc0 = W4G.main(
        [
            "score",
            "--manifest", str(manifest_p),
            "--out-dir", str(out_legacy),
            "--backbone", "acoustic_only",
        ]
    )
    assert rc0 == 0
    sum_legacy = json.loads((out_legacy / "accent_gate_summary.json").read_text(encoding="utf-8"))
    assert sum_legacy["overall"]["griot_atr_eo_conf_rate"]["n"] == 0
    assert sum_legacy["overall"]["griot_atr_eo_conf_rate"]["median"] is None
    assert "griot_transcripts_source" not in sum_legacy

    # 2. CSV join from wave3_score_batch bo8_all_candidates.csv (multi-slot: winner/slot-0 must win!)
    csv_p = tmp_path / "bo8_all_candidates.csv"
    with open(csv_p, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["job_id", "prompt_id", "k", "slot", "is_winner", "wav_path", "untoned_text", "hyp_griot"],
        )
        w.writeheader()
        # Non-winner slot 1 with 0% confusion
        w.writerow(
            {
                "job_id": "k100_s1",
                "prompt_id": "k100",
                "k": 100,
                "slot": 1,
                "is_winner": "False",
                "wav_path": "/stale/path/k100_s1.wav",
                "untoned_text": "Mekɔɔ fie bɛtɔɔ ɛmo",
                "hyp_griot": "Mekɔɔ fie bɛtɔɔ ɛmo",
            }
        )
        # Winner slot 0 with exact ATR flattening: 2 of 6 flattened -> 1/3
        w.writerow(
            {
                "job_id": "k100_s0",
                "prompt_id": "k100",
                "k": 100,
                "slot": 0,
                "is_winner": "True",
                "wav_path": "/stale/path/k100_s0.wav",
                "untoned_text": "Mekɔɔ fie bɛtɔɔ ɛmo",
                "hyp_griot": "Mekoo fie bɛtɔɔ ɛmo",
            }
        )
        # k106 matched via k / wav_stem with 1 of 3 flattened -> 1/3
        w.writerow(
            {
                "job_id": "k106_s0",
                "prompt_id": "k106",
                "k": 106,
                "slot": 0,
                "is_winner": "True",
                "wav_path": "/stale/path/k106_s0.wav",
                "untoned_text": "Kɔfi bɛkɔ",
                "hyp_griot": "Kofi bɛkɔ",
            }
        )

    out_joined = tmp_path / "out_joined"
    rc1 = W4G.main(
        [
            "score",
            "--manifest", str(manifest_p),
            "--griot-transcripts", str(csv_p),
            "--out-dir", str(out_joined),
            "--backbone", "acoustic_only",
        ]
    )
    assert rc1 == 0
    sum_joined = json.loads((out_joined / "accent_gate_summary.json").read_text(encoding="utf-8"))
    assert sum_joined["griot_transcripts_matched"] == 2
    assert sum_joined["overall"]["griot_atr_eo_conf_rate"]["n"] == 2
    assert sum_joined["overall"]["griot_atr_eo_conf_rate"]["mean"] == pytest.approx(1.0 / 3.0, abs=1e-4)
    assert sum_joined["slices"]["asante_24"]["griot_atr_eo_conf_rate"]["n"] == 2

    # 3. --wav-dir mode + JSON transcripts (falls back to lookup's untoned_text!)
    json_p = tmp_path / "griot_hyps.json"
    json_p.write_text(
        json.dumps(
            [
                {"job_id": "k100_s0", "k": 100, "untoned_text": "ɛɔ", "hyp_griot": "eo"},
                {"job_id": "k106_s0", "k": 106, "untoned_text": "ɛɔ", "hyp_griot": "ɛɔ"},
            ]
        ),
        encoding="utf-8",
    )
    out_wdir = tmp_path / "out_wdir"
    rc2 = W4G.main(
        [
            "score",
            "--wav-dir", str(wdir),
            "--griot-transcripts", str(json_p),
            "--out-dir", str(out_wdir),
            "--backbone", "acoustic_only",
        ]
    )
    assert rc2 == 0
    sum_wdir = json.loads((out_wdir / "accent_gate_summary.json").read_text(encoding="utf-8"))
    assert sum_wdir["overall"]["griot_atr_eo_conf_rate"]["n"] == 2
    assert sum_wdir["overall"]["griot_atr_eo_conf_rate"]["mean"] == pytest.approx(0.5, abs=1e-4)

    # 4. Direct score_wav(..., griot_lookup=lookup) + inline hyp_griot precedence
    lookup = W4G.load_griot_transcript_lookup(json_p)
    u_in, h_in, ext_flag = W4G.resolve_griot_transcript(
        {"job_id": "k100_s0", "untoned_text": "ɛɔ", "hyp_griot": "ɛɔ"},
        lookup,
    )
    assert u_in == "ɛɔ" and h_in == "ɛɔ" and ext_flag is False

    # Build tiny mock model to exercise AccentGateModel.score_wav(..., griot_lookup=lookup)
    ext = W4G.AccentFeatureExtractor(backbone="acoustic_only")
    dummy_pca = W4G.StreamPCAEncoder(pca_dim=2)
    dummy_model = W4G.AccentGateModel(
        backbone="acoustic_only",
        pca_encoder=dummy_pca,
        nuisance={"u_nuis": np.zeros((2, 0))},
        manifold={"mu_nat": np.zeros(2), "precision_nat": np.eye(2), "oof_median_d": 1.0, "oof_iqr_sigma": 1.0},
        probe={"weights": np.zeros(2), "bias": 0.0, "temperature": 1.0},
    )
    res_sw = dummy_model.score_wav(w1, ext, clip_meta={"job_id": "k100_s0"}, griot_lookup=lookup)
    assert res_sw["griot_atr_eo_conf_rate"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 5. Stage-3B Ranker, Ladder Summarizer & Top-2 24 kHz 7-Clip Ear-Check Export
# ---------------------------------------------------------------------------
def test_stage3b_selector_ladder_summarizer_and_top2_ear_check_wavs(tmp_path: Path):
    # Stage-3B selector: CER > 11.5% demoted; always_include arm_a_s2000 kept in mandatory Top-2
    stage3a = {
        "arm_a_s500": {"native_accent_score": 0.72, "asante_24_tone_bacc_2class": 0.73, "cer_pct": 8.5},
        "arm_a_s1000": {"native_accent_score": 0.80, "asante_24_tone_bacc_2class": 0.77, "cer_pct": 8.0},
        "arm_a_s1500": {"native_accent_score": 0.84, "asante_24_tone_bacc_2class": 0.79, "cer_pct": 7.8},
        "arm_a_s2000": {"native_accent_score": 0.76, "asante_24_tone_bacc_2class": 0.75, "cer_pct": 8.2},
    }
    plan = W4S.select_stage3b_cf40_plan(stage3a, always_include="arm_a_s2000", top_k_mandatory=2)
    assert plan["ranked"][0] == "arm_a_s1500"
    assert plan["mandatory"] == ["arm_a_s1500", "arm_a_s2000"]
    assert plan["optional"] == ["arm_a_s1000", "arm_a_s500"]

    # End-to-end summarize_step41 comparing s400 vs s500..s2000 (s500/s1000 without CF-40 simulates 80GB adaptive skip)
    ckpt_specs: dict[str, dict[str, Any]] = {}
    configs = [
        ("arm_a_s400", 0.74, 0.74, 8.9, 0.825, 2.84, 0.140, True),
        ("arm_a_s500", 0.76, 0.75, 8.4, None, None, 0.110, False),
        ("arm_a_s1000", 0.80, 0.77, 8.1, None, None, 0.095, False),
        ("arm_a_s1500", 0.85, 0.80, 7.6, 0.875, 3.15, 0.065, True),
        ("arm_a_s2000", 0.82, 0.78, 7.9, 0.850, 3.00, 0.080, True),
    ]
    for name, acc, bacc, cer, cf_flip, cf_st, atr_conf, has_cf in configs:
        cdir = tmp_path / name
        wdir = cdir / "wavs"
        for k in W4S.STEP41_EAR_CHECK_KS:
            _write_wav(wdir / f"k{k:03d}_s0.wav", duration_s=0.3, sr=24000)
        ev_p = cdir / "eval.json"
        ev_p.write_text(
            json.dumps(
                {
                    "support_gate": {
                        "single_take": {
                            "tone_bacc_2class": bacc - 0.01,
                            "unit_r": 0.52,
                            "cer_pct": cer,
                            "hnr_db": 16.2,
                            "slices": {"asante_24": {"tone_bacc_2class": bacc, "unit_r": 0.54}},
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        ac_p = cdir / "accent.json"
        ac_p.write_text(
            json.dumps(
                {
                    "slices": {
                        "asante_24": {
                            "native_accent_score": {"median": acc},
                            "vowel_diphthong_bark": {"median": 1.15},
                            "rhythm_npvi_v": {"median": 52.0},
                            "griot_atr_eo_conf_rate": {"median": atr_conf},
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        cf_p = None
        if has_cf:
            cf_p = cdir / "cf40.json"
            cf_p.write_text(
                json.dumps(
                    {
                        "support_gate": {
                            "cf40_single_take": {
                                "flip_accuracy": cf_flip,
                                "signed_delta_f0_st": cf_st,
                                "valid_pairs": 40,
                                "no_voiced_f0_count": 0,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
        ckpt_specs[name] = {
            "eval_json": ev_p,
            "cf40_json": cf_p,
            "accent_json": ac_p,
            "eval_wav_dir": wdir,
        }

    out_sum = tmp_path / "summary"
    out_ear = tmp_path / "ear_wavs"
    res = W4S.summarize_step41(ckpt_inputs=ckpt_specs, out_dir=out_sum, ear_out_dir=out_ear)
    assert res["schema_version"] == "wave4_step41_summary_v1"
    assert res["decision"]["verdict"] == "SCALE_PROMOTE_WINNER"
    assert res["decision"]["top1_checkpoint"] == "arm_a_s1500"
    assert res["decision"]["runner_up_checkpoint"] == "arm_a_s2000"
    assert res["decision"]["deltas_top1_vs_s400"]["native_accent_score"] == pytest.approx(0.11, abs=1e-4)
    assert res["decision"]["deltas_top1_vs_s400"]["griot_atr_eo_conf_rate"] == pytest.approx(-0.075, abs=1e-4)

    md_text = (out_sum / "step41_summary.md").read_text(encoding="utf-8")
    assert "arm_a_s400" in md_text and "arm_a_s1500" in md_text and "Griot ATR" in md_text

    # Top-2 matched 7-clip 24 kHz shortlist triplets + blind key verified
    blind_key = json.loads((out_ear / "shortlist_triplets" / "blind_key.json").read_text(encoding="utf-8"))
    assert blind_key["role_to_checkpoint"] == {
        "s400_base": "arm_a_s400",
        "top1": "arm_a_s1500",
        "runner_up": "arm_a_s2000",
    }
    assert len(blind_key["shortlist_files"]["top1"]) == 7
    assert len(blind_key["shortlist_files"]["runner_up"]) == 7
    assert (out_ear / "shortlist_triplets" / "k189_top1.wav").is_file()
    assert res["ear_check_manifest"]["verified_sample_rates_hz"] == [24000]

    # Sample-rate guardrail rejects non-24 kHz ear-check WAV
    bad_wdir = tmp_path / "bad_sr_wavs"
    for k in W4S.STEP41_EAR_CHECK_KS:
        _write_wav(bad_wdir / f"k{k:03d}_s0.wav", duration_s=0.3, sr=16000)
    with pytest.raises(ValueError, match="sample rate"):
        W4S.export_step41_ear_check_wavs(
            {"arm_a_s2000": bad_wdir},
            tmp_path / "bad_ear",
            top2_checkpoints=["arm_a_s2000"],
        )


# ---------------------------------------------------------------------------
# 6. Step 4.1 Colab Notebook Schema, Real-Argparse CLI & Guardrail Contracts
# ---------------------------------------------------------------------------
def _load_step41_nb() -> tuple[dict[str, Any], nbformat.NotebookNode]:
    nb_path = WORKTREE_ROOT / NB_STEP41_NAME
    assert nb_path.is_file(), f"Missing notebook: {nb_path}"
    raw = nb_path.read_text(encoding="utf-8")
    return json.loads(raw), nbformat.reads(raw, as_version=4)


def _step41_code_cells() -> dict[str, str]:
    _, nb = _load_step41_nb()
    return {str(c.get("id") or f"cell_{i}"): c.source for i, c in enumerate(nb.cells) if c.cell_type == "code"}


def _step41_parsers() -> dict[str, argparse.ArgumentParser]:
    return {
        "scripts/wave4_step41_scale.py": W4S.build_arg_parser(),
        "scripts/wave4_accent_probe.py": W4P.build_arg_parser(),
        "scripts/wave4_accent_gate.py": W4G.build_arg_parser(),
        "scripts/wave2_toned_tts.py": W2.build_parser(),
        "scripts/wave2_tone_tagger.py": W2TT.build_arg_parser(),
        "scripts/wave3_score_batch.py": W3S.build_arg_parser(),
    }


def _extract_list_tokens(node: ast.AST, *, step_value: int | None = None) -> list[str | None]:
    if not isinstance(node, (ast.List, ast.Tuple)):
        return []
    out: list[str | None] = []
    for elt in node.elts:
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
            out.append(elt.value)
        elif isinstance(elt, ast.JoinedStr) and step_value is not None:
            parts: list[str] = []
            resolved = True
            for val in elt.values:
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    parts.append(val.value)
                elif (
                    isinstance(val, ast.FormattedValue)
                    and isinstance(val.value, ast.Name)
                    and val.value.id == "step"
                ):
                    parts.append(str(step_value))
                else:
                    resolved = False
                    break
            out.append("".join(parts) if resolved else None)
        elif isinstance(elt, ast.Starred):
            out.append(None)
        else:
            out.append(None)
    return out


def _resolve_for_step_values(for_node: ast.For) -> list[int]:
    """Resolve `for step in CHECKPOINT_LADDER:` or `for step in (400, *CHECKPOINT_LADDER):`."""
    if not (isinstance(for_node.target, ast.Name) and for_node.target.id == "step"):
        return []
    it = for_node.iter
    if isinstance(it, ast.Name) and it.id == "CHECKPOINT_LADDER":
        return list(W4S.STEP41_CHECKPOINT_LADDER)
    if isinstance(it, (ast.Tuple, ast.List)):
        vals: list[int] = []
        for elt in it.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, int):
                vals.append(int(elt.value))
            elif (
                isinstance(elt, ast.Starred)
                and isinstance(elt.value, ast.Name)
                and elt.value.id == "CHECKPOINT_LADDER"
            ):
                vals.extend(W4S.STEP41_CHECKPOINT_LADDER)
        return vals
    return []


def _get_subparser(parser: argparse.ArgumentParser, subcmd: str | None) -> argparse.ArgumentParser:
    if subcmd is None:
        return parser
    for act in parser._actions:
        if isinstance(act, argparse._SubParsersAction):
            assert subcmd in act.choices, f"Unknown subcommand {subcmd!r}; valid={sorted(act.choices.keys())}"
            return act.choices[subcmd]
    raise AssertionError(f"No subparsers for {subcmd!r}")


def test_step41_notebook_valid_nbformat_v4_14_cells_a100_and_ast_compile():
    nb_json, nb = _load_step41_nb()
    nbformat.validate(nb)
    assert nb.nbformat == 4
    assert len(nb.cells) == 14
    assert nb_json["metadata"]["accelerator"] == "GPU"
    assert nb_json["metadata"]["colab"]["gpuType"] == "A100"

    md_cells = [c for c in nb.cells if c.cell_type == "markdown"]
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(md_cells) == 7 and len(code_cells) == 7

    for idx, cell in enumerate(code_cells):
        ast.parse(cell.source, filename=f"{NB_STEP41_NAME}#code_{idx}")
        compile(cell.source, f"{NB_STEP41_NAME}#code_{idx}", "exec")


def test_step41_notebook_all_cli_flags_match_real_argparse_verbatim():
    parsers = _step41_parsers()
    cells = _step41_code_cells()
    invocations: list[dict[str, Any]] = []
    dynamic_flags_checked: set[tuple[str, str]] = set()

    for cid, src in cells.items():
        tree = ast.parse(src, filename=f"{NB_STEP41_NAME}#{cid}")
        var_cmds: dict[str, dict[str, Any]] = {}

        def _register(name: str | None, toks: list[str | None]) -> None:
            s_idx = next((i for i, t in enumerate(toks) if isinstance(t, str) and t in parsers), None)
            if s_idx is None:
                return
            script = toks[s_idx]
            assert script is not None
            rest = toks[s_idx + 1 :]
            has_sub = any(isinstance(a, argparse._SubParsersAction) for a in parsers[script]._actions)
            subcmd: str | None = None
            arg_toks = rest
            if has_sub:
                assert rest and isinstance(rest[0], str) and not rest[0].startswith("-")
                subcmd = rest[0]
                arg_toks = rest[1:]
            rec = {"cell_id": cid, "script": script, "subcmd": subcmd, "segments": [arg_toks]}
            if name is not None:
                var_cmds[name] = rec
            invocations.append(rec)

        def _visit(node: ast.AST, active_steps: list[int] | None = None) -> None:
            if isinstance(node, ast.For):
                for_steps = _resolve_for_step_values(node)
                next_steps = for_steps if for_steps else active_steps
                for child in ast.iter_child_nodes(node):
                    _visit(child, next_steps)
                return

            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                toks = _extract_list_tokens(node.value)
                if toks:
                    _register(node.targets[0].id, toks)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "subprocess"
                    and node.func.attr in ("run", "Popen")
                    and node.args
                ):
                    toks = _extract_list_tokens(node.args[0])
                    if toks:
                        _register(None, toks)
                elif isinstance(node.func.value, ast.Name) and node.func.value.id in var_cmds:
                    rec = var_cmds[node.func.value.id]
                    if node.func.attr == "extend" and node.args:
                        arg0 = node.args[0]
                        has_fstring = isinstance(arg0, (ast.List, ast.Tuple)) and any(
                            isinstance(e, ast.JoinedStr) for e in arg0.elts
                        )
                        if has_fstring:
                            steps_to_expand = active_steps or [400, *W4S.STEP41_CHECKPOINT_LADDER]
                            for sv in steps_to_expand:
                                ext = _extract_list_tokens(arg0, step_value=sv)
                                if ext:
                                    rec["segments"].append(ext)
                                    for t in ext:
                                        if isinstance(t, str) and t.startswith("--s"):
                                            dynamic_flags_checked.add((str(rec["subcmd"]), t))
                        else:
                            ext = _extract_list_tokens(arg0)
                            if ext:
                                rec["segments"].append(ext)
                    elif node.func.attr == "append" and node.args:
                        a0 = node.args[0]
                        if isinstance(a0, ast.Constant) and isinstance(a0.value, str):
                            rec["segments"].append([a0.value])

            for child in ast.iter_child_nodes(node):
                _visit(child, active_steps)

        _visit(tree)

    seen_cmds: set[tuple[str, str | None]] = set()
    total_flags = 0
    for inv in invocations:
        subp = _get_subparser(parsers[inv["script"]], inv["subcmd"])
        opt_actions = subp._option_string_actions
        seen_cmds.add((inv["script"], inv["subcmd"]))
        for seg in inv["segments"]:
            i = 0
            while i < len(seg):
                tok = seg[i]
                if isinstance(tok, str) and tok.startswith("-"):
                    assert tok in opt_actions, (
                        f"Unknown flag {tok!r} in {inv['cell_id']} ({inv['script']} {inv['subcmd']}); "
                        f"valid={sorted(opt_actions.keys())}"
                    )
                    act = opt_actions[tok]
                    total_flags += 1
                    is_bool = isinstance(
                        act, (argparse._StoreTrueAction, argparse._StoreFalseAction, argparse._StoreConstAction)
                    )
                    if is_bool:
                        i += 1
                    else:
                        assert i + 1 < len(seg), f"Flag {tok!r} missing value in {inv['cell_id']}"
                        val = seg[i + 1]
                        if val is not None and act.choices is not None:
                            assert val in {str(c) for c in act.choices}
                        i += 2
                else:
                    i += 1

    # P2 #3: Assert every dynamic f"--s{step}-*" flag across (400, *CHECKPOINT_LADDER) was expanded & verified
    for step in W4S.STEP41_CHECKPOINT_LADDER:
        assert ("select-stage3b-cf40", f"--s{step}-eval") in dynamic_flags_checked
        assert ("select-stage3b-cf40", f"--s{step}-accent") in dynamic_flags_checked
    for step in (400, *W4S.STEP41_CHECKPOINT_LADDER):
        assert ("summarize-step41", f"--s{step}-eval") in dynamic_flags_checked
        assert ("summarize-step41", f"--s{step}-cf40") in dynamic_flags_checked
        assert ("summarize-step41", f"--s{step}-accent") in dynamic_flags_checked
        assert ("summarize-step41", f"--s{step}-wav-dir") in dynamic_flags_checked
    assert len(dynamic_flags_checked) == 28

    required_cmds = {
        ("scripts/wave2_toned_tts.py", "install-py313-patch"),
        ("scripts/wave2_tone_tagger.py", "infer"),
        ("scripts/wave4_accent_probe.py", "rewrite-atomic-shards"),
        ("scripts/wave4_accent_probe.py", "prepare-atomic-init-ckpt"),
        ("scripts/wave4_accent_probe.py", "audit-tokenizer"),
        ("scripts/wave4_accent_probe.py", "synth-omnivoice-arm"),
        ("scripts/wave4_step41_scale.py", "import-step40-shards"),
        ("scripts/wave4_step41_scale.py", "prepare-jw-shard"),
        ("scripts/wave4_step41_scale.py", "build-shard-atomic-input"),
        ("scripts/wave4_step41_scale.py", "finalize-jw-shard"),
        ("scripts/wave4_step41_scale.py", "combine-jw-shards"),
        ("scripts/wave4_step41_scale.py", "build-step41-config"),
        ("scripts/wave4_step41_scale.py", "select-stage3b-cf40"),
        ("scripts/wave4_step41_scale.py", "summarize-step41"),
        ("scripts/wave4_accent_gate.py", "score"),
        ("scripts/wave3_score_batch.py", "score-bo8"),
        ("scripts/wave3_score_batch.py", "score-cf40"),
    }
    missing = required_cmds - seen_cmds
    assert not missing, f"Missing required Step 4.1 CLI calls: {sorted(missing)}"
    # Step 4.1 MUST reuse cached Accent Gate v2 (never refit or recalibrate)
    assert ("scripts/wave4_accent_gate.py", "fit") not in seen_cmds
    assert ("scripts/wave4_accent_gate.py", "calibrate") not in seen_cmds
    assert total_flags >= 125


def test_step41_cell0_14_readonly_roots_cu_cap_sha256_and_try_finally_unassign():
    cells = _step41_code_cells()
    all_code = "\n".join(cells.values())

    # Isolated-exec Cell 0 guardrail checks
    ns: dict[str, Any] = {}
    exec(compile(cells["code-step41-0"], f"{NB_STEP41_NAME}#code-step41-0", "exec"), ns)

    ro_roots = ns["READONLY_DRIVE_ROOTS"]
    assert len(ro_roots) == 14
    for suf in EXPECTED_14_RO_SUFFIXES:
        assert any(r.endswith(suf) for r in ro_roots), f"Missing read-only upstream root: {suf!r}"

    # Every single upstream root (including Step 4.0!) MUST raise PermissionError on write
    for ro in ro_roots:
        with pytest.raises(PermissionError):
            ns["_assert_not_readonly_drive_write"](f"{ro}/forbidden.json")
        with pytest.raises(PermissionError):
            ns["_assert_not_readonly_drive_write"](f"{ro}/nested/model.safetensors")

    # Isolated writable Drive root strictly under wave4_accent/step41_arm_a_scale
    assert ns["DRIVE_OUT"].endswith("wave4_accent/step41_arm_a_scale")
    ns["_assert_not_readonly_drive_write"](f"{ns['DRIVE_OUT']}/step41_summary.json")

    # Locked Step 4.1 parameters
    assert ns["CU_CAP"] == pytest.approx(18.0)
    assert ns["LEDGER_FILENAME"] == "cu_ledger_step41.json"
    assert ns["DENOISE"] is False
    assert ns["AUTO_DISCONNECT"] is True
    assert ns["JW_SHARD_START"] == 0 and ns["JW_SHARD_END"] == 23
    assert ns["WAXAL_REPEAT"] == 3 and ns["JW_REPEAT"] == 2
    assert ns["ARM_A_STEPS"] == 2000 and ns["ARM_A_SAVE_STEPS"] == 500 and ns["ARM_A_KEEP_LAST_N"] == 4
    assert ns["ARM_A_LR"] == pytest.approx(1.5e-5) and ns["ARM_A_WARMUP_RATIO"] == pytest.approx(0.05)
    assert tuple(ns["CHECKPOINT_LADDER"]) == (500, 1000, 1500, 2000)
    assert tuple(ns["EVAL_ORDER"]) == (2000, 1500, 1000, 500)
    assert tuple(ns["EAR_CHECK_KS"]) == (11, 100, 106, 124, 172, 182, 189)

    # Operational invariants across notebook
    assert "omnivoice.scripts.extract_audio_tokens" in cells["code-step41-2"]
    assert "omnivoice.cli.train" in cells["code-step41-3"]
    assert "latest_ckpt.tar" in cells["code-step41-3"]
    assert "checkpoint_sha256_manifest.json" in all_code
    assert "s_sha != ARM_A_INIT_SHA256" in cells["code-step41-3"]
    assert "--griot-transcripts" in cells["code-step41-4"]
    assert "--griot-transcripts" in cells["code-step41-5"]
    assert "verify_sha256=True" in cells["code-step41-4"]
    assert "PHASE1_ONLY" in cells["code-step41-2"] and "PHASE1_ONLY" in cells["code-step41-3"]

    # Guaranteed disconnect_runtime_safely inside try/finally in Cell 6 (verified via AST!)
    tree6 = ast.parse(cells["code-step41-6"], filename=f"{NB_STEP41_NAME}#code-step41-6")
    try_nodes = [n for n in ast.walk(tree6) if isinstance(n, ast.Try) and n.finalbody]
    assert try_nodes, "Cell 6 MUST wrap finalization in try/finally"
    finally_src = "\n".join(ast.unparse(stmt) for tn in try_nodes for stmt in tn.finalbody)
    assert "disconnect_runtime_safely('step41_complete')" in finally_src or 'disconnect_runtime_safely("step41_complete")' in finally_src
    assert "runtime.unassign()" in cells["code-step41-1"]
    assert "save_ledger()" in cells["code-step41-1"]


# ---------------------------------------------------------------------------
# 7. Audit P1 #1-#3 & P2 #1-#2 Regression Tests
# ---------------------------------------------------------------------------
def _extract_fn_from_cell(cell_src: str, fn_name: str, extra_ns: dict[str, Any] | None = None) -> Any:
    tree = ast.parse(cell_src)
    fn_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fn_name]
    assert fn_nodes, f"Function {fn_name!r} not found in cell"
    mod = ast.Module(body=[fn_nodes[0]], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns: dict[str, Any] = dict(extra_ns or {})
    exec(compile(mod, f"<{fn_name}>", "exec"), ns)
    return ns[fn_name]


def test_p1_1_milestone_quiescence_popen_try_finally_and_post_exit_resync(tmp_path: Path):
    cells = _step41_code_cells()
    c3 = cells["code-step41-3"]
    tree3 = ast.parse(c3, filename=f"{NB_STEP41_NAME}#code-step41-3")

    # 1. AST: subprocess.Popen monitoring loop wrapped in try/finally with terminate + wait(timeout=30) + kill
    popen_finally_nodes = [
        n
        for n in ast.walk(tree3)
        if isinstance(n, ast.Try)
        and n.finalbody
        and "proc.poll() is None" in "\n".join(ast.unparse(s) for s in n.finalbody)
    ]
    assert popen_finally_nodes, "Cell 3 MUST wrap Popen monitoring loop in try/finally"
    fin_src = "\n".join(ast.unparse(s) for s in popen_finally_nodes[0].finalbody)
    assert "proc.terminate()" in fin_src
    assert "timeout=30" in fin_src
    assert "proc.kill()" in fin_src

    # 2. AST: Post-exit re-sync runs sync_dir_atomic over CHECKPOINT_LADDER regardless of synced_steps
    assert "tokenizer_config.json" in c3
    assert "st_mtime_ns" in c3
    assert "optimizer.bin" in c3
    post_exit_idx = c3.index("Re-sync ALL completed milestone checkpoints")
    post_exit_tail = c3[post_exit_idx:]
    assert "for step in CHECKPOINT_LADDER:" in post_exit_tail
    assert "sync_dir_atomic(loc_c, drv_c, skip_existing_same_size=True)" in post_exit_tail
    assert "if step not in synced_steps:" not in post_exit_tail[: post_exit_tail.index("resume_tar_drive")]

    # 3. Isolated execution of _checkpoint_snapshot and _wait_checkpoint_quiescent
    import time as _time

    snap_fn = _extract_fn_from_cell(c3, "_checkpoint_snapshot", {"Path": Path})
    wait_ns: dict[str, Any] = {
        "Path": Path,
        "time": _time,
        "REQUIRED_CKPT_FILES": ("model.safetensors", "config.json", "tokenizer_config.json"),
        "_checkpoint_snapshot": snap_fn,
        "total_cu": lambda: 1.0,
        "CU_CAP": 18.0,
        "EVAL_RESERVE_CU": 3.5,
    }
    wait_fn = _extract_fn_from_cell(c3, "_wait_checkpoint_quiescent", wait_ns)

    ckpt_dir = tmp_path / "checkpoint-500"
    ckpt_dir.mkdir()
    (ckpt_dir / "model.safetensors").write_bytes(b"weights")
    (ckpt_dir / "config.json").write_text("{}", encoding="utf-8")

    # Missing tokenizer_config.json -> returns False immediately
    assert wait_fn(ckpt_dir, save_resume_tar=True, proc_running=True, poll_interval_s=0.01, timeout_s=0.05) is False

    # Add tokenizer_config.json -> quiescent snapshot without optimizer/scheduler returns True
    (ckpt_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    assert wait_fn(ckpt_dir, save_resume_tar=True, proc_running=True, poll_interval_s=0.01, timeout_s=0.05) is True

    # Scheduler present without optimizer.bin -> waits cleanly up to timeout without hanging, then returns True
    (ckpt_dir / "scheduler.bin").write_bytes(b"sched")
    t0 = _time.monotonic()
    res_timeout = wait_fn(ckpt_dir, save_resume_tar=True, proc_running=True, poll_interval_s=0.01, timeout_s=0.04)
    assert res_timeout is True
    assert (_time.monotonic() - t0) >= 0.03

    # Adding optimizer.bin -> returns True on first stable poll
    (ckpt_dir / "optimizer.bin").write_bytes(b"opt")
    assert wait_fn(ckpt_dir, save_resume_tar=True, proc_running=True, poll_interval_s=0.01, timeout_s=0.5) is True


def test_p1_2_disconnect_runtime_safely_cu_cap_and_cells1_to_6_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import types

    cells = _step41_code_cells()
    c1 = cells["code-step41-1"]

    # 1. Cell 1 defines disconnect_runtime_safely and calls it BEFORE raising in check_cu_cap and PRIOR_CU >= CU_CAP
    tree1 = ast.parse(c1, filename=f"{NB_STEP41_NAME}#code-step41-1")
    check_fn_node = next(n for n in ast.walk(tree1) if isinstance(n, ast.FunctionDef) and n.name == "check_cu_cap")
    check_src = ast.unparse(check_fn_node)
    assert "disconnect_runtime_safely(" in check_src
    assert check_src.index("disconnect_runtime_safely(") < check_src.index("raise RuntimeError")
    prior_idx = c1.index("if PRIOR_CU >= CU_CAP:")
    prior_block = c1[prior_idx : prior_idx + 220]
    assert "disconnect_runtime_safely(" in prior_block
    assert prior_block.index("disconnect_runtime_safely(") < prior_block.index("raise RuntimeError")

    # 2. Cells 2-5 wrap their execution body in try ... except BaseException calling disconnect_runtime_safely + raise
    for cid in ("code-step41-2", "code-step41-3", "code-step41-4", "code-step41-5"):
        tree = ast.parse(cells[cid], filename=f"{NB_STEP41_NAME}#{cid}")
        guarded = False
        for node in tree.body:
            if isinstance(node, ast.Try):
                for h in node.handlers:
                    if isinstance(h.type, ast.Name) and h.type.id == "BaseException":
                        h_src = "\n".join(ast.unparse(s) for s in h.body)
                        has_raise = any(isinstance(s, ast.Raise) for s in h.body)
                        if "disconnect_runtime_safely(" in h_src and has_raise:
                            guarded = True
        assert guarded, f"{cid} MUST wrap its body in try ... except BaseException: disconnect_runtime_safely(...); raise"

    # 3. Isolated execution: hitting check_cu_cap calls save_ledger() AND runtime.unassign() BEFORE raising RuntimeError
    events: list[str] = []
    fake_colab = types.ModuleType("google.colab")
    fake_runtime = types.ModuleType("google.colab.runtime")
    fake_runtime.unassign = lambda: events.append("unassign")  # type: ignore[attr-defined]
    fake_colab.runtime = fake_runtime  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google.colab", fake_colab)
    monkeypatch.setitem(sys.modules, "google.colab.runtime", fake_runtime)

    smi_file = tmp_path / "smi_step41.csv"
    smi_file.write_text("gpu,util\n", encoding="utf-8")
    ns: dict[str, Any] = {
        "Path": Path,
        "AUTO_DISCONNECT": True,
        "_RUNTIME_DISCONNECTED": False,
        "SMI_LOG_PATH": smi_file,
        "DRIVE_LOGS_DIR": str(tmp_path / "logs"),
        "LEDGER_PATH": tmp_path / "cu_ledger_step41.json",
        "CU_CAP": 18.0,
        "total_cu": lambda: 18.5,
        "remaining_cu": lambda: 0.0,
        "save_ledger": lambda: events.append("save_ledger"),
        "copy_file_atomic": lambda src, dst: events.append("copy_smi"),
    }
    disc_fn = _extract_fn_from_cell(c1, "disconnect_runtime_safely", ns)
    ns["disconnect_runtime_safely"] = disc_fn
    cap_fn = _extract_fn_from_cell(c1, "check_cu_cap", ns)

    with pytest.raises(RuntimeError, match="Hard CU cap reached"):
        cap_fn("test-stage")
    assert "copy_smi" in events
    assert "save_ledger" in events
    assert events.count("unassign") == 1


def test_p1_3_stale_shard_wipe_rebuild_lst_sync_order_and_drive_done_strictness(tmp_path: Path):
    import fnmatch
    import os
    import shutil

    # 1. is_shard_done(drive_dir) MUST reject Drive dir whose .lst points to local SSD files missing from drive_dir
    local_dir = tmp_path / "local_shard"
    _make_mock_extracted_shard(local_dir, "loc", n_clips=3, secs=9.0)
    W4S.finalize_shard_done_marker(local_dir, shard_idx=4, source="step41_extracted")
    assert W4S.is_shard_done(local_dir) is True

    drive_incomplete = tmp_path / "drive_shard_missing_tars"
    drive_incomplete.mkdir()
    shutil.copy2(local_dir / "data_v3_2cl_atomic.lst", drive_incomplete / "data_v3_2cl_atomic.lst")
    shutil.copy2(local_dir / "_DONE.json", drive_incomplete / "_DONE.json")
    # Local tar/jsonl still exist on SSD, so raw fallback would pass — but is_shard_done MUST reject!
    assert W4S.is_shard_done(drive_incomplete) is False
    with pytest.raises(FileNotFoundError):
        W4S.relocate_and_validate_lst(
            drive_incomplete / "data_v3_2cl_atomic.lst",
            drive_incomplete,
            allow_raw_fallback=False,
        )
    # Explicit allow_raw_fallback=True remains backward-compatible
    fb_lines, fb_clips, _ = W4S.relocate_and_validate_lst(
        drive_incomplete / "data_v3_2cl_atomic.lst",
        drive_incomplete,
        allow_raw_fallback=True,
    )
    assert len(fb_lines) == 1 and fb_clips == 3

    # 2. finalize_shard_done_marker / --rebuild-lst ignores stale data_v3_2cl_atomic.lst
    retry_dir = tmp_path / "retry_shard"
    _make_mock_extracted_shard(retry_dir, "new_run", n_clips=5, secs=15.0)
    # Write a stale data_v3_2cl_atomic.lst claiming 999 clips from a non-existent/old run
    (retry_dir / "data_v3_2cl_atomic.lst").write_text(
        f"{(retry_dir / 'audios' / 'shard-000000.tar').as_posix()} "
        f"{(retry_dir / 'txts' / 'shard-000000.jsonl').as_posix()} 999 999.000\n",
        encoding="utf-8",
    )
    rc_fin = W4S.main(
        [
            "finalize-jw-shard",
            "--shard-dir", str(retry_dir),
            "--shard-idx", "7",
            "--source", "step41_extracted",
            "--rebuild-lst",
        ]
    )
    assert rc_fin == 0
    done_meta = json.loads((retry_dir / "_DONE.json").read_text(encoding="utf-8"))
    assert done_meta["n_clips"] == 5
    rebuilt_lst = (retry_dir / "data_v3_2cl_atomic.lst").read_text(encoding="utf-8").strip()
    assert " 5 15.000" in rebuilt_lst and " 999 " not in rebuilt_lst

    # 3. sync_dir_atomic ALWAYS syncs _DONE.json LAST and NEVER skips .lst/.json under skip_existing_same_size=True
    cells = _step41_code_cells()
    copied_order: list[str] = []

    def _real_copy_recording(src: Path | str, dst: Path | str) -> Path:
        sp, dp = Path(src), Path(dst)
        dp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sp, dp)
        copied_order.append(sp.name)
        return dp

    sync_ns: dict[str, Any] = {
        "Path": Path,
        "fnmatch": fnmatch,
        "os": os,
        "SKIP_SYNC_GLOBS": ("*optimizer*", "*scheduler*", "*random_states*", "*.tmp*", "*.tmp.wav"),
        "_assert_not_readonly_drive_write": lambda p: None,
        "copy_file_atomic": _real_copy_recording,
    }
    sync_fn = _extract_fn_from_cell(cells["code-step41-1"], "sync_dir_atomic", sync_ns)

    dst_sync = tmp_path / "synced_drive_shard"
    n_copied = sync_fn(retry_dir, dst_sync, skip_existing_same_size=True)
    assert n_copied == 4
    assert copied_order[-1] == "_DONE.json"
    assert W4S.is_shard_done(dst_sync) is True

    # Modify .lst and .json with SAME byte length -> skip_existing_same_size=True MUST overwrite both, skip .tar
    copied_order.clear()
    orig_lst = (retry_dir / "data_v3_2cl_atomic.lst").read_text(encoding="utf-8")
    mod_lst = orig_lst.replace("15.000", "15.001")
    assert len(mod_lst.encode("utf-8")) == len(orig_lst.encode("utf-8"))
    (retry_dir / "data_v3_2cl_atomic.lst").write_text(mod_lst, encoding="utf-8")
    sync_fn(retry_dir, dst_sync, skip_existing_same_size=True)
    assert "data_v3_2cl_atomic.lst" in copied_order
    assert "_DONE.json" in copied_order
    assert copied_order[-1] == "_DONE.json"
    assert "shard-000000.tar" not in copied_order
    assert (dst_sync / "data_v3_2cl_atomic.lst").read_text(encoding="utf-8") == mod_lst

    # 4. Cell 2 wipes stale shard files before re-extraction and passes --rebuild-lst
    c2 = cells["code-step41-2"]
    assert 'local_sdir / "audios", local_sdir / "txts"' in c2
    assert 'local_sdir / "data_v3_2cl_atomic.lst"' in c2
    assert 'local_sdir / "data.lst"' in c2
    assert 'local_sdir / "_DONE.json"' in c2
    assert '"--rebuild-lst"' in c2


def test_p2_1_decide_step41_blocks_accent_regression_despite_bacc_gain():
    base = {
        "native_accent_score": 0.76,
        "asante_24_tone_bacc_2class": 0.74,
        "cer_pct": 8.8,
        "cf40_flip_accuracy": 0.825,
    }
    # Substantial accent regression (-0.04 < -0.02) MUST NOT be labeled PROMOTE or IMPROVED even with +0.04 BAcc
    dec_reg = W4S.decide_step41_ladder_outcome(
        {
            "arm_a_s400": base,
            "arm_a_s2000": {
                "native_accent_score": 0.72,
                "asante_24_tone_bacc_2class": 0.78,
                "cer_pct": 7.5,
                "cf40_flip_accuracy": 0.85,
            },
        }
    )
    assert dec_reg["deltas_top1_vs_s400"]["native_accent_score"] == pytest.approx(-0.04)
    assert dec_reg["verdict"] == "SCALE_REGRESSED_HOLD_S400"

    # Tiny accent dip within tolerance (-0.01 >= -0.02) + positive BAcc gain still promotes when all gates pass
    dec_tol = W4S.decide_step41_ladder_outcome(
        {
            "arm_a_s400": base,
            "arm_a_s2000": {
                "native_accent_score": 0.75,
                "asante_24_tone_bacc_2class": 0.78,
                "cer_pct": 7.5,
                "cf40_flip_accuracy": 0.85,
            },
        }
    )
    assert dec_tol["verdict"] == "SCALE_PROMOTE_WINNER"

    # Missing baseline accent (d_acc is None) + positive BAcc gain still promotes when all gates pass
    dec_none = W4S.decide_step41_ladder_outcome(
        {
            "arm_a_s400": {
                "native_accent_score": None,
                "asante_24_tone_bacc_2class": 0.74,
                "cer_pct": 8.8,
                "cf40_flip_accuracy": 0.825,
            },
            "arm_a_s2000": {
                "native_accent_score": 0.75,
                "asante_24_tone_bacc_2class": 0.78,
                "cer_pct": 7.5,
                "cf40_flip_accuracy": 0.85,
            },
        }
    )
    assert dec_none["deltas_top1_vs_s400"]["native_accent_score"] is None
    assert dec_none["verdict"] == "SCALE_PROMOTE_WINNER"


def test_p2_2_s400_accent_gate_readonly_fallback_when_winners_absent():
    cells = _step41_code_cells()
    fallback_expr = 'Path(DRIVE_STEP40_ARM_A_EVAL) / "accent_gate" / "accent_gate_summary.json"'
    assert fallback_expr in cells["code-step41-4"]
    assert fallback_expr in cells["code-step41-5"]

    # Confirm Cell 0 read-only guard still strictly refuses writes inside DRIVE_STEP40_ARM_A_EVAL
    ns: dict[str, Any] = {}
    exec(compile(cells["code-step41-0"], f"{NB_STEP41_NAME}#code-step41-0", "exec"), ns)
    with pytest.raises(PermissionError):
        ns["_assert_not_readonly_drive_write"](
            f"{ns['DRIVE_STEP40_ARM_A_EVAL']}/accent_gate/accent_gate_summary.json"
        )


def test_drive_fuse_copy_file_atomic_uses_copyfile_unique_tmp_and_retries(tmp_path: Path):
    import os
    import shutil
    import types
    import uuid

    cells = _step41_code_cells()
    c1 = cells["code-step41-1"]
    tree1 = ast.parse(c1, filename=f"{NB_STEP41_NAME}#code-step41-1")
    copy_node = next(n for n in ast.walk(tree1) if isinstance(n, ast.FunctionDef) and n.name == "copy_file_atomic")
    copy_src = ast.unparse(copy_node)
    assert "copy2" not in copy_src, "copy_file_atomic must not call shutil.copy2 (copystat/utime breaks Drive FUSE)"
    assert "copyfile" in copy_src, "copy_file_atomic must use shutil.copyfile"
    assert ".tmp." in copy_src

    src_file = tmp_path / "train_config.json"
    src_file.write_text('{"steps": 2000}\n', encoding="utf-8")
    dst_dir = tmp_path / "drive_ckpt"
    dst_file = dst_dir / "train_config.json"

    seen_tmps: list[str] = []
    sleeps: list[float] = []
    attempts = {"copy": 0}

    def _flaky_copyfile(src: Path | str, dst: Path | str) -> Path | str:
        dp = Path(dst)
        seen_tmps.append(dp.name)
        attempts["copy"] += 1
        # Simulate FUSE transient FileNotFoundError on attempt 1 and OSError on attempt 2 (leaving partial tmp behind)
        dp.write_bytes(b"partial")
        if attempts["copy"] == 1:
            raise FileNotFoundError("simulated Drive FUSE missing tmp")
        if attempts["copy"] == 2:
            raise OSError("simulated Drive FUSE transient I/O error")
        return shutil.copyfile(src, dst)

    fake_shutil = types.SimpleNamespace(
        copyfile=_flaky_copyfile,
        copy2=lambda *a, **k: (_ for _ in ()).throw(AssertionError("shutil.copy2 must never be called")),
    )
    fake_time = types.SimpleNamespace(sleep=lambda sec: sleeps.append(float(sec)))
    ns: dict[str, Any] = {
        "Path": Path,
        "os": os,
        "shutil": fake_shutil,
        "time": fake_time,
        "uuid": uuid,
        "_assert_not_readonly_drive_write": lambda p: None,
    }
    copy_fn = _extract_fn_from_cell(c1, "copy_file_atomic", ns)

    out_p = copy_fn(src_file, dst_file)
    assert out_p == dst_file
    assert dst_file.read_text(encoding="utf-8") == '{"steps": 2000}\n'
    assert attempts["copy"] == 3
    assert len(seen_tmps) == 3
    assert len(set(seen_tmps)) == 3, f"Expected unique tmp filename per attempt, got {seen_tmps}"
    assert all(name.startswith(f".{dst_file.name}.tmp.") for name in seen_tmps)
    assert sleeps == [pytest.approx(0.5), pytest.approx(1.0)]
    assert not [p for p in dst_dir.iterdir() if ".tmp." in p.name], "Leftover .tmp. files found after retry success"

    # Persistent failure across all 3 attempts re-raises and leaves no .tmp. files behind
    dst_fail = dst_dir / "always_fail.json"
    fail_shutil = types.SimpleNamespace(
        copyfile=lambda s, d: (Path(d).write_bytes(b"x"), (_ for _ in ()).throw(OSError("permanent fuse error")))[1],
    )
    ns_fail = {**ns, "shutil": fail_shutil, "time": types.SimpleNamespace(sleep=lambda sec: None)}
    copy_fail_fn = _extract_fn_from_cell(c1, "copy_file_atomic", ns_fail)
    with pytest.raises(OSError, match="permanent fuse error"):
        copy_fail_fn(src_file, dst_fail)
    assert not [p for p in dst_dir.iterdir() if ".tmp." in p.name], "Leftover .tmp. files found after final failure"

    # write_text_atomic also uses unique hidden .tmp. names, retries transient OSError, and leaves no .tmp. files
    w_seen_tmps: list[str] = []
    w_sleeps: list[float] = []
    w_calls = {"replace": 0}
    real_replace = os.replace

    def _flaky_replace(src: Path | str, dst: Path | str) -> None:
        w_seen_tmps.append(Path(src).name)
        w_calls["replace"] += 1
        if w_calls["replace"] <= 2:
            raise FileNotFoundError("simulated FUSE replace race")
        real_replace(src, dst)

    fake_os = types.SimpleNamespace(
        getpid=os.getpid,
        fsync=os.fsync,
        replace=_flaky_replace,
    )
    w_ns: dict[str, Any] = {
        "Path": Path,
        "os": fake_os,
        "time": types.SimpleNamespace(sleep=lambda sec: w_sleeps.append(float(sec))),
        "uuid": uuid,
        "_assert_not_readonly_drive_write": lambda p: None,
    }
    write_fn = _extract_fn_from_cell(c1, "write_text_atomic", w_ns)
    w_dst = dst_dir / "ledger.json"
    write_fn(w_dst, '{"ok": true}\n')
    assert w_dst.read_text(encoding="utf-8") == '{"ok": true}\n'
    assert len(set(w_seen_tmps)) >= 2
    assert all(name.startswith(f".{w_dst.name}.tmp.") for name in w_seen_tmps)
    assert w_sleeps == [pytest.approx(0.5)]
    assert not [p for p in dst_dir.iterdir() if ".tmp." in p.name]


def test_disconnect_runtime_safely_flushes_drive_before_unassign(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import types

    cells = _step41_code_cells()
    c1 = cells["code-step41-1"]

    def _run_disconnect(*, include_drive: bool, raise_on_flush: bool = False) -> list[str]:
        events: list[str] = []
        fake_colab = types.ModuleType("google.colab")
        fake_runtime = types.ModuleType("google.colab.runtime")
        fake_runtime.unassign = lambda: events.append("unassign")  # type: ignore[attr-defined]
        fake_colab.runtime = fake_runtime  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "google.colab", fake_colab)
        monkeypatch.setitem(sys.modules, "google.colab.runtime", fake_runtime)

        if include_drive:
            fake_drive = types.ModuleType("google.colab.drive")

            def _flush() -> None:
                events.append("flush_and_unmount")
                if raise_on_flush:
                    raise RuntimeError("FUSE unmount timeout")

            fake_drive.flush_and_unmount = _flush  # type: ignore[attr-defined]
            fake_colab.drive = fake_drive  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, "google.colab.drive", fake_drive)
        else:
            monkeypatch.delitem(sys.modules, "google.colab.drive", raising=False)

        ns: dict[str, Any] = {
            "Path": Path,
            "AUTO_DISCONNECT": True,
            "_RUNTIME_DISCONNECTED": False,
            "SMI_LOG_PATH": tmp_path / "missing_smi.csv",
            "DRIVE_LOGS_DIR": str(tmp_path / "logs"),
            "LEDGER_PATH": tmp_path / "cu_ledger_step41.json",
            "CU_CAP": 18.0,
            "total_cu": lambda: 10.0,
            "save_ledger": lambda: events.append("save_ledger"),
            "copy_file_atomic": lambda src, dst: events.append("copy_smi"),
        }
        disc_fn = _extract_fn_from_cell(c1, "disconnect_runtime_safely", ns)
        disc_fn("test_reason")
        return events

    # 1. When google.colab.drive is available, flush_and_unmount() runs AFTER save_ledger() and BEFORE unassign()
    ev_ok = _run_disconnect(include_drive=True, raise_on_flush=False)
    assert ev_ok == ["save_ledger", "flush_and_unmount", "unassign"]

    # 2. When flush_and_unmount() raises, runtime.unassign() is still called
    ev_err = _run_disconnect(include_drive=True, raise_on_flush=True)
    assert ev_err == ["save_ledger", "flush_and_unmount", "unassign"]

    # 3. When google.colab.drive is absent, runtime.unassign() is still called cleanly
    ev_absent = _run_disconnect(include_drive=False)
    assert ev_absent == ["save_ledger", "unassign"]


def test_sync_milestone_clears_partial_drive_dir_preserves_complete_and_verifies_weights(tmp_path: Path):
    import hashlib
    import os
    import shutil
    import tarfile

    cells = _step41_code_cells()
    c3 = cells["code-step41-3"]

    # Cell 3 must import shutil for partial-dir rmtree cleanup
    tree3 = ast.parse(c3, filename=f"{NB_STEP41_NAME}#code-step41-3")
    imported_mods = {
        alias.name
        for node in tree3.body
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "shutil" in imported_mods, "code-step41-3 must import shutil"

    local_run = tmp_path / "arm_a_run"
    drive_ckpts = tmp_path / "drive_ckpts"
    drive_logs = tmp_path / "drive_logs"
    drive_logs.mkdir(parents=True)
    local_work = tmp_path / "local_work"
    local_work.mkdir(parents=True)

    loc_c = local_run / "checkpoint-2000"
    loc_c.mkdir(parents=True)
    weights_bytes = b"MODEL_WEIGHTS_S2000_" * 64
    (loc_c / "model.safetensors").write_bytes(weights_bytes)
    (loc_c / "config.json").write_text('{"ok": true}\n', encoding="utf-8")
    (loc_c / "tokenizer_config.json").write_text('{"ok": true}\n', encoding="utf-8")

    def _sha256(p: Path | str) -> str:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    def _make_sync_milestone(sync_impl: Any, synced_steps: set[int], ro_checked: list[Path]) -> Any:
        ns: dict[str, Any] = {
            "Path": Path,
            "os": os,
            "shutil": shutil,
            "tarfile": tarfile,
            "LOCAL_ARM_A_RUN": str(local_run),
            "DRIVE_CKPT_DIR": str(drive_ckpts),
            "DRIVE_LOGS_DIR": str(drive_logs),
            "LOCAL_WORK": str(local_work),
            "ARM_A_STEPS": 2000,
            "ARM_A_INIT_SHA256": "0" * 64,
            "CHECKPOINT_SHA256": {},
            "CU_CAP": 18.0,
            "resume_tar_drive": tmp_path / "latest_ckpt.tar",
            "synced_steps": synced_steps,
            "_wait_checkpoint_quiescent": lambda *a, **k: True,
            "_assert_not_readonly_drive_write": lambda p: ro_checked.append(Path(p)),
            "sync_dir_atomic": sync_impl,
            "sha256_file": _sha256,
            "write_json_atomic": lambda dst, payload: Path(dst).write_text(json.dumps(payload), encoding="utf-8"),
            "copy_file_atomic": lambda s, d: shutil.copyfile(s, d),
            "save_ledger": lambda: None,
            "total_cu": lambda: 5.0,
        }
        return _extract_fn_from_cell(c3, "_sync_milestone", ns)

    def _real_sync_dir(src_dir: Path | str, dst_dir: Path | str, *, skip_existing_same_size: bool = False) -> int:
        sr, dr = Path(src_dir), Path(dst_dir)
        dr.mkdir(parents=True, exist_ok=True)
        for p in sorted(sr.rglob("*")):
            if p.is_file():
                dp = dr / p.relative_to(sr)
                dp.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, dp)
        return 1

    # 1. Incomplete drv_c (missing model.safetensors, has stale FUSE debris) -> wiped before sync, then verified
    drv_c = drive_ckpts / "arm_a_s2000"
    drv_c.mkdir(parents=True)
    (drv_c / "train_config.json").write_text("stale", encoding="utf-8")
    (drv_c / "stale_fuse_debris.json").write_text("stale", encoding="utf-8")

    synced_a: set[int] = set()
    ro_checked_a: list[Path] = []
    fn_a = _make_sync_milestone(_real_sync_dir, synced_a, ro_checked_a)
    fn_a(2000, save_resume_tar=False, proc_running=False)

    assert drv_c in ro_checked_a, "Must check _assert_not_readonly_drive_write(drv_c) before rmtree"
    assert not (drv_c / "stale_fuse_debris.json").exists(), "Incomplete drv_c should have been wiped before sync"
    assert (drv_c / "model.safetensors").read_bytes() == weights_bytes
    assert 2000 in synced_a

    # 2. Complete drv_c (already has model.safetensors) -> NOT wiped before sync
    sentinel = drv_c / "existing_complete_marker.txt"
    sentinel.write_text("keep", encoding="utf-8")
    synced_b: set[int] = set()
    ro_checked_b: list[Path] = []
    fn_b = _make_sync_milestone(_real_sync_dir, synced_b, ro_checked_b)
    fn_b(2000, save_resume_tar=False, proc_running=False)

    assert sentinel.is_file(), "Complete drv_c with model.safetensors must NOT be wiped"
    assert drv_c not in ro_checked_b
    assert 2000 in synced_b

    # 3. Post-sync verification fails loudly if model.safetensors is missing or wrong size on Drive
    def _truncated_sync_dir(src_dir: Path | str, dst_dir: Path | str, *, skip_existing_same_size: bool = False) -> int:
        dr = Path(dst_dir)
        dr.mkdir(parents=True, exist_ok=True)
        (dr / "model.safetensors").write_bytes(b"TRUNCATED")
        return 1

    shutil.rmtree(drv_c)
    synced_c: set[int] = set()
    fn_c = _make_sync_milestone(_truncated_sync_dir, synced_c, [])
    with pytest.raises(AssertionError):
        fn_c(2000, save_resume_tar=False, proc_running=False)
    assert 2000 not in synced_c

    def _missing_weights_sync_dir(src_dir: Path | str, dst_dir: Path | str, *, skip_existing_same_size: bool = False) -> int:
        dr = Path(dst_dir)
        dr.mkdir(parents=True, exist_ok=True)
        (dr / "config.json").write_text("{}", encoding="utf-8")
        return 1

    shutil.rmtree(drv_c)
    synced_d: set[int] = set()
    fn_d = _make_sync_milestone(_missing_weights_sync_dir, synced_d, [])
    with pytest.raises(AssertionError):
        fn_d(2000, save_resume_tar=False, proc_running=False)
    assert 2000 not in synced_d
