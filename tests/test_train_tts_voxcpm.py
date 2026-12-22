"""CPU-only unit and contract tests for Stage 3 Round 3 (VoxCPM LoRA fine-tuning):
  - scripts/waxal_twi_clean.py (`export_clean_waxal_dataset`, tar cache, traversal guard)
  - scripts/stage3_bakeoff.py (`_patch_torchaudio_soundfile`, `synthesize_voxcpm` optimize/LoRA,
    `synthesize_voxcpm_batch` / `synth-worker-batch` LoRA hot-swapping)
  - scripts/train_tts_voxcpm.py (`build_voxcpm_train_yaml`, `TarDriveBackup`, log parsing,
    `SIGTERM` probe supervision, `discover_and_select_voxcpm_checkpoints`, end-to-end `sweep`)
  - stage3_voice_round3_voxcpm_colab.ipynb (`nbformat` + `ast` + settings/contract validation)

Run:
  python -m pytest -q tests/test_train_tts_voxcpm.py
"""
from __future__ import annotations

import ast
import io
import json
import math
import os
import sys
import tarfile
import tempfile
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import stage3_bakeoff as B  # noqa: E402
import train_tts_f5 as F5  # noqa: E402
import train_tts_voxcpm as V  # noqa: E402
import waxal_twi_clean as W  # noqa: E402


def _make_mock_vocab() -> tuple[dict[str, int], dict[int, str], int]:
    chars = ["<blank>"] + list("abcdefghijklmnopqrstuvwxyz'-")
    vocab = {c: i for i, c in enumerate(chars)}
    id2tok = {i: c for c, i in vocab.items()}
    return vocab, id2tok, 0


def _build_emission_for_sentences(
    sentences: list[str],
    spans: list[tuple[float, float]],
    total_dur: float,
    vocab: dict[str, int],
    blank_id: int = 0,
    fps: float = 50.0,
) -> np.ndarray:
    T = int(round(total_dur * fps))
    em = np.full((T, len(vocab)), -12.0, dtype=np.float32)
    em[:, blank_id] = -0.01
    for sent, (t0, t1) in zip(sentences, spans):
        words = sent.split()
        if not words:
            continue
        step = (t1 - t0) / len(words)
        for j, w in enumerate(words):
            rom = W.romanize_twi_word(w, vocab)
            if not rom:
                continue
            ws = t0 + j * step + 0.03
            we = t0 + (j + 1) * step - 0.03
            f0 = max(0, int(round(ws * fps)))
            f1 = min(T, int(round(we * fps)))
            if f1 <= f0:
                continue
            seq: list[int] = []
            for idx, ch in enumerate(rom):
                cid = vocab[ch]
                if idx > 0 and cid == vocab[rom[idx - 1]]:
                    seq.append(blank_id)
                seq.append(cid)
            span_f = max(1, f1 - f0)
            for k, cid in enumerate(seq):
                sf_i = f0 + int(math.floor(k * span_f / len(seq)))
                ef_i = max(sf_i + 1, min(f1, f0 + int(math.floor((k + 1) * span_f / len(seq)))))
                em[sf_i:ef_i, :] = -12.0
                em[sf_i:ef_i, cid] = -0.01
    return em


def _make_multisent_wav(spans: list[tuple[float, float]], total_dur: float, sr: int = 48000) -> np.ndarray:
    wav = np.zeros(int(round(total_dur * sr)), dtype=np.float32)
    for t0, t1 in spans:
        s0, s1 = int(round(t0 * sr)), int(round(t1 * sr))
        t = np.arange(max(0, s1 - s0), dtype=np.float32) / sr
        wav[s0:s1] = 0.08 * np.sin(2.0 * np.pi * 240.0 * t)
    return wav


def _synth_tonal_utterance(
    f0_targets_hz: list[float],
    sr: int = 16000,
    syl_dur: float = 0.18,
    gap: float = 0.06,
) -> np.ndarray:
    formant_centers = [600.0, 1400.0, 2400.0, 900.0, 1900.0, 2900.0, 700.0, 1600.0, 2600.0]
    chunks = [np.zeros(int(0.05 * sr), dtype=np.float32)]
    for idx, f0 in enumerate(f0_targets_hz):
        n = int(syl_dur * sr)
        t = np.arange(n, dtype=np.float64) / sr
        fc = formant_centers[idx % len(formant_centers)]
        sig = np.zeros(n, dtype=np.float64)
        for h in range(1, 15):
            freq = f0 * h
            if freq >= sr / 2 - 200:
                break
            gain = 0.3 / h + np.exp(-0.5 * ((freq - fc) / 220.0) ** 2)
            sig += gain * np.sin(2.0 * np.pi * freq * t)
        sig /= np.max(np.abs(sig)) + 1e-8
        env = np.sin(np.pi * np.linspace(0.0, 1.0, n)) ** 1.5
        chunks.append((0.25 * sig * env).astype(np.float32))
        chunks.append(np.zeros(int(gap * sr), dtype=np.float32))
    return np.concatenate(chunks)


def _create_fake_lora_step(
    base_dir: Path,
    step: int,
    *,
    lora_r: int = 32,
    lora_alpha: int = 64,
    with_optimizer: bool = True,
) -> Path:
    step_dir = base_dir / f"step_{step:07d}"
    step_dir.mkdir(parents=True, exist_ok=True)
    (step_dir / "lora_weights.safetensors").write_bytes(f"lora-weights-step-{step}".encode("utf-8"))
    (step_dir / "lora_config.json").write_text(
        json.dumps(
            {
                "base_model": "ghananlpcommunity/ghana-tts-72k",
                "lora_config": {
                    "enable_lm": True,
                    "enable_dit": True,
                    "enable_proj": False,
                    "r": lora_r,
                    "alpha": lora_alpha,
                    "dropout": 0.05,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (step_dir / "training_state.json").write_text(json.dumps({"step": step}), encoding="utf-8")
    if with_optimizer:
        (step_dir / "optimizer.pth").write_bytes(b"optimizer-state-bytes")
        (step_dir / "scheduler.pth").write_bytes(b"scheduler-state-bytes")
    return step_dir


# ---------------------------------------------------------------------------
# 1. waxal_twi_clean.export_clean_waxal_dataset + tar cache + traversal guard
# ---------------------------------------------------------------------------
def test_export_clean_waxal_dataset_16k_44k_leakage_orig_split_and_jsonl_schema():
    vocab, id2tok, blank_id = _make_mock_vocab()
    eval30 = json.loads(F5.DEFAULT_EVAL_30_PATH.read_text(encoding="utf-8"))
    leak_text = eval30[0]["text"]

    # Build 6 clean parent clips (3 per speaker), each having 2 sentences -> 2 chunks per orig_id
    # with max_chunk_sec=10.0 so we directly verify orig_id grouping across train/val!
    spans_2sent = [(0.5, 6.5), (7.5, 13.5)]
    total_dur = 14.5
    wav_2sent = _make_multisent_wav(spans_2sent, total_dur, sr=48000)

    clean_pairs = [
        ("twi_s1_a", "1", "Maakye pa ara wɔ Kumasi nnɛ.", "Aduane yi yɛ dɛ paa wɔ fie."),
        ("twi_s1_b", "1", "Mmɔfra no kɔ sukuu anɔpa yi.", "Akyerɛkyerɛfoɔ no ani gye paa."),
        ("twi_s1_c", "1", "Nsuo bɛtɔ ɛnnɛ anwummerɛ yi.", "Kɔ fie ntɛm na wɔnnhyia osuo."),
        ("twi_s2_a", "2", "Lɔɔre kɛseɛ nam kwan kɛseɛ so.", "Nnipa bebree wɔ abɔnten hɔ."),
        ("twi_s2_b", "2", "Agya kɔɔ afuom anɔpa tutuutu.", "Ɔde bɔɔdeɛ ne mankani baa fie."),
        ("twi_s2_c", "2", "Mmaa ne mmarima rehyiam wɔ ha.", "Wɔredwene kuro no nkɔsoɔ ho."),
    ]

    def _build_rows_and_aligner():
        emissions_q: list[np.ndarray] = []
        rows: list[dict] = [
            {"id": "twi_898", "speaker_id": "4", "text": "Wiem nsakraeɛ ho nkaebɔ.", "audio": (wav_2sent, 48000)},
            {"id": "twi_50", "speaker_id": "1", "text": "Corrupted duplicate.", "audio": (wav_2sent, 48000)},
            {"id": "twi_leak", "speaker_id": "2", "text": leak_text, "audio": (wav_2sent, 48000)},
        ]
        for cid, spk, s1, s2 in clean_pairs:
            raw_t = f"[10] {s1}\n{s2}"
            rows.append({"id": cid, "speaker_id": spk, "text": raw_t, "audio": (wav_2sent, 48000)})
            emissions_q.append(_build_emission_for_sentences([s1, s2], spans_2sent, total_dur, vocab, blank_id))

        class QueueAligner:
            def __init__(self, q):
                self.vocab = vocab
                self.id2tok = id2tok
                self.blank_id = blank_id
                self._q = list(q)

            def get_emissions(self, _wav_16k: np.ndarray) -> np.ndarray:
                return self._q.pop(0)

        return rows, QueueAligner(emissions_q)

    excl = F5.build_stage3_exclusions(
        waxal_test_file=None,
        eval_30_path=F5.DEFAULT_EVAL_30_PATH,
        eval_220_path=F5.DEFAULT_EVAL_220_PATH,
        load_waxal_test=False,
    )

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        # 1. 16 kHz PCM_16 WAV export (VoxCPM v1 contract)
        rows16, al16 = _build_rows_and_aligner()
        out16 = root / "ds_16k"
        stats16 = W.export_clean_waxal_dataset(
            out16,
            target_sr=16000,
            audio_format="wav",
            lang_tag="<|lang:twi-asante|>",
            val_per_speaker=2,
            split_seed=42,
            max_chunk_sec=10.0,
            rows_override=rows16,
            aligner_override=al16,
            excl=excl,
        )

        assert stats16["target_sr"] == 16000
        assert stats16["audio_format"] == "wav"
        assert stats16["total_clips"] == 12  # 6 parent clips * 2 chunks each
        assert stats16["val_clips"] == 4     # 1 parent clip (2 chunks) per speaker * 2 speakers
        assert stats16["train_clips"] == 8
        assert stats16["orig_id_overlap_count"] == 0
        assert stats16["chunking"]["excluded_ids"] == ["twi_50", "twi_898"]
        assert stats16["filter_stats"]["dropped_leakage"] == 1
        assert len(stats16["cache_fingerprint"]) >= 16

        # Verify zero orig_id leakage & intact parent-clip grouping in manifest_full.jsonl
        full_recs = [
            json.loads(ln)
            for ln in (out16 / "manifest_full.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert len(full_recs) == 12
        train_oids = {r["orig_id"] for r in full_recs if r["split"] == "train"}
        val_oids = {r["orig_id"] for r in full_recs if r["split"] == "val"}
        assert train_oids.isdisjoint(val_oids)
        assert len(val_oids) == 2 and len(train_oids) == 4

        # Verify strict VoxCPM v1 JSONL schema in train.jsonl & val.jsonl
        for fname, expected_n in (("train.jsonl", 8), ("val.jsonl", 4)):
            jrows = [
                json.loads(ln)
                for ln in (out16 / fname).read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            assert len(jrows) == expected_n
            for r in jrows:
                assert set(r.keys()) == {"audio", "text", "duration", "dataset_id"}
                assert "ref_audio" not in r
                assert r["dataset_id"] == 0
                assert r["text"].startswith("<|lang:twi-asante|> ")
                assert "[10]" not in r["text"]
                assert Path(r["audio"]).is_absolute()
                info = sf.info(r["audio"])
                assert info.samplerate == 16000
                assert info.format == "WAV"
                assert info.subtype == "PCM_16"

        # 2. 44.1 kHz FLAC export (multi-SR / format support)
        rows44, al44 = _build_rows_and_aligner()
        out44 = root / "ds_44k"
        stats44 = W.export_clean_waxal_dataset(
            out44,
            target_sr=44100,
            audio_format="flac",
            lang_tag="<|lang:twi-asante|>",
            val_per_speaker=2,
            split_seed=42,
            max_chunk_sec=10.0,
            rows_override=rows44,
            aligner_override=al44,
            excl=excl,
        )
        assert stats44["target_sr"] == 44100
        assert stats44["audio_format"] == "flac"
        assert stats44["cache_fingerprint"] != stats16["cache_fingerprint"]
        first_44 = json.loads((out44 / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
        info44 = sf.info(first_44["audio"])
        assert info44.samplerate == 44100
        assert info44.format == "FLAC"


def test_clean_dataset_tar_cache_roundtrip_fingerprint_and_traversal_guard():
    vocab, id2tok, blank_id = _make_mock_vocab()
    spans = [(0.5, 4.0)]
    wav = _make_multisent_wav(spans, 4.5, sr=48000)

    def _make_aligner(texts):
        ems = [_build_emission_for_sentences([t], spans, 4.5, vocab, blank_id) for t in texts]

        class Q:
            def __init__(self):
                self.vocab = vocab
                self.id2tok = id2tok
                self.blank_id = blank_id
                self._q = list(ems)

            def get_emissions(self, _w):
                return self._q.pop(0)

        return Q()

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        src_dir = root / "src_ds"
        cache_tar = root / "drive_cache" / "waxal_twi_clean_16000.tar"
        texts = [
            "Maakye pa ara wɔ Kumasi.",
            "Aduane yi yɛ dɛ paa.",
            "Nsuo bɛtɔ nnɛ anwummerɛ.",
        ]
        rows = [
            {"id": f"twi_{i}", "speaker_id": "1", "text": t, "audio": (wav, 48000)}
            for i, t in enumerate(texts)
        ]
        stats = W.export_clean_waxal_dataset(
            src_dir,
            target_sr=16000,
            audio_format="wav",
            val_per_speaker=1,
            rows_override=rows,
            aligner_override=_make_aligner(texts),
            no_leakage_check=True,
            cache_tar=cache_tar,
        )
        assert cache_tar.is_file()

        # Restore into a brand-new path and verify abs paths regenerated
        dst_dir = root / "restored_vm_ds"
        restored = W.restore_clean_dataset_tar(
            cache_tar,
            dst_dir,
            expected_fingerprint=stats["cache_fingerprint"],
        )
        assert restored is not None
        assert restored["restored_from_cache"] is True
        train_rows = [json.loads(ln) for ln in (dst_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        val_rows = [json.loads(ln) for ln in (dst_dir / "val.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(train_rows) == stats["train_clips"]
        assert len(val_rows) == stats["val_clips"]
        for r in (*train_rows, *val_rows):
            assert str(dst_dir.resolve()) in r["audio"]
            assert str(src_dir.resolve()) not in r["audio"]
            assert Path(r["audio"]).is_file()
            assert "ref_audio" not in r and r["dataset_id"] == 0

        # Wrong fingerprint -> clean cache miss (returns None without writing destination)
        miss_dir = root / "miss_ds"
        assert W.restore_clean_dataset_tar(cache_tar, miss_dir, expected_fingerprint="deadbeef") is None
        assert not miss_dir.exists()

        # Corrupt tar -> returns None
        bad_tar = root / "corrupt.tar"
        bad_tar.write_bytes(b"not-a-valid-tar")
        assert W.restore_clean_dataset_tar(bad_tar, root / "corrupt_out") is None

        # Path traversal guard: '../escape.txt' MUST raise ValueError
        evil_tar = root / "evil_traversal.tar"
        with tarfile.open(evil_tar, "w") as tf:
            ti = tarfile.TarInfo(name="../escaped.txt")
            data = b"pwned"
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        with pytest.raises(ValueError, match="traversal|escapes"):
            W.restore_clean_dataset_tar(evil_tar, root / "safe_out")
        assert not (root / "escaped.txt").exists()

        # Symlink member MUST raise ValueError
        sym_tar = root / "evil_symlink.tar"
        with tarfile.open(sym_tar, "w") as tf:
            ti = tarfile.TarInfo(name="wavs/link.wav")
            ti.type = tarfile.SYMTYPE
            ti.linkname = "/etc/passwd"
            tf.addfile(ti)
        with pytest.raises(ValueError, match="Disallowed tar member"):
            W.restore_clean_dataset_tar(sym_tar, root / "safe_out2")


# ---------------------------------------------------------------------------
# 2. build_voxcpm_train_yaml (LoRA & full SFT)
# ---------------------------------------------------------------------------
def test_build_voxcpm_train_yaml_lora_and_full_contracts():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        # 1. Default LoRA YAML
        cfg_lora = V.build_voxcpm_train_yaml(
            pretrained_path=root / "ghana-tts-72k",
            train_manifest=root / "train.jsonl",
            val_manifest=root / "val.jsonl",
            save_path=root / "ckpts",
            train_mode="lora",
        )
        assert cfg_lora["sample_rate"] == 16000
        assert cfg_lora["out_sample_rate"] == 16000
        assert cfg_lora["batch_size"] == 8
        assert cfg_lora["grad_accum_steps"] == 2
        assert cfg_lora["num_iters"] == 1200
        assert cfg_lora["max_steps"] == 1200
        assert cfg_lora["num_iters"] == cfg_lora["max_steps"]
        assert cfg_lora["learning_rate"] == 1e-4
        assert cfg_lora["weight_decay"] == 0.01
        assert cfg_lora["warmup_steps"] == 100
        assert cfg_lora["max_grad_norm"] == 1.0
        assert cfg_lora["max_batch_tokens"] == 8192
        assert cfg_lora["log_interval"] == 25
        assert cfg_lora["valid_interval"] == 75
        assert cfg_lora["save_interval"] == 150
        assert cfg_lora["lambdas"] == {"loss/diff": 1.0, "loss/stop": 1.0}
        assert cfg_lora["lora"] == {
            "enable_lm": True,
            "enable_dit": True,
            "enable_proj": False,
            "r": 32,
            "alpha": 64,
            "dropout": 0.05,
        }
        assert cfg_lora["hf_model_id"] == "ghananlpcommunity/ghana-tts-72k"
        assert cfg_lora["distribute"] is True

        # Round-trip through YAML file
        ypath = V.write_voxcpm_train_yaml(cfg_lora, root / "lora.yaml")
        loaded = yaml.safe_load(ypath.read_text(encoding="utf-8"))
        assert loaded == cfg_lora

        # 2. Full SFT YAML (--train-mode full)
        cfg_full = V.build_voxcpm_train_yaml(
            pretrained_path=root / "ghana-tts-72k",
            train_manifest=root / "train.jsonl",
            val_manifest=root / "val.jsonl",
            save_path=root / "ckpts_full",
            train_mode="full",
        )
        assert "lora" not in cfg_full
        assert cfg_full["learning_rate"] == 1e-5
        assert cfg_full["num_iters"] == 450
        assert cfg_full["max_steps"] == 450
        assert cfg_full["warmup_steps"] == 50
        assert cfg_full["save_interval"] == 75
        assert cfg_full["max_grad_norm"] == 1.0
        assert cfg_full["sample_rate"] == 16000
        assert cfg_full["out_sample_rate"] == 16000
        assert cfg_full["max_batch_tokens"] == 8192

        # 3. Mismatched num_iters != max_steps rejected
        with pytest.raises(ValueError, match="num_iters == max_steps"):
            V.build_voxcpm_train_yaml(
                pretrained_path=root / "ghana-tts-72k",
                train_manifest=root / "train.jsonl",
                save_path=root / "ckpts_bad",
                num_iters=100,
                max_steps=200,
            )


# ---------------------------------------------------------------------------
# 3. TarDriveBackup rotation, validation, resume & lora_steps mirroring
# ---------------------------------------------------------------------------
def test_tar_drive_backup_rotation_resume_validation_and_lora_mirror():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        ckpt_dir = root / "local_ckpts"
        backup_dir = root / "drive_ckpts"
        _create_fake_lora_step(ckpt_dir, 0)
        _create_fake_lora_step(ckpt_dir, 150)
        s300 = _create_fake_lora_step(ckpt_dir, 300)
        # Symlink latest -> step_0000300 (matches upstream)
        os.symlink(s300, ckpt_dir / "latest")
        # Stale snapshot must be cleaned up on init
        (ckpt_dir / ".backup_snapshot.tar").write_bytes(b"stale")

        now = [1000.0]
        db = V.TarDriveBackup(ckpt_dir, backup_dir, every_min=30.0, train_mode="lora", clock=lambda: now[0])
        assert not (ckpt_dir / ".backup_snapshot.tar").exists()
        assert db.slot == 0  # both missing -> slot 0 (ckpt_backup_a.tar)

        # Interval not yet elapsed -> no-op
        assert db.maybe(now=False, block=True) is False
        assert not (backup_dir / "ckpt_backup_a.tar").exists()

        # Advance 31 min -> backs up to ckpt_backup_a.tar
        now[0] += 31.0 * 60.0
        assert db.maybe(now=False, block=True) is True
        tar_a = backup_dir / "ckpt_backup_a.tar"
        assert tar_a.is_file()
        assert not (ckpt_dir / ".backup_snapshot.tar").exists()
        assert V.is_complete_tar_backup(tar_a) is True

        # Verify archive contents: real files under latest/ (with optimizer.pth), lightweight files under step_NNNNNNN/ (no optimizer.pth)
        with tarfile.open(tar_a, "r:*") as tf:
            names = set(tf.getnames())
            assert all(not m.issym() for m in tf.getmembers())
        assert "latest/training_state.json" in names
        assert "latest/lora_weights.safetensors" in names
        assert "latest/optimizer.pth" in names
        assert "step_0000150/lora_weights.safetensors" in names
        assert "step_0000150/lora_config.json" in names
        assert "step_0000150/optimizer.pth" not in names

        # Second backup writes to slot 1 (ckpt_backup_b.tar)
        s450 = _create_fake_lora_step(ckpt_dir, 450)
        (ckpt_dir / "latest").unlink()
        os.symlink(s450, ckpt_dir / "latest")
        time.sleep(0.02)
        assert db.maybe(now=True, block=True) is True
        tar_b = backup_dir / "ckpt_backup_b.tar"
        assert tar_b.is_file() and V.is_complete_tar_backup(tar_b)

        # New TarDriveBackup after restart must pick OLDER slot (slot 0 = ckpt_backup_a.tar) first!
        db2 = V.TarDriveBackup(ckpt_dir, backup_dir, every_min=30.0, train_mode="lora")
        assert db2.slot == 0

        # Corrupt newer tar_b -> restore must reject tar_b and cleanly restore valid tar_a (step 300)!
        tar_b.write_bytes(b"truncated-dead-vm-tar")
        assert V.is_complete_tar_backup(tar_b) is False
        fresh_vm_dir = root / "fresh_vm_ckpts"
        mode, start_step = V.resolve_voxcpm_start_mode(fresh_vm_dir, backup_dir, resume=True)
        assert mode == "resume" and start_step == 300
        assert (fresh_vm_dir / "latest" / "lora_weights.safetensors").is_file()
        assert (fresh_vm_dir / "latest" / "optimizer.pth").is_file()
        assert (fresh_vm_dir / "step_0000150" / "lora_weights.safetensors").is_file()

        # Without --resume, existing local latest/ must fail cleanly instead of clobbering
        with pytest.raises(SystemExit):
            V.resolve_voxcpm_start_mode(fresh_vm_dir, backup_dir, resume=False)

        # Mirror lora_steps/ skips step_0000000 and omits optimizer.pth
        mirrored = V.mirror_lora_steps_to_drive(ckpt_dir, backup_dir / "lora_steps")
        assert mirrored == ["step_0000150", "step_0000300", "step_0000450"]
        assert not (backup_dir / "lora_steps" / "step_0000000").exists()
        assert (backup_dir / "lora_steps" / "step_0000450" / "lora_weights.safetensors").is_file()
        assert not (backup_dir / "lora_steps" / "step_0000450" / "optimizer.pth").exists()


# ---------------------------------------------------------------------------
# 4. Probe log parsing & SIGTERM budget supervision
# ---------------------------------------------------------------------------
def test_probe_log_parsing_and_sigterm_budget_supervision():
    lines = [
        "[train] step 0: loss/diff: 0.710000, loss/stop: 0.040000, lr: 0.000001, epoch: 0.000000, grad_norm: 1.500000",
        "[val] step 0: loss/total: 0.720000, loss/diff: 0.680000, loss/stop: 0.040000, log interval: 5.20s",
        "[train] step 10: loss/diff: 0.650000, loss/stop: 0.030000, lr: 0.000010, epoch: 0.065000, grad_norm: 0.900000, log interval: 22.00s",
        "[train] step 20: loss/diff: 0.590000, loss/stop: 0.025000, lr: 0.000020, epoch: 0.130000, grad_norm: 0.850000, log interval: 5.00s",
        "[train] step 30: loss/diff: 0.540000, loss/stop: 0.020000, lr: 0.000030, epoch: 0.195000, grad_norm: 0.800000, log interval: 5.00s",
        "[train] step 40: loss/diff: 0.500000, loss/stop: 0.018000, lr: 0.000040, epoch: 0.260000, grad_norm: 0.780000, log interval: 5.00s",
        "[train] step 50: loss/diff: 0.480000, loss/stop: 0.015000, lr: 0.000050, epoch: 0.325000, grad_norm: 0.750000, log interval: 5.00s",
    ]
    parsed = [V.parse_voxcpm_log_line(ln) for ln in lines]
    assert all(p is not None for p in parsed)
    assert parsed[0]["split"] == "train" and parsed[0]["step"] == 0 and parsed[0]["log_interval_secs"] is None
    assert parsed[1]["split"] == "val" and parsed[1]["metrics"]["loss/total"] == pytest.approx(0.72)
    assert parsed[-1]["step"] == 50 and parsed[-1]["log_interval_secs"] == pytest.approx(5.0)
    assert V.parse_voxcpm_log_line("unrelated stderr output") is None

    # Steady intervals: step 10->20 (dropped as first clean interval), 20->30, 30->40, 40->50 => 0.50 s/step!
    proj = V.compute_probe_projection(
        parsed,
        start_step=0,
        planned_steps=1200,
        updates_per_epoch=150,
        cu_per_hour=9.6,
        cu_cap=25.0,
        cu_reserve=6.0,
        cu_spent_before=1.0,
        elapsed_seconds=45.0,
        stop_reason="probe_complete (50 updates)",
        gpu_name="A100",
        probe_updates=50,
    )
    assert proj["steady_sec_per_step"] == pytest.approx(0.5, abs=1e-4)
    assert proj["steady_steps_per_sec"] == pytest.approx(2.0, abs=1e-3)
    # 1200 steps * 0.5 s = 600 s = 1/6 h -> 1.60 CU total
    assert proj["projected_cu_total"] == pytest.approx(1.6, abs=1e-2)
    assert proj["projected_cu_per_epoch"] == pytest.approx(0.2, abs=1e-3)
    assert proj["last_train_metrics"]["loss/diff"] == pytest.approx(0.48)
    assert proj["last_val_metrics"]["loss/total"] == pytest.approx(0.72)

    # Real subprocess SIGTERM supervision test (mimics upstream train_voxcpm_finetune.py)
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        ckpt_dir = root / "ckpts"
        backup_dir = root / "drive_bk"
        fake_trainer = root / "fake_trainer.py"
        fake_trainer.write_text(
            "\n".join(
                [
                    "import json, os, signal, sys, time",
                    "from pathlib import Path",
                    "out = Path(sys.argv[1])",
                    "cur = {'step': 0}",
                    "def save(step):",
                    "    sd = out / f'step_{step:07d}'",
                    "    sd.mkdir(parents=True, exist_ok=True)",
                    "    (sd / 'lora_weights.safetensors').write_bytes(b'w' * 32)",
                    "    (sd / 'lora_config.json').write_text(json.dumps({'lora_config': {'r': 32, 'alpha': 64}}))",
                    "    (sd / 'training_state.json').write_text(json.dumps({'step': step}))",
                    "    (sd / 'optimizer.pth').write_bytes(b'opt')",
                    "    lat = out / 'latest'",
                    "    if lat.is_symlink() or lat.exists(): lat.unlink()",
                    "    os.symlink(sd, lat)",
                    "def handler(signum, _frame):",
                    "    print(f'Signal {signum} received. Saving checkpoint at step {cur[\"step\"]} ...', file=sys.stderr, flush=True)",
                    "    save(cur['step'])",
                    "    os._exit(0)",
                    "signal.signal(signal.SIGTERM, handler)",
                    "for s in range(0, 200, 10):",
                    "    cur['step'] = s",
                    "    if s == 0:",
                    "        print('[train] step 0: loss/diff: 0.700000, loss/stop: 0.040000', file=sys.stderr, flush=True)",
                    "        save(0)",
                    "    else:",
                    "        print(f'[train] step {s}: loss/diff: 0.500000, loss/stop: 0.020000, log interval: 2.00s', file=sys.stderr, flush=True)",
                    "    time.sleep(0.08)",
                ]
            ),
            encoding="utf-8",
        )

        summary = V.supervise_voxcpm_training(
            cmd=[sys.executable, str(fake_trainer), str(ckpt_dir)],
            ckpt_dir=ckpt_dir,
            planned_steps=1200,
            updates_per_epoch=150,
            start_step=0,
            train_mode="lora",
            backup_dir=backup_dir,
            backup_every_min=30.0,
            cu_cap=25.0,
            cu_per_hour=9.6,
            cu_spent_before=0.0,
            cu_reserve=6.0,
            probe_updates=30,
            gpu_name="MockA100",
        )
        assert summary["sent_sigterm"] is True
        assert summary["returncode"] == 0
        assert "probe_complete" in summary["stop_reason"]
        assert summary["end_step"] >= 30
        assert (ckpt_dir / "probe_projection.json").is_file()
        assert (ckpt_dir / "train_summary.json").is_file()
        assert (backup_dir / "ckpt_backup_a.tar").is_file()
        assert V.is_complete_tar_backup(backup_dir / "ckpt_backup_a.tar")
        assert (backup_dir / "probe_projection.json").is_file()
        assert any((backup_dir / "lora_steps").glob("step_00000*"))


# ---------------------------------------------------------------------------
# 5. synthesize_voxcpm + synthesize_voxcpm_batch (optimize fallback, lora_config.json, load_lora)
# ---------------------------------------------------------------------------
def test_synthesize_voxcpm_optimize_fallback_lora_config_and_batch_hotswap(monkeypatch):
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        base_dir = root / "ghana-tts-72k"
        base_dir.mkdir()
        (base_dir / "config.json").write_text(json.dumps({"architecture": "voxcpm"}), encoding="utf-8")

        ckpt1 = _create_fake_lora_step(root / "ckpts", 150, lora_r=32, lora_alpha=64)
        ckpt2 = _create_fake_lora_step(root / "ckpts", 300, lora_r=32, lora_alpha=64)

        sents = [
            {"k": 137, "id": "s137", "text": "Nsuo da hɔ."},
            {"k": 153, "id": "s153", "text": "Aboduaba, ahwehwɛ."},
        ]
        sents_path = root / "sents.json"
        sents_path.write_text(json.dumps(sents, ensure_ascii=False), encoding="utf-8")

        ref_wav = root / "ref.wav"
        sf.write(ref_wav, np.zeros(1600, dtype=np.float32), 16000)

        events: dict[str, list] = {"inits": [], "load_lora": [], "generates": []}
        fail_opt_mode = {"fail_on_optimize": True, "bad_load_lora": False}

        class FakeVoxCPM:
            def __init__(
                self,
                voxcpm_model_path: str,
                enable_denoiser: bool = False,
                optimize: bool = False,
                device: str = "cpu",
                lora_config=None,
                lora_weights_path=None,
            ):
                events["inits"].append(
                    {
                        "path": voxcpm_model_path,
                        "optimize": optimize,
                        "dynamo_env": os.environ.get("TORCHDYNAMO_DISABLE"),
                        "lora_config": lora_config,
                        "lora_weights_path": lora_weights_path,
                    }
                )
                if optimize and fail_opt_mode["fail_on_optimize"]:
                    raise RuntimeError("Simulated torch.compile Inductor crash on Py3.13")
                self.tts_model = types.SimpleNamespace(sample_rate=16000, lora_config=lora_config)
                self.lora_enabled_flag = True

            def load_lora(self, lora_path: str):
                events["load_lora"].append(lora_path)
                if fail_opt_mode["bad_load_lora"]:
                    return ["lora_A"], ["unexpected.lora_B"]
                return ["base_lm.layers.0.q_proj.lora_A", "base_lm.layers.0.q_proj.lora_B"], []

            def set_lora_enabled(self, flag: bool):
                self.lora_enabled_flag = flag

            def _generate(self, text, prompt_wav_path=None, prompt_text=None, cfg_value=2.0,
                          inference_timesteps=10, normalize=False, streaming=False, seed=None):
                events["generates"].append(
                    {"text": text, "prompt_wav_path": prompt_wav_path, "prompt_text": prompt_text, "seed": seed}
                )
                return np.full(1600, 0.05, dtype=np.float32)

            def generate(self, **kw):
                return self._generate(**kw)

        fake_mod = types.ModuleType("voxcpm")
        fake_mod.VoxCPM = FakeVoxCPM  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "voxcpm", fake_mod)

        # 1. synthesize_voxcpm: optimize=True pops TORCHDYNAMO_DISABLE, fails -> falls back to optimize=False
        #    Auto-loads lora_config.json, respects use_lang_tag=False and ref_name="none"
        os.environ["TORCHDYNAMO_DISABLE"] = "1"
        cond = B.ConditionSpec(
            name="vox_opt_test",
            backend="voxcpm",
            ref_name="none",
            model_id=str(base_dir),
            ref_wav=None,
            ref_text=None,
            params={
                "optimize": True,
                "lora_weights_path": str(ckpt1),
                "use_lang_tag": False,
            },
        )
        meta = B.synthesize_voxcpm(
            cond=cond,
            sentences=sents,
            out_wav_dir=root / "single_run" / "wavs",
            device="cpu",
            cu_per_hour=9.6,
            seed=7,
        )
        assert len(events["inits"]) == 2
        assert events["inits"][0]["optimize"] is True
        assert events["inits"][0]["dynamo_env"] is None  # TORCHDYNAMO_DISABLE popped!
        assert events["inits"][0]["lora_config"]["r"] == 32  # auto-loaded from lora_config.json!
        assert events["inits"][1]["optimize"] is False
        assert events["inits"][1]["dynamo_env"] == "1"
        assert meta["optimize_requested"] is True
        assert meta["optimize_used"] is False
        assert "Inductor crash" in meta["optimize_fallback_error"]
        assert meta["use_lang_tag"] is False
        assert all("<|lang:" not in g["text"] and g["prompt_wav_path"] is None for g in events["generates"])

        # 2. synthesize_voxcpm_batch: optimize=True succeeds, loads base ONCE, hot-swaps 2 ckpts x 3 refs = 6 runs
        events["inits"].clear()
        events["load_lora"].clear()
        events["generates"].clear()
        fail_opt_mode["fail_on_optimize"] = False

        batch_runs = []
        for tag, ck in (("s150", ckpt1), ("s300", ckpt2)):
            for ref_name in ("waxal_s4", "bible", "native_asante"):
                run_id = f"r3_{tag}_{ref_name}"
                batch_runs.append(
                    {
                        "run_id": run_id,
                        "ckpt_tag": tag,
                        "lora_weights_path": str(ck),
                        "ref_name": ref_name,
                        "ref_wav": str(ref_wav),
                        "ref_text": f"Ref text for {ref_name}.",
                        "out_wav_dir": str(root / "batch" / run_id / "wavs"),
                    }
                )

        batch_spec = {
            "base_model_id": str(base_dir),
            "sentences_path": str(sents_path),
            "device": "cpu",
            "cu_per_hour": 9.6,
            "seed": 0,
            "optimize": True,
            "out_results_json": str(root / "batch" / "batch_results.json"),
            "runs": batch_runs,
        }
        batch_out = B.synthesize_voxcpm_batch(batch_spec)
        assert batch_out["n_model_loads"] == 1
        assert batch_out["n_lora_swaps"] == 2  # swapped once for s150, once for s300 (NOT 6!)
        assert batch_out["optimize_used"] is True
        assert batch_out["optimize_fallback_error"] == ""
        assert events["load_lora"] == [str(ckpt1), str(ckpt2)]
        assert (root / "batch" / "batch_results.json").is_file()
        for r in batch_runs:
            run_dir = Path(r["out_wav_dir"]).parent
            assert (run_dir / "synth_meta.json").is_file()
            assert (run_dir / "synth_timings.csv").is_file()
            assert (run_dir / "wavs" / "137.wav").is_file()

        # 3. Contract enforcement: non-empty skipped keys from model.load_lora() MUST raise
        fail_opt_mode["bad_load_lora"] = True
        with pytest.raises(RuntimeError, match="contract violation"):
            B.synthesize_voxcpm_batch(batch_spec)


def test_patch_torchaudio_soundfile_frame_offset_num_frames_and_channels_first(monkeypatch):
    class FakeTorchModule(types.ModuleType):
        @staticmethod
        def from_numpy(arr):
            return arr

    fake_torch = FakeTorchModule("torch")
    fake_ta = types.ModuleType("torchaudio")
    fake_ta.load = None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "torchaudio", fake_ta)

    B._patch_torchaudio_soundfile()
    assert callable(fake_ta.load)

    with tempfile.TemporaryDirectory() as d:
        wav_p = Path(d) / "stereo.wav"
        stereo = np.stack(
            [np.linspace(0.0, 0.5, 1600, dtype=np.float32), np.linspace(-0.5, 0.0, 1600, dtype=np.float32)],
            axis=1,
        )
        sf.write(wav_p, stereo, 16000)

        t_cf, sr1 = fake_ta.load(str(wav_p), frame_offset=100, num_frames=250, channels_first=True)
        assert sr1 == 16000 and t_cf.shape == (2, 250)

        t_cl, sr2 = fake_ta.load(str(wav_p), frame_offset=100, num_frames=250, channels_first=False)
        assert sr2 == 16000 and t_cl.shape == (250, 2)
        assert np.allclose(t_cf.T, t_cl, atol=1e-4)


def test_run_upstream_trainer_trampoline_sets_env_syspath_and_config_path():
    import subprocess

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        repo = root / "OpenBMB_VoxCPM"
        (repo / "src").mkdir(parents=True)
        (repo / "scripts").mkdir(parents=True)
        (repo / "src" / "dummy_voxcpm_pkg.py").write_text("TAG = 'pinned-300e4260b5'\n", encoding="utf-8")

        marker_json = root / "trampoline_out.json"
        cfg_yaml = root / "train_config.yaml"
        cfg_yaml.write_text("num_iters: 10\nmax_steps: 10\n", encoding="utf-8")

        (repo / "scripts" / "train_voxcpm_finetune.py").write_text(
            "\n".join(
                [
                    "import json, os, sys",
                    "from pathlib import Path",
                    "import dummy_voxcpm_pkg",
                    f"Path({str(marker_json)!r}).write_text(json.dumps({{",
                    "    'argv': sys.argv,",
                    "    'dynamo': os.environ.get('TORCHDYNAMO_DISABLE'),",
                    "    'tag': dummy_voxcpm_pkg.TAG,",
                    "}), encoding='utf-8')",
                ]
            ),
            encoding="utf-8",
        )

        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "train_tts_voxcpm.py"),
                "_run-upstream-trainer",
                "--upstream-repo",
                str(repo),
                "--config-path",
                str(cfg_yaml),
            ],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        out = json.loads(marker_json.read_text(encoding="utf-8"))
        assert out["dynamo"] == "1"
        assert out["tag"] == "pinned-300e4260b5"
        assert "--config_path" in out["argv"]
        assert str(cfg_yaml.resolve()) in out["argv"]


def test_synth_worker_batch_cli_invocation(monkeypatch):
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        base_dir = root / "base"
        base_dir.mkdir()
        (base_dir / "config.json").write_text(json.dumps({"architecture": "voxcpm"}), encoding="utf-8")
        ckpt = _create_fake_lora_step(root / "ckpts", 150)
        sents_p = root / "sents.json"
        sents_p.write_text(json.dumps([{"k": 137, "id": "s137", "text": "Nsuo da hɔ."}]), encoding="utf-8")

        class FakeVoxCPM:
            def __init__(self, voxcpm_model_path, enable_denoiser=False, optimize=False, device="cpu",
                         lora_config=None, lora_weights_path=None):
                self.tts_model = types.SimpleNamespace(sample_rate=16000, lora_config=lora_config)

            def load_lora(self, path):
                return ["k1"], []

            def set_lora_enabled(self, flag):
                pass

            def _generate(self, text, cfg_value=2.0, inference_timesteps=10, normalize=False, streaming=False, seed=None):
                return np.full(1600, 0.05, dtype=np.float32)

            def generate(self, **kw):
                return self._generate(**kw)

        fake_mod = types.ModuleType("voxcpm")
        fake_mod.VoxCPM = FakeVoxCPM  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "voxcpm", fake_mod)

        spec_p = root / "batch_spec.json"
        spec_p.write_text(
            json.dumps(
                {
                    "base_model_id": str(base_dir),
                    "sentences_path": str(sents_p),
                    "device": "cpu",
                    "optimize": False,
                    "runs": [
                        {
                            "run_id": "r3_s150_none",
                            "ckpt_tag": "s150",
                            "lora_weights_path": str(ckpt),
                            "ref_name": "none",
                            "out_wav_dir": str(root / "out" / "r3_s150_none" / "wavs"),
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        rc = B.main(["synth-worker-batch", "--batch-spec-json", str(spec_p)])
        assert rc == 0
        res = json.loads((root / "batch_results.json").read_text(encoding="utf-8"))
        assert res["n_runs"] == 1 and res["n_model_loads"] == 1 and res["n_lora_swaps"] == 1
        assert (root / "out" / "r3_s150_none" / "wavs" / "137.wav").is_file()


# ---------------------------------------------------------------------------
# 6. End-to-end mock sweep (2 ckpts x 3 refs + single-load Griot + ear-test + model_best/)
# ---------------------------------------------------------------------------
def test_voxcpm_sweep_end_to_end_2ckpts_3refs_single_griot_ear_test_and_model_best():
    tonal_pattern = [210.0, 155.0, 115.0, 205.0, 150.0, 112.0, 200.0, 150.0, 110.0]
    flat_pattern = [150.0] * len(tonal_pattern)
    wav_tonal = _synth_tonal_utterance(tonal_pattern, sr=16000)
    wav_flat = _synth_tonal_utterance(flat_pattern, sr=16000)

    sents = [
        {"k": 137, "row": 1, "id": "c_137", "text": "Nsuo da hɔ."},
        {"k": 153, "row": 2, "id": "c_153", "text": "Aboduaba, ahwehwɛ."},
        {"k": 172, "row": 3, "id": "c_172", "text": "Maamefoɔ bi gyina afuom."},
        {"k": 211, "row": 4, "id": "c_211", "text": "Mmayewa a wɔnam ha yi."},
        {"k": 1, "row": 5, "id": "c_001", "text": "Lɔɔre nam kwan so."},
        {"k": 41, "row": 6, "id": "c_041", "text": "Nnipa nnan gyina hɔ."},
    ]

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        ckpt_dir = root / "local_ckpts"
        drive_ls = root / "drive_lora_steps"
        _create_fake_lora_step(ckpt_dir, 0)    # step_0000000 -> MUST be skipped by default!
        _create_fake_lora_step(ckpt_dir, 150)
        s300 = _create_fake_lora_step(ckpt_dir, 300)
        os.symlink(s300, ckpt_dir / "latest")
        # Duplicate step 300 in Drive lora_steps -> must deduplicate cleanly
        _create_fake_lora_step(drive_ls, 300, with_optimizer=False)

        # Verify discovery + dedup + backup tar rescue
        found = V.discover_and_select_voxcpm_checkpoints(ckpt_dir, drive_lora_steps_dir=drive_ls, max_ckpts=6)
        assert [(c["step"], c["tag"]) for c in found] == [(150, "s150"), (300, "s300")]

        fb_dir = root / "drive_fb"
        V.create_voxcpm_backup_tar(ckpt_dir, fb_dir / "ckpt_backup_a.tar", train_mode="lora")
        rescued = V.discover_and_select_voxcpm_checkpoints(
            ckpt_dir=root / "empty_local",
            fallback_backup_dir=fb_dir,
            extract_dir=root / "rescued",
            max_ckpts=6,
        )
        assert [c["step"] for c in rescued] == [150, 300]

        sents_path = root / "eval_6.json"
        sents_path.write_text(json.dumps(sents, ensure_ascii=False), encoding="utf-8")
        real_dir = root / "real"
        real_dir.mkdir()
        for s in sents:
            sf.write(real_dir / f"{s['k']:03d}.wav", wav_tonal, 16000)

        base_csv = root / "baseline.csv"
        pd.DataFrame(
            [
                {"set": bset, "k": s["k"], "tone_bacc": 0.50 if bset == "f5v2_ref_bible" else 0.48}
                for bset in ("f5v2_ref_bible", "f5v2_ref_waxal_s4")
                for s in sents
            ]
        ).to_csv(base_csv, index=False)

        refs = {}
        for rname in ("waxal_s4", "bible", "native_asante"):
            rw = root / f"{rname}.wav"
            sf.write(rw, wav_tonal, 16000)
            refs[rname] = (rw, f"Reference sentence for {rname}.")

        batch_calls: list[dict] = []

        def mock_batch_synth(spec: dict) -> dict:
            batch_calls.append(spec)
            spec_sents = json.loads(Path(spec["sentences_path"]).read_text(encoding="utf-8"))
            runs_meta = {}
            for r in spec["runs"]:
                rid = r["run_id"]
                wdir = Path(r["out_wav_dir"])
                wdir.mkdir(parents=True, exist_ok=True)
                # Make s300 win (tonal -> 1.0 tone_bacc), s150 flat (< 0.45)
                is_winner = "s300" in rid
                for s in spec_sents:
                    sf.write(wdir / f"{int(s['k']):03d}.wav", wav_tonal if is_winner else wav_flat, 16000)
                opt_flag = bool(spec.get("optimize", False))
                rtf = 0.18 if opt_flag else 0.90
                meta = {
                    "run_id": rid,
                    "rtf": rtf,
                    "total_synth_secs": round(rtf * len(spec_sents), 3),
                    "total_audio_secs": float(len(spec_sents)),
                    "warmup_secs": 0.5,
                    "model_load_secs": 1.0,
                    "peak_vram_gb": 2.4,
                    "optimize_requested": opt_flag,
                    "optimize_used": opt_flag,
                    "optimize_fallback_error": "",
                }
                B.write_json_atomic(wdir.parent / "synth_meta.json", meta)
                runs_meta[rid] = meta
            return {
                "n_model_loads": 1,
                "n_lora_swaps": 2,
                "optimize_requested": bool(spec.get("optimize", False)),
                "optimize_used": bool(spec.get("optimize", False)),
                "optimize_fallback_error": "",
                "runs": runs_meta,
            }

        asr_calls: list[int] = []

        def mock_griot(_wav_16k: np.ndarray, sent: dict) -> str:
            asr_calls.append(int(sent["k"]))
            return sent["text"]

        out_dir = root / "sweep_out"
        best_dir = root / "checkpoints" / "model_best"
        sweep = V.run_voxcpm_sweep(
            ckpt_dir=ckpt_dir,
            base_model_id=str(root / "base_model"),
            out_dir=out_dir,
            refs=refs,
            sentences_path=sents_path,
            baseline_csv=base_csv,
            real_dir=real_dir,
            drive_lora_steps_dir=drive_ls,
            max_ckpts=6,
            device="cpu",
            workers=1,
            run_griot_asr=True,
            benchmark_optimize=True,
            benchmark_clips=4,
            best_ckpt_out=best_dir,
            batch_synth_fn=mock_batch_synth,
            asr_transcribe_fn=mock_griot,
        )

        # 2 ckpts x 3 refs = 6 runs in ONE batch call (+ 2 calls for optimize benchmark)
        assert len(batch_calls) == 3
        assert len(batch_calls[0]["runs"]) == 6
        assert sweep["counts"]["total"] == 6
        assert sweep["best_overall"]["step"] == 300
        assert sweep["best_bible"]["run_id"] == "r3_s300_bible"
        assert sweep["best_bible"]["gate_verdict"] == "PASS"
        assert sweep["best_waxal_s4"]["run_id"] == "r3_s300_waxal_s4"
        assert sweep["best_native_asante"]["run_id"] == "r3_s300_native_asante"
        assert sweep["best_bible"]["cer_pct"] == 0.0
        assert len(asr_calls) == 6 * (1 + len(sents))  # 1 warmup + 6 clips per run, shared mock

        # Deliverables verified
        assert (out_dir / "sweep_summary.json").is_file()
        md = (out_dir / "sweep_summary.md").read_text(encoding="utf-8")
        assert "r3_s300_waxal_s4" in md and "r3_s300_bible" in md and "r3_s300_native_asante" in md
        assert (out_dir / "best_model_meta.json").is_file()

        for bname in ("best_bible", "best_waxal_s4", "best_native_asante"):
            assert len(list((out_dir / bname / "wavs").glob("*.wav"))) == 6
            assert (out_dir / bname / "summary.json").is_file()
            assert (out_dir / bname / "per_clip_scores.csv").is_file()
            assert (out_dir / bname / "asr_griot_summary.json").is_file()

        # Ear-test WAVs named <k>_r3_<ckpt_tag>_<ref>.wav
        for k in (137, 153, 172, 211):
            for ref_name in ("waxal_s4", "bible", "native_asante"):
                assert (out_dir / "ear_test_wavs" / f"{k}_r3_s300_{ref_name}.wav").is_file()

        # Winning checkpoint copied to checkpoints/model_best/ WITHOUT optimizer.pth
        assert (best_dir / "lora_weights.safetensors").is_file()
        assert (best_dir / "lora_config.json").is_file()
        assert (best_dir / "training_state.json").is_file()
        assert (best_dir / "best_model_meta.json").is_file()
        assert not (best_dir / "optimizer.pth").exists()

        # Optimize benchmark written
        bm = json.loads((out_dir / "optimize_benchmark.json").read_text(encoding="utf-8"))
        assert bm["n_clips"] == 4
        assert bm["speedup_x"] == pytest.approx(5.0, abs=1e-2)


# ---------------------------------------------------------------------------
# 7. stage3_voice_round3_voxcpm_colab.ipynb nbformat + AST + contract tests
# ---------------------------------------------------------------------------
def test_stage3_round3_voxcpm_colab_notebook_nbformat_ast_and_contract():
    import nbformat

    nb_path = REPO_ROOT / "stage3_voice_round3_voxcpm_colab.ipynb"
    assert nb_path.exists(), "stage3_voice_round3_voxcpm_colab.ipynb missing at repo root"

    raw = nb_path.read_text(encoding="utf-8")
    nb_dict = json.loads(raw)
    assert nb_dict["nbformat"] == 4
    assert nb_dict["metadata"]["colab"]["gpuType"] == "A100"

    nb_obj = nbformat.reads(raw, as_version=4)
    nbformat.validate(nb_obj)

    # Strict contract: ZERO userdata references anywhere in the notebook
    assert "userdata" not in raw

    code_cells = [c for c in nb_dict["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 8  # Settings + Cells 1-7

    all_code = []
    for i, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        tree = ast.parse(src, filename=f"stage3_voice_round3_voxcpm_colab.ipynb:cell_{i}")
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and any(a.name == "userdata" for a in node.names):
                raise AssertionError(f"Notebook cell {i} imports userdata")
            if isinstance(node, ast.Name) and node.id == "userdata":
                raise AssertionError(f"Notebook cell {i} references userdata")
        all_code.append(src)
    joined = "\n".join(all_code)

    # Execute Settings cell and verify exact Round 3 defaults
    ns: dict = {}
    exec(all_code[0], ns)
    assert ns["BRANCH"] == "stage3-voxcpm-ft"
    assert ns["DRIVE_OUT"] == "/content/drive/MyDrive/ghana_sts/tts_stage3/round3_voxcpm"
    assert ns["CU_CAP"] == 25.0
    assert ns["CU_RESERVE"] == 6.0
    assert ns["CU_PER_HOUR"] == 9.6
    assert ns["BACKUP_EVERY_MIN"] == 30.0
    assert ns["VOXCPM_COMMIT"] == "300e4260b5"
    assert ns["INIT_MODEL"] == "ghananlpcommunity/ghana-tts-72k"
    assert ns["TRAIN_MODE"] == "lora"
    assert ns["TARGET_SR"] == 16000
    assert ns["AUDIO_FORMAT"] == "wav"
    assert ns["LANG_TAG"] == "<|lang:twi-asante|>"
    assert ns["VAL_PER_SPEAKER"] == 30
    assert ns["DROP_FANTE"] is False
    assert ns["BATCH_SIZE"] == 8
    assert ns["GRAD_ACCUM_STEPS"] == 2
    assert ns["MAX_STEPS"] == 1200
    assert ns["LR"] == 1e-4
    assert ns["WARMUP_STEPS"] == 100
    assert ns["SAVE_INTERVAL"] == 150
    assert ns["LORA_R"] == 32
    assert ns["LORA_ALPHA"] == 64
    assert ns["LORA_DROPOUT"] == 0.05
    assert ns["SWEEP_MAX_CKPTS"] == 6

    for token in (
        "nvidia-smi",
        "drive.mount",
        ".hf_token",
        "hf_token.txt",
        "cu_ledger.json",
        "/content/venvs",
        "--system-site-packages",
        "--without-pip",
        "torch_constraints.txt",
        "OpenBMB/VoxCPM.git",
        "300e4260b5",
        "--no-deps",
        "argbind",
        "tensorboardX",
        "safetensors",
        "einops",
        "pydantic",
        "soundfile",
        "librosa",
        "matplotlib",
        "datasets>=3,<4",
        "transformers>=4.36.2",
        "huggingface-hub",
        "tqdm",
        "pyyaml",
        "setuptools",
        ".ready",
        "venv_setup.json",
        "scripts/train_tts_voxcpm.py",
        "--cache-tar",
        "--probe-updates",
        "--resume",
        "--backup-every",
        "--voxcpm-python",
        "--benchmark-optimize",
        "sweep_summary.md",
        "sweep_summary.json",
        "optimize_benchmark.json",
        "best_bible",
        "best_waxal_s4",
        "best_native_asante",
        "ear_test_wavs",
        "model_best",
        "Disconnect and delete runtime",
    ):
        assert token in joined, f"Missing expected Round 3 notebook contract token: {token!r}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
