"""CPU unit tests for Stage 3 Wave 1 OmniVoice-Ghana data-prep, tokenization, and training pipeline.

Covers:
  - `scripts/waxal_twi_clean.py`: `extra_excluded_ids` fingerprint backwards-compatibility & exclusion,
    `prepare_clean_waxal_twi` alias, `--extra-exclude` CLI flag, and `export_omnivoice_jsonl`.
  - `scripts/train_tts_omnivoice.py`: `build_train_config` (LoRA + Full SFT defaults & guards),
    `install_py313_patch` (`sitecustomize.py` idempotency + live `torchaudio.load` soundfile test),
    `stage_base_model`, token tar save/restore + `data.lst`/`data_config.json` path rewriting +
    path-traversal rejection, `prepare_omnivoice_data` end-to-end & cache hit, LoRA & Full SFT
    checkpoint pruning, background `CheckpointHarvester`, resume detection, 30-min `OmniDriveBackup`,
    `CULedger` + probe projection + `CU_CAP` watchdog (`SIGTERM` + final snapshot), `merge_lora_checkpoint`
    (CLI + fallback + verification), and CLI argument parsing for all 6 subcommands.

Run:
  python -m pytest tests/test_waxal_twi_clean.py tests/test_train_tts_omnivoice.py -v
"""
from __future__ import annotations

import io
import json
import math
import os
import sys
import tarfile
import time
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import train_tts_f5 as F5  # noqa: E402
import train_tts_omnivoice as OV  # noqa: E402
import waxal_twi_clean as W  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers & synthetic fixtures
# ---------------------------------------------------------------------------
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


def _make_minimal_safetensors_bytes(tag: str = "x") -> bytes:
    """Build a valid minimal `.safetensors` binary payload for unit tests."""
    import struct

    payload = tag.encode("utf-8") or b"0"
    hdr = json.dumps({"w": {"dtype": "U8", "shape": [len(payload)], "data_offsets": [0, len(payload)]}}).encode("utf-8")
    return struct.pack("<Q", len(hdr)) + hdr + payload


def _make_base_checkpoint(root: Path, subfolder: str = "checkpoint-45000") -> Path:
    ckpt = (root / subfolder) if subfolder else root
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "model.safetensors").write_bytes(_make_minimal_safetensors_bytes("fake-base-weights"))
    (ckpt / "config.json").write_text(json.dumps({"model_type": "omnivoice"}), encoding="utf-8")
    (ckpt / "tokenizer.json").write_text(json.dumps({"version": "1.0"}), encoding="utf-8")
    (ckpt / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Qwen2Tokenizer"}), encoding="utf-8")
    (ckpt / "chat_template.jinja").write_text("{{ text }}", encoding="utf-8")
    return ckpt


def _make_raw_lora_checkpoint(output_dir: Path, step: int, *, include_train_config: bool = True) -> Path:
    d = output_dir / f"checkpoint-{step}"
    d.mkdir(parents=True, exist_ok=True)
    # Raw accelerate.save_state + peft save_pretrained files (~2.88 GB in real training)
    (d / "model.safetensors").write_bytes(_make_minimal_safetensors_bytes("HUGE-BASE-MODEL-COPY"))
    (d / "optimizer.bin").write_bytes(b"HUGE-OPTIMIZER-STATE")
    (d / "scheduler.bin").write_bytes(b"SCHEDULER-STATE")
    (d / "random_states_0.pkl").write_bytes(b"RNG-STATE")
    (d / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32}), encoding="utf-8")
    (d / "adapter_model.safetensors").write_bytes(_make_minimal_safetensors_bytes(f"lora-adapter-step-{step}"))
    (d / "tokenizer.json").write_text(json.dumps({"version": "1.0"}), encoding="utf-8")
    (d / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Qwen2Tokenizer"}), encoding="utf-8")
    (d / "chat_template.jinja").write_text("{{ text }}", encoding="utf-8")
    if include_train_config:
        (d / "train_config.json").write_text(json.dumps({"steps": 1500, "use_lora": True}), encoding="utf-8")
    return d


def _make_raw_full_sft_checkpoint(output_dir: Path, step: int, *, include_train_config: bool = True) -> Path:
    d = output_dir / f"checkpoint-{step}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "model.safetensors").write_bytes(_make_minimal_safetensors_bytes(f"full-sft-weights-step-{step}"))
    (d / "config.json").write_text(json.dumps({"model_type": "omnivoice"}), encoding="utf-8")
    (d / "optimizer.bin").write_bytes(b"HUGE-4.9GB-OPTIMIZER")
    (d / "scheduler.bin").write_bytes(b"SCHEDULER-STATE")
    (d / "random_states_0.pkl").write_bytes(b"RNG-STATE")
    (d / "tokenizer.json").write_text(json.dumps({"version": "1.0"}), encoding="utf-8")
    (d / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "Qwen2Tokenizer"}), encoding="utf-8")
    (d / "chat_template.jinja").write_text("{{ text }}", encoding="utf-8")
    if include_train_config:
        (d / "train_config.json").write_text(json.dumps({"steps": 1000, "use_lora": False}), encoding="utf-8")
    return d


def _make_fake_token_tree(
    tokens_dir: Path,
    *,
    train_shards: int = 4,
    dev_shards: int = 2,
    tokens_fingerprint: str = "fp_tokens_test_0001",
) -> Path:
    tokens_dir = tokens_dir.resolve()
    for split, n_sh in (("train", train_shards), ("dev", dev_shards)):
        aud_dir = tokens_dir / split / "audios"
        txt_dir = tokens_dir / split / "txts"
        aud_dir.mkdir(parents=True, exist_ok=True)
        txt_dir.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        for idx in range(n_sh):
            tar_p = aud_dir / f"shard-{idx:06d}.tar"
            jsonl_p = txt_dir / f"shard-{idx:06d}.jsonl"
            with tarfile.open(tar_p, "w") as tf:
                buf = io.BytesIO()
                np.save(buf, np.zeros((8, 50), dtype=np.int16))
                raw = buf.getvalue()
                ti = tarfile.TarInfo(name=f"{split}_{idx}.npy")
                ti.size = len(raw)
                tf.addfile(ti, io.BytesIO(raw))
            jsonl_p.write_text(
                json.dumps({"id": f"{split}_{idx}", "text": "Maakye pa ara.", "language_id": "twi-asante"}) + "\n",
                encoding="utf-8",
            )
            lines.append(f"{tar_p.as_posix()} {jsonl_p.as_posix()} 1 2.0")
        (tokens_dir / split / "data.lst").write_text("\n".join(lines) + "\n", encoding="utf-8")

    (tokens_dir / "jsonl").mkdir(parents=True, exist_ok=True)
    (tokens_dir / "jsonl" / "train.jsonl").write_text(
        json.dumps({"id": "train_0", "audio_path": "/abs/t.wav", "text": "Maakye.", "language_id": "twi-asante"}) + "\n",
        encoding="utf-8",
    )
    (tokens_dir / "jsonl" / "dev.jsonl").write_text(
        json.dumps({"id": "dev_0", "audio_path": "/abs/d.wav", "text": "Aduane.", "language_id": "twi-asante"}) + "\n",
        encoding="utf-8",
    )
    OV.write_json_atomic(tokens_dir / "data_config.json", OV.build_data_config(tokens_dir))
    OV.write_json_atomic(
        tokens_dir / "token_meta.json",
        {
            "schema_version": OV.TOKEN_TAR_SCHEMA_VERSION,
            "tokens_fingerprint": tokens_fingerprint,
            "language_id": "twi-asante",
            "train_shards": train_shards,
            "dev_shards": dev_shards,
        },
    )
    return tokens_dir


# ---------------------------------------------------------------------------
# 1. Config builders & command builders
# ---------------------------------------------------------------------------
def test_build_train_config_lora_and_full_sft_defaults_and_guards(tmp_path: Path):
    base_dir = _make_base_checkpoint(tmp_path / "base")

    lora_cfg = OV.build_train_config(
        mode="lora",
        init_from_checkpoint=base_dir,
        validate_init_dir=True,
    )
    # Common defaults
    assert lora_cfg["llm_name_or_path"] == "Qwen/Qwen3-0.6B"
    assert lora_cfg["audio_vocab_size"] == 1025
    assert lora_cfg["audio_mask_id"] == 1024
    assert lora_cfg["num_audio_codebook"] == 8
    assert lora_cfg["audio_codebook_weights"] == [8, 8, 6, 6, 4, 4, 2, 2]
    assert lora_cfg["drop_cond_ratio"] == 0.1
    assert lora_cfg["prompt_ratio_range"] == [0.0, 0.3]
    assert lora_cfg["mask_ratio_range"] == [0.0, 1.0]
    assert lora_cfg["language_ratio"] == 0.8
    assert lora_cfg["use_pinyin_ratio"] == 0.0
    assert lora_cfg["instruct_ratio"] == 0.0
    assert lora_cfg["only_instruct_ratio"] == 0.0
    assert lora_cfg["init_from_checkpoint"] == str(base_dir.resolve())
    assert lora_cfg["resume_from_checkpoint"] is None
    assert lora_cfg["weight_decay"] == 0.01
    assert lora_cfg["max_grad_norm"] == 1.0
    assert lora_cfg["lr_scheduler_type"] == "cosine"
    assert lora_cfg["warmup_type"] == "ratio"
    assert lora_cfg["warmup_ratio"] == 0.05
    assert lora_cfg["batch_tokens"] == 8192
    assert lora_cfg["gradient_accumulation_steps"] == 1
    assert lora_cfg["num_workers"] == 4
    assert lora_cfg["mixed_precision"] == "bf16"
    assert lora_cfg["allow_tf32"] is True
    assert lora_cfg["use_deepspeed"] is False
    assert lora_cfg["deepspeed_config"] is None
    assert lora_cfg["attn_implementation"] == "sdpa"
    assert lora_cfg["min_sample_tokens"] == 35
    assert lora_cfg["max_sample_tokens"] == 2000
    assert lora_cfg["max_batch_size"] == 64
    assert lora_cfg["logging_steps"] == 25
    assert lora_cfg["seed"] == 42
    # LoRA-specific defaults
    assert lora_cfg["use_lora"] is True
    assert lora_cfg["learning_rate"] == 5e-5
    assert lora_cfg["steps"] == 1500
    assert lora_cfg["eval_steps"] == 250
    assert lora_cfg["save_steps"] == 250
    assert lora_cfg["keep_last_n_checkpoints"] == 2
    assert lora_cfg["lora_r"] == 16
    assert lora_cfg["lora_alpha"] == 32
    assert lora_cfg["lora_dropout"] == 0.05
    assert lora_cfg["lora_target_modules"] == [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    ]
    assert lora_cfg["lora_modules_to_save"] == ["audio_embeddings", "audio_heads"]

    full_cfg = OV.build_train_config(
        mode="full_sft",
        init_from_checkpoint=base_dir,
        validate_init_dir=True,
    )
    assert full_cfg["use_lora"] is False
    assert full_cfg["learning_rate"] == 1e-5
    assert full_cfg["steps"] == 1000
    assert full_cfg["eval_steps"] == 200
    assert full_cfg["save_steps"] == 200
    assert full_cfg["keep_last_n_checkpoints"] == 1
    assert "lora_r" not in full_cfg
    assert "lora_target_modules" not in full_cfg

    # Guards: never pass init_from_checkpoint as resume_from_checkpoint
    with pytest.raises(ValueError, match="resume_from_checkpoint"):
        OV.build_train_config(
            mode="lora",
            init_from_checkpoint=base_dir,
            resume_from_checkpoint=base_dir,
        )
    with pytest.raises(ValueError, match="Unsupported mode"):
        OV.build_train_config(mode="adapter", init_from_checkpoint=base_dir)
    with pytest.raises(FileNotFoundError):
        OV.build_train_config(
            mode="lora",
            init_from_checkpoint=tmp_path / "missing_ckpt",
            validate_init_dir=True,
        )


def test_build_accelerate_and_extract_cmds(tmp_path: Path):
    fake_venv_bin = tmp_path / "venv" / "bin"
    fake_venv_bin.mkdir(parents=True)
    fake_py = fake_venv_bin / "python"
    fake_acc = fake_venv_bin / "accelerate"
    fake_py.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_acc.write_text("#!/bin/sh\n", encoding="utf-8")

    cmd = OV.build_accelerate_train_cmd(
        train_config_path=tmp_path / "train_config.json",
        data_config_path=tmp_path / "data_config.json",
        output_dir=tmp_path / "out",
        omnivoice_python=fake_py,
        gpu_ids="0",
        num_processes=1,
    )
    assert cmd[:8] == [
        str(fake_acc), "launch", "--gpu_ids", "0", "--num_processes", "1", "-m", "omnivoice.cli.train"
    ]
    assert "--train_config" in cmd and "--data_config" in cmd and "--output_dir" in cmd

    # Fallback to python -m accelerate.commands.launch when sibling binary absent
    fake_acc.unlink()
    cmd_fb = OV.build_accelerate_train_cmd(
        train_config_path=tmp_path / "train_config.json",
        data_config_path=tmp_path / "data_config.json",
        output_dir=tmp_path / "out",
        omnivoice_python=fake_py,
    )
    assert cmd_fb[:3] == [str(fake_py), "-m", "accelerate.commands.launch"]

    ext_cmd = OV.build_extract_audio_tokens_cmd(
        omnivoice_python=fake_py,
        input_jsonl=tmp_path / "train.jsonl",
        tar_output_pattern=tmp_path / "train/audios/shard-%06d.tar",
        jsonl_output_pattern=tmp_path / "train/txts/shard-%06d.jsonl",
        min_num_shards=16,
    )
    assert ext_cmd[:3] == [str(fake_py), "-m", "omnivoice.scripts.extract_audio_tokens"]
    assert "--tokenizer_path" in ext_cmd and "bosonai/higgs-audio-v2-tokenizer" in ext_cmd
    assert ext_cmd[ext_cmd.index("--min_num_shards") + 1] == "16"
    assert ext_cmd[ext_cmd.index("--nj_per_gpu") + 1] == "1"
    assert ext_cmd[ext_cmd.index("--loader_workers") + 1] == "2"
    assert ext_cmd[ext_cmd.index("--min_length") + 1] == "1.5"
    assert ext_cmd[ext_cmd.index("--max_length") + 1] == "25.0"
    assert ext_cmd[ext_cmd.index("--shuffle") + 1] == "True"


# ---------------------------------------------------------------------------
# 2. waxal_twi_clean: extra_excluded_ids fingerprint compat & OmniVoice export
# ---------------------------------------------------------------------------
def test_waxal_clean_extra_excluded_ids_fingerprint_compatibility():
    fp_base = W.compute_clean_dataset_fingerprint(target_sr=16000)
    assert W.compute_clean_dataset_fingerprint(target_sr=16000, extra_excluded_ids=None) == fp_base
    assert W.compute_clean_dataset_fingerprint(target_sr=16000, extra_excluded_ids=set()) == fp_base
    assert W.compute_clean_dataset_fingerprint(target_sr=16000, extra_excluded_ids=frozenset()) == fp_base
    # Already-excluded IDs do not perturb existing 16 kHz cache fingerprints
    assert W.compute_clean_dataset_fingerprint(target_sr=16000, extra_excluded_ids={"twi_898"}) == fp_base

    # Non-empty extra exclusion changes fingerprint deterministically & order-independently
    fp_968 = W.compute_clean_dataset_fingerprint(target_sr=24000, extra_excluded_ids={"twi_968"})
    fp_24k = W.compute_clean_dataset_fingerprint(target_sr=24000)
    assert fp_968 != fp_24k
    assert (
        W.compute_clean_dataset_fingerprint(target_sr=24000, extra_excluded_ids={"twi_968", "twi_111"})
        == W.compute_clean_dataset_fingerprint(target_sr=24000, extra_excluded_ids=frozenset({"twi_111", "twi_968"}))
    )

    # Alias and CLI flag check
    assert W.prepare_clean_waxal_twi is W.export_clean_waxal_dataset
    parsed = W.build_cli_parser().parse_args(["--out", "/tmp/x", "--extra-exclude", "twi_968", "--extra-exclude", "twi_1,twi_2"])
    assert W._normalize_extra_excluded_ids(parsed.extra_exclude) == ["twi_1", "twi_2", "twi_968"]


def test_waxal_clean_excludes_extra_ids_and_exports_omnivoice_jsonl(tmp_path: Path):
    vocab, id2tok, blank_id = _make_mock_vocab()
    spans_2sent = [(0.5, 5.5), (6.5, 11.5)]
    total_dur = 12.5
    wav_2sent = _make_multisent_wav(spans_2sent, total_dur, sr=48000)

    clean_pairs = [
        ("twi_s1_a", "1", "Maakye pa ara wɔ Kumasi nnɛ.", "Aduane yi yɛ dɛ paa wɔ fie."),
        ("twi_s1_b", "1", "Mmɔfra no kɔ sukuu anɔpa yi.", "Akyerɛkyerɛfoɔ no ani gye paa."),
        ("twi_s2_a", "2", "Nsuo bɛtɔ ɛnnɛ anwummerɛ yi.", "Kɔ fie ntɛm na wɔnnhyia osuo."),
        ("twi_s2_b", "2", "Lɔɔre kɛseɛ nam kwan kɛseɛ so.", "Nnipa bebree wɔ abɔnten hɔ."),
    ]
    rows: list[dict] = [
        {"id": "twi_898", "speaker_id": "4", "text": "Excluded default 898.", "audio": (wav_2sent, 48000)},
        {"id": "twi_50", "speaker_id": "1", "text": "Excluded default 50.", "audio": (wav_2sent, 48000)},
        {"id": "twi_968", "speaker_id": "4", "text": "Held out Wave 1 ref 968.", "audio": (wav_2sent, 48000)},
    ]
    emissions_q: list[np.ndarray] = []
    for cid, spk, s1, s2 in clean_pairs:
        rows.append({"id": cid, "speaker_id": spk, "text": f"{s1}\n{s2}", "audio": (wav_2sent, 48000)})
        emissions_q.append(_build_emission_for_sentences([s1, s2], spans_2sent, total_dur, vocab, blank_id))

    class QueueAligner:
        def __init__(self, q):
            self.vocab = vocab
            self.id2tok = id2tok
            self.blank_id = blank_id
            self._q = list(q)

        def get_emissions(self, _wav_16k: np.ndarray) -> np.ndarray:
            return self._q.pop(0)

    ds_dir = tmp_path / "clean_24k"
    stats = W.prepare_clean_waxal_twi(
        ds_dir,
        target_sr=24000,
        audio_format="wav",
        lang_tag="<|lang:twi-asante|>",  # intentionally pass VoxCPM tag to prove OmniVoice export strips/uses clean_text
        val_per_speaker=2,
        split_seed=42,
        max_chunk_sec=8.0,
        rows_override=rows,
        aligner_override=QueueAligner(emissions_q),
        no_leakage_check=True,
        extra_excluded_ids={"twi_968"},
    )
    assert stats["chunking"]["excluded_ids"] == ["twi_50", "twi_898", "twi_968"]
    assert stats["extra_excluded_ids"] == ["twi_968"]
    assert stats["total_clips"] == 8  # 4 kept clips * 2 chunks each

    ov_dir = tmp_path / "omnivoice_jsonl"
    export_meta = W.export_omnivoice_jsonl(ds_dir, ov_dir, language_id="twi-asante")
    assert export_meta["orig_id_overlap_count"] == 0
    assert export_meta["train_count"] + export_meta["dev_count"] == 8
    assert export_meta["train_count"] > 0 and export_meta["dev_count"] > 0

    train_rows = [json.loads(ln) for ln in (ov_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    dev_rows = [json.loads(ln) for ln in (ov_dir / "dev.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    for r in (*train_rows, *dev_rows):
        assert set(r.keys()) == {"id", "audio_path", "text", "language_id"}
        assert r["language_id"] == "twi-asante"
        assert "<|lang:" not in r["text"]
        assert Path(r["audio_path"]).is_file()
        assert "twi_968" not in r["id"]
    # Native Twi orthography preserved
    all_text = " ".join(r["text"] for r in (*train_rows, *dev_rows))
    assert "ɛ" in all_text and "ɔ" in all_text

    # Test missing audio detection
    first_wav = Path(train_rows[0]["audio_path"])
    first_wav.unlink()
    with pytest.raises(FileNotFoundError):
        W.export_omnivoice_jsonl(ds_dir, tmp_path / "ov_missing_wav")

    # Test orig_id overlap detection
    bad_ds = tmp_path / "bad_overlap_ds"
    bad_ds.mkdir()
    w1 = bad_ds / "a.wav"
    w2 = bad_ds / "b.wav"
    sf.write(w1, np.zeros(2400, dtype=np.float32), 24000)
    sf.write(w2, np.zeros(2400, dtype=np.float32), 24000)
    (bad_ds / "manifest_full.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"chunk_id": "twi_1_c00", "orig_id": "twi_1", "audio": str(w1), "clean_text": "Maakye.", "split": "train"}),
                json.dumps({"chunk_id": "twi_1_c01", "orig_id": "twi_1", "audio": str(w2), "clean_text": "Yoo.", "split": "val"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="orig_id overlap"):
        W.export_omnivoice_jsonl(bad_ds, tmp_path / "ov_overlap")


# ---------------------------------------------------------------------------
# 3. Token tar save/restore, path rewriting, path traversal guard, & prepare-data
# ---------------------------------------------------------------------------
def test_token_tar_save_restore_rewrites_paths_and_rejects_traversal(tmp_path: Path):
    old_tokens = _make_fake_token_tree(tmp_path / "old_location", train_shards=4, dev_shards=2, tokens_fingerprint="fp_abc123")
    tar_path = tmp_path / "drive_cache" / "waxal_twi_higgs_tokens_24k.tar"
    OV.save_token_cache_tar(old_tokens, tar_path)
    assert tar_path.is_file()

    # Fingerprint mismatch -> cache miss (None)
    assert OV.restore_token_cache_tar(tar_path, tmp_path / "miss_dir", expected_fingerprint="wrong_fp") is None

    # Restore into brand new directory -> all paths in data.lst and data_config.json rewritten!
    new_tokens = tmp_path / "new_vm_tokens"
    meta = OV.restore_token_cache_tar(
        tar_path,
        new_tokens,
        expected_fingerprint="fp_abc123",
        min_train_shards=4,
        min_dev_shards=2,
    )
    assert meta is not None
    assert meta["restored_from_cache"] is True
    assert meta["train_shards"] == 4
    assert meta["dev_shards"] == 2

    cfg = json.loads((new_tokens / "data_config.json").read_text(encoding="utf-8"))
    assert cfg["train"][0]["manifest_path"] == [(new_tokens / "train" / "data.lst").resolve().as_posix()]
    assert cfg["dev"][0]["manifest_path"] == [(new_tokens / "dev" / "data.lst").resolve().as_posix()]
    for split in ("train", "dev"):
        entries = OV.parse_data_lst(new_tokens / split / "data.lst")
        for e in entries:
            assert str(new_tokens.resolve()) in e["tar_path"]
            assert str(new_tokens.resolve()) in e["jsonl_path"]
            assert "old_location" not in e["tar_path"]
            assert Path(e["tar_path"]).is_file()
            assert Path(e["jsonl_path"]).is_file()

    # Path traversal rejection: .. component
    evil_rel = tmp_path / "evil_rel.tar"
    with tarfile.open(evil_rel, "w") as tf:
        ti = tarfile.TarInfo(name="../escape.txt")
        data = b"pwned"
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))
    with pytest.raises(ValueError, match="Path traversal"):
        OV.restore_token_cache_tar(evil_rel, tmp_path / "extract_evil_rel")

    # Path traversal rejection: absolute path
    evil_abs = tmp_path / "evil_abs.tar"
    with tarfile.open(evil_abs, "w") as tf:
        ti = tarfile.TarInfo(name="/tmp/escape_abs.txt")
        data = b"pwned"
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))
    with pytest.raises(ValueError, match="Absolute path"):
        OV.restore_token_cache_tar(evil_abs, tmp_path / "extract_evil_abs")

    # Symlink rejection
    evil_sym = tmp_path / "evil_sym.tar"
    with tarfile.open(evil_sym, "w") as tf:
        ti = tarfile.TarInfo(name="train/link")
        ti.type = tarfile.SYMTYPE
        ti.linkname = "/etc/passwd"
        tf.addfile(ti)
    with pytest.raises(ValueError, match="Disallowed tar member type"):
        OV.restore_token_cache_tar(evil_sym, tmp_path / "extract_evil_sym")


def test_prepare_omnivoice_data_end_to_end_and_cache_hit(tmp_path: Path):
    vocab, id2tok, blank_id = _make_mock_vocab()
    spans_2sent = [(0.5, 5.5), (6.5, 11.5)]
    total_dur = 12.5
    wav_2sent = _make_multisent_wav(spans_2sent, total_dur, sr=48000)

    clean_pairs = [
        ("twi_s1_a", "1", "Maakye pa ara wɔ Kumasi nnɛ.", "Aduane yi yɛ dɛ paa wɔ fie."),
        ("twi_s1_b", "1", "Mmɔfra no kɔ sukuu anɔpa yi.", "Akyerɛkyerɛfoɔ no ani gye paa."),
        ("twi_s2_a", "2", "Nsuo bɛtɔ ɛnnɛ anwummerɛ yi.", "Kɔ fie ntɛm na wɔnnhyia osuo."),
        ("twi_s2_b", "2", "Lɔɔre kɛseɛ nam kwan kɛseɛ so.", "Nnipa bebree wɔ abɔnten hɔ."),
    ]
    rows: list[dict] = [
        {"id": "twi_968", "speaker_id": "4", "text": "Ref clip held out.", "audio": (wav_2sent, 48000)},
    ]
    emissions_q: list[np.ndarray] = []
    for cid, spk, s1, s2 in clean_pairs:
        rows.append({"id": cid, "speaker_id": spk, "text": f"{s1}\n{s2}", "audio": (wav_2sent, 48000)})
        emissions_q.append(_build_emission_for_sentences([s1, s2], spans_2sent, total_dur, vocab, blank_id))

    class QueueAligner:
        def __init__(self, q):
            self.vocab = vocab
            self.id2tok = id2tok
            self.blank_id = blank_id
            self._q = list(q)

        def get_emissions(self, _wav_16k: np.ndarray) -> np.ndarray:
            return self._q.pop(0)

    extract_cmds: list[list[str]] = []

    def fake_extract(cmd: list[str]) -> None:
        extract_cmds.append(cmd)
        in_jsonl = Path(cmd[cmd.index("--input_jsonl") + 1])
        tar_pat = cmd[cmd.index("--tar_output_pattern") + 1]
        txt_pat = cmd[cmd.index("--jsonl_output_pattern") + 1]
        min_sh = int(cmd[cmd.index("--min_num_shards") + 1])
        split_root = Path(tar_pat).parent.parent
        Path(tar_pat).parent.mkdir(parents=True, exist_ok=True)
        Path(txt_pat).parent.mkdir(parents=True, exist_ok=True)
        in_rows = [json.loads(ln) for ln in in_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        n_sh = min(min_sh, max(len(in_rows), 4))
        manifest_lines: list[str] = []
        for idx in range(n_sh):
            tp = Path(tar_pat % idx)
            jp = Path(txt_pat % idx)
            with tarfile.open(tp, "w") as tf:
                buf = io.BytesIO()
                np.save(buf, np.zeros((8, 40), dtype=np.int16))
                raw = buf.getvalue()
                ti = tarfile.TarInfo(name=f"s{idx}.npy")
                ti.size = len(raw)
                tf.addfile(ti, io.BytesIO(raw))
            jp.write_text(json.dumps(in_rows[idx % len(in_rows)]) + "\n", encoding="utf-8")
            manifest_lines.append(f"{tp.resolve().as_posix()} {jp.resolve().as_posix()} 1 2.5")
        (split_root / "data.lst").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    drive_cache = tmp_path / "drive_cache"
    meta1 = OV.prepare_omnivoice_data(
        clean_dir=tmp_path / "clean1",
        tokens_dir=tmp_path / "tokens1",
        omnivoice_python=sys.executable,
        drive_cache_dir=drive_cache,
        extra_excluded_ids={"twi_968"},
        val_per_speaker=2,
        max_chunk_sec=8.0,
        rows_override=rows,
        aligner_override=QueueAligner(emissions_q),
        no_leakage_check=True,
        train_min_shards=4,
        dev_min_shards=2,
        num_gpus=1,
        num_workers=4,
        run_extract_fn=fake_extract,
    )
    assert meta1["restored_from_cache"] is False
    assert len(extract_cmds) == 2
    assert (drive_cache / OV.DEFAULT_CLEAN_TAR_NAME).is_file()
    assert (drive_cache / OV.DEFAULT_TOKEN_TAR_NAME).is_file()
    assert meta1["extra_excluded_ids"] == ["twi_968"]

    # Second run into fresh directories -> instant token cache hit, zero extract invocations!
    extract_cmds.clear()
    meta2 = OV.prepare_omnivoice_data(
        clean_dir=tmp_path / "clean2",
        tokens_dir=tmp_path / "tokens2",
        omnivoice_python=sys.executable,
        drive_cache_dir=drive_cache,
        extra_excluded_ids={"twi_968"},
        val_per_speaker=2,
        max_chunk_sec=8.0,
        no_leakage_check=True,
        train_min_shards=4,
        dev_min_shards=2,
        num_gpus=1,
        num_workers=4,
        run_extract_fn=fake_extract,
    )
    assert meta2["restored_from_cache"] is True
    assert extract_cmds == []
    assert str((tmp_path / "tokens2").resolve()) in meta2["data_config"]


# ---------------------------------------------------------------------------
# 4. Base model staging (`stage-base`)
# ---------------------------------------------------------------------------
def test_stage_base_model_filtered_download_and_skip(tmp_path: Path):
    calls: list[dict] = []

    def fake_snapshot_download(repo_id: str, **kw) -> str:
        calls.append({"repo_id": repo_id, **kw})
        out = Path(kw["local_dir"])
        _make_base_checkpoint(out, subfolder="checkpoint-45000")
        return str(out)

    out_dir = tmp_path / "staged"
    info1 = OV.stage_base_model(out_dir, snapshot_download_fn=fake_snapshot_download)
    assert info1["skipped"] is False
    assert info1["checkpoint_dir"] == str((out_dir / "checkpoint-45000").resolve())
    assert len(calls) == 1
    assert calls[0]["repo_id"] == "ghananlpcommunity/omnivoice-ghana"
    assert calls[0]["allow_patterns"] == ["checkpoint-45000/*"]
    assert set(calls[0]["ignore_patterns"]) == {
        "*optimizer*", "*random_states*", "*scheduler*", "*train_config*"
    }

    # Second call skips download because required files exist
    info2 = OV.stage_base_model(out_dir, snapshot_download_fn=fake_snapshot_download)
    assert info2["skipped"] is True
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# 5. LoRA & Full SFT pruning, CheckpointHarvester, Resume & OmniDriveBackup
# ---------------------------------------------------------------------------
def test_prune_lora_and_full_sft_checkpoints(tmp_path: Path):
    out_lora = tmp_path / "raw_lora"
    src_lora = _make_raw_lora_checkpoint(out_lora, 250)
    dst_lora = tmp_path / "snaps_lora" / "step_0000250"
    info_lora = OV.prune_lora_checkpoint(src_lora, dst_lora)

    kept_lora = {p.name for p in dst_lora.iterdir()}
    assert kept_lora == set(OV.LORA_PRUNED_FILES)
    assert "model.safetensors" not in kept_lora
    assert "optimizer.bin" not in kept_lora
    assert "scheduler.bin" not in kept_lora
    assert "random_states_0.pkl" not in kept_lora
    assert info_lora["total_bytes"] > 0

    out_full = tmp_path / "raw_full"
    src_full = _make_raw_full_sft_checkpoint(out_full, 200)
    dst_full = tmp_path / "snaps_full" / "step_0000200"
    info_full = OV.prune_full_sft_checkpoint(src_full, dst_full)

    kept_full = {p.name for p in dst_full.iterdir()}
    assert {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "train_config.json"} <= kept_full
    assert "optimizer.bin" not in kept_full
    assert "scheduler.bin" not in kept_full
    assert "random_states_0.pkl" not in kept_full
    assert info_full["total_bytes"] > 0


def test_background_harvester_captures_before_rotation(tmp_path: Path):
    out_dir = tmp_path / "train_out"
    snaps_dir = tmp_path / "snapshots"
    out_dir.mkdir()

    harvester = OV.CheckpointHarvester(out_dir, snaps_dir, mode="lora", poll_seconds=0.05)
    harvester.start()
    try:
        # Incomplete checkpoint (no train_config.json yet) should NOT be harvested prematurely
        ckpt_250 = _make_raw_lora_checkpoint(out_dir, 250, include_train_config=False)
        time.sleep(0.15)
        assert not (snaps_dir / "step_0000250").exists()

        # Finalize checkpoint-250 (train_config.json written last by OmniTrainer)
        (ckpt_250 / "train_config.json").write_text(json.dumps({"steps": 1500}), encoding="utf-8")
        deadline = time.monotonic() + 3.0
        while not (snaps_dir / "step_0000250").is_dir() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert (snaps_dir / "step_0000250" / "adapter_model.safetensors").is_file()
        assert not (snaps_dir / "step_0000250" / "model.safetensors").exists()

        # Simulate upstream keep_last_n rotation deleting checkpoint-250 while creating checkpoint-500
        for p in list(ckpt_250.iterdir()):
            p.unlink()
        ckpt_250.rmdir()
        _make_raw_lora_checkpoint(out_dir, 500, include_train_config=True)
        deadline = time.monotonic() + 3.0
        while not (snaps_dir / "step_0000500").is_dir() and time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        steps = harvester.stop(final_harvest=True)

    assert steps == [250, 500]
    assert (snaps_dir / "step_0000250" / "adapter_config.json").is_file()
    assert (snaps_dir / "step_0000500" / "adapter_config.json").is_file()


def test_resume_detection_and_drive_backup_restore(tmp_path: Path):
    out_dir = tmp_path / "out"
    snaps_dir = tmp_path / "snaps"
    drive_dir = tmp_path / "drive"
    out_dir.mkdir()

    # Invalid checkpoint (no optimizer.bin) is ignored
    bad_ckpt = out_dir / "checkpoint-999"
    bad_ckpt.mkdir()
    (bad_ckpt / "model.safetensors").write_bytes(b"weights-only")

    c250 = _make_raw_lora_checkpoint(out_dir, 250)
    c500 = _make_raw_lora_checkpoint(out_dir, 500)
    (out_dir / "train.log").write_text("Step 500 | train/loss: 0.42\n", encoding="utf-8")
    OV.prune_lora_checkpoint(c250, snaps_dir / "step_0000250")
    OV.prune_lora_checkpoint(c500, snaps_dir / "step_0000500")

    # Without --resume, refuses to clobber
    with pytest.raises(RuntimeError, match="already contains resumable checkpoint"):
        OV.resolve_resume_state(out_dir, target_steps=1500, resume=False)

    # With --resume and step < target_steps -> resumes from checkpoint-500 (not invalid 999)
    rs = OV.resolve_resume_state(out_dir, target_steps=1500, resume=True)
    assert rs["action"] == "resume"
    assert rs["resumed_step"] == 500
    assert rs["checkpoint_path"] == str(c500.resolve())

    # When step >= target_steps -> already_completed
    rs_done = OV.resolve_resume_state(out_dir, target_steps=500, resume=True)
    assert rs_done["action"] == "already_completed"
    assert rs_done["resumed_step"] == 500

    # Periodic Drive backup syncs rotating tar + logs + pruned LoRA snapshots
    now = [0.0]
    db = OV.OmniDriveBackup(
        output_dir=out_dir,
        drive_out_dir=drive_dir,
        snapshots_dir=snaps_dir,
        every_minutes=30.0,
        sync_snapshots=True,
        clock=lambda: now[0],
    )
    assert db.maybe() is False
    now[0] = 1805.0
    assert db.maybe(block=True) is True
    assert (drive_dir / "backups" / "ckpt_backup_a.tar").is_file()
    assert (drive_dir / "logs" / "train.log").is_file()
    assert (drive_dir / "snapshots" / "step_0000500" / "adapter_model.safetensors").is_file()

    # Fresh VM restore from Drive backup tar
    fresh_out = tmp_path / "fresh_vm_out"
    rs_restored = OV.resolve_resume_state(fresh_out, target_steps=1500, resume=True, drive_out_dir=drive_dir)
    assert rs_restored["action"] == "resume"
    assert rs_restored["resumed_step"] == 500
    assert (fresh_out / "checkpoint-500" / "optimizer.bin").is_file()


# ---------------------------------------------------------------------------
# 6. Log parsing, CU projection, CULedger, & hard CU_CAP watchdog (SIGTERM)
# ---------------------------------------------------------------------------
def test_log_parsing_and_probe_projection_update(tmp_path: Path):
    ev1 = OV.parse_omnivoice_log_line(
        "Step 10 | train/loss: 1.8500 | train/learning_rate: 2.00e-05 | train/grad_norm: 0.9500 | train/epoch: 0 | train/steps_per_sec: 1.0000"
    )
    ev2 = OV.parse_omnivoice_log_line(
        "Step 20 | train/loss: 1.4200 | train/learning_rate: 4.00e-05 | train/grad_norm: 0.7200 | train/epoch: 0 | train/steps_per_sec: 2.0000"
    )
    ev3 = OV.parse_omnivoice_log_line(
        "Step 30 | train/loss: 1.2100 | train/learning_rate: 5.00e-05 | train/grad_norm: 0.6100 | train/epoch: 0 | train/steps_per_sec: 2.0000"
    )
    ev_eval = OV.parse_omnivoice_log_line("06/27/2026 12:00:00 - INFO - Eval Loss: 1.1523")
    ev_save = OV.parse_omnivoice_log_line("Saved checkpoint to /tmp/out/checkpoint-250")
    assert ev1 is not None and ev1["step"] == 10 and ev1["metrics"]["train/steps_per_sec"] == 1.0
    assert ev_eval == {"kind": "eval", "eval_loss": 1.1523}
    assert ev_save == {"kind": "save", "path": "/tmp/out/checkpoint-250", "step": 250}

    # Warmup interval (ev1: 1.0 sps) is dropped -> steady rate = 2.0 sps = 0.5 sec/step
    proj_lora = OV.compute_probe_projection(
        [ev1, ev2, ev3, ev_eval],
        mode="lora",
        probe_steps=50,
        target_steps=1500,
        elapsed_seconds=30.0,
        cu_per_hour=9.6,
        cu_cap=22.0,
        cu_spent_before=2.0,
        cu_reserve=4.0,
    )
    assert proj_lora["steady_sec_per_step"] == 0.5
    assert proj_lora["steady_steps_per_sec"] == 2.0
    assert proj_lora["projected_wall_seconds"] == 750.0  # 1500 * 0.5
    assert proj_lora["projected_cu"] == 2.0              # (750/3600) * 9.6 = 2.0 CU
    assert proj_lora["fits_cu_cap"] is True
    assert proj_lora["fits_cu_cap_with_reserve"] is True
    assert proj_lora["last_eval_loss"] == 1.1523

    proj_full = OV.compute_probe_projection(
        [ev1, ev2],
        mode="full_sft",
        probe_steps=50,
        target_steps=1000,
        elapsed_seconds=45.0,
        cu_per_hour=9.6,
        cu_cap=22.0,
        cu_spent_before=2.1,
        cu_reserve=4.0,
    )
    assert proj_full["target_steps"] == 1000
    assert proj_full["projected_wall_seconds"] == 500.0

    # Writes and merges both modes cleanly into probe_projection.json
    proj_path = tmp_path / "probe_projection.json"
    OV.update_probe_projection_file(proj_path, proj_lora)
    doc = OV.update_probe_projection_file(proj_path, proj_full)
    assert set(doc["modes"].keys()) == {"lora", "full_sft"}
    assert doc["latest_mode"] == "full_sft"
    assert doc["combined_projected_cu"] == round(proj_lora["projected_cu"] + proj_full["projected_cu"], 3)
    assert doc["combined_fits_cu_cap_with_reserve"] is True


def test_cu_ledger_and_hard_cap_watchdog_sends_sigterm_and_snapshots(tmp_path: Path):
    out_dir = tmp_path / "train_out"
    snaps_dir = tmp_path / "snapshots"
    drive_dir = tmp_path / "drive_out"
    ledger_path = drive_dir / "cu_ledger.json"
    out_dir.mkdir()
    drive_dir.mkdir()

    # Pre-seed ledger with 19.5 CU spent in prior session; cap is 20.0 CU
    OV.write_json_atomic(
        ledger_path,
        {
            "cu_cap": 20.0,
            "sessions": [
                {"id": "prev-session", "gpu": "A100", "rate": 9.6, "cu": 19.5},
            ],
        },
    )

    # Stub training process writes a completed checkpoint-250, emits Step 25, then waits for SIGTERM
    stub_script = tmp_path / "stub_trainer.py"
    stub_script.write_text(
        f"""
import json, signal, struct, sys, time
from pathlib import Path

def _st(tag: str) -> bytes:
    payload = tag.encode("utf-8")
    hdr = json.dumps({{"w": {{"dtype": "U8", "shape": [len(payload)], "data_offsets": [0, len(payload)]}}}}).encode("utf-8")
    return struct.pack("<Q", len(hdr)) + hdr + payload

out_dir = Path({str(out_dir)!r})
got_sigterm = False
def _on_term(_sig, _frame):
    global got_sigterm
    got_sigterm = True
    print("Received SIGTERM cleanly", flush=True)
    sys.exit(0)

signal.signal(signal.SIGTERM, _on_term)

ck = out_dir / "checkpoint-250"
ck.mkdir(parents=True, exist_ok=True)
(ck / "model.safetensors").write_bytes(_st("HUGE-BASE"))
(ck / "optimizer.bin").write_bytes(b"OPT")
(ck / "scheduler.bin").write_bytes(b"SCHED")
(ck / "random_states_0.pkl").write_bytes(b"RNG")
(ck / "adapter_config.json").write_text('{{"r": 16}}', encoding="utf-8")
(ck / "adapter_model.safetensors").write_bytes(_st("ADAPTER-250"))
(ck / "tokenizer.json").write_text('{{"v": 1}}', encoding="utf-8")
(ck / "tokenizer_config.json").write_text('{{}}', encoding="utf-8")
(ck / "chat_template.jinja").write_text('tpl', encoding="utf-8")
(ck / "train_config.json").write_text('{{"steps": 1500}}', encoding="utf-8")
print("Step 250 | train/loss: 0.7777 | train/steps_per_sec: 1.5000", flush=True)
for _ in range(200):
    time.sleep(0.05)
""",
        encoding="utf-8",
    )

    # Deterministic clock: stays under cap until stub has written checkpoint-250, then crosses 20.0 CU
    ready_marker = out_dir / "checkpoint-250" / "train_config.json"

    def fake_clock() -> float:
        return 250.0 if ready_marker.is_file() else 0.0

    ledger = OV.CULedger(
        ledger_path=ledger_path,
        cu_cap=20.0,
        cu_per_hour=9.6,
        clock=fake_clock,
    )

    summary = OV.supervise_omnivoice_training(
        cmd=[sys.executable, str(stub_script)],
        mode="lora",
        output_dir=out_dir,
        target_steps=1500,
        snapshots_dir=snaps_dir,
        drive_out_dir=drive_dir,
        backup_interval_minutes=30.0,
        harvest_poll_seconds=0.05,
        cu_ledger=ledger,
        cu_reserve=0.0,
        sigterm_grace_secs=10.0,
        clock=fake_clock,
    )

    assert summary["status"] == "stopped_cu_cap"
    assert summary["cu_cap_hit"] is True
    assert summary["sent_sigterm"] is True
    assert summary["harvested_steps"] == [250]
    assert (snaps_dir / "step_0000250" / "adapter_model.safetensors").is_file()
    assert not (snaps_dir / "step_0000250" / "optimizer.bin").exists()
    assert (drive_dir / "snapshots" / "step_0000250" / "adapter_model.safetensors").is_file()
    assert (drive_dir / "backups" / "ckpt_backup_a.tar").is_file()
    assert (out_dir / "train_summary.json").is_file()

    # Ledger updated atomically with cumulative CU >= 20.0
    saved_ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    assert len(saved_ledger["sessions"]) == 2
    total_saved = sum(float(s["cu"]) for s in saved_ledger["sessions"])
    assert total_saved >= 20.0

    # Attached session_id updates in place without double-counting
    attached = OV.CULedger(
        ledger_path=ledger_path,
        cu_cap=22.0,
        cu_per_hour=9.6,
        session_id="prev-session",
        clock=lambda: 0.0,
    )
    assert len(attached.data["sessions"]) == 2
    assert math.isclose(attached.total_cu(), total_saved, rel_tol=1e-3)


# ---------------------------------------------------------------------------
# 7. Python 3.13 sitecustomize.py patcher
# ---------------------------------------------------------------------------
def test_install_py313_patch_idempotent_and_patches_torchaudio_load(tmp_path: Path):
    sp = tmp_path / "site-packages"
    sp.mkdir()
    sc = sp / "sitecustomize.py"
    sc.write_text("# existing user sitecustomize\nEXISTING_VAR = 123\n", encoding="utf-8")

    r1 = OV.install_py313_patch(site_packages_dir=sp)
    assert r1["status"] == "installed"
    content1 = sc.read_text(encoding="utf-8")
    assert "EXISTING_VAR = 123" in content1
    assert OV.PY313_PATCH_MARKER_START in content1
    assert OV.PY313_PATCH_MARKER_END in content1
    pth_file = Path(r1["pth_path"])
    mod_file = Path(r1["module_path"])
    assert pth_file.is_file() and OV.PY313_PATCH_MODULE_NAME in pth_file.read_text(encoding="utf-8")
    assert mod_file.is_file() and OV.PY313_PATCH_MARKER_START in mod_file.read_text(encoding="utf-8")

    # Second call is 100% idempotent
    r2 = OV.install_py313_patch(site_packages_dir=sp)
    assert r2["status"] == "already_installed"
    assert sc.read_text(encoding="utf-8") == content1

    # Verify sitecustomize actually patches torchaudio.load -> soundfile.read
    wav_path = tmp_path / "tone.wav"
    sr = 24000
    sig = (0.25 * np.sin(2.0 * np.pi * 440.0 * np.arange(sr, dtype=np.float32) / sr)).astype(np.float32)
    sf.write(wav_path, sig, sr, subtype="PCM_16")

    fake_torch = types.ModuleType("torch")
    fake_torch.from_numpy = lambda arr: arr  # return numpy array directly for CPU-only test
    fake_ta = types.ModuleType("torchaudio")

    def _broken_torchcodec(*_a, **_kw):
        raise RuntimeError("torchcodec broken on py3.13")

    fake_ta.load = _broken_torchcodec

    orig_torch = sys.modules.get("torch")
    orig_ta = sys.modules.get("torchaudio")
    try:
        sys.modules["torch"] = fake_torch
        sys.modules["torchaudio"] = fake_ta
        ns: dict = {}
        exec(compile(content1, str(sc), "exec"), ns)
        assert ns["EXISTING_VAR"] == 123
        assert getattr(fake_ta.load, "_omnivoice_sf_patched", False) is True
        assert getattr(fake_ta.save, "_omnivoice_sf_patched", False) is True
        assert hasattr(fake_ta, "info")

        loaded, out_sr = fake_ta.load(str(wav_path), frame_offset=100, num_frames=500, channels_first=True)
        assert out_sr == sr
        assert loaded.shape == (1, 500)
        assert np.allclose(loaded[0], sig[100:600], atol=1e-3)

        loaded_cf, _ = fake_ta.load(wav_path, frame_offset=0, num_frames=200, channels_first=False)
        assert loaded_cf.shape == (200, 1)

        # Round-trip save + info check
        saved_wav = tmp_path / "saved_rt.wav"
        fake_ta.save(str(saved_wav), loaded, sr, channels_first=True)
        info = fake_ta.info(str(saved_wav))
        assert info.sample_rate == sr and info.num_frames == 500 and info.num_channels == 1
    finally:
        sys.meta_path[:] = [f for f in sys.meta_path if not getattr(f, "_omnivoice_ta_finder", False)]
        if orig_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = orig_torch
        if orig_ta is None:
            sys.modules.pop("torchaudio", None)
        else:
            sys.modules["torchaudio"] = orig_ta


def test_py313_patch_lazy_meta_path_hook_when_torchaudio_added_after_pth(tmp_path: Path):
    """Simulates Colab/Ubuntu `--system-site-packages` `.pth` ordering:
    hook executes BEFORE system dist-packages (`torch`, `torchaudio`) is on `sys.path`,
    then `dist-packages` is appended and `import torchaudio` is executed later."""
    sp = tmp_path / "venv_sp"
    sp.mkdir()
    r = OV.install_py313_patch(site_packages_dir=sp)
    mod_path = Path(r["module_path"])

    # Create a fake dist-packages containing a broken torchaudio (not yet on sys.path)
    late_dist = tmp_path / "late_dist_packages"
    late_dist.mkdir()
    (late_dist / "torchaudio.py").write_text(
        "def load(*a, **kw):\n"
        "    raise RuntimeError('torchcodec broken on py3.13')\n"
        "def save(*a, **kw):\n"
        "    raise RuntimeError('torchcodec save broken on py3.13')\n",
        encoding="utf-8",
    )

    fake_torch = types.ModuleType("torch")
    fake_torch.from_numpy = lambda arr: arr

    orig_torch = sys.modules.get("torch")
    orig_ta = sys.modules.pop("torchaudio", None)
    orig_meta_path = list(sys.meta_path)
    orig_sys_path = list(sys.path)
    try:
        sys.modules.pop("torch", None)
        # 1. Execute `.pth` hook BEFORE late_dist or torch are available
        exec(compile(mod_path.read_text(encoding="utf-8"), str(mod_path), "exec"), {})
        assert any(getattr(f, "_omnivoice_ta_finder", False) for f in sys.meta_path)

        # 2. Now append late_dist (mimicking /usr/local/lib/python3.13/dist-packages) and import torchaudio
        sys.modules["torch"] = fake_torch
        sys.path.insert(0, str(late_dist))
        import importlib

        importlib.invalidate_caches()
        ta = importlib.import_module("torchaudio")
        assert getattr(ta.load, "_omnivoice_sf_patched", False) is True
        assert getattr(ta.save, "_omnivoice_sf_patched", False) is True
        assert hasattr(ta, "info")

        wav_path = tmp_path / "lazy_rt.wav"
        sig = np.linspace(-0.2, 0.2, 400, dtype=np.float32)[None, :]
        ta.save(str(wav_path), sig, 24000, channels_first=True)
        out_arr, out_sr = ta.load(str(wav_path), channels_first=True)
        assert out_sr == 24000 and out_arr.shape == (1, 400)
    finally:
        sys.meta_path[:] = orig_meta_path
        sys.path[:] = orig_sys_path
        sys.modules.pop("torchaudio", None)
        if orig_ta is not None:
            sys.modules["torchaudio"] = orig_ta
        if orig_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = orig_torch


# ---------------------------------------------------------------------------
# 8. LoRA merge (CLI + in-memory fallback + verification)
# ---------------------------------------------------------------------------
def test_merge_lora_cli_fallback_and_verification(tmp_path: Path):
    base_dir = _make_base_checkpoint(tmp_path / "base")
    adapter_dir = tmp_path / "adapter"
    OV.prune_lora_checkpoint(_make_raw_lora_checkpoint(tmp_path / "raw", 500), adapter_dir)

    # 1. Primary CLI path succeeds
    cli_calls: list[list[str]] = []

    def fake_cli_ok(cmd: list[str]) -> int:
        cli_calls.append(cmd)
        out = Path(cmd[cmd.index("--output_dir") + 1])
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text('{"model_type": "omnivoice"}', encoding="utf-8")
        (out / "model.safetensors").write_bytes(b"merged-cli-weights")
        (out / "tokenizer.json").write_text('{"v": 1}', encoding="utf-8")
        return 0

    out_cli = tmp_path / "merged_cli"
    res_cli = OV.merge_lora_checkpoint(
        lora_adapter=adapter_dir,
        base_model=base_dir,
        output_dir=out_cli,
        merge_cli_bin="/fake/bin/omnivoice-merge-lora",
        run_cli_fn=fake_cli_ok,
    )
    assert res_cli["method"] == "cli"
    assert res_cli["verified"] is True
    assert cli_calls[0][0] == "/fake/bin/omnivoice-merge-lora"
    assert "--base_model" in cli_calls[0] and "--lora_adapter" in cli_calls[0] and "--output_dir" in cli_calls[0]

    # 2. CLI fails -> automatic fallback merges & copies missing tokenizer files
    fb_calls: list[tuple[str, str, str]] = []

    def fake_fallback(base_s: str, adapter_s: str, out_s: str) -> None:
        fb_calls.append((base_s, adapter_s, out_s))
        out = Path(out_s)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text('{"model_type": "omnivoice"}', encoding="utf-8")
        (out / "model.safetensors").write_bytes(b"merged-fallback-weights")
        # Intentionally omit tokenizer.json to verify _copy_missing_tokenizer_files fills it in

    out_fb = tmp_path / "merged_fb"
    res_fb = OV.merge_lora_checkpoint(
        lora_adapter=adapter_dir,
        base_model=base_dir,
        output_dir=out_fb,
        merge_cli_bin="/fake/bin/omnivoice-merge-lora",
        run_cli_fn=lambda _cmd: 1,
        fallback_merge_fn=fake_fallback,
    )
    assert res_fb["method"] == "fallback"
    assert res_fb["verified"] is True
    assert len(fb_calls) == 1
    assert (out_fb / "tokenizer.json").is_file()
    assert (out_fb / "chat_template.jinja").is_file()

    # 3. Verification fails if model.safetensors missing
    out_bad = tmp_path / "merged_bad"
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        OV.merge_lora_checkpoint(
            lora_adapter=adapter_dir,
            base_model=base_dir,
            output_dir=out_bad,
            prefer_fallback=True,
            fallback_merge_fn=lambda _b, _a, o: (Path(o) / "config.json").write_text("{}", encoding="utf-8"),
        )


# ---------------------------------------------------------------------------
# 9. CLI parser coverage for all 6 subcommands
# ---------------------------------------------------------------------------
def test_cli_parser_all_subcommands():
    parser = OV.build_parser()

    a1 = parser.parse_args(["install-py313-patch", "--venv-python", "/content/venvs/ov/bin/python"])
    assert a1.cmd == "install-py313-patch" and a1.venv_python == "/content/venvs/ov/bin/python"

    a2 = parser.parse_args(["stage-base", "--out-dir", "/content/models/ov"])
    assert a2.cmd == "stage-base"
    assert a2.repo == "ghananlpcommunity/omnivoice-ghana"
    assert a2.subfolder == "checkpoint-45000"

    a3 = parser.parse_args([
        "prepare-data",
        "--clean-dir", "/content/clean",
        "--tokens-dir", "/content/tokens",
        "--omnivoice-python", "/content/venvs/ov/bin/python",
        "--drive-cache-dir", "/drive/cache",
        "--extra-exclude", "twi_968",
    ])
    assert a3.cmd == "prepare-data"
    assert a3.target_sr == 24000
    assert a3.language_id == "twi-asante"
    assert a3.train_min_shards == 16 and a3.dev_min_shards == 4
    assert a3.nj_per_gpu == 1 and a3.loader_workers == 2
    assert a3.token_min_length == 1.5 and a3.token_max_length == 25.0
    assert a3.shuffle is True
    assert OV._parse_extra_exclude_arg(a3.extra_exclude) == ["twi_968"]

    a4 = parser.parse_args([
        "probe",
        "--mode", "lora",
        "--init-from-checkpoint", "/content/models/ov/checkpoint-45000",
        "--data-config", "/content/tokens/data_config.json",
        "--output-dir", "/content/probe_lora",
    ])
    assert a4.cmd == "probe" and a4.mode == "lora" and a4.probe_steps == 50 and a4.cu_cap == 22.0

    a5 = parser.parse_args([
        "train",
        "--mode", "full_sft",
        "--init-from-checkpoint", "/content/models/ov/checkpoint-45000",
        "--data-config", "/content/tokens/data_config.json",
        "--output-dir", "/content/train_full",
        "--snapshots-dir", "/content/snaps_full",
        "--drive-out-dir", "/drive/wave1/full_sft",
        "--resume",
    ])
    assert a5.cmd == "train" and a5.mode == "full_sft" and a5.resume is True
    assert a5.backup_interval_minutes == 30.0 and a5.harvest_poll_seconds == 20.0

    a6 = parser.parse_args([
        "merge-lora",
        "--lora-adapter", "/content/snaps_lora/step_0001000",
        "--base-model", "/content/models/ov/checkpoint-45000",
        "--output-dir", "/content/merged",
    ])
    assert a6.cmd == "merge-lora" and a6.prefer_fallback is False


def test_resolve_venv_site_packages_real_python():
    sp = OV.resolve_venv_site_packages(sys.executable)
    assert sp.is_dir()


def test_pre_launch_cu_cap_skips_training(tmp_path: Path):
    out_dir = tmp_path / "skip_out"
    ledger_path = tmp_path / "cu_ledger.json"
    OV.write_json_atomic(
        ledger_path,
        {"cu_cap": 22.0, "sessions": [{"id": "s1", "cu": 22.1}]},
    )
    ledger = OV.CULedger(ledger_path=ledger_path, cu_cap=22.0, cu_per_hour=9.6, clock=lambda: 0.0)
    summary = OV.supervise_omnivoice_training(
        cmd=[sys.executable, "-c", "raise SystemExit(99)"],
        mode="full_sft",
        output_dir=out_dir,
        target_steps=1000,
        cu_ledger=ledger,
        clock=lambda: 0.0,
    )
    assert summary["status"] == "skipped_cu_cap"
    assert summary["cu_cap_hit"] is True
    assert (out_dir / "train_summary.json").is_file()


def test_cmd_train_already_completed_short_circuits(tmp_path: Path):
    base_dir = _make_base_checkpoint(tmp_path / "base")
    tokens_dir = _make_fake_token_tree(tmp_path / "tokens", train_shards=4, dev_shards=2)
    out_dir = tmp_path / "train_out"
    snaps_dir = tmp_path / "snaps"
    drive_dir = tmp_path / "drive_out"
    _make_raw_lora_checkpoint(out_dir, 1500, include_train_config=True)

    rc = OV.main([
        "train",
        "--mode", "lora",
        "--init-from-checkpoint", str(base_dir),
        "--data-config", str(tokens_dir / "data_config.json"),
        "--output-dir", str(out_dir),
        "--snapshots-dir", str(snaps_dir),
        "--drive-out-dir", str(drive_dir),
        "--resume",
    ])
    assert rc == 0
    summary = json.loads((out_dir / "train_summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "already_completed"
    assert summary["harvested_steps"] == [1500]
    assert (snaps_dir / "step_0001500" / "adapter_model.safetensors").is_file()
    assert (drive_dir / "snapshots" / "step_0001500" / "adapter_model.safetensors").is_file()


def test_harvester_defers_final_step_and_rejects_truncated_safetensors(tmp_path: Path):
    """Prevents upstream OmniTrainer double-save race on final step + validates safetensors integrity."""
    out_dir = tmp_path / "out"
    snaps_dir = tmp_path / "snaps"
    _make_raw_full_sft_checkpoint(out_dir, 800, include_train_config=True)
    c1000 = _make_raw_full_sft_checkpoint(out_dir, 1000, include_train_config=True)

    harv = OV.CheckpointHarvester(out_dir, snaps_dir, mode="full_sft", target_steps=1000)
    # Live poll harvests step 800, skips step 1000 (>= target_steps)
    live = harv.harvest_once(require_train_config=True, final_pass=False)
    assert live == [800]
    assert not (snaps_dir / "step_0001000").exists()

    # Corrupt checkpoint-1000 safetensors (truncated mid-write) -> prune rejects it
    (c1000 / "model.safetensors").write_bytes(b"\xff\x00\x00\x00\x00\x00\x00\x00{broken")
    with pytest.raises(ValueError, match="Safetensors"):
        OV.prune_full_sft_checkpoint(c1000, snaps_dir / "step_0001000")
    assert not (snaps_dir / "step_0001000").exists()

    # Repair checkpoint-1000 (second save completed) -> stop(final_harvest=True) captures it cleanly
    (c1000 / "model.safetensors").write_bytes(_make_minimal_safetensors_bytes("final-clean-1000"))
    final_steps = harv.stop(final_harvest=True)
    assert final_steps == [800, 1000]
    assert (snaps_dir / "step_0001000" / "model.safetensors").is_file()


def test_drive_backup_skips_incomplete_mid_save_checkpoint(tmp_path: Path):
    """Live 30-min backup must skip a half-written checkpoint missing scheduler.bin/train_config.json."""
    out_dir = tmp_path / "out"
    drive_dir = tmp_path / "drive"
    c200 = _make_raw_full_sft_checkpoint(out_dir, 200, include_train_config=True)
    # Simulate checkpoint-400 actively mid-save (optimizer + model exist, scheduler & train_config missing)
    c400 = out_dir / "checkpoint-400"
    c400.mkdir(parents=True)
    (c400 / "optimizer.bin").write_bytes(b"PARTIAL-OPT")
    (c400 / "model.safetensors").write_bytes(_make_minimal_safetensors_bytes("partial-400"))

    assert OV.is_valid_resumable_checkpoint(c400, require_complete=False) is True
    assert OV.is_valid_resumable_checkpoint(c400, require_complete=True) is False
    latest_complete = OV.find_latest_resumable_checkpoint(out_dir, require_complete=True)
    assert latest_complete is not None and latest_complete["step"] == 200

    now = [0.0]
    db = OV.OmniDriveBackup(
        output_dir=out_dir,
        drive_out_dir=drive_dir,
        every_minutes=30.0,
        sync_snapshots=False,
        target_steps=1000,
        clock=lambda: now[0],
    )
    now[0] = 1805.0
    assert db.maybe(block=True) is True
    tar_p = drive_dir / "backups" / "ckpt_backup_a.tar"
    assert OV.is_complete_checkpoint_backup_tar(tar_p) is True
    fresh = tmp_path / "fresh"
    restored = OV.restore_latest_checkpoint_backup(fresh, drive_dir)
    assert restored is not None and restored["step"] == 200
    assert (c200 / "scheduler.bin").is_file()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
