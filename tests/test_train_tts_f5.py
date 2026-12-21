"""Checks for F5-TTS Stage 3 prep, leakage exclusion, Fante filter, warm-start, backups and budget caps.
Run: python -m pytest tests/test_train_tts_f5.py"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import train_tts_f5 as T  # noqa: E402


def test_vocab_growth():
    # NFC merges "e" + combining acute into one symbol; only unseen symbols are added.
    assert T.normalize("  Mè  yí ") == "Mè yí"
    vocab = [" ", "a", "ɛ"]
    assert T.missing_symbols(["aɛƐ", "a ŋ"], vocab) == ["ŋ", "Ɛ"]
    # Greek/reversed/U+2107 look-alikes become the real Twi letters; non-Latin script is rejected.
    assert T.normalize("ℇyɛ, wo ho tε sͻn ‘yoo’") == "Ɛyɛ, wo ho tɛ sɔn 'yoo'"
    assert T.is_latin_text("Ɛyɛ, wo ho te sɛn? 123") and not T.is_latin_text("ɛyɛ इ")


def test_expand_embeddings_keeps_old_rows():
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file, save_file

    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "a.safetensors"), Path(d, "b.safetensors")
        old = torch.randn(5, 4)
        save_file({T.EMBED_KEY: old, "other": torch.ones(2)}, str(src))
        T.expand_embeddings(str(src), dst, 3)
        new = load_file(str(dst))
        assert new[T.EMBED_KEY].shape == (8, 4)
        assert torch.equal(new[T.EMBED_KEY][:5], old)
        assert torch.equal(new["other"], torch.ones(2))


def test_bibletts_restore():
    v = "Ɔfrɛɛ Israel nyinaa, asahene ne asraadɔm ntuanofoɔ, atemmufoɔ, amanyɛ ne mmusua ntuanofoɔ nyinaa."
    bt = "fr Israel nyinaa asahene ne asraad m ntuanofo atemmufo amany ne mmusua ntuanofo nyinaa"
    assert T.bibletts_strip(v) == bt
    verses = {
        ("2CH", 1, 2): v,
        ("EZR", 1, 5): "Na Onyankopɔn kaa Lewifoɔ akoma sɛ, wɔnsane mmɛsiesie Awurade asɔredan no.",
        ("JOH", 3, 16): "Na sɛdeɛ Onyankopɔn dɔɔ ewiase nie",
    }
    assert T.restore_bible_text("2CH_001_Verse_002", bt, verses) == ("exact", v)
    ezr = "Na Onyankop n kaa Lewifo akoma s w nsane mm siesie nd Awurade nd as redan no"
    assert T.restore_bible_text("EZR_001_Verse_005", ezr, verses)[0] == "markup"
    assert T.restore_bible_text("EZR_001_Verse_005", ezr.replace("kaa", "ka"), verses) == ("mismatch", None)
    assert T.restore_bible_text("EZR_001_Verse_005", ezr + " f fr 1 5 ft", verses) == ("mismatch", None)
    assert T.restore_bible_text("JHN_003_Verse_016", "Na s de Onyankop n d ewiase nie", verses)[0] == "exact"
    assert T.restore_bible_text("GEN_001_Verse_001", "x", verses) == ("no_verse", None)
    assert T.restore_bible_text("readme", "x", verses) == ("bad_name", None)
    verses[("EZR", 5, 9)] = "Yɛbisaa ntuanofoɔ no sɛ, “Hwan na ɔmaa mo kwan sɛ monsiesie asɔredan yi?”"
    assert T.restore_bible_text("EZR_005_Verse_009", "Y bisaa ntuanofo no s Hwan na maa mo kwan s monsiesie as redan yi?",
                                verses)[0] == "exact"
    verses[("EZR", 2, 59)] = "wɔfiri Tel-Mela, Tel-Harsa ne Imer"
    assert T.restore_bible_text("EZR_002_Verse_059", "w firi Tel-Mela Tel-Harsa ne Imer", verses)[0] == "exact"
    verses[("PSA", 1, 4)] = "Nanso nnebɔneyɛfoɔ nte saa, wɔte sɛ ntɛtɛ a mframa bɔ guo."
    psa = "Nanso nneb ney fo nte saa te s nt t a frama b guo"
    assert T.restore_bible_text("PSA_001_Verse_004", psa, verses) == ("initial", verses[("PSA", 1, 4)])
    assert T.restore_bible_text("PSA_001_Verse_004", psa.replace("frama", "rama"), verses) == ("mismatch", None)
    assert T.restore_bible_text("PSA_001_Verse_004", psa + " Dawid Dwom", verses) == ("mismatch", None)
    assert T.normalize("nʼani") == "n'ani"


def test_fold_map():
    vocab = [" ", "a", "o", "ɛ"]
    assert T.fold_map(["ã", "õ", "ŋ"], vocab) == {"ã": "a", "õ": "o"}


def test_init_from_checkpoint_preserve_grow_and_errors():
    torch = pytest.importorskip("torch")

    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "model_backup_a.pt"), Path(d, "pretrained_init.pt")
        old_emb = torch.randn(4, 2)
        ema = {T.EMBED_KEY: old_emb, "initted": torch.tensor(True), "step": torch.tensor(62965)}
        torch.save(
            {
                "ema_model_state_dict": ema,
                "model_state_dict": {"x": torch.ones(2)},
                "optimizer_state_dict": {"state": {}},
                "update": 62965,
                "epoch": 7,
            },
            src,
        )

        # 1. Exact vocab match: preserves embedding identically and resets epoch/update/step cleanly.
        meta = T.init_from_checkpoint(src, dst, 3, old_vocab=[" ", "a", "b"], new_vocab=[" ", "a", "b"])
        assert meta == {"old_rows": 4, "new_rows": 4, "grown": 0}
        out = torch.load(dst, weights_only=True)
        assert set(out) == {"ema_model_state_dict"}
        assert torch.equal(out["ema_model_state_dict"][T.EMBED_KEY], old_emb)
        assert int(out["ema_model_state_dict"]["step"]) == 0

        # 2. Growing vocab (3 -> 5 symbols): preserves first 4 rows identically and appends 2 rows.
        meta2 = T.init_from_checkpoint(
            src, dst, 5, old_vocab=[" ", "a", "b"], new_vocab=[" ", "a", "b", "ɛ", "ɔ"]
        )
        assert meta2 == {"old_rows": 4, "new_rows": 6, "grown": 2}
        out2 = torch.load(dst, weights_only=True)
        assert out2["ema_model_state_dict"][T.EMBED_KEY].shape == (6, 2)
        assert torch.equal(out2["ema_model_state_dict"][T.EMBED_KEY][:4], old_emb)

        # 3. Shrinking vocab must fail cleanly.
        with pytest.raises(SystemExit):
            T.init_from_checkpoint(src, dst, 2)

        # 4. Vocab prefix mismatch must fail cleanly.
        with pytest.raises(SystemExit):
            T.init_from_checkpoint(src, dst, 4, old_vocab=[" ", "a", "b"], new_vocab=[" ", "b", "a", "ɛ"])

        # 5. Mispaired old_vocab length must fail cleanly.
        with pytest.raises(SystemExit):
            T.init_from_checkpoint(src, dst, 4, old_vocab=[" ", "a"], new_vocab=[" ", "a", "b", "c"])


def test_backup_replaces_slot_atomically():
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d, "model_last.pt"), Path(d, "model_backup_a.pt")
        src.write_bytes(b"new")
        dst.write_bytes(b"old")
        Path(d, "model_backup_a.pt.tmp").write_bytes(b"partial copy left by a dead VM")
        real_copy = T.shutil.copyfile

        def dies_mid_copy(a, b):
            Path(b).write_bytes(b"ne")
            raise OSError("VM died")

        T.shutil.copyfile = dies_mid_copy
        try:
            T.replace_atomically(src, dst)
        except OSError:
            pass
        finally:
            T.shutil.copyfile = real_copy
        assert dst.read_bytes() == b"old"
        T.replace_atomically(src, dst)
        assert dst.read_bytes() == b"new" and not Path(d, "model_backup_a.pt.tmp").exists()


def test_waxal_aka_asr_source_uses_v1_train_shards_only():
    src = T.HF_SOURCES["waxal_aka_asr"]
    assert src["repo"] == "google/WaxalNLP"
    assert src["kind"] == "parquet"
    assert src["license"] == "CC-BY-4.0"
    assert src["text"] == "transcription"
    assert src["files"] == tuple(f"data/ASR/aka/aka-train-{i:05d}.parquet" for i in range(6))
    for f in src["files"]:
        assert "ASR_v2" not in f and "ASR_v3" not in f
        assert "validation" not in f and "test" not in f

    # Guardrail refuses v3 / validation / test paths.
    T._assert_waxal_v1_train_files(src["files"])
    for bad in (
        ["data/ASR_v3/aka/aka-train-00000.parquet"],
        ["data/ASR/aka/aka-validation-00000.parquet"],
        ["data/ASR/aka/aka-test-00000.parquet"],
    ):
        with pytest.raises(ValueError):
            T._assert_waxal_v1_train_files(bad)


def test_decode_and_resample_44k_stereo_to_24k_mono():
    import soundfile as sf

    sr_in = 44100
    dur_in = 1.5
    t = np.arange(int(sr_in * dur_in), dtype=np.float32) / sr_in
    ch0 = 0.25 * np.sin(2 * np.pi * 440.0 * t)
    ch1 = 0.25 * np.sin(2 * np.pi * 440.0 * t)
    stereo = np.stack([ch0, ch1], axis=1)
    buf = io.BytesIO()
    sf.write(buf, stereo, sr_in, format="FLAC")
    raw = buf.getvalue()

    wav, dur = T.decode_and_resample_audio({"bytes": raw, "path": "clip.flac"}, target_sr=24000)
    assert wav.ndim == 1 and wav.dtype == np.float32
    assert abs(dur - dur_in) < 0.01
    assert abs(len(wav) - int(round(dur_in * 24000))) <= 5

    with pytest.raises(Exception):
        T.decode_and_resample_audio({"bytes": b"not-audio"})


def test_zero_leakage_exclusion_blocklist():
    idx = T.ExclusionIndex(min_sentence_chars=25)
    idx.add_source(
        "waxal_aka_test",
        [
            "Nnipa nnan bi gyinagyina baabi. Mmienu hyɛ kyɛ. Adeɛ no sɛ sika kɔkɔɔ wɔ ne ti so.",
            "Short clip.",
        ],
    )
    idx.add_source("eval_sentences_30", ["Mmayewa a wɔnam ha yi afa wɔn ho abibirem afefadeɛ."])

    # Exact full-text match (ignoring case, punctuation, look-alikes)
    h1 = idx.check("short clip")
    assert h1 == {"match_type": "full", "sources": ["waxal_aka_test"]}

    # Embedded >=25-char constituent sentence with look-alikes (ε, ͻ)
    h2 = idx.check("Ɛnnɛ deɛ yɛwɔ ha. Adeε no sε sika kͻkͻͻ wͻ ne ti so! Me kɔ fie.")
    assert h2 == {"match_type": "sentence", "sources": ["waxal_aka_test"]}

    # Match against eval_sentences_30
    h3 = idx.check("Mmayewa a wɔnam ha yi afa wɔn ho abibirem afefadeɛ. Ebi abɔ wɔn ti.")
    assert h3 == {"match_type": "sentence", "sources": ["eval_sentences_30"]}

    # Short sentence (<25 chars: "Mmienu hyɛ kyɛ" is 14 chars) inside a different full text does NOT trigger false drop
    assert idx.check("Abofra bi nam kwan so. Mmienu hyɛ kyɛ. Ɔrekɔ sukuu nnɛ.") is None

    # Completely disjoint Asante Twi sentence passes cleanly
    assert idx.check("Akwadaa no kɔɔ sukuu ntɛm anɔpa yi.") is None


def test_fante_filter_markers_and_asante_twi_precision():
    # High-precision Fante markers must be caught (including look-alike letters).
    fante_samples = [
        "Ɔkaa dɛ ɔbɛba ɔkyena.",
        "Buroni kor na Bibinikor na wɔgyina hɔn enim.",
        "Nnyimpa bebree wɔ mpoano hɔ.",
        "Kaal si nyimpa no mfimfin.",
        "Dan no yɛ dan a wɔdze ndua ayɛ.",
        "Ɔdze ne nsa akata n'ano.",
        "Yɛdze sika no kɔmaa no.",
        "Mbɔfra no reserew wɔ dan mu.",
        "Mbofra bi gyinagyina kaal no n'ekyir.",
        "Obi tsena agua do wɔ hɔ.",
        "Wɔgyina hͻn enim dε wɔnkasa.",  # look-alikes ͻ / ε
    ]
    for s in fante_samples:
        assert T.is_fante_text(s), f"expected Fante filter to drop: {s!r}"

    # Genuine Asante Twi sentences must NEVER be falsely dropped (including Twi "yɛ dɛ" = sweet).
    asante_samples = [
        "Maakye, wo ho te sɛn? Me ho yɛ paa.",
        "Nnipa bebree gyinagyina hɔ, wɔn nyinaa hyɛ ntadeɛ fitaa.",
        "Wɔde nsuo regu mmɔfra no so, ɛna nkwadaa no ani agye.",
        "Aduane yi yɛ dɛ paa, meda wo ase.",
        "Ɛyɛ dɛ sɛ yɛahyia ɛnnɛ wɔ Kumasi.",
        "Nnuaba mu nsuo no nyɛ dɛ nanso ɛboa nipadua no.",
        "Ɔde ne nsa ahyɛ ne bɔtɔ mu wɔ akyire hɔ.",
        "Mmarima mmienu ne mmaa baasa te akonnwa so wɔ dan mu.",
        "Mmeranteɛ no hyɛ shirts ne coats fitaa.",  # English loanwords with 'ts' must not match
    ]
    for s in asante_samples:
        assert not T.is_fante_text(s), f"false positive Fante drop on Asante Twi: {s!r} ({T.fante_markers_in(s)})"

    # Verify zero false positives across the full 1,012-sentence FLORES Asante Twi benchmark!
    flores = REPO_ROOT / "results/mt_benchmark_2026-12-13/per_sentence_3.3B/nllb-200-3.3B__en2tw__twi_Latn__flores_aka.csv"
    if flores.exists():
        import csv

        with open(flores, encoding="utf-8", newline="") as f:
            refs = [r["reference"] for r in csv.DictReader(f) if r.get("reference")]
        fp = [(s, T.fante_markers_in(s)) for s in refs if T.is_fante_text(s)]
        assert fp == [], f"Unexpected Fante false positives on FLORES Asante Twi: {fp[:5]}"

    # Default toggle: enabled for waxal_aka_asr, disabled for other sources unless explicitly overridden.
    assert T.should_drop_fante("waxal_aka_asr", None) is True
    assert T.should_drop_fante("waxal_twi", None) is False
    assert T.should_drop_fante("waxal_fante", None) is False
    assert T.should_drop_fante("waxal_aka_asr", False) is False
    assert T.should_drop_fante("waxal_twi", True) is True


def test_waxal_aka_asr_rows_end_to_end_filtering_and_resampling():
    import pyarrow as pa
    import pyarrow.parquet as pq
    import soundfile as sf

    def make_flac_bytes(dur_s: float, sr: int = 44100) -> bytes:
        t = np.arange(int(sr * dur_s), dtype=np.float32) / sr
        sig = np.stack([0.2 * np.sin(2 * np.pi * 220 * t)] * 2, axis=1)
        buf = io.BytesIO()
        sf.write(buf, sig, sr, format="FLAC")
        return buf.getvalue()

    good_audio = make_flac_bytes(1.6, sr=44100)
    short_audio = make_flac_bytes(0.4, sr=44100)

    eval30 = json.loads(T.DEFAULT_EVAL_30_PATH.read_text(encoding="utf-8"))
    eval30_sent = eval30[0]["text"]

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_pq = tmp / "heldout_test.parquet"
        pq.write_table(
            pa.table({
                "id": ["t0"],
                "transcription": ["Aborɔfo mmeɛnsa gyina aborosan soro wɔ Kumasi."],
            }),
            test_pq,
        )

        train_pq = tmp / "aka-train-00000.parquet"
        rows = [
            ("r0", "Maakye, wo ho te sɛn? Aduane yi yɛ dɛ paa.", {"bytes": good_audio, "path": "r0.flac"}, "spk1"),
            ("r1", "Aborɔfo mmeɛnsa gyina aborosan soro wɔ Kumasi.", {"bytes": good_audio, "path": "r1.flac"}, "spk2"),
            ("r2", f"Ɛnnɛ anɔpa yi. {eval30_sent}", {"bytes": good_audio, "path": "r2.flac"}, "spk3"),
            ("r3", "Nnyimpa bebree gyina hɔn enim dɛ wɔnkasa.", {"bytes": good_audio, "path": "r3.flac"}, "spk4"),
            ("r4", "Mmeranteɛ no redi agorɔ wɔ abɔnten hɔ.", {"bytes": b"corrupt", "path": "r4.flac"}, "spk5"),
            ("r5", "Mmaa baanu te pono ho wɔ fie.", {"bytes": short_audio, "path": "r5.flac"}, "spk6"),
            ("r6", "Mmarima baasa rekyerɛ mmɔfra no adeɛ wɔ sukuu mu.", {"bytes": good_audio, "path": "r6.flac"}, "spk7"),
        ]
        pq.write_table(
            pa.table({
                "id": [r[0] for r in rows],
                "transcription": [r[1] for r in rows],
                "audio": [r[2] for r in rows],
                "speaker_id": [r[3] for r in rows],
            }),
            train_pq,
        )

        excl = T.build_stage3_exclusions(
            waxal_test_file=test_pq,
            eval_30_path=T.DEFAULT_EVAL_30_PATH,
            eval_220_path=T.DEFAULT_EVAL_220_PATH,
        )
        stats = T._new_source_stats()
        args = SimpleNamespace(waxal_aka_train_files=[str(train_pq)], min_sec=1.0, max_sec=30.0)
        kept = list(T.waxal_aka_asr_rows(tmp / "wavs", args, stats=stats, excl=excl, drop_fante=True))

        assert len(kept) == 2
        assert [text for _, text, _ in kept] == [
            "Maakye, wo ho te sɛn? Aduane yi yɛ dɛ paa.",
            "Mmarima baasa rekyerɛ mmɔfra no adeɛ wɔ sukuu mu.",
        ]
        assert stats["rows_seen"] == 7
        assert stats["dropped_leakage"] == 2
        assert stats["leakage_by_source"]["waxal_aka_test"] == 1
        assert stats["leakage_by_source"]["eval_sentences_30"] == 1
        assert stats["dropped_fante"] == 1
        assert stats["dropped_undecodable"] == 1
        assert stats["dropped_duration"] == 1
        assert stats["kept"] == 2

        # Verify written FLAC is 24 kHz mono
        out_wav, out_sr = sf.read(kept[0][0], always_2d=False)
        assert out_sr == 24000 and out_wav.ndim == 1


def _write_dummy_ckpt(path: Path, payload: bytes = b"ok"):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("archive/data.pkl", payload)


def test_train_start_mode_init_vs_resume_and_slot_rotation():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        ckpt_dir = root / "out"
        backup_dir = root / "drive_backup"
        init_ckpt = root / "v2" / "model_backup_a.pt"
        _write_dummy_ckpt(init_ckpt, b"v2")

        # 1. Fresh --init-ckpt without --resume ignores existing backups in backup_dir.
        _write_dummy_ckpt(backup_dir / "model_backup_a.pt", b"old_r1")
        assert T.resolve_train_start_mode(ckpt_dir, backup_dir, init_ckpt, resume=False) == "init_ckpt"
        assert not (ckpt_dir / "model_last.pt").exists()

        # 2. --resume restores newest complete Drive backup into ckpt_dir/model_last.pt.
        time.sleep(0.02)
        _write_dummy_ckpt(backup_dir / "model_backup_b.pt", b"newer_r1")
        assert T.resolve_train_start_mode(ckpt_dir, backup_dir, init_ckpt, resume=True) == "resume"
        assert (ckpt_dir / "model_last.pt").exists()
        with zipfile.ZipFile(ckpt_dir / "model_last.pt") as z:
            assert z.read("archive/data.pkl") == b"newer_r1"

        # 3. Without --resume, existing local model_*.pt refuses to silently clobber/resume.
        with pytest.raises(SystemExit):
            T.resolve_train_start_mode(ckpt_dir, backup_dir, init_ckpt, resume=False)

        # 4. --resume + --init-ckpt on an empty run falls back cleanly to --init-ckpt (Colab auto-resume).
        empty_out, empty_bk = root / "out2", root / "bk2"
        assert T.resolve_train_start_mode(empty_out, empty_bk, init_ckpt, resume=True) == "init_ckpt"

        # 5. --resume alone with no checkpoint anywhere raises SystemExit.
        with pytest.raises(SystemExit):
            T.resolve_train_start_mode(empty_out, empty_bk, None, resume=True)

        # 6. DriveBackup picks the OLDER slot first (model_backup_a.pt is older than model_backup_b.pt -> slot 0).
        db = T.DriveBackup(ckpt_dir, backup_dir, every_min=30.0)
        assert db.slot == 0


def test_budget_monitor_probe_cu_cap_and_max_minutes():
    # Fake clock: each step advances by 0.25 s (4.0 upd/s).
    now = [1000.0]

    def clock():
        return now[0]

    # 1. Probe stops at 50 updates and computes accurate CU/epoch projection.
    mon = T.BudgetMonitor(
        cu_cap=40.0,
        cu_per_hour=9.6,
        cu_spent_before=1.0,
        cu_reserve=2.0,
        probe_updates=50,
        updates_per_epoch=2880,  # 2880 * 0.25 s = 720 s = 0.2 h/epoch -> 1.92 CU/epoch
        planned_epochs=10,
        clock=clock,
    )
    with pytest.raises(T._StopTraining) as exc:
        for _ in range(60):
            now[0] += 0.25
            mon.on_update()
    assert "probe_complete" in exc.value.reason
    assert mon.updates_this_run == 50
    proj = mon.projection(stop_reason=exc.value.reason, gpu_name="A100")
    assert abs(proj["steady_sec_per_update"] - 0.25) < 1e-6
    assert abs(proj["steady_updates_per_sec"] - 4.0) < 1e-6
    assert abs(proj["projected_hours_per_epoch"] - 0.2) < 1e-4
    assert abs(proj["projected_cu_per_epoch"] - 1.92) < 1e-3
    assert abs(proj["projected_cu_for_planned_epochs"] - 19.2) < 1e-2

    # 2. CU cap stops cleanly before exceeding 40 CU (accounting for cu_spent_before + cu_reserve).
    now[0] = 0.0
    mon_cu = T.BudgetMonitor(
        cu_cap=40.0,
        cu_per_hour=9.6,
        cu_spent_before=36.0,
        cu_reserve=1.6,  # remaining = 2.4 CU = 0.25 h = 900 s
        clock=clock,
    )
    with pytest.raises(T._StopTraining) as exc2:
        for _ in range(100):
            now[0] += 60.0  # 1 min per update
            mon_cu.on_update()
    assert "cu_cap" in exc2.value.reason
    assert mon_cu.updates_this_run == 15  # 15 min = 0.25 h -> 2.4 CU -> 36 + 2.4 + 1.6 == 40.0
    assert mon_cu.cu_total() <= 40.0

    # 3. --max-minutes wall-clock stop.
    now[0] = 0.0
    mon_t = T.BudgetMonitor(cu_cap=0.0, max_minutes=5.0, clock=clock)
    with pytest.raises(T._StopTraining) as exc3:
        for _ in range(20):
            now[0] += 60.0
            mon_t.on_update()
    assert "max_minutes" in exc3.value.reason
    assert mon_t.updates_this_run == 5


def test_cli_defaults():
    p = T.build_parser()
    ta = p.parse_args(["train"])
    assert ta.cu_cap == 40.0
    assert ta.cu_per_hour == 9.6
    assert ta.max_minutes == 0.0
    assert ta.probe_updates == 0
    assert ta.init_ckpt is None
    assert ta.resume is False

    ta2 = p.parse_args(["train", "--init-ckpt", "v2.pt", "--probe-updates", "50", "--max-minutes", "120"])
    assert ta2.init_ckpt == "v2.pt" and ta2.probe_updates == 50 and ta2.max_minutes == 120.0

    pa = p.parse_args(["prepare", "--source", "waxal_aka_asr"])
    assert pa.drop_fante is None  # auto -> True for waxal_aka_asr
    pa_no = p.parse_args(["prepare", "--source", "waxal_aka_asr", "--no-drop-fante"])
    assert pa_no.drop_fante is False
    pa_yes = p.parse_args(["prepare", "--source", "waxal_twi", "--drop-fante"])
    assert pa_yes.drop_fante is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
