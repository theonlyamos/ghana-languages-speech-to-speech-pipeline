"""English<->Twi parallel data for fine-tuning NLLB-200 (Stage 2, MT).

Builds one deduplicated training mix from the candidate corpora in
results/mt_prep_2026-12-19/README.md, removes every pair that overlaps the four
benchmark test sets of results/mt_benchmark_2026-12-13 (crowd674, akuapem150,
flores_aka, flores_twi), and proves the result has zero overlap.

    python scripts/mt_data.py build  --cache DL_DIR --out DATA_DIR [--pristine-cap 60000]
    python scripts/mt_data.py verify --cache DL_DIR --out DATA_DIR

`build` writes DATA_DIR/train.tsv, val.tsv and manifest.json (per-source counts,
licence, Twi variety, share of Twi lines with the open vowels ɛ/ɔ, sha256 of
the files). `verify` reloads the test sets independently of `build` and fails
if any exact or contained overlap is left. The test sets load exactly as
mt_baseline_colab.ipynb loads them (same pinned commit, same FLORES tarball).

Needs only the standard library plus pandas and pyarrow (parquet sources).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import re
import sys
import tarfile
import unicodedata
import urllib.request
import zipfile
from pathlib import Path

# ---------------------------------------------------------------- test sets
GLE_RAW = ("https://raw.githubusercontent.com/rootabytes/ghanaian-language-eval/"
           "8304cbc1b0095be35741cd0f23b664a5d3e67630/data/twi/{}.jsonl")
FLORES_TGZ = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
EVAL_SETS = ("crowd674", "akuapem150", "flores_aka", "flores_twi")
FLORES_CODE = {"flores_aka": "aka_Latn", "flores_twi": "twi_Latn"}

# ---------------------------------------------------------------- sources
ZENODO = "https://zenodo.org/api/records/4432117/files/{}/content"
MAFAND = "https://raw.githubusercontent.com/masakhane-io/lafand-mt/main/data/json_files/en-twi/{}.json"
HF_PARQUET = "https://huggingface.co/datasets/{}/resolve/refs%2Fconvert%2Fparquet/{}/train/{:04d}.parquet"
OPUS = "https://object.pouta.csc.fi/OPUS-{}/{}/moses/{}.txt.zip"

# name -> card facts. "use": train / val / excluded. Facts checked 19 Dec 2026.
SOURCES = {
    "azunre_verified": dict(
        url=ZENODO.format("verified_data.csv"), licence="CC BY 4.0", variety="Akuapem",
        note="Zenodo 4432117 v1.0.1 verified_data.csv; MT first, corrected by native speakers. "
             "akuapem150 was drawn from this file, so those rows are removed."),
    "ghananlp_en_tw": dict(
        url="https://huggingface.co/datasets/Ghana-NLP/ENGLISH_TWI_PARALLEL_TEXT", licence="CC BY 4.0 (card body; no licence tag)",
        variety="Asante (card)", note="professional translation of Wikipedia-style English"),
    "ghananlp_tw_en": dict(
        url="https://huggingface.co/datasets/Ghana-NLP/TWI_ENGLISH_PARALLEL_TEXT", licence="CC BY 4.0 (card body; no licence tag)",
        variety="Asante (card)", note="Twi originals with English translations"),
    "mafand": dict(
        url="https://github.com/masakhane-io/lafand-mt (en-twi train+dev)", licence="CC BY-NC 4.0",
        variety="not stated", note="MAFAND-MT news, human translated; test split used as validation"),
    "smol": dict(
        url="https://huggingface.co/datasets/google/smol (smolsent/smoldoc/gatitos en_ak)", licence="CC BY 4.0",
        variety="'Twi' (card: Akan incl. Akuapem, Fante; Asante)", note="professional translations; GATITOS are words/short phrases"),
    "flores_dev": dict(
        url=FLORES_TGZ + " (dev split)", licence="CC BY-SA 4.0", variety="aka_Latn=Asante, twi_Latn=Akuapem",
        note="FLORES-200 dev only; the test sets use devtest, which is a different 1012 sentences"),
    "agric": dict(
        url="https://huggingface.co/datasets/ghananlpcommunity/twi-english-agric", licence="CC BY-NC 4.0",
        variety="spoken Twi, not stated", note="YouTube farming talk transcribed, translated to English"),
    "navigation": dict(
        url="https://huggingface.co/datasets/ghananlpcommunity/navigation-corpus-twi", licence="CC BY-NC 4.0",
        variety="not stated (card names Asante and Akuapem)", note="map/navigation instructions"),
    "citizens_budget": dict(
        url="https://huggingface.co/datasets/ghananlpcommunity/twi-english-citizens-budget", licence="CC BY-NC 4.0",
        variety="Asante (card)", note="Ghana MoF Citizens Budget"),
    "wikimedia": dict(
        url="OPUS wikimedia v20260327 en-tw + ak-en", licence="CC BY-SA (Wikipedia content)",
        variety="Twi/Akan Wikipedia, mixed", note="Content Translation tool output, often MT post-edited"),
    "translatewiki": dict(
        url="OPUS translatewiki v2026-07-01 en-tw", licence="CC BY (translatewiki.net)",
        variety="not stated", note="software UI strings"),
    "pristine": dict(
        url="https://huggingface.co/datasets/ghanaopenai/pristine-twi-english (shard 0000)", licence="CC BY-NC 4.0 (+ Gemini terms on the English side)",
        variety="written formal Twi, mixed", note="Twi originals, English made by Gemini; capped sample of short passages"),
}

# Candidates looked at and left out (with the reason). Reported in the README/manifest.
EXCLUDED = {
    "OPUS NLLB en-tw (4,037,214) / ak-en (133,151)": "LASER-mined, already in NLLB-200's own training data; noisy, Bible-heavy",
    "ghananlpcommunity/english-twi_sentence-pairs-4m (4,037,439)": "same as OPUS NLLB en-tw with a similarity column",
    "ghananlpcommunity/twi-english-paragraph-dataset_news (256,797)": "Twi side is NLLB-3.3B output (card): would teach the model its own errors",
    "michsethowusu/twi-english-parallel-synthetic-50m (47.9M)": "synthetic fragments, English is a paraphrase; only 45% of Twi sample has ɛ/ɔ",
    "ghananlpcommunity/twi-english-parallel-text (124,445)": "dictionary headwords and glosses, not sentences; tone-marked old orthography",
    "kweku2088/twi_to_english (561,216)": "no licence; looks like Watchtower/JW content (copyrighted)",
    "ghanaopenai/twi-asr-english-parallel (1,430,129)": "ASR podcast text + Gemini English; rows carry audio (huge download). Good v2 candidate for spoken style",
    "ghananlpcommunity/english-twi-sentences-non-nouns (1,763,936)": "no provenance on the card",
    "ghanaopenai/english-twi-translate-llm-instruct-160k, *-reasoning-*": "instruction/LLM formats derived from the above",
    "OPUS CCAligned ak-en (479), QED en-tw (16), Ubuntu ak-en": "tiny and noisy",
    "rootabytes/ghanaian-language-eval, Zenodo crowdsourced_data.csv": "these ARE the test sets",
}

OPEN_VOWELS = re.compile("[ɛɔƐƆ]")
# Look-alikes some sources type for the Twi open vowels (as scripts/train_tts_f5.py LOOKALIKES).
# FLORES devtest itself has them: 135/1012 aka_Latn and 36/1012 twi_Latn references use Greek ε.
TWI_LOOKALIKES = str.maketrans({"ε": "ɛ", "Ε": "Ɛ", "ϵ": "ɛ", "ͻ": "ɔ", "ↄ": "ɔ", "Ↄ": "Ɔ", "ᴐ": "ɔ"})
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
NGRAM = 8          # an eval sentence of >= NGRAM words: any shared NGRAM-word run removes the pair
MIN_CONTAIN = 6    # eval sentences of MIN_CONTAIN..NGRAM-1 words: removed if contained whole
MAX_CHARS = 400
NAVIGATION_CAP = 5000  # route instructions split into ~54k templated sentences; keep a sample


def nfc(s) -> str:
    return unicodedata.normalize("NFC", str(s or "").strip())


def bare(s) -> str:
    """The benchmark's `match` normalisation (lower case, no spaces or punctuation), with Twi
    look-alike letters folded, so a Greek-ε copy of a test sentence still counts as overlap."""
    return re.sub(r"[^\w]+", "", nfc(s).translate(TWI_LOOKALIKES).lower())


def words(s) -> list[str]:
    return re.findall(r"\w+", nfc(s).translate(TWI_LOOKALIKES).lower())


# ---------------------------------------------------------------- downloads
def fetch(url: str, cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    name = hashlib.sha1(url.encode()).hexdigest()[:12] + "_" + re.sub(r"[^\w.]+", "_", url.split("/")[-1])[-60:]
    path = cache / name
    if not path.exists():
        tmp = path.with_suffix(path.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": "mt-data-prep"})
        with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        os.replace(tmp, path)  # an interrupted download is never mistaken for a full one
    return path


def flores(cache: Path, split: str, code: str) -> list[str]:
    with tarfile.open(fetch(FLORES_TGZ, cache)) as t:
        raw = t.extractfile(f"./flores200_dataset/{split}/{code}.{split}").read().decode("utf-8")
    return raw.rstrip("\n").split("\n")


def load_eval_sets(cache: Path) -> dict[str, list[dict]]:
    """The four test sets, loaded as mt_baseline_colab.ipynb does. Each row is {id, en, tw}."""
    sets = {}
    for name in ("crowd674", "akuapem150"):
        lines = fetch(GLE_RAW.format(name), cache).read_text("utf-8").splitlines()
        sets[name] = [dict(id=r["id"], en=r["english"], tw=r["reference"]) for r in map(json.loads, filter(None, lines))]
    en = flores(cache, "devtest", "eng_Latn")
    for name, code in FLORES_CODE.items():
        tw = flores(cache, "devtest", code)
        assert len(en) == len(tw) == 1012, (name, len(en), len(tw))
        sets[name] = [dict(id=f"{code}-{i:04d}", en=e, tw=t) for i, (e, t) in enumerate(zip(en, tw))]
    assert [len(sets[k]) for k in EVAL_SETS] == [674, 150, 1012, 1012], {k: len(v) for k, v in sets.items()}
    return {k: sets[k] for k in EVAL_SETS}


def read_parquet(url: str, cache: Path, columns: list[str]):
    import pyarrow.parquet as pq
    return pq.read_table(fetch(url, cache), columns=columns).to_pylist()


def opus_pairs(corpus: str, version: str, pair: str, cache: Path) -> list[tuple[str, str]]:
    """(en, tw) lines from an OPUS moses zip, whichever order the pair is named in."""
    zf = zipfile.ZipFile(fetch(OPUS.format(corpus, version, pair), cache))
    names = {n.rsplit(".", 1)[-1]: n for n in zf.namelist() if n.startswith(f"{corpus}.{pair}.")}
    twi = "tw" if "tw" in names else "ak"
    en = zf.read(names["en"]).decode("utf-8").splitlines()
    tw = zf.read(names[twi]).decode("utf-8").splitlines()
    assert len(en) == len(tw), (corpus, pair, len(en), len(tw))
    return list(zip(en, tw))


def load_source(name: str, cache: Path, pristine_cap: int, seed: int) -> list[tuple[str, str]]:
    """Raw (en, tw) pairs of one source, before cleaning."""
    if name == "azunre_verified":
        with open(fetch(SOURCES[name]["url"], cache), encoding="utf-8", newline="") as f:
            return [(r["English"], r["Akuapem Twi"]) for r in csv.DictReader(f)]
    if name == "ghananlp_en_tw":
        rows = read_parquet(HF_PARQUET.format("Ghana-NLP/ENGLISH_TWI_PARALLEL_TEXT", "default", 0), cache, ["text", "label"])
        return [(r["text"], r["label"]) for r in rows]
    if name == "ghananlp_tw_en":
        rows = read_parquet(HF_PARQUET.format("Ghana-NLP/TWI_ENGLISH_PARALLEL_TEXT", "default", 0), cache, ["text", "label"])
        return [(r["label"], r["text"]) for r in rows]
    if name in ("mafand", "mafand_test"):
        out = []
        for split in (("train", "dev") if name == "mafand" else ("test",)):
            for line in fetch(MAFAND.format(split), cache).read_text("utf-8").splitlines():
                if line.strip():
                    t = json.loads(line)["translation"]
                    out.append((t["en"], t["twi"]))
        return out
    if name == "smol":
        out = []
        for r in read_parquet(HF_PARQUET.format("google/smol", "smolsent__en_ak", 0), cache, ["src", "trg"]):
            out.append((r["src"], r["trg"]))
        for r in read_parquet(HF_PARQUET.format("google/smol", "gatitos__en_ak", 0), cache, ["src", "trgs"]):
            out += [(r["src"], t) for t in r["trgs"]]
        for r in read_parquet(HF_PARQUET.format("google/smol", "smoldoc__en_ak", 0), cache, ["srcs", "trgs"]):
            if len(r["srcs"]) == len(r["trgs"]):  # sentence-aligned documents only
                out += list(zip(r["srcs"], r["trgs"]))
        return out
    if name == "flores_dev":
        en = flores(cache, "dev", "eng_Latn")
        return [(e, t) for code in FLORES_CODE.values() for e, t in zip(en, flores(cache, "dev", code))]
    if name == "agric":
        rows = read_parquet(HF_PARQUET.format("ghananlpcommunity/twi-english-agric", "default", 0), cache,
                            ["original_twi", "translated_english"])
        return [(r["translated_english"], r["original_twi"]) for r in rows]
    if name == "navigation":
        rows = read_parquet(HF_PARQUET.format("ghananlpcommunity/navigation-corpus-twi", "default", 0), cache,
                            ["english", "translated"])
        return [(r["english"], r["translated"]) for r in rows]
    if name == "citizens_budget":
        rows = read_parquet(HF_PARQUET.format("ghananlpcommunity/twi-english-citizens-budget", "default", 0), cache,
                            ["english", "twi"])
        return [(r["english"], r["twi"]) for r in rows]
    if name == "wikimedia":
        return opus_pairs("wikimedia", "v20260327", "en-tw", cache) + opus_pairs("wikimedia", "v20260327", "ak-en", cache)
    if name == "translatewiki":
        return opus_pairs("translatewiki", "v2026-07-01", "en-tw", cache)
    if name == "pristine":
        import pyarrow.parquet as pq
        t = pq.read_table(fetch(HF_PARQUET.format("ghanaopenai/pristine-twi-english", "default", 0), cache),
                          columns=["twi", "english_translation"])
        # Passages are long (clean() splits them into sentences); sample passages in Arrow, since
        # the shard is ~1 GB of text. A passage gives ~3-6 sentence pairs, so 1 per 3 of the cap.
        take = sorted(random.Random(seed).sample(range(t.num_rows), min(t.num_rows, max(1, pristine_cap // 3))))
        t = t.take(take)
        rows = list(zip(t["english_translation"].to_pylist(), t["twi"].to_pylist()))
        return rows
    raise KeyError(name)


# ---------------------------------------------------------------- cleaning and overlap
def clean(pairs, max_chars: int = MAX_CHARS):
    """Repair Twi look-alike letters; drop empty, over-long, untranslated and badly length-mismatched pairs."""
    kept, drops = [], {"empty": 0, "too_long": 0, "untranslated": 0, "length_ratio": 0,
                       "twi_lookalikes_fixed": 0, "long_pairs_split": 0}
    queue = list(pairs)
    while queue:
        en, tw = queue.pop()
        en, tw = re.sub(r"\s+", " ", nfc(en)), re.sub(r"\s+", " ", nfc(tw))
        fixed = tw.translate(TWI_LOOKALIKES)
        drops["twi_lookalikes_fixed"] += fixed != tw  # repaired, not dropped
        tw = fixed
        if not bare(en) or not bare(tw):
            drops["empty"] += 1
        elif len(en) > max_chars or len(tw) > max_chars:
            se, st = SENT_SPLIT.split(en), SENT_SPLIT.split(tw)
            if len(se) == len(st) > 1:  # same sentence count on both sides: keep it sentence by sentence
                drops["long_pairs_split"] += 1
                queue += list(zip(se, st))
            else:
                drops["too_long"] += 1
        elif bare(en) == bare(tw):
            drops["untranslated"] += 1
        elif min(len(en), len(tw)) > 20 and not (1 / 3 <= len(tw) / len(en) <= 3):
            drops["length_ratio"] += 1
        else:
            kept.append((en, tw))
    kept.reverse()  # source order
    return kept, drops


class EvalIndex:
    """Every test sentence (both sides): exact bare() keys, NGRAM-word runs, and whole short sentences."""

    def __init__(self, eval_sets: dict[str, list[dict]]):
        self.exact, self.grams = {}, {}
        for set_name, rows in eval_sets.items():
            for r in rows:
                for side in ("en", "tw"):
                    tag = f"{set_name}:{r['id']}:{side}"
                    self.exact.setdefault(bare(r[side]), tag)
                    w = words(r[side])
                    if len(w) >= NGRAM:
                        for i in range(len(w) - NGRAM + 1):
                            self.grams.setdefault(tuple(w[i:i + NGRAM]), tag)
                    elif len(w) >= MIN_CONTAIN:
                        self.grams.setdefault(tuple(w), tag)
        self.sizes = sorted({len(g) for g in self.grams})

    def hit(self, text: str):
        """(kind, test tag) if `text` overlaps a test sentence, else None."""
        tag = self.exact.get(bare(text))
        if tag:
            return "exact", tag
        w = words(text)
        for n in self.sizes:
            for i in range(len(w) - n + 1):
                tag = self.grams.get(tuple(w[i:i + n]))
                if tag:
                    return "contained", tag
        return None


def remove_overlap(pairs, index: EvalIndex):
    kept, removed = [], []
    for en, tw in pairs:
        h = index.hit(en) or index.hit(tw)
        if h:
            removed.append((h[0], h[1], en, tw))
        else:
            kept.append((en, tw))
    return kept, removed


def open_vowel_share(pairs) -> float:
    return round(sum(bool(OPEN_VOWELS.search(tw)) for _, tw in pairs) / max(len(pairs), 1), 3)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def write_tsv(path: Path, rows):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
        w.writerow(["source", "en", "tw"])
        w.writerows(rows)
    os.replace(tmp, path)


def read_tsv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_MINIMAL))


# ---------------------------------------------------------------- build / verify
def build(cache: Path, out: Path, sources: list[str], pristine_cap: int, val_n: int, seed: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    index = EvalIndex(load_eval_sets(cache))
    seen, train, manifest, removed_all = set(), [], {"sources": {}, "excluded": EXCLUDED}, []

    # validation: a fixed sample of MAFAND test (never trained on, never a benchmark set)
    val_raw, _ = clean(load_source("mafand_test", cache, 0, seed))
    val_raw, val_removed = remove_overlap(val_raw, index)
    random.Random(seed).shuffle(val_raw)
    val = []
    for en, tw in val_raw:
        k = (bare(en), bare(tw))
        if k not in seen and len(val) < val_n:
            seen.add(k)
            val.append(("mafand_test", en, tw))
    # Block the validation sentences from training on either side, not just as a pair.
    val_sides = {bare(en) for _, en, _ in val} | {bare(tw) for _, _, tw in val}

    for name in sources:
        raw = load_source(name, cache, pristine_cap, seed)
        kept, drops = clean(raw)
        cap = {"pristine": pristine_cap, "navigation": NAVIGATION_CAP}.get(name)
        if cap is not None and len(kept) > cap:  # seeded sample, so the mix is not dominated by one domain
            kept = random.Random(seed).sample(kept, cap)
        kept, removed = remove_overlap(kept, index)
        removed_all += [(name, *r) for r in removed]
        uniq, dup, val_hit = [], 0, 0
        for en, tw in kept:
            k = (bare(en), bare(tw))
            if bare(en) in val_sides or bare(tw) in val_sides:
                val_hit += 1
            elif k in seen:
                dup += 1
            else:
                seen.add(k)
                uniq.append((name, en, tw))
        train += uniq
        manifest["sources"][name] = dict(
            **SOURCES[name], raw_pairs=len(raw), dropped_by_cleaning=drops,
            removed_eval_exact=sum(r[0] == "exact" for r in removed),
            removed_eval_contained=sum(r[0] == "contained" for r in removed),
            removed_val=val_hit, removed_duplicates=dup, final_pairs=len(uniq),
            share_tw_with_open_vowels=open_vowel_share([(e, t) for _, e, t in uniq]))
        print(f"{name:16s} raw {len(raw):7d} -> final {len(uniq):7d}  "
              f"(eval overlap removed {len(removed)}, dup {dup}, ɛ/ɔ share {manifest['sources'][name]['share_tw_with_open_vowels']})",
              flush=True)

    write_tsv(out / "train.tsv", train)
    write_tsv(out / "val.tsv", val)
    with open(out / "removed_eval_overlap.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["source", "kind", "test_sentence", "en", "tw"])
        w.writerows(removed_all)
    manifest.update(
        train_pairs=len(train), val_pairs=len(val), val_overlap_removed=len(val_removed),
        train_sha256=sha256(out / "train.tsv"), val_sha256=sha256(out / "val.tsv"),
        share_tw_with_open_vowels=open_vowel_share([(e, t) for _, e, t in train]),
        overlap_rule=f"a pair is removed if either side equals a test sentence (either side) after bare() "
                     f"normalisation, or contains any {NGRAM}-word run of one, or contains a whole "
                     f"{MIN_CONTAIN}-{NGRAM - 1}-word test sentence",
        seed=seed, pristine_cap=pristine_cap)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), "utf-8")
    print(f"train {len(train)} pairs, val {len(val)} -> {out}")
    return manifest


def verify(cache: Path, out: Path) -> dict:
    """Independent check: reload the test sets and scan train.tsv + val.tsv side by side."""
    eval_sets = load_eval_sets(cache)
    index = EvalIndex(eval_sets)
    report = {"test_sentences": {k: len(v) for k, v in eval_sets.items()}}
    for split in ("train", "val"):
        rows = read_tsv(out / f"{split}.tsv")
        hits = [(r["source"], *h) for r in rows for h in [index.hit(r["en"]) or index.hit(r["tw"])] if h]
        keys = [(bare(r["en"]), bare(r["tw"])) for r in rows]
        report[split] = dict(pairs=len(rows), eval_overlaps=len(hits), duplicate_pairs=len(keys) - len(set(keys)),
                             examples=hits[:5])
    train_sides = {bare(r[s]) for r in read_tsv(out / "train.tsv") for s in ("en", "tw")}
    report["val_sides_seen_in_train"] = sum(bare(r[s]) in train_sides for r in read_tsv(out / "val.tsv") for s in ("en", "tw"))
    m = json.loads((out / "manifest.json").read_text("utf-8"))
    report["sha256_match"] = m["train_sha256"] == sha256(out / "train.tsv") and m["val_sha256"] == sha256(out / "val.tsv")
    ok = (report["train"]["eval_overlaps"] == report["val"]["eval_overlaps"] == 0
          and report["train"]["duplicate_pairs"] == 0 and report["val_sides_seen_in_train"] == 0 and report["sha256_match"])
    report["ok"] = ok
    (out / "overlap_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["build", "verify"])
    p.add_argument("--cache", type=Path, default=Path("mt_dl"))
    p.add_argument("--out", type=Path, default=Path("mt_data"))
    p.add_argument("--sources", default=",".join(SOURCES))
    p.add_argument("--pristine-cap", type=int, default=60000)
    p.add_argument("--val-n", type=int, default=500)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args(argv)
    if a.cmd == "build":
        build(a.cache, a.out, [s for s in a.sources.split(",") if s], a.pristine_cap, a.val_n, a.seed)
        a.cmd = "verify"
    if not verify(a.cache, a.out)["ok"]:
        sys.exit("overlap check FAILED")


if __name__ == "__main__":
    main()
