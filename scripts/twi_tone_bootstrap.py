#!/usr/bin/env python3
"""Wave 2 Acoustic Pseudo-Tone Distillation Bootstrap Kit for Asante Twi / Akan.

Provides four modular, CPU-testable components:
1. Wiktionary Gold Tone Lexicon Extractor (`fetch_wiktionary_akan_tones`,
   `parse_wiktionary_akan_wikitext`, `parse_ipa_tone_sequence`):
   Queries English Wiktionary's `Category:Akan_terms_with_IPA_pronunciation`
   with polite rate limiting + retry/backoff and extracts structured
   `(orthography, dialect, ipa_toned, tone_sequence)` calibration records.
2. 3-State Akan Surface-Tone Viterbi/HMM Decoder (`decode_akan_tones_viterbi`):
   Decodes speaker-normalized vowel-nucleus `(time_s, f0_st)` observations into
   discrete Akan surface tones `{"H", "L", "!H"}` with robust phrase downdrift
   estimation (clamped to `[-2.0, 0.0] st/s`), Akan terracing (register reset on
   `!H`), strict phonological transition constraints (`!H` never utterance-initial
   and never after `L`), and joint `(f0_resid, delta_f0)` Gaussian emissions.
3. Deterministic Tone-Notation Serializer (`apply_surface_tones`,
   `strip_surface_tones`, `find_akan_tbu_positions`):
   Applies and strips both Unicode combining marks (`á/à/áꜜ`, `ɛ́/ɛ̀`, `ɔ́/ɔ̀`,
   syllabic `m̀/ḿ/ǹ/ń`) and explicit ASCII tags (`a:H`, `a:L`, `a:!H`) with exact
   round-trip reversibility.
4. Amos Calibration Kit Generator (`export_amos_calibration_kit`):
   Selects 15 clean, non-Fante, expressive Asante Twi sentences from
   `results/stage3_voice_round1/eval_sentences_30.json` for a native human-ceiling
   baseline and emits the 60-syllable (`20 H / 20 L / 20 !H`) labeling template
   for Wave 2 Step 2.1 (`ToneCL` / `AfriHuBERT` calibration).

CLI examples:
  python scripts/twi_tone_bootstrap.py --fetch-wiktionary --export-calibration
  python scripts/twi_tone_bootstrap.py --export-calibration
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_SENTENCES = REPO_ROOT / "results" / "stage3_voice_round1" / "eval_sentences_30.json"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "stage3_tone_distill"
DEFAULT_WIKTIONARY_JSON = DEFAULT_OUT_DIR / "wiktionary_akan_tones.json"
DEFAULT_AMOS_CEILING_JSON = DEFAULT_OUT_DIR / "amos_human_ceiling_15.json"
DEFAULT_AMOS_TEMPLATE_JSON = DEFAULT_OUT_DIR / "amos_syllable_calibration_template.json"

WIKTIONARY_API_URL = "https://en.wiktionary.org/w/api.php"
WIKTIONARY_CATEGORY = "Category:Akan_terms_with_IPA_pronunciation"
DEFAULT_USER_AGENT = (
    "GhanaVoiceAI-ToneBootstrap/0.1 "
    "(research tone-lexicon extraction; polite rate-limited bot)"
)

# ---------------------------------------------------------------------------
# Constants: Akan tone symbols, orthography TBUs, and Eval-30 audit sets
# ---------------------------------------------------------------------------
TONE_STATES: tuple[str, str, str] = ("H", "L", "!H")
VALID_TONE_LABELS: frozenset[str] = frozenset(TONE_STATES)

COMBINING_GRAVE = "\u0300"
COMBINING_ACUTE = "\u0301"
COMBINING_CIRCUMFLEX = "\u0302"
COMBINING_MACRON = "\u0304"
COMBINING_DOUBLE_ACUTE = "\u030B"
COMBINING_CARON = "\u030C"
COMBINING_DOUBLE_GRAVE = "\u030F"
COMBINING_NON_SYLLABIC = "\u032F"
DOWNSTEP_SIGN = "\uA71C"  # ꜜ MODIFIER LETTER RAISED DOWN ARROW

TONE_COMBINING_MARKS: frozenset[str] = frozenset(
    {
        COMBINING_GRAVE,
        COMBINING_ACUTE,
        COMBINING_CIRCUMFLEX,
        COMBINING_MACRON,
        COMBINING_DOUBLE_ACUTE,
        COMBINING_CARON,
        COMBINING_DOUBLE_GRAVE,
    }
)

AKAN_VOWELS: frozenset[str] = frozenset("aAeEɛƐiIoOɔƆuU")
AKAN_NASALS: frozenset[str] = frozenset("mMnN")
AKAN_TBU_CHARS: frozenset[str] = AKAN_VOWELS | AKAN_NASALS

# Audited exclusions from results/stage3_voice_round1/eval_sentences_30.json
# - Fante / Fante-mixed clips (6/30): k in {11, 27, 96, 137, 138, 159}
# - Flat real speakers (<8.0 st pitch range, 6/30): k in {45, 58, 124, 153, 171, 211}
# - Corrupted / severe ASR artifact / unpunctuated run-on Asante clips (3/30):
#   k=24 ("aberabteɛ", missing spaces "mu,tuntum"/"no,w'ase"),
#   k=61 ("hy ho", stutter "sisi sisi", extreme octave jumps),
#   k=116 (29-word zero-punctuation run-on).
FANTE_EXCLUDED_K: frozenset[int] = frozenset({11, 27, 96, 137, 138, 159})
FLAT_SPEAKER_EXCLUDED_K: frozenset[int] = frozenset({45, 58, 124, 153, 171, 211})
CORRUPTED_EXCLUDED_K: frozenset[int] = frozenset({24, 61, 116})

# Clean expressive Asante anchor clips highlighted in Stage 3 Eval v2
CORE_EXPRESSIVE_ASANTE_K: tuple[int, ...] = (100, 102, 106, 172, 182, 189)
PURE_ASANTE_NO_LOAN_K: frozenset[int] = frozenset({41, 100, 102, 106, 172, 182, 183, 189})

_FANTE_LEXICAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\btsena\b", re.IGNORECASE),
    re.compile(r"\bwɔdze\b", re.IGNORECASE),
    re.compile(r"\blebɔ\b", re.IGNORECASE),
    re.compile(r"\bɔletwa\b", re.IGNORECASE),
    re.compile(r"\bnyimpa\b", re.IGNORECASE),
    re.compile(r"\bhɔn\b", re.IGNORECASE),
    re.compile(r"\bntar\b", re.IGNORECASE),
    re.compile(r"\batar\b", re.IGNORECASE),
    re.compile(r"\bkaal\b", re.IGNORECASE),
    re.compile(r"\bmbofra\b", re.IGNORECASE),
    re.compile(r"\bekyir\b", re.IGNORECASE),
    re.compile(r"\bɛkor\b", re.IGNORECASE),
    re.compile(r"\bndua\b", re.IGNORECASE),
    re.compile(r"\bkɔ\s+do\b", re.IGNORECASE),
    re.compile(r"\bagua\s+do\b", re.IGNORECASE),
    re.compile(r"\bpaake\s+no\s+do\b", re.IGNORECASE),
)

_ENGLISH_LOAN_PATTERN = re.compile(
    r"\b(?:blue|blu|green|black|paper|trouser|nose\s+mask|light|colours|tablo|baage|paake|bɔɔl)\b",
    re.IGNORECASE,
)

_DIALECT_ALIASES: dict[str, str] = {
    "asante": "Asante",
    "asante twi": "Asante",
    "ashanti": "Asante",
    "akuapem": "Akuapem",
    "akuapem twi": "Akuapem",
    "akwapim": "Akuapem",
    "fante": "Fante",
    "fanti": "Fante",
    "twi": "Twi",
    "bono": "Bono",
    "akyem": "Akyem",
    "kwahu": "Kwahu",
    "wassa": "Wassa",
    "akan": "Akan",
}


# ---------------------------------------------------------------------------
# JSON / atomic I/O helpers
# ---------------------------------------------------------------------------
def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json_atomic(path: Path | str, obj: Any) -> Path:
    """Atomically write JSON with UTF-8 encoding and clean formatting."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    tmp.write_text(
        json.dumps(_json_safe(obj), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, dst)
    return dst


# ---------------------------------------------------------------------------
# 1. Wiktionary Gold Tone Lexicon Extractor & IPA/Wikitext Parser
# ---------------------------------------------------------------------------
def extract_akan_section(wikitext: str) -> str:
    """Slice out only the `==Akan==` L2 language section from a Wiktionary page."""
    if not wikitext:
        return ""
    m_start = re.search(r"(?m)^==\s*Akan\s*==\s*$", wikitext)
    if not m_start:
        return ""
    rest = wikitext[m_start.end():]
    m_end = re.search(r"(?m)^==[^=].*?==\s*$", rest)
    return rest[: m_end.start()] if m_end else rest


def _normalize_dialect_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    parts = re.split(r"[,;/|]+", raw)
    out: list[str] = []
    for part in parts:
        cleaned = part.strip()
        if not cleaned:
            continue
        key = re.sub(r"\s+", " ", cleaned).lower()
        canonical = _DIALECT_ALIASES.get(key)
        if canonical is None:
            # Handle phrases like "Asante Twi, informal" or "older Akuapem"
            for alias, norm in _DIALECT_ALIASES.items():
                if re.search(rf"\b{re.escape(alias)}\b", key):
                    canonical = norm
                    break
        if canonical and canonical not in out:
            out.append(canonical)
    return out


def _split_grapheme_clusters(nfd_text: str) -> list[tuple[str, list[str]]]:
    """Group each base character with all immediately following Unicode combining marks."""
    clusters: list[tuple[str, list[str]]] = []
    for ch in nfd_text:
        if unicodedata.category(ch).startswith("M"):
            if clusters:
                clusters[-1][1].append(ch)
        else:
            clusters.append((ch, []))
    return clusters


def parse_ipa_tone_sequence(ipa_str: str) -> list[str]:
    """Extract an ordered Akan tone sequence (`H`, `L`, `!H`, or `M`) from a toned IPA string.

    Handles:
    - Combining acute (`́` -> `H` / `!H`), grave (`̀` -> `L`), circumflex (`̂` -> `H, L`),
      caron (`̌` -> `L, H`), double acute (`̋` -> `H`), double grave (`̏` -> `L`),
      and macron (`̄` -> `!H` after H/`!H`, else `M`).
    - Explicit downstep signs (`ꜜ`, `↓`, `!`) preceding a high-toned syllable/vowel,
      converting the next `H` into `!H`.
    - Chao tone letters (`˥`/`˦` -> `H`/`!H`, `˨`/`˩` -> `L`, `˧` -> `!H` after H/`!H` else `M`).
    - Syllabic nasals and liquids (`m̩`, `n̩`, `ɲ̩`, `ŋ̩`, `ɹ̩`, `ḿ`, `ǹ`, `ń`, `m̀`).
    - Non-syllabic glides (`\u032F`, e.g. `ì̯à` in `[è.d͡ʑà.nã́ɲ.bì̯à]`): skips redundant
      same-tone glide diacritics when immediately followed by a syllabic vowel of the same tone.
    """
    if not ipa_str:
        return []
    # Strip any trailing inline Wiktionary modifiers like `<a:Asante>`
    cleaned = re.sub(r"<[^>]+>", "", ipa_str).strip()
    if len(cleaned) >= 2 and (
        (cleaned[0] == "[" and cleaned[-1] == "]")
        or (cleaned[0] == "/" and cleaned[-1] == "/")
    ):
        cleaned = cleaned[1:-1]

    nfd = unicodedata.normalize("NFD", cleaned)
    clusters = _split_grapheme_clusters(nfd)

    tones: list[str] = []
    pending_downstep = False

    def _emit_high() -> str:
        nonlocal pending_downstep
        if pending_downstep:
            pending_downstep = False
            return "!H"
        return "H"

    def _emit_mid_or_downstep() -> str:
        nonlocal pending_downstep
        pending_downstep = False
        if tones and tones[-1] in ("H", "!H"):
            return "!H"
        return "M"

    def _cluster_base_tones(marks: list[str]) -> list[str]:
        res: list[str] = []
        for m in marks:
            if m in (COMBINING_ACUTE, COMBINING_DOUBLE_ACUTE):
                res.append("H")
            elif m in (COMBINING_GRAVE, COMBINING_DOUBLE_GRAVE):
                res.append("L")
            elif m == COMBINING_CIRCUMFLEX:
                res.extend(["H", "L"])
            elif m == COMBINING_CARON:
                res.extend(["L", "H"])
            elif m == COMBINING_MACRON:
                res.append("MACRON")
        return res

    for idx, (base, marks) in enumerate(clusters):
        if base in (DOWNSTEP_SIGN, "\u2193", "!"):
            pending_downstep = True
            continue
        if base in ("˥", "˦"):
            tones.append(_emit_high())
            continue
        if base in ("˨", "˩"):
            pending_downstep = False
            tones.append("L")
            continue
        if base == "˧":
            tones.append(_emit_mid_or_downstep())
            continue

        raw_tones = _cluster_base_tones(marks)
        if not raw_tones:
            continue

        # Skip redundant tone mark on non-syllabic onglide (e.g. ì̯ before à)
        if COMBINING_NON_SYLLABIC in marks and idx + 1 < len(clusters):
            next_base, next_marks = clusters[idx + 1]
            if next_base not in (".", " ", "-", DOWNSTEP_SIGN, "\u2193", "!"):
                next_tones = _cluster_base_tones(next_marks)
                if next_tones and next_tones[0] == raw_tones[0]:
                    continue

        for tok in raw_tones:
            if tok == "H":
                tones.append(_emit_high())
            elif tok == "L":
                pending_downstep = False
                tones.append("L")
            elif tok == "MACRON":
                tones.append(_emit_mid_or_downstep())

    return tones


def _iter_templates(text: str, name: str) -> list[tuple[int, int, str]]:
    """Find balanced `{{name|...}}` templates returning `(start, end, inner_body)`."""
    results: list[tuple[int, int, str]] = []
    prefix = "{{" + name
    pos = 0
    n = len(text)
    while pos < n:
        idx = text.find(prefix, pos)
        if idx < 0:
            break
        after = idx + len(prefix)
        if after >= n or text[after] not in ("|", "}", " ", "\t"):
            pos = after
            continue
        depth = 0
        j = idx
        end = -1
        while j < n - 1:
            two = text[j : j + 2]
            if two == "{{":
                depth += 1
                j += 2
                continue
            if two == "}}":
                depth -= 1
                j += 2
                if depth == 0:
                    end = j
                    break
                continue
            j += 1
        if end < 0:
            break
        results.append((idx, end, text[idx + 2 : end - 2]))
        pos = end
    return results


def _split_template_args(body: str) -> list[str]:
    """Split template inner body on top-level `|` characters (respecting nested braces/links)."""
    parts: list[str] = []
    buf: list[str] = []
    brace_depth = 0
    bracket_depth = 0
    i = 0
    n = len(body)
    while i < n:
        two = body[i : i + 2]
        if two == "{{":
            brace_depth += 1
            buf.append(two)
            i += 2
            continue
        if two == "}}" and brace_depth > 0:
            brace_depth -= 1
            buf.append(two)
            i += 2
            continue
        if two == "[[":
            bracket_depth += 1
            buf.append(two)
            i += 2
            continue
        if two == "]]" and bracket_depth > 0:
            bracket_depth -= 1
            buf.append(two)
            i += 2
            continue
        ch = body[i]
        if ch == "|" and brace_depth == 0 and bracket_depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return parts


def _normalize_orthography(title: str) -> str:
    """Normalize Wiktionary page title (e.g. `a/languages A to L` -> `a`)."""
    cleaned = title.strip()
    cleaned = re.sub(r"/languages\s+.*$", "", cleaned)
    return cleaned.strip()


def parse_wiktionary_akan_wikitext(title: str, wikitext: str) -> list[dict[str, Any]]:
    """Parse all tone-marked Akan IPA entries from a Wiktionary page's wikitext."""
    sec = extract_akan_section(wikitext)
    if not sec:
        return []

    orthography = _normalize_orthography(title)
    entries: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str, tuple[str, ...]]] = set()

    for line in sec.splitlines():
        if "{{IPA|" not in line:
            continue

        # Collect line-level qualifiers/accent hints outside the IPA template
        line_dialects: list[str] = []
        line_qualifiers: list[str] = []
        for qname in ("a", "accent"):
            for _, _, body in _iter_templates(line, qname):
                qparts = _split_template_args(body)
                for qp in qparts[1:]:
                    if "=" not in qp:
                        line_dialects.extend(_normalize_dialect_list(qp))
        for qname in ("qual", "q", "qualifier"):
            for _, _, body in _iter_templates(line, qname):
                qparts = _split_template_args(body)
                for qp in qparts[1:]:
                    val = qp.strip()
                    if not val or "=" in val:
                        continue
                    d_hit = _normalize_dialect_list(val)
                    if d_hit:
                        line_dialects.extend(d_hit)
                    else:
                        line_qualifiers.append(val)

        for _, _, body in _iter_templates(line, "IPA"):
            args = _split_template_args(body)
            if len(args) < 3:
                continue
            lang_code = args[1].strip()
            if lang_code != "ak":
                continue

            tpl_dialects: list[str] = []
            tpl_qualifiers: list[str] = []
            raw_ipas: list[tuple[str, list[str], list[str]]] = []

            for arg in args[2:]:
                arg_s = arg.strip()
                if not arg_s:
                    continue
                m_kv = re.match(r"^([a-zA-Z0-9_]+)\s*=\s*(.*)$", arg_s)
                if m_kv:
                    k = m_kv.group(1).lower()
                    v = m_kv.group(2).strip()
                    if k in ("a", "aa", "a1", "a2"):
                        tpl_dialects.extend(_normalize_dialect_list(v))
                    elif k in ("q", "qq", "qual", "qualifier") and v:
                        d_hit = _normalize_dialect_list(v)
                        if d_hit:
                            tpl_dialects.extend(d_hit)
                        else:
                            tpl_qualifiers.append(v)
                    continue

                # Positional IPA argument, possibly with inline modifiers `<a:Asante><qq:noun>`
                item_dialects: list[str] = []
                item_quals: list[str] = []
                for mod_k, mod_v in re.findall(r"<([a-zA-Z0-9_]+):([^>]+)>", arg_s):
                    mk = mod_k.lower()
                    mv = mod_v.strip()
                    if mk in ("a", "aa"):
                        item_dialects.extend(_normalize_dialect_list(mv))
                    elif mk in ("q", "qq"):
                        d_hit = _normalize_dialect_list(mv)
                        if d_hit:
                            item_dialects.extend(d_hit)
                        else:
                            item_quals.append(mv)
                ipa_clean = re.sub(r"<[^>]+>", "", arg_s).strip()
                if ipa_clean:
                    raw_ipas.append((ipa_clean, item_dialects, item_quals))

            # Separate phonetic `[...]` vs phonemic `/.../` within this template.
            # Prefer phonetic `[...]` when both are present on the same line, while
            # preserving the phonemic transcription in `ipa_phonemic`.
            phonetic_items: list[tuple[str, list[str], list[str], list[str]]] = []
            phonemic_items: list[tuple[str, list[str], list[str], list[str]]] = []
            for ipa_clean, idials, iquals in raw_ipas:
                tones = parse_ipa_tone_sequence(ipa_clean)
                if not tones:
                    continue
                if ipa_clean.startswith("[") and ipa_clean.endswith("]"):
                    phonetic_items.append((ipa_clean, idials, iquals, tones))
                else:
                    phonemic_items.append((ipa_clean, idials, iquals, tones))

            paired_phonemic = phonemic_items[0][0] if (phonetic_items and phonemic_items) else None
            chosen = phonetic_items if phonetic_items else phonemic_items

            for ipa_val, idials, iquals, tones in chosen:
                dialects = idials or tpl_dialects or line_dialects or ["Akan"]
                # Deduplicate dialect list while preserving order
                unique_dialects = list(dict.fromkeys(dialects))
                all_quals = list(dict.fromkeys(iquals + tpl_qualifiers + line_qualifiers))
                qualifier_str = "; ".join(all_quals) if all_quals else None

                for dialect in unique_dialects:
                    dedup_key = (orthography, dialect, ipa_val, tuple(tones))
                    if dedup_key in seen_keys:
                        continue
                    seen_keys.add(dedup_key)
                    entries.append(
                        {
                            "orthography": orthography,
                            "page_title": title,
                            "dialect": dialect,
                            "ipa_toned": ipa_val,
                            "ipa_phonemic": paired_phonemic,
                            "tone_sequence": tones,
                            "qualifier": qualifier_str,
                        }
                    )

    return entries


def _http_get_json(
    url: str,
    params: dict[str, Any],
    *,
    user_agent: str = DEFAULT_USER_AGENT,
    timeout_s: float = 20.0,
    max_retries: int = 4,
    base_backoff_s: float = 1.5,
    session: Any = None,
) -> dict[str, Any]:
    """Perform a polite MediaWiki API GET with retry + exponential backoff on 429/5xx."""
    last_err: Exception | None = None
    headers = {"User-Agent": user_agent, "Accept": "application/json"}

    for attempt in range(max_retries):
        try:
            if session is not None:
                resp = session.get(url, params=params, headers=headers, timeout=timeout_s)
                status = int(resp.status_code)
                if status == 429 or status >= 500:
                    retry_after = resp.headers.get("Retry-After")
                    wait_s = float(retry_after) if retry_after and retry_after.isdigit() else base_backoff_s * (2**attempt)
                    last_err = RuntimeError(f"HTTP {status} from {url}")
                    if attempt + 1 < max_retries:
                        time.sleep(min(wait_s, 15.0))
                        continue
                    raise last_err
                resp.raise_for_status()
                return resp.json()
            else:
                query = urllib.parse.urlencode(params)
                req = urllib.request.Request(f"{url}?{query}", headers=headers)
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    body = resp.read().decode("utf-8")
                    if not body.strip():
                        raise RuntimeError("Empty response body from MediaWiki API")
                    return json.loads(body)
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = float(retry_after) if retry_after and retry_after.isdigit() else base_backoff_s * (2**attempt)
                time.sleep(min(wait_s, 15.0))
                continue
            raise
        except Exception as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(min(base_backoff_s * (2**attempt), 15.0))
                continue
            raise

    assert last_err is not None
    raise last_err


def fetch_wiktionary_akan_tones(
    output_path: Path | str | None = DEFAULT_WIKTIONARY_JSON,
    *,
    category: str = WIKTIONARY_CATEGORY,
    api_url: str = WIKTIONARY_API_URL,
    delay_s: float = 0.6,
    batch_size: int = 40,
    max_pages: int | None = None,
    timeout_s: float = 20.0,
    max_retries: int = 4,
    base_backoff_s: float = 1.5,
    session: Any = None,
    raise_on_error: bool = False,
) -> dict[str, Any]:
    """Fetch and parse tone-marked Akan IPA entries from English Wiktionary.

    Gracefully handles offline/network failures when `raise_on_error=False`, returning
    a structured payload with `ok=False` and `error` populated instead of crashing.
    """
    if session is None:
        try:
            import requests

            session = requests.Session()
        except ImportError:
            session = None

    try:
        titles: list[str] = []
        cmcontinue: str | None = None
        while True:
            params: dict[str, Any] = {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": category,
                "cmnamespace": 0,
                "cmlimit": 500,
                "format": "json",
                "formatversion": 2,
            }
            if cmcontinue:
                params["cmcontinue"] = cmcontinue
            data = _http_get_json(
                api_url,
                params,
                timeout_s=timeout_s,
                max_retries=max_retries,
                base_backoff_s=base_backoff_s,
                session=session,
            )
            members = data.get("query", {}).get("categorymembers", [])
            for m in members:
                if "title" in m:
                    titles.append(str(m["title"]))
            cmcontinue = data.get("continue", {}).get("cmcontinue")
            if not cmcontinue or (max_pages is not None and len(titles) >= max_pages):
                break
            if delay_s > 0:
                time.sleep(delay_s)

        if max_pages is not None:
            titles = titles[:max_pages]

        all_entries: list[dict[str, Any]] = []
        pages_with_tones = 0
        pages_without_tones: list[str] = []

        for start in range(0, len(titles), batch_size):
            batch = titles[start : start + batch_size]
            if start > 0 and delay_s > 0:
                time.sleep(delay_s)
            params = {
                "action": "query",
                "prop": "revisions",
                "rvprop": "content",
                "rvslots": "main",
                "titles": "|".join(batch),
                "format": "json",
                "formatversion": 2,
            }
            data = _http_get_json(
                api_url,
                params,
                timeout_s=timeout_s,
                max_retries=max_retries,
                base_backoff_s=base_backoff_s,
                session=session,
            )
            pages = data.get("query", {}).get("pages", [])
            if isinstance(pages, dict):
                pages = list(pages.values())
            for page in pages:
                title = str(page.get("title", ""))
                revs = page.get("revisions", [])
                if not revs:
                    pages_without_tones.append(title)
                    continue
                rev0 = revs[0]
                if "slots" in rev0:
                    wikitext = rev0["slots"].get("main", {}).get("content") or rev0["slots"].get("main", {}).get("*", "")
                else:
                    wikitext = rev0.get("content") or rev0.get("*", "")
                parsed = parse_wiktionary_akan_wikitext(title, wikitext)
                if parsed:
                    pages_with_tones += 1
                    all_entries.extend(parsed)
                else:
                    pages_without_tones.append(title)

        all_entries.sort(key=lambda e: (e["orthography"].lower(), e["dialect"], e["ipa_toned"]))
        dialect_counts = dict(sorted(Counter(e["dialect"] for e in all_entries).items()))
        tone_counts = dict(sorted(Counter(t for e in all_entries for t in e["tone_sequence"]).items()))

        payload: dict[str, Any] = {
            "ok": True,
            "source": f"https://en.wiktionary.org/wiki/{category}",
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "pages_scanned": len(titles),
            "pages_with_tones": pages_with_tones,
            "pages_without_tones": sorted(pages_without_tones),
            "unique_orthographies": len({e["orthography"] for e in all_entries}),
            "entry_count": len(all_entries),
            "dialect_counts": dialect_counts,
            "tone_symbol_counts": tone_counts,
            "entries": all_entries,
        }
        if output_path is not None:
            write_json_atomic(output_path, payload)
        return payload
    except Exception as exc:
        if raise_on_error:
            raise
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "source": f"https://en.wiktionary.org/wiki/{category}",
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "pages_scanned": 0,
            "pages_with_tones": 0,
            "unique_orthographies": 0,
            "entry_count": 0,
            "dialect_counts": {},
            "tone_symbol_counts": {},
            "entries": [],
        }


# ---------------------------------------------------------------------------
# 2. 3-State Akan Surface-Tone Viterbi / HMM Decoder (`H`, `L`, `!H`)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AkanViterbiConfig:
    """Parameters for the 3-state Akan terraced-tone Viterbi/HMM decoder."""

    mu_h: float = 2.0
    mu_l: float = -2.0
    downstep_st: float = 1.75
    l_terrace_factor: float = 0.25
    min_hl_gap_st: float = 1.5
    sigma_f0: float = 1.2
    sigma_df0: float = 1.0
    sigma_intercept_prior: float = 2.5
    max_downsteps: int = 6
    slope_min: float = -2.0
    slope_max: float = 0.0
    # Transition probabilities over ("H", "L", "!H"):
    # - Initial: !H strictly forbidden (0.0)
    # - From L: !H strictly forbidden (0.0)
    init_probs: tuple[float, float, float] = (0.5, 0.5, 0.0)
    trans_from_h: tuple[float, float, float] = (0.40, 0.32, 0.28)
    trans_from_l: tuple[float, float, float] = (0.50, 0.50, 0.0)
    trans_from_downstep_h: tuple[float, float, float] = (0.40, 0.38, 0.22)
    refinement_iters: int = 2


def _theil_sen_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Exact pairwise median slope (Theil-Sen estimator), pure NumPy."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 2:
        return 0.0
    iu, ju = np.triu_indices(n, k=1)
    dx = x[ju] - x[iu]
    dy = y[ju] - y[iu]
    valid = np.abs(dx) > 1e-12
    if not np.any(valid):
        return 0.0
    return float(np.median(dy[valid] / dx[valid]))


def _log_prob_safe(p: float) -> float:
    return math.log(p) if p > 0.0 else -math.inf


def _log_gauss(x: float, mu: float, sigma: float) -> float:
    z = (x - mu) / sigma
    return -0.5 * z * z - math.log(sigma) - 0.5 * math.log(2.0 * math.pi)


def _build_terrace_means(cfg: AkanViterbiConfig) -> np.ndarray:
    """Return emission F0 mean table of shape `(max_downsteps + 1, 3)` for `(H, L, !H)`."""
    n_levels = cfg.max_downsteps + 1
    means = np.zeros((n_levels, 3), dtype=float)
    for d in range(n_levels):
        mu_h_d = cfg.mu_h - d * cfg.downstep_st
        mu_l_d = min(
            cfg.mu_l - cfg.l_terrace_factor * d * cfg.downstep_st,
            mu_h_d - cfg.min_hl_gap_st,
        )
        means[d, 0] = mu_h_d  # H at terrace d
        means[d, 1] = mu_l_d  # L at terrace d
        # !H at terrace d: lower than H by half a downstep so !H can actually win on F0 level
        means[d, 2] = mu_h_d - 0.5 * cfg.downstep_st
    return means


def _viterbi_fixed_trend(
    dt: np.ndarray,
    y: np.ndarray,
    slope: float,
    intercept: float,
    cfg: AkanViterbiConfig,
) -> tuple[list[str], list[int], np.ndarray, np.ndarray, float]:
    """Run exact register-augmented Viterbi decoding for a fixed `(slope, intercept)`."""
    n_obs = len(y)
    n_levels = cfg.max_downsteps + 1
    n_states = n_levels * 3
    means = _build_terrace_means(cfg)

    resid = y - slope * dt - intercept
    delta = np.zeros(n_obs, dtype=float)
    if n_obs > 1:
        delta[1:] = np.diff(resid)

    log_init = [_log_prob_safe(p) for p in cfg.init_probs]
    trans_rows = (
        [_log_prob_safe(p) for p in cfg.trans_from_h],
        [_log_prob_safe(p) for p in cfg.trans_from_l],
        [_log_prob_safe(p) for p in cfg.trans_from_downstep_h],
    )

    dp = np.full((n_obs, n_states), -np.inf, dtype=float)
    back = np.full((n_obs, n_states), -1, dtype=int)

    # t = 0: strictly terrace d = 0, and !H has log_init = -inf (never utterance-initial)
    for tone_id in (0, 1):
        s_idx = tone_id  # d = 0
        if math.isfinite(log_init[tone_id]):
            dp[0, s_idx] = log_init[tone_id] + _log_gauss(float(resid[0]), float(means[0, tone_id]), cfg.sigma_f0)

    # Precompute allowed transitions: (prev_state, curr_state, log_tr, expected_df0)
    transitions: list[tuple[int, int, float, float]] = []
    for prev_d in range(n_levels):
        for prev_t in range(3):
            prev_s = prev_d * 3 + prev_t
            mu_prev = float(means[prev_d, prev_t])
            for curr_t in range(3):
                log_tr = trans_rows[prev_t][curr_t]
                if not math.isfinite(log_tr):
                    continue
                if curr_t == 2:
                    # !H: only allowed from H or !H (enforced by trans_from_l[2] == 0.0)
                    # and resets the H-register downward by incrementing terrace d -> d + 1.
                    if prev_t == 1 or prev_d >= cfg.max_downsteps:
                        continue
                    curr_d = prev_d + 1
                else:
                    # H and L preserve current terrace depth d.
                    curr_d = prev_d
                curr_s = curr_d * 3 + curr_t
                expected_df0 = float(means[curr_d, curr_t]) - mu_prev
                transitions.append((prev_s, curr_s, log_tr, expected_df0))

    # Forward Viterbi recursion
    for i in range(1, n_obs):
        ri = float(resid[i])
        di = float(delta[i])
        # Precompute f0 emission log-likelihood per state at step i
        em_f0 = np.empty(n_states, dtype=float)
        for d in range(n_levels):
            for t_id in range(3):
                em_f0[d * 3 + t_id] = _log_gauss(ri, float(means[d, t_id]), cfg.sigma_f0)

        prev_dp = dp[i - 1]
        curr_dp = dp[i]
        curr_back = back[i]
        for prev_s, curr_s, log_tr, exp_df0 in transitions:
            prev_val = prev_dp[prev_s]
            if not math.isfinite(prev_val):
                continue
            cand = prev_val + log_tr + em_f0[curr_s] + _log_gauss(di, exp_df0, cfg.sigma_df0)
            if cand > curr_dp[curr_s]:
                curr_dp[curr_s] = cand
                curr_back[curr_s] = prev_s

    best_last = int(np.argmax(dp[n_obs - 1]))
    best_ll = float(dp[n_obs - 1, best_last])
    # Gentle prior keeping intercept anchored near speaker-normalized 0 on monotone phrases
    penalized_ll = best_ll - 0.5 * (intercept / cfg.sigma_intercept_prior) ** 2

    state_path = [0] * n_obs
    cur = best_last
    for i in range(n_obs - 1, -1, -1):
        state_path[i] = cur
        cur = int(back[i, cur]) if i > 0 else -1

    tones = [TONE_STATES[s % 3] for s in state_path]
    terraces = [s // 3 for s in state_path]
    return tones, terraces, resid, delta, penalized_ll


def decode_akan_tones_viterbi(
    observations: Sequence[tuple[float, float | None]],
    config: AkanViterbiConfig | None = None,
) -> dict[str, Any]:
    """Decode phrase vowel-nucleus `(time_s, f0_st)` observations into `{"H", "L", "!H"}`.

    Args:
        observations: Sequence of `(time_s, f0_st)` tuples (speaker-normalized semitones;
            `None` or `NaN` f0 values are preserved as abstentions `None`).
        config: Optional `AkanViterbiConfig` overriding HMM parameters.

    Returns:
        Dictionary with keys: `tones`, `terrace_levels`, `slope_st_per_s`, `intercept_st`,
        `f0_resid_st`, `delta_f0_st`, `log_likelihood`, `times_s`, `f0_st`.
    """
    cfg = config or AkanViterbiConfig()
    n_total = len(observations)
    times_all = np.array([float(obs[0]) for obs in observations], dtype=float)
    f0_all = np.array(
        [np.nan if obs[1] is None else float(obs[1]) for obs in observations],
        dtype=float,
    )

    valid_mask = np.isfinite(times_all) & np.isfinite(f0_all)
    valid_idx = np.flatnonzero(valid_mask)

    if len(valid_idx) == 0:
        return {
            "tones": [None] * n_total,
            "terrace_levels": [None] * n_total,
            "slope_st_per_s": 0.0,
            "intercept_st": 0.0,
            "f0_resid_st": [None] * n_total,
            "delta_f0_st": [None] * n_total,
            "log_likelihood": 0.0,
            "times_s": times_all.tolist(),
            "f0_st": [None if not np.isfinite(v) else float(v) for v in f0_all],
        }

    t_valid = times_all[valid_idx]
    y_valid = f0_all[valid_idx]
    dt = t_valid - t_valid[0]
    n_valid = len(valid_idx)

    if n_valid == 1:
        mid = 0.5 * (cfg.mu_h + cfg.mu_l)
        tone0 = "H" if float(y_valid[0]) >= mid else "L"
        tones_out: list[str | None] = [None] * n_total
        terr_out: list[int | None] = [None] * n_total
        resid_out: list[float | None] = [None] * n_total
        delta_out: list[float | None] = [None] * n_total
        idx0 = int(valid_idx[0])
        tones_out[idx0] = tone0
        terr_out[idx0] = 0
        resid_out[idx0] = float(y_valid[0])
        delta_out[idx0] = 0.0
        ll0 = _log_gauss(float(y_valid[0]), cfg.mu_h if tone0 == "H" else cfg.mu_l, cfg.sigma_f0) + math.log(0.5)
        return {
            "tones": tones_out,
            "terrace_levels": terr_out,
            "slope_st_per_s": 0.0,
            "intercept_st": 0.0,
            "f0_resid_st": resid_out,
            "delta_f0_st": delta_out,
            "log_likelihood": float(ll0),
            "times_s": times_all.tolist(),
            "f0_st": [None if not np.isfinite(v) else float(v) for v in f0_all],
        }

    # Initial slope candidates: robust Theil-Sen + coarse grid across [slope_min, slope_max]
    # (on n_valid < 3, declination cannot be robustly separated from a single tone step).
    if n_valid >= 3 and float(np.max(dt) - np.min(dt)) > 1e-6:
        m_ts = float(np.clip(_theil_sen_slope(dt, y_valid), cfg.slope_min, cfg.slope_max))
        grid = [m_ts, 0.0, -0.5, -1.0, -1.5, -2.0]
        cand_slopes = sorted({float(np.clip(m, cfg.slope_min, cfg.slope_max)) for m in grid})
    else:
        cand_slopes = [0.0]

    best_score = -math.inf
    best_slope = 0.0
    best_intercept = 0.0
    best_tones: list[str] = []
    best_terraces: list[int] = []
    best_resid = np.zeros(n_valid, dtype=float)
    best_delta = np.zeros(n_valid, dtype=float)

    for m in cand_slopes:
        r_m = y_valid - m * dt
        cand_intercepts = [0.0]
        span = float(np.max(r_m) - np.min(r_m))
        if span >= 1.5:
            b_mid = 0.5 * (float(np.percentile(r_m, 95)) + float(np.percentile(r_m, 5)))
            cand_intercepts.append(b_mid)
        for b in cand_intercepts:
            tones_c, terr_c, resid_c, delta_c, ll_c = _viterbi_fixed_trend(dt, y_valid, m, b, cfg)
            if ll_c > best_score:
                best_score = ll_c
                best_slope = m
                best_intercept = b
                best_tones = tones_c
                best_terraces = terr_c
                best_resid = resid_c
                best_delta = delta_c

    # Tone-adjusted Theil-Sen refinement (exact coordinate ascent on (slope, intercept))
    if n_valid >= 3 and float(np.max(dt) - np.min(dt)) > 1e-6:
        means = _build_terrace_means(cfg)
        tone_to_id = {t: idx for idx, t in enumerate(TONE_STATES)}
        for _ in range(cfg.refinement_iters):
            state_mu = np.array(
                [means[d, tone_to_id[t_lbl]] for t_lbl, d in zip(best_tones, best_terraces)],
                dtype=float,
            )
            y_adj = y_valid - state_mu
            m_ref = float(np.clip(_theil_sen_slope(dt, y_adj), cfg.slope_min, cfg.slope_max))
            b_raw = float(np.median(y_adj - m_ref * dt))
            # MAP shrinkage toward 0 intercept (prevents flat all-H/all-L shift)
            prec_data = n_valid / (cfg.sigma_f0**2)
            prec_prior = 1.0 / (cfg.sigma_intercept_prior**2)
            b_map = b_raw * (prec_data / (prec_data + prec_prior))

            improved = False
            for b_cand in (b_map, b_raw, 0.0):
                tones_c, terr_c, resid_c, delta_c, ll_c = _viterbi_fixed_trend(dt, y_valid, m_ref, b_cand, cfg)
                if ll_c > best_score + 1e-9:
                    best_score = ll_c
                    best_slope = m_ref
                    best_intercept = b_cand
                    best_tones = tones_c
                    best_terraces = terr_c
                    best_resid = resid_c
                    best_delta = delta_c
                    improved = True
            if not improved:
                break

    tones_out = [None] * n_total
    terr_out = [None] * n_total
    resid_out = [None] * n_total
    delta_out = [None] * n_total
    for k_pos, orig_i in enumerate(valid_idx):
        i = int(orig_i)
        tones_out[i] = best_tones[k_pos]
        terr_out[i] = int(best_terraces[k_pos])
        resid_out[i] = float(best_resid[k_pos])
        delta_out[i] = float(best_delta[k_pos])

    return {
        "tones": tones_out,
        "terrace_levels": terr_out,
        "slope_st_per_s": float(best_slope),
        "intercept_st": float(best_intercept),
        "f0_resid_st": resid_out,
        "delta_f0_st": delta_out,
        "log_likelihood": float(best_score),
        "times_s": times_all.tolist(),
        "f0_st": [None if not np.isfinite(v) else float(v) for v in f0_all],
    }


def extract_vowel_nuclei_f0(
    wav: np.ndarray,
    sr: int = 16000,
    hop_s: float = 0.01,
) -> list[tuple[float, float]]:
    """Extract speaker-normalized `(time_s, f0_st)` vowel-nucleus observations via Parselmouth.

    Uses Praat's exact timestamp axis (`p.xs()[0]` aligned with `it.xs()[0]`) and 2-pass
    adaptive pitch bounds `[0.55*med, 2.0*med]` to avoid octave-jump and 25 ms offset bugs.
    """
    import parselmouth
    from scipy.signal import find_peaks

    y = np.asarray(wav, dtype=np.float64)
    if y.ndim > 1:
        y = y.mean(axis=1)
    snd = parselmouth.Sound(y, sampling_frequency=float(sr))

    # Pass 1: broad pitch track to estimate speaker median F0
    p1 = snd.to_pitch_ac(time_step=hop_s, pitch_floor=65.0, pitch_ceiling=420.0)
    f1 = p1.selected_array["frequency"]
    v1 = f1[f1 > 0]
    if len(v1) == 0:
        return []
    med_hz = float(np.median(v1))
    floor_hz = max(55.0, 0.55 * med_hz)
    ceil_hz = min(500.0, 2.0 * med_hz)

    # Pass 2: adaptive bounds on Praat's exact time grid
    p2 = snd.to_pitch_ac(time_step=hop_s, pitch_floor=floor_hz, pitch_ceiling=ceil_hz)
    f2 = p2.selected_array["frequency"]
    t_pitch = np.asarray(p2.xs(), dtype=float)
    v2 = f2 > 0
    if not np.any(v2):
        return []
    ref_hz = float(np.median(f2[v2]))
    f0_st = np.full(len(f2), np.nan, dtype=float)
    f0_st[v2] = 12.0 * np.log2(f2[v2] / ref_hz)

    # Intensity peak nuclei aligned in seconds (no unshifted frame-index mismatch)
    it = snd.to_intensity(minimum_pitch=max(75.0, floor_hz), time_step=hop_s)
    iv = it.values[0]
    t_int = np.asarray(it.xs(), dtype=float)
    min_dist = max(1, int(round(0.10 / hop_s)))
    peaks, _ = find_peaks(iv, prominence=2.0, distance=min_dist)

    obs: list[tuple[float, float]] = []
    for pk in peaks:
        t_pk = float(t_int[pk])
        win = (t_pitch >= t_pk - 0.02) & (t_pitch <= t_pk + 0.05)
        vals = f0_st[win]
        vals = vals[np.isfinite(vals)]
        if len(vals) >= 2:
            obs.append((t_pk, float(np.median(vals))))
    return obs


# ---------------------------------------------------------------------------
# 3. Deterministic Akan Surface-Tone Notation Serializer (Unicode & ASCII)
# ---------------------------------------------------------------------------
def find_akan_tbu_positions(text: str) -> list[int]:
    """Return character indices of Akan tone-bearing units (TBUs) in untoned `text`.

    TBUs are:
    - All Akan vowels: `a, e, ɛ, i, o, ɔ, u` (case-insensitive).
    - Syllabic nasals `m, n` (case-insensitive): `m`/`n` that is NOT an onset before a
      vowel and NOT the first letter of a palatal/labialized nasal digraph (`ny`/`nw`)
      immediately preceding a vowel. Examples:
        * `mmofra` -> `[0 ('m'), 2 ('o'), 5 ('a')]`
        * `nnipa`  -> `[0 ('n'), 2 ('i'), 4 ('a')]`
        * `ananse` -> `[0 ('a'), 2 ('a'), 3 ('n'), 5 ('e')]`
        * `aban`   -> `[0 ('a'), 2 ('a'), 3 ('n')]`
        * `nyinaa` -> `[2 ('i'), 4 ('a'), 5 ('a')]`
    """
    positions: list[int] = []
    n = len(text)
    for i, ch in enumerate(text):
        if ch in AKAN_VOWELS:
            positions.append(i)
            continue
        if ch in AKAN_NASALS:
            next_ch = text[i + 1] if i + 1 < n else ""
            # Onset nasal before a vowel is not a TBU
            if next_ch in AKAN_VOWELS:
                continue
            # Palatal/labialized nasal digraphs `ny` / `nw` before a vowel are onsets
            if (
                ch in ("n", "N")
                and next_ch in ("y", "Y", "w", "W")
                and i + 2 < n
                and text[i + 2] in AKAN_VOWELS
            ):
                continue
            positions.append(i)
    return positions


def apply_surface_tones(
    text: str,
    tones: Sequence[str | None],
    *,
    style: str = "unicode",
    strict: bool = False,
) -> str:
    """Deterministically apply surface tones `{"H", "L", "!H"}` to Akan orthography.

    Args:
        text: Untoned Akan/Twi orthography string.
        tones: Sequence of tone labels aligned 1-to-1 with TBUs (`find_akan_tbu_positions`).
            `None` skips marking that TBU.
        style: `"unicode"` (`á/à/áꜜ`, `ɛ́/ɛ̀`, `ɔ́/ɔ̀`, `m̀/ḿ/ǹ/ń`) or
            `"ascii"` (`a:H`, `a:L`, `a:!H`, `ɛ:H`, `m:L`).
        strict: If True, raise `ValueError` when `len(tones) != len(tbu_positions)`.
    """
    if style not in ("unicode", "ascii"):
        raise ValueError(f"Unsupported tone style: {style!r} (expected 'unicode' or 'ascii')")

    # Strip any pre-existing tone marks only? No: preserve caller's exact base text so
    # round-trip `strip_surface_tones(apply_surface_tones(text, tones)) == text` is exact.
    tbu_positions = find_akan_tbu_positions(text)
    if strict and len(tones) != len(tbu_positions):
        raise ValueError(
            f"Tone count ({len(tones)}) does not match Akan TBU count ({len(tbu_positions)}) in {text!r}"
        )

    pos_to_tone: dict[int, str] = {}
    for pos, tone in zip(tbu_positions, tones):
        if tone is None:
            continue
        if tone not in VALID_TONE_LABELS:
            raise ValueError(f"Invalid Akan tone label {tone!r}; expected one of {sorted(VALID_TONE_LABELS)}")
        pos_to_tone[pos] = tone

    out: list[str] = []
    for idx, ch in enumerate(text):
        tone = pos_to_tone.get(idx)
        if tone is None:
            out.append(ch)
            continue
        if style == "ascii":
            out.append(f"{ch}:{tone}")
        else:
            if tone == "H":
                out.append(unicodedata.normalize("NFC", ch + COMBINING_ACUTE))
            elif tone == "L":
                out.append(unicodedata.normalize("NFC", ch + COMBINING_GRAVE))
            else:  # "!H"
                out.append(unicodedata.normalize("NFC", ch + COMBINING_ACUTE) + DOWNSTEP_SIGN)
    return "".join(out)


_ASCII_TONE_TAG_RE = re.compile(r"(?<=[AaEeƐɛIiOoƆɔUuMmNn]):(?:!H|H|L)")


def strip_surface_tones(toned_text: str, *, style: str = "auto") -> str:
    """Invert `apply_surface_tones`, removing Unicode and/or ASCII surface tone marks."""
    if style not in ("auto", "unicode", "ascii"):
        raise ValueError(f"Unsupported strip style: {style!r} (expected 'auto', 'unicode', or 'ascii')")

    text = toned_text
    if style in ("auto", "ascii"):
        text = _ASCII_TONE_TAG_RE.sub("", text)
    if style in ("auto", "unicode"):
        text = text.replace(DOWNSTEP_SIGN, "")
        nfd = unicodedata.normalize("NFD", text)
        stripped = "".join(ch for ch in nfd if ch not in TONE_COMBINING_MARKS)
        text = unicodedata.normalize("NFC", stripped)
    return text


# ---------------------------------------------------------------------------
# 4. Amos Calibration Kit Generator (15 Human-Ceiling + 60-Syllable Template)
# ---------------------------------------------------------------------------
def is_fante_text(text: str) -> bool:
    """Lexical heuristic detector for Fante / Fante-mixed Akan text."""
    return any(pat.search(text) for pat in _FANTE_LEXICAL_PATTERNS)


_LEGIT_TWI_REDUPLICATIONS: frozenset[str] = frozenset(
    {"ahodoɔ", "ne", "baako", "bɔkɔɔ", "bi", "bebree", "kɛseɛ", "nketenkete"}
)


def detect_text_corruptions(text: str) -> list[str]:
    """Identify ASR transcript artifacts / corruptions in a candidate eval sentence."""
    issues: list[str] = []
    if re.search(r"(?:^|\s)[b-df-hj-np-tv-z](?:\s|$)", text, re.IGNORECASE):
        issues.append("stray_single_consonant")
    if re.search(r"([a-zɛɔ])\1{3,}", text, re.IGNORECASE):
        issues.append("elongated_repeated_char")
    for m in re.finditer(r"\b(\w+)\s+\1\b", text, re.IGNORECASE):
        if m.group(1).lower() not in _LEGIT_TWI_REDUPLICATIONS:
            issues.append("duplicated_word_stutter")
            break
    if re.search(r",[^\s]", text):
        issues.append("missing_space_after_comma")
    if re.search(r"\bhy\s+ho\b", text, re.IGNORECASE):
        issues.append("truncated_token")
    if re.search(r"\baberabteɛ\b", text, re.IGNORECASE):
        issues.append("corrupted_spelling_aberabteɛ")
    words = text.split()
    punct_count = len(re.findall(r"[.!?]", text))
    if len(words) >= 24 and punct_count <= 1 and "," not in text:
        issues.append("unpunctuated_run_on")
    return issues


def _select_amos_ceiling_sentences(
    sentences: Sequence[dict[str, Any]],
    target_count: int = 15,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select `target_count` clean, non-Fante, expressive Asante Twi sentences."""
    kept: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    for sent in sentences:
        k = int(sent["k"])
        text = str(sent["text"])
        reasons: list[str] = []
        if k in FANTE_EXCLUDED_K or is_fante_text(text):
            reasons.append("fante_or_fante_mixed")
        if k in FLAT_SPEAKER_EXCLUDED_K:
            reasons.append("flat_real_reference_speaker_lt_8st")
        corruptions = detect_text_corruptions(text)
        if k in CORRUPTED_EXCLUDED_K or corruptions:
            reasons.append(
                "corrupted_transcript"
                + (f":{'+'.join(corruptions)}" if corruptions else "")
            )

        if reasons:
            excluded.append({"k": k, "id": sent.get("id"), "reasons": reasons})
            continue

        loans = sorted({m.group(0).lower() for m in _ENGLISH_LOAN_PATTERN.finditer(text)})
        if k in CORE_EXPRESSIVE_ASANTE_K:
            tier = "core_expressive_asante"
            priority = (0, CORE_EXPRESSIVE_ASANTE_K.index(k))
        elif k in PURE_ASANTE_NO_LOAN_K and not loans:
            tier = "pure_expressive_asante"
            priority = (1, k)
        else:
            tier = "expressive_asante_with_adapted_loan"
            priority = (2, len(loans), k)

        notes: list[str] = []
        if k == 185:
            notes.append("Minor source typo 'Nkamofoɔ' in sentence 1: read naturally as 'Nkramofoɔ'.")
        if loans:
            notes.append(f"Contains natural spoken loanword(s): {', '.join(loans)}.")

        kept.append(
            {
                "_priority": priority,
                "k": k,
                "row": int(sent["row"]),
                "id": str(sent["id"]),
                "text": text,
                "tier": tier,
                "word_count": len(text.split()),
                "estimated_tbu_count": len(find_akan_tbu_positions(text)),
                "loanwords": loans,
                "suggested_filename": f"amos_ceiling_{k:03d}.wav",
                "recording_notes": " ".join(notes) if notes else "Clean pure Asante Twi; read naturally.",
            }
        )

    kept.sort(key=lambda item: item["_priority"])
    selected = kept[:target_count]
    overflow = kept[target_count:]
    for item in overflow:
        excluded.append({"k": item["k"], "id": item["id"], "reasons": ["overflow_beyond_15"]})

    for rec_idx, item in enumerate(selected, start=1):
        item.pop("_priority", None)
        item["recording_index"] = rec_idx

    excluded.sort(key=lambda item: item["k"])
    return selected, excluded


def build_amos_syllable_calibration_template(
    per_tone_count: int = 20,
    wiktionary_entries: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the 60-syllable (`20 H / 20 L / 20 !H`) Wave 2 Step 2.1 calibration template."""
    buckets: tuple[tuple[str, str, str], ...] = (
        (
            "H",
            "cal_H",
            "Select clear High-toned vowel nucleus or syllabic nasal across initial, medial, and phrase-final positions.",
        ),
        (
            "L",
            "cal_L",
            "Select clear Low-toned vowel nucleus or syllabic nasal across initial, medial, and phrase-final positions.",
        ),
        (
            "!H",
            "cal_DH",
            "Select clear non-automatic downstepped High (`!H`); prev_syllable_tone MUST be 'H' or '!H' (never utterance-initial or after 'L').",
        ),
    )

    items: list[dict[str, Any]] = []
    for tone_label, prefix, guidance in buckets:
        for idx in range(1, per_tone_count + 1):
            items.append(
                {
                    "slot_id": f"{prefix}_{idx:02d}",
                    "target_tone_bucket": tone_label,
                    "source_corpus": None,
                    "speaker_id": None,
                    "utterance_id": None,
                    "audio_path": None,
                    "utterance_text": None,
                    "word_text": None,
                    "syllable_text": None,
                    "syllable_index_in_word": None,
                    "syllable_index_in_phrase": None,
                    "start_s": None,
                    "end_s": None,
                    "vowel_nucleus_time_s": None,
                    "f0_st_norm": None,
                    "prev_syllable_tone": None,
                    "wiktionary_reference_ipa": None,
                    "amos_gold_tone": None,
                    "amos_confidence": None,
                    "abstain_reason": None,
                    "notes": guidance,
                }
            )

    wiktionary_seeds: list[dict[str, Any]] = []
    if wiktionary_entries:
        asante_words = [
            e
            for e in wiktionary_entries
            if e.get("dialect") == "Asante"
            and not str(e.get("orthography", "")).startswith("-")
            and not str(e.get("orthography", "")).endswith("-")
            and len(str(e.get("orthography", ""))) > 1
        ]
        # Prioritize entries containing !H so all 3 tones are illustrated, then representative words
        downstep_seeds = [e for e in asante_words if "!H" in e.get("tone_sequence", [])]
        other_seeds = [e for e in asante_words if "!H" not in e.get("tone_sequence", [])]
        for entry in (downstep_seeds + other_seeds)[:12]:
            wiktionary_seeds.append(
                {
                    "orthography": entry["orthography"],
                    "ipa_toned": entry["ipa_toned"],
                    "tone_sequence": entry["tone_sequence"],
                    "qualifier": entry.get("qualifier"),
                }
            )

    return {
        "schema_version": "1.0",
        "purpose": (
            "60-syllable native Asante Twi calibration set (20 H, 20 L, 20 !H) for Wave 2 "
            "Step 2.1 calibration of ToneCL, AfriHuBERT vowel probe, and 3-state Akan Viterbi HMM."
        ),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_syllables": per_tone_count * len(buckets),
        "target_counts": {"H": per_tone_count, "L": per_tone_count, "!H": per_tone_count},
        "allowed_labels": list(TONE_STATES),
        "allowed_confidence_levels": ["high", "medium", "low"],
        "allowed_abstain_reasons": ["unvoiced", "unclear", "clipped", "dialect_mismatch"],
        "label_definitions": {
            "H": "High surface tone at the phrase's current H-terrace level.",
            "L": "Low surface tone below the phrase's H-terrace.",
            "!H": (
                "Non-automatic downstepped High tone: occurs only after H or !H "
                "(never utterance-initial, never immediately after L), drops ~1.5-2.0 st "
                "below the preceding H while staying above L, and resets the phrase's "
                "H-terrace ceiling downward for subsequent H tones."
            ),
        },
        "recommended_audio_sources": [
            "amos_human_ceiling_15 (native Asante anchor recordings)",
            "waxal_twi_clean (Speakers 1-4 studio Asante Twi)",
            "BibleTTS Asante Twi (studio single narrator)",
            "new-twi-tts-aligned-ipa (top-10 clean ECAPA pseudo-speakers)",
        ],
        "wave2_kill_gate": "Kill-Gate 2.1: >=85% syllable tone accuracy on a held-out 100-syllable Amos validation set.",
        "wiktionary_seed_examples": wiktionary_seeds,
        "field_schema": {
            "slot_id": "Unique slot identifier (cal_H_01..20, cal_L_01..20, cal_DH_01..20).",
            "target_tone_bucket": "Stratification target bucket ('H', 'L', or '!H').",
            "source_corpus": "Origin corpus name (e.g., 'amos_human_ceiling_15', 'waxal_twi_clean').",
            "speaker_id": "Speaker identifier.",
            "utterance_id": "Utterance ID matching the source manifest.",
            "audio_path": "Relative or absolute path to the source WAV clip.",
            "utterance_text": "Full untoned Asante Twi utterance text.",
            "word_text": "Target word containing the syllable.",
            "syllable_text": "Orthographic or IPA syllable string being labeled.",
            "syllable_index_in_word": "0-indexed TBU position inside word_text.",
            "syllable_index_in_phrase": "0-indexed TBU position inside the prosodic phrase.",
            "start_s": "Forced-aligned syllable start time in seconds.",
            "end_s": "Forced-aligned syllable end time in seconds.",
            "vowel_nucleus_time_s": "Vowel-nucleus / syllabic-nasal F0 sample timestamp in seconds.",
            "f0_st_norm": "Speaker-normalized F0 in semitones at vowel_nucleus_time_s.",
            "prev_syllable_tone": "Previous syllable tone ('H', 'L', '!H', or None if phrase-initial).",
            "wiktionary_reference_ipa": "Optional matching Wiktionary IPA entry for lexical cross-check.",
            "amos_gold_tone": "Amos's verified surface tone label ('H', 'L', or '!H').",
            "amos_confidence": "Labeler confidence ('high', 'medium', or 'low').",
            "abstain_reason": "Optional reason if skipping this slot (null when labeled).",
            "notes": "Context or phonological guidance.",
        },
        "items": items,
    }


def export_amos_calibration_kit(
    eval_sentences_path: Path | str = DEFAULT_EVAL_SENTENCES,
    ceiling_output_path: Path | str = DEFAULT_AMOS_CEILING_JSON,
    template_output_path: Path | str = DEFAULT_AMOS_TEMPLATE_JSON,
    *,
    wiktionary_json_path: Path | str | None = DEFAULT_WIKTIONARY_JSON,
    target_sentence_count: int = 15,
    per_tone_syllables: int = 20,
) -> dict[str, Any]:
    """Generate both Amos calibration artifacts from `eval_sentences_30.json`.

    Writes:
    1. `ceiling_output_path` (`amos_human_ceiling_15.json`): 15 clean, non-Fante,
       expressive Asante Twi sentences for a ~10-minute native human ceiling baseline.
    2. `template_output_path` (`amos_syllable_calibration_template.json`): 60-syllable
       (`20 H`, `20 L`, `20 !H`) schema for Wave 2 Step 2.1 `ToneCL`/`AfriHuBERT` calibration.
    """
    src_path = Path(eval_sentences_path)
    sentences = json.loads(src_path.read_text(encoding="utf-8"))
    if not isinstance(sentences, list) or not sentences:
        raise ValueError(f"Expected non-empty sentence list in {src_path}")

    selected, excluded = _select_amos_ceiling_sentences(sentences, target_count=target_sentence_count)
    if len(selected) != target_sentence_count:
        raise ValueError(
            f"Requested {target_sentence_count} clean Asante sentences, but only {len(selected)} passed filtering."
        )

    try:
        source_eval_label = str(src_path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        source_eval_label = str(src_path)

    ceiling_payload: dict[str, Any] = {
        "schema_version": "1.0",
        "purpose": (
            "15 clean, non-Fante, expressive Asante Twi sentences from eval_sentences_30.json "
            "for Amos to record a ~10-minute true native human ceiling baseline."
        ),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_eval_file": source_eval_label,
        "selection_summary": {
            "source_count": len(sentences),
            "selected_count": len(selected),
            "excluded_count": len(excluded),
            "selected_ks": [s["k"] for s in selected],
            "excluded_fante_ks": sorted(FANTE_EXCLUDED_K),
            "excluded_flat_speaker_ks": sorted(FLAT_SPEAKER_EXCLUDED_K),
            "excluded_corrupted_ks": sorted(CORRUPTED_EXCLUDED_K),
            "total_estimated_tbus": sum(s["estimated_tbu_count"] for s in selected),
            "total_words": sum(s["word_count"] for s in selected),
        },
        "recording_protocol": {
            "target_format": "Mono WAV, 24 kHz or 48 kHz, 16-bit PCM (uncompressed)",
            "environment": "Quiet indoor room, consistent mic distance, no aggressive noise gate",
            "speaking_style": "Natural conversational Asante Twi (~4.3-5.5 syllables/s), clear sentence pauses, no Bible/oratorical cadence",
            "estimated_session_minutes": 10,
            "file_naming": "Save each take using each item's `suggested_filename` (e.g. amos_ceiling_100.wav)",
        },
        "sentences": selected,
        "excluded_audit": excluded,
    }

    wikt_entries: list[dict[str, Any]] | None = None
    if wiktionary_json_path is not None:
        wp = Path(wiktionary_json_path)
        if wp.exists():
            try:
                wdata = json.loads(wp.read_text(encoding="utf-8"))
                wikt_entries = wdata.get("entries") or None
            except Exception:
                wikt_entries = None

    template_payload = build_amos_syllable_calibration_template(
        per_tone_count=per_tone_syllables,
        wiktionary_entries=wikt_entries,
    )

    write_json_atomic(ceiling_output_path, ceiling_payload)
    write_json_atomic(template_output_path, template_payload)

    return {
        "ceiling_path": str(ceiling_output_path),
        "template_path": str(template_output_path),
        "ceiling": ceiling_payload,
        "template": template_payload,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Wave 2 Acoustic Pseudo-Tone Distillation Bootstrap Kit for Asante Twi."
    )
    parser.add_argument(
        "--fetch-wiktionary",
        action="store_true",
        help="Fetch English Wiktionary Akan IPA tone lexicon and save to JSON.",
    )
    parser.add_argument(
        "--wiktionary-out",
        type=Path,
        default=DEFAULT_WIKTIONARY_JSON,
        help="Output path for Wiktionary Akan tones JSON.",
    )
    parser.add_argument(
        "--delay-s",
        type=float,
        default=0.6,
        help="Polite delay in seconds between Wiktionary API requests.",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Optional cap on Wiktionary category pages to fetch (for smoke tests).",
    )
    parser.add_argument(
        "--export-calibration",
        action="store_true",
        help="Generate Amos 15-sentence human ceiling & 60-syllable calibration template JSONs.",
    )
    parser.add_argument(
        "--eval-sentences",
        type=Path,
        default=DEFAULT_EVAL_SENTENCES,
        help="Input eval_sentences_30.json path.",
    )
    parser.add_argument(
        "--ceiling-out",
        type=Path,
        default=DEFAULT_AMOS_CEILING_JSON,
        help="Output path for amos_human_ceiling_15.json.",
    )
    parser.add_argument(
        "--template-out",
        type=Path,
        default=DEFAULT_AMOS_TEMPLATE_JSON,
        help="Output path for amos_syllable_calibration_template.json.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if not args.fetch_wiktionary and not args.export_calibration:
        parser.print_help()
        return 0

    exit_code = 0
    if args.fetch_wiktionary:
        res = fetch_wiktionary_akan_tones(
            output_path=args.wiktionary_out,
            delay_s=args.delay_s,
            max_pages=args.max_pages,
            raise_on_error=False,
        )
        if res.get("ok"):
            print(
                f"[wiktionary] OK: scanned {res['pages_scanned']} pages, "
                f"{res['pages_with_tones']} with tones, {res['entry_count']} entries "
                f"({res['unique_orthographies']} unique orthographies) -> {args.wiktionary_out}"
            )
            print(f"[wiktionary] dialects: {res['dialect_counts']}")
            print(f"[wiktionary] tones: {res['tone_symbol_counts']}")
        else:
            print(f"[wiktionary] OFFLINE/ERROR: {res.get('error')}")
            exit_code = 1

    if args.export_calibration:
        kit = export_amos_calibration_kit(
            eval_sentences_path=args.eval_sentences,
            ceiling_output_path=args.ceiling_out,
            template_output_path=args.template_out,
            wiktionary_json_path=args.wiktionary_out,
        )
        csum = kit["ceiling"]["selection_summary"]
        print(
            f"[calibration] ceiling: {csum['selected_count']}/{csum['source_count']} clean Asante sentences "
            f"(ks={csum['selected_ks']}) -> {args.ceiling_out}"
        )
        print(
            f"[calibration] template: {kit['template']['total_syllables']} slots "
            f"({kit['template']['target_counts']}) -> {args.template_out}"
        )

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
