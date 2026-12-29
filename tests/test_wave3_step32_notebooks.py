"""Static, real-argparse CLI, and isolated-exec guardrail tests for Stage 3.2 Colab notebooks.

Audits BOTH Stage 3.2 notebooks without requiring GPU or Google Drive:
  - `stage3_wave3_step32a_vrpo_pairs_colab.ipynb` (L4-24GB, 12 cells)
  - `stage3_wave3_step32b_vrpo_train_colab.ipynb` (A100-40GB, 12 cells)

Verifies:
  1. Valid nbformat v4 schema, exact 12-cell layout, GPU metadata, and clean `ast.parse` / `compile`
     on every code cell.
  2. Verbatim CLI flag compliance against REAL `argparse` parsers in:
       `wave3_vrpo_pairs.py`, `wave3_vrpo_train.py`, `wave3_bo8_worker.py`,
       `wave3_score_batch.py`, `wave2_toned_tts.py`, and `wave2_tone_tagger.py`.
  3. Isolated-exec Cell 0 guard tests: 10 read-only upstream Drive roots (all 9 Stage 3.1 roots
     + `wave3_rl/step31_verifier_raft`), writable isolation to `wave3_rl/step32_vrpo`,
     `DENOISE is False`, generous CU caps (`>= 12.0` / `>= 14.0`), `AUTO_DISCONNECT is True`,
     and pinned SHA-256 constants (`raft_s200` + `raft_soup`).
  4. Step 3.2a commit-marker ordering (`chunk_XXX_pair_summary.json` written LAST), isolated-exec
     `_chunk_drive_outputs_complete` validation of paired `(w, l)` `.npy` tokens, unsplit ref
     invariant (full-text `tone_tagger_v3 --emit-downstep off` BEFORE `ensure_single_sentence_ref`),
     bounded non-WAXAL Asante tagging (`4..40` words, cap `2500`, `seed=42`), and optional
     `human_ear_ab.jsonl` auto-attachment.
  5. Step 3.2b 3-tier base staging, `BACKBONE_PYTHON` execution of `train-vrpo`, distinct SHA-256
     anti-aliasing across `raft_s200` / `vrpo_s100` / `vrpo_s200` / `vrpo_s300` / soups,
     conditional `vrpo_s100` + `vrpo_soup_raft` + `vrpo_soup_armd` (BOTH Eval-30 & CF-40),
     7 matched ear-check WAVs for best single + best soup, winner checkpoint archive, and
     `runtime.unassign()` auto-disconnect in both notebooks.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import sys
from pathlib import Path
from typing import Any

import nbformat
import numpy as np
import pytest

WORKTREE_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = WORKTREE_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import wave2_tone_tagger as W2TT  # noqa: E402
import wave2_toned_tts as W2  # noqa: E402
import wave3_bo8_worker as W3W  # noqa: E402
import wave3_score_batch as W3S  # noqa: E402
import wave3_vrpo_pairs as W3P  # noqa: E402
import wave3_vrpo_train as W3T  # noqa: E402


NB_32A_NAME = "stage3_wave3_step32a_vrpo_pairs_colab.ipynb"
NB_32B_NAME = "stage3_wave3_step32b_vrpo_train_colab.ipynb"
NB_32C_NAME = "stage3_wave3_step32c_vrpo_train_colab.ipynb"

EXPECTED_RAFT_S200_SHA256 = "a8d507944d30aa53947eae5ecd7c62bdf884a8ec2640b5f767db72c2e8fd1a60"
EXPECTED_RAFT_SOUP_SHA256 = "f62302c87d6b9346ac6e6063b74b189fb08ef816029cc1e9ef2243ba420315e0"

EXPECTED_10_RO_SUFFIXES = (
    "wave3_rl/step31_verifier_raft",
    "wave3_rl/step30_bo8_gate",
    "wave2_tone/tts_v22_adapt400",
    "wave2_tone/tts_v2_sweetspot",
    "wave2_tone/tts_v2_exposure",
    "wave2_tone/tts_oracle_probe",
    "wave2_tone/tone_tagger_v3",
    "wave2_tone/step21_extractor_v2",
    "wave1_omnivoice",
    "refs",
)
EXPECTED_11_RO_SUFFIXES_32C = (
    "wave3_rl/step32_vrpo",
    *EXPECTED_10_RO_SUFFIXES,
)


# ---------------------------------------------------------------------------
# Helpers: Notebook Loading & AST Command Extraction + Real Argparse Introspection
# ---------------------------------------------------------------------------
def _load_nb(nb_name: str) -> tuple[dict[str, Any], nbformat.NotebookNode]:
    nb_path = WORKTREE_ROOT / nb_name
    assert nb_path.is_file(), f"Missing notebook: {nb_path}"
    raw_text = nb_path.read_text(encoding="utf-8")
    nb_json = json.loads(raw_text)
    nb = nbformat.reads(raw_text, as_version=4)
    return nb_json, nb


def _code_cells_by_id(nb_name: str) -> dict[str, str]:
    _, nb = _load_nb(nb_name)
    return {
        str(c.get("id") or f"cell_{idx}"): c.source
        for idx, c in enumerate(nb.cells)
        if c.cell_type == "code"
    }


def _script_parsers() -> dict[str, argparse.ArgumentParser]:
    return {
        "scripts/wave3_vrpo_pairs.py": W3P.build_arg_parser(),
        "scripts/wave3_vrpo_train.py": W3T.build_parser(),
        "scripts/wave3_bo8_worker.py": W3W.build_arg_parser(),
        "scripts/wave3_score_batch.py": W3S.build_arg_parser(),
        "scripts/wave2_toned_tts.py": W2.build_parser(),
        "scripts/wave2_tone_tagger.py": W2TT.build_arg_parser(),
    }


def _get_subparser(parser: argparse.ArgumentParser, subcmd: str | None) -> argparse.ArgumentParser:
    if subcmd is None:
        return parser
    for act in parser._actions:
        if isinstance(act, argparse._SubParsersAction):
            assert subcmd in act.choices, f"Unknown subcommand {subcmd!r}; valid={sorted(act.choices.keys())}"
            return act.choices[subcmd]
    raise AssertionError(f"Parser has no subparsers but subcommand {subcmd!r} was given")


def _extract_list_literal_tokens(node: ast.AST) -> list[str | None]:
    """Return list of string literal elements (`None` for non-literal expressions like variables)."""
    if not isinstance(node, (ast.List, ast.Tuple)):
        return []
    out: list[str | None] = []
    for elt in node.elts:
        if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
            out.append(elt.value)
        else:
            out.append(None)
    return out


def _collect_script_cli_invocations(nb_name: str) -> list[dict[str, Any]]:
    """Extract every `scripts/*.py` CLI invocation (base list + `.extend` + `.append` + flag maps) via AST."""
    parsers = _script_parsers()
    cells = _code_cells_by_id(nb_name)
    invocations: list[dict[str, Any]] = []

    for cid, src in cells.items():
        tree = ast.parse(src, filename=f"{nb_name}#{cid}")

        # Track string-tuple dictionaries (e.g. ARM_SUMMARY_FLAGS) for summarize-step32
        flag_dicts: dict[str, list[tuple[str, str | None]]] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if isinstance(node.value, ast.Dict):
                    pairs: list[tuple[str, str | None]] = []
                    for val in node.value.values:
                        for tok in _extract_list_literal_tokens(val):
                            if tok and tok.startswith("--"):
                                pairs.append((tok, None))
                    if pairs:
                        flag_dicts[node.targets[0].id] = pairs

        # 1. Track named command list variables (e.g. `train_cmd = [...]`, `mine_cmd.extend([...])`)
        var_cmds: dict[str, dict[str, Any]] = {}

        def _maybe_register_list(name: str | None, toks: list[str | None]) -> dict[str, Any] | None:
            script_idx = next(
                (i for i, t in enumerate(toks) if isinstance(t, str) and t in parsers),
                None,
            )
            if script_idx is None:
                return None
            script = toks[script_idx]
            assert script is not None
            rest = toks[script_idx + 1 :]
            # Detect subcommand if parser uses subparsers
            has_sub = any(isinstance(a, argparse._SubParsersAction) for a in parsers[script]._actions)
            subcmd: str | None = None
            arg_tokens = rest
            if has_sub:
                assert rest and isinstance(rest[0], str) and not rest[0].startswith("-"), (
                    f"{nb_name}#{cid}: missing subcommand for {script}"
                )
                subcmd = rest[0]
                arg_tokens = rest[1:]
            rec = {
                "notebook": nb_name,
                "cell_id": cid,
                "var_name": name,
                "script": script,
                "subcmd": subcmd,
                "segments": [arg_tokens],
            }
            if name is not None:
                var_cmds[name] = rec
            invocations.append(rec)
            return rec

        # Walk statements in order to capture assignments, extends, appends, and inline subprocess.run([...])
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                toks = _extract_list_literal_tokens(node.value)
                if toks:
                    _maybe_register_list(node.targets[0].id, toks)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                # Inline subprocess.run([...])
                if (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "subprocess"
                    and node.func.attr == "run"
                    and node.args
                ):
                    toks = _extract_list_literal_tokens(node.args[0])
                    if toks:
                        _maybe_register_list(None, toks)
                # Mutating cmd.extend([...]) or cmd.append("--flag")
                elif isinstance(node.func.value, ast.Name) and node.func.value.id in var_cmds:
                    rec = var_cmds[node.func.value.id]
                    if node.func.attr == "extend" and node.args:
                        ext_toks = _extract_list_literal_tokens(node.args[0])
                        if ext_toks:
                            rec["segments"].append(ext_toks)
                    elif node.func.attr == "append" and node.args:
                        arg0 = node.args[0]
                        if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                            rec["segments"].append([arg0.value])

        # Attach any flag dictionary iterated into a command list (e.g. ARM_SUMMARY_FLAGS -> sum_cmd)
        for node in ast.walk(tree):
            if isinstance(node, ast.For) and isinstance(node.iter, ast.Call):
                if (
                    isinstance(node.iter.func, ast.Attribute)
                    and node.iter.func.attr == "items"
                    and isinstance(node.iter.func.value, ast.Name)
                    and node.iter.func.value.id in flag_dicts
                ):
                    dname = node.iter.func.value.id
                    for subnode in ast.walk(node):
                        if (
                            isinstance(subnode, ast.Call)
                            and isinstance(subnode.func, ast.Attribute)
                            and subnode.func.attr == "extend"
                            and isinstance(subnode.func.value, ast.Name)
                            and subnode.func.value.id in var_cmds
                        ):
                            rec = var_cmds[subnode.func.value.id]
                            for flg, _ in flag_dicts[dname]:
                                rec["segments"].append([flg, None])
                            break

    return invocations


def _validate_invocation_against_real_argparse(inv: dict[str, Any]) -> int:
    """Validate every flag and literal choice in `inv` against the real script's ArgumentParser.

    Returns the count of verified `--flag` usages in this invocation.
    """
    parsers = _script_parsers()
    subp = _get_subparser(parsers[inv["script"]], inv["subcmd"])
    opt_actions = subp._option_string_actions
    verified_flags = 0

    for seg in inv["segments"]:
        i = 0
        while i < len(seg):
            tok = seg[i]
            if isinstance(tok, str) and tok.startswith("-"):
                assert tok in opt_actions, (
                    f"CLI flag mismatch in {inv['notebook']}#{inv['cell_id']} "
                    f"({inv['script']} {inv['subcmd'] or ''}): unknown flag {tok!r}; "
                    f"valid={sorted(opt_actions.keys())}"
                )
                act = opt_actions[tok]
                verified_flags += 1
                is_bool_flag = isinstance(act, (argparse._StoreTrueAction, argparse._StoreFalseAction, argparse._StoreConstAction))
                if is_bool_flag:
                    # Next token (if any) must either not exist or be another flag
                    if i + 1 < len(seg) and seg[i + 1] is not None:
                        assert str(seg[i + 1]).startswith("-"), (
                            f"Boolean flag {tok!r} in {inv['notebook']}#{inv['cell_id']} "
                            f"unexpectedly followed by value {seg[i + 1]!r}"
                        )
                    i += 1
                else:
                    assert i + 1 < len(seg), (
                        f"Value-taking flag {tok!r} in {inv['notebook']}#{inv['cell_id']} missing value"
                    )
                    val = seg[i + 1]
                    if val is not None and act.choices is not None:
                        valid_strs = {str(c) for c in act.choices}
                        assert val in valid_strs, (
                            f"Flag {tok!r}={val!r} in {inv['notebook']}#{inv['cell_id']} "
                            f"not in argparse choices {sorted(valid_strs)}"
                        )
                    i += 2
            else:
                i += 1

    return verified_flags


# ===========================================================================
# 1. Structure, nbformat v4 Validation, AST Parse & Compile on BOTH Notebooks
# ===========================================================================
@pytest.mark.parametrize(
    "nb_name,expected_gpu",
    [
        (NB_32A_NAME, "L4"),
        (NB_32B_NAME, "A100"),
        (NB_32C_NAME, "A100"),
    ],
)
def test_step32_notebooks_valid_nbformat_v4_12_cells_and_ast_compile(nb_name: str, expected_gpu: str):
    nb_json, nb = _load_nb(nb_name)
    nbformat.validate(nb)

    assert nb.nbformat == 4
    assert len(nb.cells) == 12, f"{nb_name}: expected exactly 12 cells, got {len(nb.cells)}"
    assert nb_json["metadata"]["accelerator"] == "GPU"
    assert nb_json["metadata"]["colab"]["gpuType"] == expected_gpu

    md_cells = [c for c in nb.cells if c.cell_type == "markdown"]
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(md_cells) == 6
    assert len(code_cells) == 6

    for idx, cell in enumerate(code_cells):
        ast.parse(cell.source, filename=f"{nb_name}#code_{idx}")
        compile(cell.source, f"{nb_name}#code_{idx}", "exec")


# ===========================================================================
# 2. Verbatim CLI Flag Audit Against REAL Argparse Across BOTH Notebooks
# ===========================================================================
def test_step32_notebooks_all_cli_flags_match_real_argparse_verbatim():
    inv_32a = _collect_script_cli_invocations(NB_32A_NAME)
    inv_32b = _collect_script_cli_invocations(NB_32B_NAME)
    inv_32c = _collect_script_cli_invocations(NB_32C_NAME)
    all_invs = [*inv_32a, *inv_32b, *inv_32c]

    assert len(inv_32a) >= 12, f"Expected >= 12 script CLI calls in 3.2a, found {len(inv_32a)}"
    assert len(inv_32b) >= 10, f"Expected >= 10 script CLI calls in 3.2b, found {len(inv_32b)}"
    assert len(inv_32c) >= 10, f"Expected >= 10 script CLI calls in 3.2c, found {len(inv_32c)}"

    total_flags_verified = 0
    seen_commands: set[tuple[str, str | None]] = set()
    for inv in all_invs:
        n_flags = _validate_invocation_against_real_argparse(inv)
        assert n_flags >= 1, f"CLI call {inv['script']} {inv['subcmd']} had 0 flags"
        total_flags_verified += n_flags
        seen_commands.add((inv["script"], inv["subcmd"]))

    # Confirm every required Stage 3.2 CLI command is present and audited
    required_commands = {
        ("scripts/wave3_vrpo_pairs.py", "build-pair-prompt-pool"),
        ("scripts/wave3_vrpo_pairs.py", "build-pair-rollout-manifest"),
        ("scripts/wave3_vrpo_pairs.py", "mine-contrastive-pairs"),
        ("scripts/wave3_vrpo_pairs.py", "pack-vrpo-pairs"),
        ("scripts/wave3_vrpo_pairs.py", "verify-vrpo-pairs"),
        ("scripts/wave3_vrpo_pairs.py", "summarize-step32"),
        ("scripts/wave3_vrpo_train.py", "extract-ckpt-from-tar"),
        ("scripts/wave3_vrpo_train.py", "train-vrpo"),
        ("scripts/wave3_bo8_worker.py", None),
        ("scripts/wave3_score_batch.py", "score-raft-rollouts"),
        ("scripts/wave3_score_batch.py", "score-bo8"),
        ("scripts/wave3_score_batch.py", "score-cf40"),
        ("scripts/wave2_toned_tts.py", "install-py313-patch"),
        ("scripts/wave2_toned_tts.py", "rewrite-token-shards"),
        ("scripts/wave2_toned_tts.py", "build-counterfactual-prompts"),
        ("scripts/wave2_toned_tts.py", "merge-checkpoints"),
        ("scripts/wave2_tone_tagger.py", "infer"),
    }
    missing = required_commands - seen_commands
    assert not missing, f"Missing expected CLI command invocations across Stage 3.2 notebooks: {sorted(missing)}"
    assert total_flags_verified >= 180, f"Expected >= 180 verified CLI flags, got {total_flags_verified}"


# ===========================================================================
# 3. Isolated-Exec Cell 0 Guard Tests (10 Read-Only Roots, CU Caps, DENOISE, Locks)
# ===========================================================================
@pytest.mark.parametrize(
    "nb_name,expected_cu_cap,expected_ledger,min_cu_cap",
    [
        (NB_32A_NAME, 12.0, "cu_ledger_32a.json", 12.0),
        (NB_32B_NAME, 14.0, "cu_ledger_32b.json", 14.0),
    ],
)
def test_step32_cell0_isolated_exec_10_readonly_roots_cu_caps_and_locks(
    nb_name: str,
    expected_cu_cap: float,
    expected_ledger: str,
    min_cu_cap: float,
):
    cells = _code_cells_by_id(nb_name)
    all_code = "\n".join(cells.values())
    cell0_src = next(iter(cells.values()))

    ns: dict[str, Any] = {}
    exec(compile(cell0_src, f"{nb_name}#cell0", "exec"), ns)

    # 10 strictly read-only upstream Drive roots (all 9 Stage 3.1 + step31_verifier_raft)
    ro_roots = ns["READONLY_DRIVE_ROOTS"]
    assert len(ro_roots) == 10
    assert "assert len(READONLY_DRIVE_ROOTS) == 10" in cell0_src
    for suf in EXPECTED_10_RO_SUFFIXES:
        assert any(r.endswith(suf) for r in ro_roots), f"{nb_name}: missing read-only root {suf!r}"

    # Every single read-only root MUST raise PermissionError on attempted write
    for ro in ro_roots:
        with pytest.raises(PermissionError):
            ns["_assert_not_readonly_drive_write"](f"{ro}/forbidden_write.json")
        with pytest.raises(PermissionError):
            ns["_assert_not_readonly_drive_write"](f"{ro}/nested/dir/bad.tar")

    # Writable root MUST be isolated to wave3_rl/step32_vrpo and permitted
    assert ns["DRIVE_OUT"].endswith("wave3_rl/step32_vrpo")
    ns["_assert_not_readonly_drive_write"](f"{ns['DRIVE_OUT']}/allowed.json")

    # Core locked parameters
    assert ns["DENOISE"] is False
    assert ns["OMNIVOICE_GIT_REF"] == "e3c7218c3b"
    assert ns["BRANCH"] == "stage3-wave3-rl"
    assert ns["AUTO_DISCONNECT"] is True
    assert ns["CU_CAP"] == pytest.approx(expected_cu_cap)
    assert ns["CU_CAP"] >= min_cu_cap
    assert ns["LEDGER_FILENAME"] == expected_ledger
    assert ns["BASE_CKPT_CHOICE"] == "raft_s200"
    assert ns["RAFT_S200_SHA256"] == EXPECTED_RAFT_S200_SHA256
    assert ns["RAFT_SOUP_SHA256"] == EXPECTED_RAFT_SOUP_SHA256
    assert ns["RAFT_S200_TAR_MEMBER_PREFIX"] == "checkpoint-200"
    assert "runtime.unassign()" in all_code
    assert "install-py313-patch" in all_code

    if nb_name == NB_32A_NAME:
        assert ns["FINAL_PACK_RESERVE_CU"] == pytest.approx(0.50)
        assert ns["N_PROMPTS"] == 400
        assert ns["K_ROLLOUTS"] == 6
        assert ns["CHUNK_SIZE"] == 50
        assert ns["PROMPT_SEED"] == 20261232
        assert ns["ROLLOUT_BASE_SEED"] == 32000
        assert ns["SECONDARY_ASR"] == "none"
        assert ns["EXTRA_ASANTE_MIN_WORDS"] == 4
        assert ns["EXTRA_ASANTE_MAX_WORDS"] == 40
        assert ns["EXTRA_ASANTE_TAG_CAP"] == 2500
        assert ns["EXTRA_ASANTE_SAMPLE_SEED"] == 42
        assert ns["DRIVE_CACHED_RAFT_S200"].endswith("wave3_rl/step32_vrpo/base_ckpt/raft_s200")
        assert ns["DRIVE_EAR_PAIRS_JSONL"].endswith("wave3_rl/step32_vrpo/ear_pairs/human_ear_ab.jsonl")
    else:
        assert ns["TRAIN_EVAL_RESERVE_CU"] == pytest.approx(2.0)
        assert ns["SOUP_MIN_HEADROOM_CU"] == pytest.approx(0.80)
        assert ns["STEPS"] == 300
        assert ns["SAVE_STEPS"] == 100
        assert ns["GRAD_ACCUM"] == 4
        assert ns["BETA"] == pytest.approx(2.0)
        assert ns["N_T"] == 4
        assert ns["LAMBDA_NLL"] == pytest.approx(0.20)
        assert ns["LR"] == pytest.approx(2e-5)
        assert ns["LORA_R"] == 16
        assert ns["LORA_ALPHA"] == 32
        assert ns["LORA_DROPOUT"] == pytest.approx(0.0)
        assert ns["EAR_CHECK_KS"] == (100, 106, 172, 182, 189, 124, 11)


# ===========================================================================
# 4. Step 3.2a Commit-Marker Ordering & Isolated-Exec Chunk Durability Tests
# ===========================================================================
def test_step32a_commit_marker_ordering_and_paired_token_durability(tmp_path: Path):
    cells = _code_cells_by_id(NB_32A_NAME)
    cell4 = cells["code-32a-step4"]
    cell5 = cells["code-32a-step5"]

    # Static commit-marker ordering check: pair_summary MUST be written STRICTLY LAST after all chunk files & .npy
    idx_tok_copy = cell4.index("copy_file_atomic(src_tok, dst_tok)")
    idx_all_csv = cell4.index('_write_csv_atomic(dp["all_csv"]')
    idx_tel = cell4.index('write_text_atomic(\n        dp["telemetry"]')
    idx_pairs = cell4.index('write_text_atomic(\n        dp["mined_pairs"]')
    idx_ptok_json = cell4.index('dp["paired_tokens_json"]')
    idx_wsum = cell4.index('dp["worker_summary"]')
    idx_ssum = cell4.index('dp["score_summary"]')
    idx_commit = cell4.index('write_json_atomic(dp["pair_summary"], pdoc_commit)')

    for prior_idx in (idx_tok_copy, idx_all_csv, idx_tel, idx_pairs, idx_ptok_json, idx_wsum, idx_ssum):
        assert prior_idx < idx_commit, "Commit marker chunk_XXX_pair_summary.json MUST be written strictly LAST"

    # Never sync raw WAVs; delete local WAVs and unpaired .npy files; auto-attach human_ear_ab.jsonl
    assert "sync_dir_atomic(LOCAL_WAV_DIR" not in cell4
    assert "sync_dir_atomic(LOCAL_WAV_DIR" not in cell5
    assert "Path(wp).unlink(missing_ok=True)" in cell4
    assert "Path(tp).unlink(missing_ok=True)" in cell4
    assert "DRIVE_EAR_PAIRS_JSONL" in cell4 and '"--ear-pairs-jsonl"' in cell4
    assert "pack-vrpo-pairs" in cell5 and "verify-vrpo-pairs" in cell5

    # Extract & execute actual _chunk_drive_paths & _chunk_drive_outputs_complete from Cell 4 AST
    tree = ast.parse(cell4)
    fn_nodes = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in ("_chunk_drive_paths", "_chunk_drive_outputs_complete")
    ]
    assert len(fn_nodes) == 2
    mod = ast.Module(body=fn_nodes, type_ignores=[])
    drive_chunks = tmp_path / "drive_chunks"
    ns: dict[str, Any] = {
        "json": json,
        "Path": Path,
        "W2": W2,
        "W3W": W3W,
        "DRIVE_CHUNKS_DIR": str(drive_chunks),
    }
    exec(compile(mod, "cell4_durability", "exec"), ns)
    check_complete = ns["_chunk_drive_outputs_complete"]

    # Missing chunk -> False
    assert check_complete(0) is False

    # Populate all chunk files EXCEPT commit marker -> MUST still be False
    cdir = drive_chunks / "chunk_000"
    tok_dir = cdir / "paired_tokens"
    tok_dir.mkdir(parents=True, exist_ok=True)
    w_arr = np.full((8, 70), 12, dtype=np.int16)
    l_arr = np.full((8, 72), 34, dtype=np.int16)
    np.save(tok_dir / "vrpo_p0001_s0.npy", w_arr)
    np.save(tok_dir / "vrpo_p0001_s3.npy", l_arr)

    with open(cdir / "chunk_000_all_candidates.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["job_id", "prompt_id"])
        w.writeheader()
        w.writerow({"job_id": "vrpo_p0001_s0", "prompt_id": "vrpo_p0001"})
        w.writerow({"job_id": "vrpo_p0001_s3", "prompt_id": "vrpo_p0001"})
    (cdir / "chunk_000_score_summary.json").write_text(
        json.dumps({"n_prompts": 1, "n_candidates": 6}), encoding="utf-8"
    )
    (cdir / "chunk_000_worker_summary.json").write_text(
        json.dumps({"n_total": 6, "n_completed": 6}), encoding="utf-8"
    )
    W2.write_jsonl_atomic(
        cdir / "chunk_000_telemetry.jsonl",
        [
            {"job_id": "vrpo_p0001_s0", "status": "ok"},
            {"job_id": "vrpo_p0001_s3", "status": "ok"},
        ],
    )
    W2.write_jsonl_atomic(
        cdir / "chunk_000_mined_pairs.jsonl",
        [
            {
                "pair_id": "vrpo_p0001_pair0",
                "prompt_id": "vrpo_p0001",
                "winner_cand_id": "vrpo_p0001_s0",
                "loser_cand_id": "vrpo_p0001_s3",
            }
        ],
    )
    (cdir / "chunk_000_paired_token_files.json").write_text(
        json.dumps({"n_pairs": 1, "n_unique_token_files": 2}), encoding="utf-8"
    )
    assert check_complete(0) is False  # Commit marker absent!

    # Write commit marker with commit_complete=False -> False
    commit_p = cdir / "chunk_000_pair_summary.json"
    commit_p.write_text(
        json.dumps({"n_candidates_input": 6, "n_pairs_mined": 1, "commit_complete": False}),
        encoding="utf-8",
    )
    assert check_complete(0) is False

    # Write final commit marker with commit_complete=True -> True (zero WAVs anywhere!)
    commit_p.write_text(
        json.dumps({"n_candidates_input": 6, "n_pairs_mined": 1, "commit_complete": True}),
        encoding="utf-8",
    )
    assert check_complete(0) is True

    # Deleting loser .npy OR corrupting winner .npy -> False
    (tok_dir / "vrpo_p0001_s3.npy").unlink()
    assert check_complete(0) is False
    np.save(tok_dir / "vrpo_p0001_s3.npy", l_arr)
    assert check_complete(0) is True

    np.save(tok_dir / "vrpo_p0001_s0.npy", np.zeros((4, 70), dtype=np.float32))
    assert check_complete(0) is False
    np.save(tok_dir / "vrpo_p0001_s0.npy", w_arr)
    assert check_complete(0) is True

    # Missing telemetry entry for loser -> False
    W2.write_jsonl_atomic(
        cdir / "chunk_000_telemetry.jsonl",
        [{"job_id": "vrpo_p0001_s0", "status": "ok"}],
    )
    assert check_complete(0) is False


# ===========================================================================
# 5. Unsplit Ref Invariant, Bounded Non-WAXAL Tagging & 3-Tier Base Caching
# ===========================================================================
def test_step32a_unsplit_ref_invariant_bounded_asante_and_base_ckpt_cache():
    cells = _code_cells_by_id(NB_32A_NAME)
    all_code = "\n".join(cells.values())
    cell2 = cells["code-32a-step2"]
    cell3 = cells["code-32a-step3"]

    # NEVER use pre-split step30_ref_texts / DRIVE_STEP30_REFS_JSON
    assert "step30_ref_texts" not in all_code
    assert "DRIVE_STEP30_REFS_JSON" not in all_code

    # Raw unsplit studio WAXAL refs tagged full-text via tone_tagger_v3 --emit-downstep off BEFORE ensure_single_sentence_ref
    assert "LOCAL_V3_REF968_2CL.read_text" in cell2
    assert 'rows_925["twi_925"]["text"]' in cell2
    assert '"--emit-downstep", "off"' in cell2
    assert cell2.index("wave2_tone_tagger.py") < cell2.index("W2.ensure_single_sentence_ref(")
    assert "W2.validate_toned_text" in cell2
    assert "W2._assert_zero_downstep" in cell2
    assert '"ref_audio": str(final_wav)' in cell2

    # 3-tier raft_s200 staging + clean Drive cache to DRIVE_OUT/base_ckpt/raft_s200/ + optional raft_soup
    assert "DRIVE_CACHED_RAFT_S200" in cell2
    assert "DRIVE_STEP31_RAFT_S200_CKPT" in cell2
    assert "extract-ckpt-from-tar" in cell2
    assert "RAFT_S200_TAR_MEMBER_PREFIX" in cell2
    assert "_cache_clean_ckpt_to_drive(local_dir, Path(DRIVE_CACHED_RAFT_S200), RAFT_S200_SHA256" in cell2
    assert "RAFT_SOUP_SHA256" in cell2

    # Bounded non-WAXAL Asante tagging (4..40 words, cap 2500, seed 42) BEFORE tone_tagger_v3
    assert "EXTRA_ASANTE_MIN_WORDS" in cell3
    assert "EXTRA_ASANTE_MAX_WORDS" in cell3
    assert "EXTRA_ASANTE_TAG_CAP" in cell3
    assert "EXTRA_ASANTE_SAMPLE_SEED" in cell3
    assert "random.Random(int(EXTRA_ASANTE_SAMPLE_SEED))" in cell3
    assert cell3.index("EXTRA_ASANTE_TAG_CAP") < cell3.index("wave2_tone_tagger.py")


# ===========================================================================
# 6. Step 3.2b Trainer Venv, SHA-256 Anti-Aliasing, Soups & Ear-Check Export
# ===========================================================================
def test_step32b_trainer_sha256_anti_aliasing_soups_ear_checks_and_winner_archive():
    cells = _code_cells_by_id(NB_32B_NAME)
    all_code = "\n".join(cells.values())
    cell2 = cells["code-32b-step2"]
    cell3 = cells["code-32b-step3"]
    cell4 = cells["code-32b-step4"]
    cell5 = cells["code-32b-step5"]

    # Never pre-split refs; never rewrite vrpo_pairs.lst (preserve SHA-256 for verify-vrpo-pairs)
    assert "step30_ref_texts" not in all_code
    assert "DRIVE_STEP30_REFS_JSON" not in all_code
    assert "verify-vrpo-pairs" in cell2
    assert "extract-ckpt-from-tar" in cell2
    assert "rewrite-token-shards" in cell2
    assert "LOCAL_TRAIN_REFS_MANIFEST" in cell2

    # Cell 3: train-vrpo runs in BACKBONE_PYTHON (/content/venvs/omnivoice/bin/python), resume-safe via Drive sync
    assert 'BACKBONE_PYTHON,\n        "scripts/wave3_vrpo_train.py",\n        "train-vrpo"' in cell3
    assert '"--drive-sync-dir", DRIVE_TRAIN_RUN_DIR' in cell3
    assert "adapter_ckpt" in cell3 and "vrpo_train_metrics.jsonl" in cell3
    assert '"--resume"' in cell3
    # Distinct SHA-256 across raft_s200, vrpo_s100, vrpo_s200, vrpo_s300
    assert "assert h != RAFT_S200_SHA256" in cell3
    assert 'assert len({RAFT_S200_SHA256, CHECKPOINT_SHA256["vrpo_s100"], CHECKPOINT_SHA256["vrpo_s200"], CHECKPOINT_SHA256["vrpo_s300"]}) == 4' in cell3

    # Cell 4: Eval-30 + CF-40 on vrpo_s300, vrpo_s200, conditional vrpo_s100, and BOTH soups with Eval-30 + CF-40
    assert 'run_single_pass_eval_arm("vrpo_s300", CKPT_300)' in cell4
    assert 'run_single_pass_eval_arm("vrpo_s200", CKPT_200)' in cell4
    assert 'run_single_pass_eval_arm("vrpo_s100", CKPT_100)' in cell4
    assert "s300_regressed and s200_regressed" in cell4
    assert 'run_single_pass_eval_arm("vrpo_soup_raft", soup_raft_dir)' in cell4
    assert 'run_single_pass_eval_arm("vrpo_soup_armd", soup_armd_dir)' in cell4
    assert "assert soup_raft_sha != RAFT_S200_SHA256" in cell4
    assert "assert soup_armd_sha != ARM_D_SHA256" in cell4
    assert "score-bo8" in cell4 and "score-cf40" in cell4

    # Cell 5: summarize-step32, 7 ear-check WAVs for BOTH best single + best soup, winner archive SHA-256 check, auto-disconnect
    assert "summarize-step32" in cell5
    assert "best_single_arm" in cell5 and "best_soup_arm" in cell5
    assert "assert len(exp_list) == 7 and not miss_list" in cell5
    assert "SAFE_CHECKPOINT_SIDECARS" in cell5
    assert "assert archived_sha == expected_sha" in cell5
    assert "assert archived_sha != RAFT_S200_SHA256" in cell5
    assert "runtime.unassign()" in cell5


# ===========================================================================
# 7. Step 3.2c Calibrated VRPO Notebook Guardrails, Isolation & 4-Arm Eval
# ===========================================================================
def test_step32c_cell0_isolated_exec_11_readonly_roots_calibrated_hparams_and_isolation():
    _, nb = _load_nb(NB_32C_NAME)
    expected_ids = [
        "md-32c-step0",
        "code-32c-step0",
        "md-32c-step1",
        "code-32c-step1",
        "md-32c-step2",
        "code-32c-step2",
        "md-32c-step3",
        "code-32c-step3",
        "md-32c-step4",
        "code-32c-step4",
        "md-32c-step5",
        "code-32c-step5",
    ]
    assert [str(c.get("id")) for c in nb.cells] == expected_ids

    cells = _code_cells_by_id(NB_32C_NAME)
    all_code = "\n".join(cells.values())
    cell0_src = cells["code-32c-step0"]

    ns: dict[str, Any] = {}
    exec(compile(cell0_src, f"{NB_32C_NAME}#code-32c-step0", "exec"), ns)

    # 11 strictly read-only upstream Drive roots (all 10 Step 3.2b roots + wave3_rl/step32_vrpo)
    ro_roots = ns["READONLY_DRIVE_ROOTS"]
    assert len(ro_roots) == 11
    assert "assert len(READONLY_DRIVE_ROOTS) == 11" in cell0_src
    for suf in EXPECTED_11_RO_SUFFIXES_32C:
        assert any(r.endswith(suf) for r in ro_roots), f"{NB_32C_NAME}: missing read-only root {suf!r}"

    # Every single read-only root (including step32_vrpo!) MUST raise PermissionError on write
    for ro in ro_roots:
        with pytest.raises(PermissionError):
            ns["_assert_not_readonly_drive_write"](f"{ro}/forbidden_write.json")
        with pytest.raises(PermissionError):
            ns["_assert_not_readonly_drive_write"](f"{ro}/base_ckpt/raft_s200/model.safetensors")

    # Isolated writable output root strictly under wave3_rl/step32c_vrpo
    assert ns["DRIVE_OUT"].endswith("wave3_rl/step32c_vrpo")
    ns["_assert_not_readonly_drive_write"](f"{ns['DRIVE_OUT']}/allowed.json")
    assert ns["LEDGER_FILENAME"] == "cu_ledger_32c.json"
    assert ns["LOCAL_WORK"] == "/content/wave3_step32c_vrpo_train"
    assert ns["DRIVE_STEP32B_ROOT"].endswith("wave3_rl/step32_vrpo")
    assert ns["DRIVE_STEP32B_RAFT_S200_CKPT"].endswith("wave3_rl/step32_vrpo/base_ckpt/raft_s200")
    assert ns["DRIVE_STEP32B_VRPO_PAIRS_DIR"].endswith("wave3_rl/step32_vrpo/vrpo_pairs")

    # Calibrated Stage 3.2c hyperparameters
    assert ns["BETA"] == pytest.approx(30.0)
    assert ns["LAMBDA_NLL"] == pytest.approx(0.03)
    assert ns["LR"] == pytest.approx(4e-5)
    assert ns["STEPS"] == 300
    assert ns["SAVE_STEPS"] == 100
    assert ns["GRAD_ACCUM"] == 4
    assert ns["N_T"] == 4
    assert ns["T_MIN"] == pytest.approx(0.05)
    assert ns["T_MAX"] == pytest.approx(0.95)
    assert ns["LORA_R"] == 16
    assert ns["LORA_ALPHA"] == 32
    assert ns["LORA_DROPOUT"] == pytest.approx(0.0)
    assert ns["WEIGHT_DECAY"] == pytest.approx(0.01)
    assert ns["WARMUP_RATIO"] == pytest.approx(0.10)
    assert ns["MAX_GRAD_NORM"] == pytest.approx(1.0)
    assert ns["MIXED_PRECISION"] == "bf16"
    assert ns["ATTN_IMPLEMENTATION"] == "sdpa"
    assert ns["EXPORT_DTYPE"] == "auto"
    assert ns["LOGGING_STEPS"] == 10
    assert ns["SEED"] == 42

    # Compute budget, soup switches, and locked eval knobs
    assert ns["CU_CAP"] == pytest.approx(18.0)
    assert ns["TRAIN_EVAL_RESERVE_CU"] == pytest.approx(2.5)
    assert ns["SOUP_MIN_HEADROOM_CU"] == pytest.approx(1.0)
    assert ns["AUTO_DISCONNECT"] is True
    assert ns["DENOISE"] is False
    assert ns["ENABLE_SOUP_RAFT"] is True
    assert ns["ENABLE_SOUP_ARMD"] is False
    assert ns["BASE_CKPT_CHOICE"] == "raft_s200"
    assert ns["RAFT_S200_SHA256"] == EXPECTED_RAFT_S200_SHA256
    assert ns["RAFT_SOUP_SHA256"] == EXPECTED_RAFT_SOUP_SHA256
    assert ns["EVAL_REF_ID"] == "waxal_s4_twi_968"
    assert ns["EVAL_SPEED"] == pytest.approx(0.96)
    assert ns["EVAL_GUIDANCE_SCALE"] == pytest.approx(2.0)
    assert ns["EVAL_CLASS_TEMPERATURE"] == pytest.approx(0.0)
    assert ns["CF40_MIN_DURATION_S"] == pytest.approx(2.8)
    assert ns["CF40_MIN_VOICED_FRAC"] == pytest.approx(0.35)
    assert ns["CF40_MAX_RETRIES"] == 2
    assert ns["EAR_CHECK_KS"] == (100, 106, 172, 182, 189, 124, 11)

    # Zero leftover step32b write paths or identifiers
    for forbidden in (
        "cu_ledger_32b",
        "smi_step32b",
        "wave3_step32b_vrpo_train",
        "step32b_",
        "_cache_clean_ckpt_to_drive",
        "DRIVE_CACHED_RAFT_S200",
        "step30_ref_texts",
        "DRIVE_STEP30_REFS_JSON",
    ):
        assert forbidden not in all_code, f"Unexpected leftover identifier in 3.2c notebook: {forbidden!r}"


def test_step32c_readonly_staging_calibration_health_unconditional_3arm_eval_and_archive():
    cells = _code_cells_by_id(NB_32C_NAME)
    cell2 = cells["code-32c-step2"]
    cell3 = cells["code-32c-step3"]
    cell4 = cells["code-32c-step4"]
    cell5 = cells["code-32c-step5"]

    # Cell 2: strictly read-only staging of raft_s200 + 213 vrpo_pairs to LOCAL SSD only + verify-vrpo-pairs
    assert "DRIVE_STEP32B_RAFT_S200_CKPT" in cell2
    assert "DRIVE_STEP31_RAFT_S200_CKPT" in cell2
    assert "extract-ckpt-from-tar" in cell2
    assert "DRIVE_STEP32B_VRPO_PAIRS_DIR" in cell2
    assert "verify-vrpo-pairs" in cell2
    assert "rewrite-token-shards" in cell2
    assert "LOCAL_TRAIN_REFS_MANIFEST" in cell2

    # Cell 3: train-vrpo via BACKBONE_PYTHON, calibration_health diagnostics printout, 4-way SHA-256 anti-aliasing
    assert 'BACKBONE_PYTHON,\n        "scripts/wave3_vrpo_train.py",\n        "train-vrpo"' in cell3
    assert '"--drive-sync-dir", DRIVE_TRAIN_RUN_DIR' in cell3
    assert '"--resume"' in cell3
    assert "calibration_health" in cell3
    assert "loss_apo_drop_pct" in cell3
    assert "mean_win_acc_last100" in cell3
    assert "mean_chosen_delta_pos_last100" in cell3
    assert "mean_beta_margin_last100" in cell3
    assert "assert h != RAFT_S200_SHA256" in cell3
    assert 'assert len({RAFT_S200_SHA256, CHECKPOINT_SHA256["vrpo_s100"], CHECKPOINT_SHA256["vrpo_s200"], CHECKPOINT_SHA256["vrpo_s300"]}) == 4' in cell3

    # Cell 4: UNCONDITIONAL vrpo_s300, vrpo_s200, AND vrpo_s100 evals + vrpo_soup_raft (Eval-30 + CF-40)
    assert 'EVAL_RESULTS["vrpo_s300"] = run_single_pass_eval_arm("vrpo_s300", CKPT_300)' in cell4
    assert 'EVAL_RESULTS["vrpo_s200"] = run_single_pass_eval_arm("vrpo_s200", CKPT_200)' in cell4
    assert 'EVAL_RESULTS["vrpo_s100"] = run_single_pass_eval_arm("vrpo_s100", CKPT_100)' in cell4
    assert "s300_regressed and s200_regressed" not in cell4
    assert 'run_single_pass_eval_arm("vrpo_soup_raft", soup_raft_dir)' in cell4
    assert "assert soup_raft_sha != RAFT_S200_SHA256" in cell4
    assert "score-bo8" in cell4 and "score-cf40" in cell4

    # Cell 5: summarize-step32, 7 matched ear-check WAVs (best single + best soup), winner archive SHA-256, auto-disconnect
    assert "summarize-step32" in cell5
    assert "DRIVE_STEP32B_PAIR_MINING_SUMMARY" in cell5
    assert "best_single_arm" in cell5 and "best_soup_arm" in cell5
    assert "assert len(exp_list) == 7 and not miss_list" in cell5
    assert "SAFE_CHECKPOINT_SIDECARS" in cell5
    assert "assert archived_sha == expected_sha" in cell5
    assert "assert archived_sha != RAFT_S200_SHA256" in cell5
    assert "runtime.unassign()" in cell5
