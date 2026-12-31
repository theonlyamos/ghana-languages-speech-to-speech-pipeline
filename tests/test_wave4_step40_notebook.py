"""Static, real-argparse CLI, and isolated-exec guardrail tests for Step 4.0 Colab notebook.

Audits `stage3_wave4_step40_accent_probe_colab.ipynb` without requiring GPU or Google Drive:
  1. Valid nbformat v4 schema, 14-cell layout (7 markdown + 7 code), A100 GPU metadata, and
     clean `ast.parse` / `compile` on every code cell.
  2. Verbatim CLI flag compliance against REAL `argparse` parsers in:
       `wave4_accent_probe.py`, `wave4_accent_gate.py`, `train_tts_f5.py`,
       `wave2_toned_tts.py`, `wave2_tone_tagger.py`, and `wave3_score_batch.py`.
  3. Isolated-exec Cell 0 guard tests: ALL 13 read-only upstream Drive roots enforced with
     `PermissionError` on attempted write, strictly isolated writable `DRIVE_OUT` under
     `wave4_accent/step40_probe`, generous `CU_CAP >= 8.0` (`8.5`), `DENOISE is False`,
     `AUTO_DISCONNECT is True`, and locked 7 ear-check IDs.
  4. Operational invariants: resumable CU ledger, SHA-256 checkpoint anti-aliasing for both
     Arm A and Arm B, `install-py313-patch`, `runtime.unassign()`, and matched 7-clip export.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any

import nbformat
import pytest

WORKTREE_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = WORKTREE_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import train_tts_f5 as F5  # noqa: E402
import wave2_tone_tagger as W2TT  # noqa: E402
import wave2_toned_tts as W2  # noqa: E402
import wave3_score_batch as W3S  # noqa: E402
import wave4_accent_gate as W4G  # noqa: E402
import wave4_accent_probe as W4P  # noqa: E402

NB_STEP40_NAME = "stage3_wave4_step40_accent_probe_colab.ipynb"

EXPECTED_13_RO_SUFFIXES = (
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


def _load_nb(nb_name: str = NB_STEP40_NAME) -> tuple[dict[str, Any], nbformat.NotebookNode]:
    nb_path = WORKTREE_ROOT / nb_name
    assert nb_path.is_file(), f"Missing notebook: {nb_path}"
    raw_text = nb_path.read_text(encoding="utf-8")
    return json.loads(raw_text), nbformat.reads(raw_text, as_version=4)


def _code_cells_by_id(nb_name: str = NB_STEP40_NAME) -> dict[str, str]:
    _, nb = _load_nb(nb_name)
    return {
        str(c.get("id") or f"cell_{idx}"): c.source
        for idx, c in enumerate(nb.cells)
        if c.cell_type == "code"
    }


def _script_parsers() -> dict[str, argparse.ArgumentParser]:
    return {
        "scripts/wave4_accent_probe.py": W4P.build_arg_parser(),
        "scripts/wave4_accent_gate.py": W4G.build_arg_parser(),
        "scripts/train_tts_f5.py": F5.build_parser(),
        "scripts/wave2_toned_tts.py": W2.build_parser(),
        "scripts/wave2_tone_tagger.py": W2TT.build_arg_parser(),
        "scripts/wave3_score_batch.py": W3S.build_arg_parser(),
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
    if not isinstance(node, (ast.List, ast.Tuple)):
        return []
    return [
        elt.value if (isinstance(elt, ast.Constant) and isinstance(elt.value, str)) else None
        for elt in node.elts
    ]


def _collect_script_cli_invocations(nb_name: str = NB_STEP40_NAME) -> list[dict[str, Any]]:
    parsers = _script_parsers()
    cells = _code_cells_by_id(nb_name)
    invocations: list[dict[str, Any]] = []

    for cid, src in cells.items():
        tree = ast.parse(src, filename=f"{nb_name}#{cid}")
        var_cmds: dict[str, dict[str, Any]] = {}

        def _maybe_register(name: str | None, toks: list[str | None]) -> None:
            script_idx = next((i for i, t in enumerate(toks) if isinstance(t, str) and t in parsers), None)
            if script_idx is None:
                return
            script = toks[script_idx]
            assert script is not None
            rest = toks[script_idx + 1 :]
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
                "script": script,
                "subcmd": subcmd,
                "segments": [arg_tokens],
            }
            if name is not None:
                var_cmds[name] = rec
            invocations.append(rec)

        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                toks = _extract_list_literal_tokens(node.value)
                if toks:
                    _maybe_register(node.targets[0].id, toks)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "subprocess"
                    and node.func.attr == "run"
                    and node.args
                ):
                    toks = _extract_list_literal_tokens(node.args[0])
                    if toks:
                        _maybe_register(None, toks)
                elif isinstance(node.func.value, ast.Name) and node.func.value.id in var_cmds:
                    rec = var_cmds[node.func.value.id]
                    if node.func.attr == "extend" and node.args:
                        ext = _extract_list_literal_tokens(node.args[0])
                        if ext:
                            rec["segments"].append(ext)
                    elif node.func.attr == "append" and node.args:
                        arg0 = node.args[0]
                        if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                            rec["segments"].append([arg0.value])
    return invocations


def _validate_invocation_against_real_argparse(inv: dict[str, Any]) -> int:
    parsers = _script_parsers()
    subp = _get_subparser(parsers[inv["script"]], inv["subcmd"])
    opt_actions = subp._option_string_actions
    verified = 0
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
                verified += 1
                is_bool = isinstance(act, (argparse._StoreTrueAction, argparse._StoreFalseAction, argparse._StoreConstAction))
                if is_bool:
                    i += 1
                else:
                    assert i + 1 < len(seg), f"Value flag {tok!r} missing value in {inv['cell_id']}"
                    val = seg[i + 1]
                    if val is not None and act.choices is not None:
                        assert val in {str(c) for c in act.choices}, f"Invalid choice {tok}={val!r}"
                    i += 2
            else:
                i += 1
    return verified


# ---------------------------------------------------------------------------
# 1. nbformat v4 Schema, Cell Layout, GPU Metadata & AST Compile
# ---------------------------------------------------------------------------
def test_step40_notebook_valid_nbformat_v4_14_cells_and_ast_compile():
    nb_json, nb = _load_nb()
    nbformat.validate(nb)
    assert nb.nbformat == 4
    assert len(nb.cells) == 14
    assert nb_json["metadata"]["accelerator"] == "GPU"
    assert nb_json["metadata"]["colab"]["gpuType"] == "A100"

    md_cells = [c for c in nb.cells if c.cell_type == "markdown"]
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(md_cells) == 7 and len(code_cells) == 7

    for idx, cell in enumerate(code_cells):
        ast.parse(cell.source, filename=f"{NB_STEP40_NAME}#code_{idx}")
        compile(cell.source, f"{NB_STEP40_NAME}#code_{idx}", "exec")


# ---------------------------------------------------------------------------
# 2. Verbatim CLI Flag Audit Against REAL Argparse Parsers
# ---------------------------------------------------------------------------
def test_step40_notebook_all_cli_flags_match_real_argparse_verbatim():
    invs = _collect_script_cli_invocations()
    assert len(invs) >= 14, f"Expected >= 14 script CLI invocations, got {len(invs)}"

    total_flags = 0
    seen_cmds: set[tuple[str, str | None]] = set()
    for inv in invs:
        n_f = _validate_invocation_against_real_argparse(inv)
        assert n_f >= 1
        total_flags += n_f
        seen_cmds.add((inv["script"], inv["subcmd"]))

    required_cmds = {
        ("scripts/wave2_toned_tts.py", "install-py313-patch"),
        ("scripts/wave2_tone_tagger.py", "infer"),
        ("scripts/wave4_accent_probe.py", "prepare-shared-data"),
        ("scripts/wave4_accent_probe.py", "rewrite-atomic-shards"),
        ("scripts/wave4_accent_probe.py", "prepare-atomic-init-ckpt"),
        ("scripts/wave4_accent_probe.py", "audit-tokenizer"),
        ("scripts/wave4_accent_probe.py", "build-arm-a-config"),
        ("scripts/wave4_accent_probe.py", "build-arm-b-commands"),
        ("scripts/wave4_accent_probe.py", "synth-omnivoice-arm"),
        ("scripts/wave4_accent_probe.py", "synth-f5-arm"),
        ("scripts/wave4_accent_probe.py", "summarize-step40"),
        ("scripts/wave4_accent_gate.py", "higgs-roundtrip"),
        ("scripts/wave4_accent_gate.py", "fit"),
        ("scripts/wave4_accent_gate.py", "calibrate"),
        ("scripts/wave4_accent_gate.py", "score"),
        ("scripts/wave3_score_batch.py", "score-bo8"),
        ("scripts/wave3_score_batch.py", "score-cf40"),
    }
    missing = required_cmds - seen_cmds
    assert not missing, f"Missing required Step 4.0 CLI calls in notebook: {sorted(missing)}"
    assert total_flags >= 100


# ---------------------------------------------------------------------------
# 3. Isolated-Exec Cell 0 Read-Only Drive Roots, Generous CU_CAP & Operational Locks
# ---------------------------------------------------------------------------
def test_step40_cell0_isolated_exec_13_readonly_roots_cu_cap_and_locks():
    cells = _code_cells_by_id()
    all_code = "\n".join(cells.values())
    cell0_src = next(iter(cells.values()))

    ns: dict[str, Any] = {}
    exec(compile(cell0_src, f"{NB_STEP40_NAME}#cell0", "exec"), ns)

    ro_roots = ns["READONLY_DRIVE_ROOTS"]
    assert len(ro_roots) == 13
    for suf in EXPECTED_13_RO_SUFFIXES:
        assert any(r.endswith(suf) for r in ro_roots), f"Missing read-only upstream root: {suf!r}"

    # Every single upstream root MUST raise PermissionError on attempted write
    for ro in ro_roots:
        with pytest.raises(PermissionError):
            ns["_assert_not_readonly_drive_write"](f"{ro}/forbidden.json")
        with pytest.raises(PermissionError):
            ns["_assert_not_readonly_drive_write"](f"{ro}/nested/bad.safetensors")

    # Isolated writable Drive root strictly under wave4_accent/step40_probe
    assert ns["DRIVE_OUT"].endswith("wave4_accent/step40_probe")
    ns["_assert_not_readonly_drive_write"](f"{ns['DRIVE_OUT']}/step40_summary.json")

    # Operational locks & generous CU_CAP (10.5 CU covering 5.738 CU prior pass + ~2.0-2.8 CU resume headroom)
    assert ns["BRANCH"] == "stage3-wave4-accent"
    assert ns["DENOISE"] is False
    assert ns["AUTO_DISCONNECT"] is True
    assert ns["CU_CAP"] == pytest.approx(10.5)
    assert ns["CU_CAP"] >= 10.0
    assert ns["ALLOW_PROVISIONAL_ACCENT_GATE"] is True
    assert ns["FORCE_REFIT_ACCENT_GATE"] is False
    assert ns["LEDGER_FILENAME"] == "cu_ledger_step40.json"
    assert ns["ARM_A_STEPS"] == 400
    assert ns["ARM_B_EPOCHS"] == 3
    assert tuple(ns["EAR_CHECK_KS"]) == (11, 100, 106, 124, 172, 182, 189)

    _, nb = _load_nb()
    assert "10.5 CU" in nb.cells[0].source and "CU_CAP = 10.5" in nb.cells[0].source

    # Operational invariants across notebook
    assert "runtime.unassign()" in all_code
    assert "sha256_file" in all_code
    assert "ARM_A_FINAL_SHA256 != ARM_A_INIT_SHA256" in all_code
    assert "ARM_B_FINAL_SHA256 != F5_R1_SHA256" in all_code
    assert "checkpoint_sha256_manifest.json" in all_code
    assert "install-py313-patch" in all_code


# ---------------------------------------------------------------------------
# 4. Explicit Contract Tests for OmniVoice Module CLIs, Rehydration, Accent Gate & Scorer Manifests
# ---------------------------------------------------------------------------
def test_step40_cell3_omnivoice_module_cli_and_language_id_contracts():
    """P0 #1 & P1 #9: Verify Cell 3 uses exact OmniVoice extract_audio_tokens, accelerate train & language_id."""
    cells = _code_cells_by_id()
    c3 = cells["code-step40-3"]

    # Forbid broken legacy OmniVoice CLI module & hyphenated flags
    assert "omnivoice.cli.extract_tokens" not in c3
    assert '"--input-jsonl"' not in c3
    assert '"--train-config"' not in c3
    assert '"--data-config"' not in c3

    # P1 #9: jw_twi JSONL must emit "language_id", not "language"
    assert '"language_id": "twi-asante"' in c3
    assert '"language": "twi-asante"' not in c3

    # Parse AST of Cell 3 and verify exact `-m omnivoice.*` subprocess invocations
    tree = ast.parse(c3, filename=f"{NB_STEP40_NAME}#code-step40-3")
    module_calls: dict[str, list[str | None]] = {}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "subprocess"
            and node.func.attr == "run"
            and node.args
        ):
            toks = _extract_list_literal_tokens(node.args[0])
            for i, tok in enumerate(toks):
                if tok == "-m" and i + 1 < len(toks) and isinstance(toks[i + 1], str) and toks[i + 1].startswith("omnivoice."):
                    module_calls[toks[i + 1]] = toks

    assert "omnivoice.scripts.extract_audio_tokens" in module_calls
    ext_toks = module_calls["omnivoice.scripts.extract_audio_tokens"]
    for req_flag in (
        "--input_jsonl",
        "--tar_output_pattern",
        "--jsonl_output_pattern",
        "--tokenizer_path",
        "--nj_per_gpu",
    ):
        assert req_flag in ext_toks, f"Missing {req_flag!r} in extract_audio_tokens call: {ext_toks}"
    assert "bosonai/higgs-audio-v2-tokenizer" in ext_toks

    assert "omnivoice.cli.train" in module_calls
    tr_toks = module_calls["omnivoice.cli.train"]
    for req_flag in ("--gpu_ids", "--num_processes", "--train_config", "--data_config", "--output_dir"):
        assert req_flag in tr_toks, f"Missing {req_flag!r} in omnivoice.cli.train call: {tr_toks}"
    assert "accelerate" in c3


def test_step40_cell4_waxal_rehydration_and_cell5_accent_gate_and_scorer_contracts():
    """P0 #3, P0 #4, P0 #7, P1 #12, P2 #13: Verify WAXAL rehydration parity, calibrated Accent Gate & scorer manifests."""
    cells = _code_cells_by_id()
    c2, c4, c5 = cells["code-step40-2"], cells["code-step40-4"], cells["code-step40-5"]

    # P2 #13: Cell 2 passes 4-source exclusion flags to rewrite-atomic-shards
    assert "--cf40-json" in c2 and "rewrite-atomic-shards" in c2

    # P0 #7: Cell 4 rehydrates from google/WaxalNLP (twi_tts), NOT non-existent DRIVE_STEP21_ROOT/wavs
    assert 'Path(DRIVE_STEP21_ROOT) / "wavs"' not in c4
    assert "WAXAL_TWI_PARQUET_FILES" in c4
    assert "build_wave4_exclusion_index" in c4
    assert "assert n_waxal_linked > 0" in c4
    assert "waxal_parity_ratio" in c4

    # P0 #3 & P0 #4: Cell 5 runs higgs-roundtrip via BACKBONE_PYTHON, checks gate_of_the_gate_passed, NEVER acoustic_only
    assert "acoustic_only" not in c5
    assert "higgs-roundtrip" in c5
    assert "BACKBONE_PYTHON" in c5
    assert "openslr/librispeech_asr" in c5
    assert "control_a1_waxal_s4_raw" in c5
    assert "control_b_waxal_s4_higgs_rt" in c5
    assert "control_a2_unseen_native" in c5
    assert "control_c_anglicized_32c" in c5
    assert "gate_of_the_gate_passed" in c5
    assert "--heldout-speakers-json" in c5

    # P1 #12: Companion toned_unicode scorer manifests passed to frozen wave3_score_batch.py
    assert "eval30_score_manifest.json" in c5
    assert "cf40_score_manifest.json" in c5
    assert "ev_score_m" in c5 and "cf_score_m" in c5


def test_step40_cell5_round2_defect_contracts():
    """Round-2 audit contracts for Cell 5:
      - Defect 1 (P0): LibriSpeech audio uses W4P.decode_hf_audio_to_f32 (not F5.decode_and_resample_audio)
      - Defect 4 (P1): Higgs-RT fit records preserve src_rec['corpus'] with is_higgs_rt=True (no +'_rt' on corpus)
      - Defect 5 (P2): Control C checks DRIVE_STEP32C_ROOT/eval/vrpo_s300/eval30/wavs BEFORE DRIVE_STEP32C_EAR_DIR
      - Defect 6 (P2): calibrate runs with check=False and syncs model+cal dirs to Drive BEFORE checking returncode
    """
    cells = _code_cells_by_id()
    c5 = cells["code-step40-5"]

    # Defect 1: decoded HF audio helper
    assert "W4P.decode_hf_audio_to_f32(aud, target_sr=16000)" in c5
    assert "F5.decode_and_resample_audio(aud" not in c5

    # Defect 4: preserve src_rec["corpus"] on all Higgs-RT fit records (no "_rt" appended to corpus)
    assert '"_rt"' not in c5
    assert "librispeech_en_rt" not in c5
    assert "src_rec['corpus']}_rt" not in c5
    assert c5.count('"corpus": src_rec["corpus"]') >= 2
    assert c5.count('"is_higgs_rt": True') >= 2

    tree = ast.parse(c5, filename=f"{NB_STEP40_NAME}#code-step40-5")
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value == "corpus":
                    if isinstance(v, ast.Constant) and isinstance(v.value, str):
                        assert not v.value.endswith("_rt"), f"Forbidden '_rt' corpus suffix: {v.value!r}"
                    assert not isinstance(v, ast.JoinedStr), "Corpus must not be f-string appending '_rt'"

    # Defect 5: Control C prefers Step 3.2c eval/vrpo_s300/eval30/wavs before DRIVE_STEP32C_EAR_DIR
    eval30_vrpo_expr = 'Path(DRIVE_STEP32C_ROOT) / "eval" / "vrpo_s300" / "eval30" / "wavs"'
    ear_expr = "Path(DRIVE_STEP32C_EAR_DIR)"
    assert eval30_vrpo_expr in c5 and ear_expr in c5
    assert c5.index(eval30_vrpo_expr) < c5.index(ear_expr)

    # Defect 6 + v2 warn-and-continue: calibrate runs with check=False and syncs to Drive
    # with skip_existing_same_size=False BEFORE inspecting returncode / gate_of_the_gate_passed
    cal_idx = c5.index('"calibrate"')
    check_false_idx = c5.index("check=False", cal_idx)
    sync_model_idx = c5.index("sync_dir_atomic(ag_model_dir, drive_ag_model, skip_existing_same_size=False)", check_false_idx)
    sync_cal_idx = c5.index("sync_dir_atomic(ag_cal_dir, drive_ag_cal, skip_existing_same_size=False)", sync_model_idx)
    rc_check_idx = c5.index("cal_res.returncode", sync_cal_idx)
    gate_check_idx = c5.index('cal_report.get("gate_of_the_gate_passed") is True', rc_check_idx)
    assert cal_idx < check_false_idx < sync_model_idx < sync_cal_idx < rc_check_idx < gate_check_idx
    assert "drive_ag_cal / 'calibration_report.json'" in c5


def test_step40_resume_safe_cu_reserve_f5_skip_v2_cache_invalidation_and_provisional_gate(tmp_path: Path):
    """Verify v2 Accent Gate cache invalidation, warn-and-continue provisional mode, and resume-safe
    CU reserve / F5 prepare_cmd skip across Cells 7, 9, and 11."""
    cells = _code_cells_by_id()
    c3, c4, c5 = cells["code-step40-3"], cells["code-step40-4"], cells["code-step40-5"]

    # Cell 7 (Arm A): reserve=0.0 when Drive checkpoint already exists, else EVAL_RESERVE_CU
    assert 'Path(DRIVE_CKPT_DIR) / f"arm_a_s{ARM_A_STEPS}" / "model.safetensors"' in c3
    assert 'check_cu_cap("arm-a-init-and-train", reserve=0.0 if _arm_a_drive_done else EVAL_RESERVE_CU)' in c3

    # Cell 9 (Arm B): reserve=0.0 when Drive checkpoint exists; sync Drive ckpt BEFORE prepare_cmd;
    # skip prepare_cmd (raw.arrow) when ARM_B_FINAL_CKPT & ARM_B_FINAL_VOCAB exist and assert Chao bars directly
    assert 'Path(DRIVE_CKPT_DIR) / "arm_b_f5_chao" / "model_last.pt"' in c4
    assert 'check_cu_cap("arm-b-f5-chao-train", reserve=0.0 if _arm_b_drive_done else EVAL_RESERVE_CU)' in c4
    sync_drive_b_idx = c4.index("sync_dir_atomic(drive_arm_b_ckpt, LOCAL_ARM_B_F5_CKPT")
    prep_cmd_idx = c4.index('arm_b_cmds["prepare_cmd"]')
    assert sync_drive_b_idx < prep_cmd_idx, "Must sync cached Arm B checkpoint BEFORE deciding whether to run prepare_cmd"
    assert "if ARM_B_FINAL_CKPT.is_file() and ARM_B_FINAL_VOCAB.is_file():" in c4
    assert "ARM_B_FINAL_VOCAB.read_text(" in c4
    assert "LOCAL_WAXAL_REHYDRATED_META" in c4
    assert "ARM_B_FINAL_SHA256 != F5_R1_SHA256" in c4

    # Cell 11 (Accent Gate v2 cache invalidation & warn-and-continue)
    assert "import wave4_accent_gate as W4G" in c5
    assert "W4G.ACCENT_GATE_SCHEMA_VERSION" in c5
    assert "FORCE_REFIT_ACCENT_GATE" in c5
    assert "accent_gate_calibration_status.json" in c5
    assert "if not ALLOW_PROVISIONAL_ACCENT_GATE:" in c5
    assert "raise AssertionError(" in c5
    assert "[WARN: Accent Gate PROVISIONAL]" in c5

    # Extract and execute _is_valid_cached_accent_gate from Cell 11 AST to prove v2 cache invalidation behavior
    tree = ast.parse(c5, filename=f"{NB_STEP40_NAME}#code-step40-5")
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_is_valid_cached_accent_gate"
    )
    fn_mod = ast.Module(body=[fn_node], type_ignores=[])
    ns: dict[str, Any] = {"Path": Path, "json": json, "W4G": W4G, "FORCE_REFIT_ACCENT_GATE": False}
    exec(compile(fn_mod, f"{NB_STEP40_NAME}#_is_valid_cached_accent_gate", "exec"), ns)
    is_valid = ns["_is_valid_cached_accent_gate"]

    m_dir = tmp_path / "model"
    c_dir = tmp_path / "cal"
    m_dir.mkdir()
    c_dir.mkdir()
    (m_dir / "accent_gate_model.npz").write_bytes(b"npz")

    # 1. Stale v1 schema -> rejected even if calibration passed
    (m_dir / "accent_gate_meta.json").write_text(json.dumps({"schema_version": "wave4_accent_gate_v1"}), encoding="utf-8")
    (c_dir / "calibration_report.json").write_text(json.dumps({"gate_of_the_gate_passed": True}), encoding="utf-8")
    assert is_valid(m_dir, c_dir) is False

    # 2. v2 schema but failed calibration -> rejected
    (m_dir / "accent_gate_meta.json").write_text(json.dumps({"schema_version": W4G.ACCENT_GATE_SCHEMA_VERSION}), encoding="utf-8")
    (c_dir / "calibration_report.json").write_text(json.dumps({"gate_of_the_gate_passed": False}), encoding="utf-8")
    assert is_valid(m_dir, c_dir) is False

    # 3. v2 schema + passed calibration + FORCE_REFIT=False -> accepted
    (c_dir / "calibration_report.json").write_text(json.dumps({"gate_of_the_gate_passed": True}), encoding="utf-8")
    assert is_valid(m_dir, c_dir) is True

    # 4. FORCE_REFIT_ACCENT_GATE=True -> rejected even when v2 + passed
    ns["FORCE_REFIT_ACCENT_GATE"] = True
    assert is_valid(m_dir, c_dir) is False
