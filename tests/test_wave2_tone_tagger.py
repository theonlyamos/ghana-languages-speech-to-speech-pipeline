"""CPU-only unit & integration tests for Stage 3 Wave 2 Step 2.2 v3 (`scripts/wave2_tone_tagger.py`).

Zero HuggingFace downloads required — exercises the complete architecture via the offline
`mock-tiny` backbone (`MockBackboneEncoder` + `MockSubwordTokenizer`).
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from twi_tone_bootstrap import (  # noqa: E402
    apply_surface_tones,
    find_akan_tbu_positions,
    strip_surface_tones,
)
from wave2_byt5_diacritizer import (  # noqa: E402
    ProjectionResult,
    enforce_akan_tone_phonology,
    write_jsonl_atomic,
)
import wave2_tone_tagger as tt  # noqa: E402


# ---------------------------------------------------------------------------
# 1. `Ɛ -> ɛ` Fold, Zero-<unk> Verification & `▁` Leading-Whitespace Offsets
# ---------------------------------------------------------------------------
def test_eps_fold_preserves_char_offsets_and_zero_unk_on_eval_sets() -> None:
    tok = tt.MockSubwordTokenizer(simulate_xlmr_eps_unk=True)
    wrapper = tt.TBUAlignmentTokenizer("mock-tiny", tokenizer=tok)
    assert wrapper.apply_eps_fold is True

    # Without fold, capital Ɛ triggers <unk> (reproducing XLM-R / AfroXLMR bug)
    raw_check = tt.check_tokenizer_zero_unk(tok, ["Ɛdan kɛseɛ no si hɔ."], apply_eps_fold=False)
    assert raw_check["ok"] is False
    assert raw_check["n_unk_tokens"] >= 1

    # Load all texts from eval_sentences_30.json and minimal_pairs_40.json
    eval30_texts = [
        item["text"]
        for item in json.loads(tt.DEFAULT_EVAL_30_JSON.read_text(encoding="utf-8"))
    ]
    mp40_texts = [
        item["twi_text"]
        for item in json.loads(tt.DEFAULT_MINIMAL_PAIRS_JSON.read_text(encoding="utf-8"))
    ]
    orth_texts = [
        "Ɛdan Ɛha Ɛhyɛn Ɛbi Ɛnneɛma Ɔhene ɔbaa ɛyɛ ɔkwan",
        *eval30_texts,
        *mp40_texts,
    ]

    folded_check = tt.check_tokenizer_zero_unk(tok, orth_texts, apply_eps_fold=True)
    assert folded_check["ok"] is True, f"Found unexpected <unk> tokens: {folded_check['unk_examples']}"
    assert folded_check["n_unk_tokens"] == 0

    # Verify exact 1-to-1 character offset preservation and untouched original untoned_text
    sample = "Ɛdan kɛseɛ no si bepɔ no so."
    enc = wrapper.encode_example(sample)
    assert enc.untoned_text == sample
    assert enc.encoder_text == "ɛdan kɛseɛ no si bepɔ no so."
    assert len(enc.encoder_text) == len(enc.untoned_text)
    assert enc.tbu_positions == find_akan_tbu_positions(sample)
    # CharCNN still sees capital Ɛ (distinct ID from lowercase ɛ)
    assert enc.char_ids[0] == tt.CHAR_TO_ID["Ɛ"]
    assert enc.char_ids[0] != tt.CHAR_TO_ID["ɛ"]


def test_leading_whitespace_span_normalization_consistency() -> None:
    tok = tt.MockSubwordTokenizer(simulate_xlmr_eps_unk=True)
    wrapper = tt.TBUAlignmentTokenizer("mock-tiny", tokenizer=tok)

    # Utterance-initial "papa" vs non-initial " p a p a" (preceded by SentencePiece `▁` space)
    enc_init = wrapper.encode_example("papa")
    enc_mid = wrapper.encode_example("Me papa kɔ")

    # Verify mock tokenizer actually includes the leading space in the non-initial token span
    raw_enc = tok("Me papa kɔ", add_special_tokens=False, return_offsets_mapping=True)
    papa_span = [sp for sp in raw_enc["offset_mapping"] if sp[1] == 7][0]
    assert papa_span == (2, 7) and "Me papa kɔ"[papa_span[0]] == " "

    # After `▁` whitespace stripping, char_off / subword_ord / subword_cnt MUST be identical!
    # "Me" has 1 TBU (index 0); "papa" has 2 TBUs (indices 1, 2)
    assert enc_init.tbu_char_off == enc_mid.tbu_char_off[1:3] == [1, 3]
    assert enc_init.tbu_subword_ord == enc_mid.tbu_subword_ord[1:3] == [0, 1]
    assert enc_init.tbu_subword_cnt == enc_mid.tbu_subword_cnt[1:3] == [1, 1]


# ---------------------------------------------------------------------------
# 2. Multi-TBU Subword Pooling, M=0 / M=1, Empty-Span Fallback & Sliding Window
# ---------------------------------------------------------------------------
def test_multi_tbu_subword_pooling_produces_distinct_representations() -> None:
    torch.manual_seed(0)
    cfg = tt.ToneTaggerConfig(backbone="mock-tiny", use_wiktionary_prior=False)
    model, wrapper = tt.build_backbone_and_model(cfg)
    model.eval()

    for word in ("papa", "adwuma", "kwan", "nnipa"):
        enc = wrapper.encode_example(word)
        assert len(enc.tbu_positions) >= 2
        # Confirm all TBUs share the same single subword token in MockSubwordTokenizer
        assert len({tuple(sp) for sp in enc.tbu_token_spans}) == 1

        batch = tt.collate_tagger_batch([{"untoned_text": word}], wrapper, include_targets=False)
        with torch.no_grad():
            out = model(
                win_input_ids=batch["win_input_ids"],
                win_attention_mask=batch["win_attention_mask"],
                char_ids=batch["char_ids"],
                tbu_char_pos=batch["tbu_char_pos"],
                tbu_win_idx=batch["tbu_win_idx"],
                tbu_tok_indices=batch["tbu_tok_indices"],
                tbu_tok_mask=batch["tbu_tok_mask"],
                tbu_char_off=batch["tbu_char_off"],
                tbu_subword_ord=batch["tbu_subword_ord"],
                tbu_subword_cnt=batch["tbu_subword_cnt"],
                tbu_micro=batch["tbu_micro"],
                tbu_mask=batch["tbu_mask"],
                tbu_wikt=batch["tbu_wikt"],
            )
        reprs = out["tbu_repr"][0]  # (M, 512)
        for i in range(reprs.shape[0]):
            for j in range(i + 1, reprs.shape[0]):
                diff = (reprs[i] - reprs[j]).abs().max().item()
                assert diff > 1e-3, f"TBUs {i} and {j} in {word!r} collapsed to identical vectors!"


def test_m0_m1_mixed_batch_and_empty_covering_set_and_sliding_window() -> None:
    torch.manual_seed(1)
    cfg = tt.ToneTaggerConfig(backbone="mock-tiny", use_wiktionary_prior=False)
    model, wrapper = tt.build_backbone_and_model(cfg)
    model.eval()

    # Mixed batch: M == 0 ("12345!!!"), M == 1 ("da"), M > 1 ("Kwame kɔ")
    records = [
        {"untoned_text": "12345!!!"},
        {"untoned_text": "da"},
        {"untoned_text": "Kwame kɔ"},
    ]
    batch = tt.collate_tagger_batch(records, wrapper, include_targets=False)
    with torch.no_grad():
        out = model(
            win_input_ids=batch["win_input_ids"],
            win_attention_mask=batch["win_attention_mask"],
            char_ids=batch["char_ids"],
            tbu_char_pos=batch["tbu_char_pos"],
            tbu_win_idx=batch["tbu_win_idx"],
            tbu_tok_indices=batch["tbu_tok_indices"],
            tbu_tok_mask=batch["tbu_tok_mask"],
            tbu_char_off=batch["tbu_char_off"],
            tbu_subword_ord=batch["tbu_subword_ord"],
            tbu_subword_cnt=batch["tbu_subword_cnt"],
            tbu_micro=batch["tbu_micro"],
            tbu_mask=batch["tbu_mask"],
            tbu_wikt=batch["tbu_wikt"],
        )
    assert torch.isfinite(out["emit_hl"]).all()
    assert torch.isfinite(out["z_ds"]).all()

    # All-empty batch (M == 0 for every item)
    empty_batch = tt.collate_tagger_batch([{"untoned_text": "999 ---"}], wrapper, include_targets=False)
    with torch.no_grad():
        out_empty = model(
            win_input_ids=empty_batch["win_input_ids"],
            win_attention_mask=empty_batch["win_attention_mask"],
            char_ids=empty_batch["char_ids"],
            tbu_char_pos=empty_batch["tbu_char_pos"],
            tbu_win_idx=empty_batch["tbu_win_idx"],
            tbu_tok_indices=empty_batch["tbu_tok_indices"],
            tbu_tok_mask=empty_batch["tbu_tok_mask"],
            tbu_char_off=empty_batch["tbu_char_off"],
            tbu_subword_ord=empty_batch["tbu_subword_ord"],
            tbu_subword_cnt=empty_batch["tbu_subword_cnt"],
            tbu_micro=empty_batch["tbu_micro"],
            tbu_mask=empty_batch["tbu_mask"],
            tbu_wikt=empty_batch["tbu_wikt"],
        )
    assert out_empty["emit_hl"].shape == (1, 0, 2)

    # Empty covering-set guard (|S(m)| == 0): custom tokenizer that skips one char span
    class GapTokenizer(tt.MockSubwordTokenizer):
        def __call__(self, text, **kwargs):
            res = super().__call__(text, **kwargs)
            if "offset_mapping" in res and isinstance(res["offset_mapping"], list) and len(res["offset_mapping"]) >= 2:
                # Drop middle span so TBUs there have |S(m)| == 0
                res["input_ids"] = res["input_ids"][:1] + res["input_ids"][2:]
                res["attention_mask"] = res["attention_mask"][:1] + res["attention_mask"][2:]
                res["offset_mapping"] = res["offset_mapping"][:1] + res["offset_mapping"][2:]
            return res

    gap_wrapper = tt.TBUAlignmentTokenizer("mock-tiny", tokenizer=GapTokenizer())
    gap_enc = gap_wrapper.encode_example("Kwame papa kɔ fie")
    assert len(gap_enc.tbu_token_spans) == len(gap_enc.tbu_positions)
    assert all(len(sp) >= 1 for sp in gap_enc.tbu_token_spans)

    # Long-input sliding-window chunking
    short_win_wrapper = tt.TBUAlignmentTokenizer("mock-tiny", max_length=12, stride=6)
    long_text = " ".join(["Kwame resua nwoma wɔ fie nnɛ"] * 8)
    long_enc = short_win_wrapper.encode_example(long_text)
    assert len(long_enc.window_input_ids) >= 3
    assert len(long_enc.tbu_window_idx) == len(long_enc.tbu_positions)
    assert max(long_enc.tbu_window_idx) >= 2
    # Forward pass across multi-window batch succeeds with exact output length
    preds = tt.predict_texts(model, short_win_wrapper, [long_text], device="cpu")
    assert len(preds) == 1
    assert len(preds[0].tbu_tones) == len(find_akan_tbu_positions(long_text))
    assert strip_surface_tones(preds[0].guarded_unicode) == long_text


# ---------------------------------------------------------------------------
# 3. Pure-PyTorch `PartialLinearChainCRF` Exact Brute-Force Verification
# ---------------------------------------------------------------------------
def _brute_force_crf_score(
    emit: np.ndarray,
    start_t: np.ndarray,
    trans: np.ndarray,
    end_t: np.ndarray,
    seq: tuple[int, ...],
) -> float:
    score = float(start_t[seq[0]] + emit[0, seq[0]])
    for t in range(1, len(seq)):
        score += float(trans[seq[t - 1], seq[t]] + emit[t, seq[t]])
    score += float(end_t[seq[-1]])
    return score


def test_partial_crf_matches_brute_force_partition_marginalization_and_viterbi() -> None:
    torch.manual_seed(7)
    mods = tt.get_torch_modules()
    crf = mods["PartialLinearChainCRF"](num_tags=2)
    with torch.no_grad():
        crf.start_transitions.copy_(torch.tensor([0.35, -0.42]))
        crf.end_transitions.copy_(torch.tensor([-0.21, 0.57]))
        crf.transitions.copy_(torch.tensor([[0.8, -0.3], [-0.5, 0.65]]))

    # Batch of 3 variable-length sequences: len=5 (mixed obs/masked), len=4 (all obs), len=3 (M_obs==0)
    bsz, t_max = 3, 5
    emissions = torch.randn(bsz, t_max, 2)
    mask = torch.tensor(
        [
            [True, True, True, True, True],
            [True, True, True, True, False],
            [True, True, True, False, False],
        ],
        dtype=torch.bool,
    )
    # Allowed sets:
    # seq 0: obs at t=0(1), masked t=1, obs t=2(0), masked t=3, obs t=4(1) -> M_obs = 3
    # seq 1: obs at all 4 positions [0, 1, 1, 0] -> M_obs = 4
    # seq 2: all masked -> M_obs = 0 (must contribute 0.0, excluded from mean)
    allowed_mask = torch.ones(bsz, t_max, 2, dtype=torch.bool)
    allowed_mask[0, 0] = torch.tensor([False, True])
    allowed_mask[0, 2] = torch.tensor([True, False])
    allowed_mask[0, 4] = torch.tensor([False, True])

    for t, tag in enumerate([0, 1, 1, 0]):
        allowed_mask[1, t] = torch.tensor([tag == 0, tag == 1])

    loss_crf = crf(emissions, mask, allowed_mask).item()

    # Brute-force computation
    start_np = crf.start_transitions.detach().numpy()
    trans_np = crf.transitions.detach().numpy()
    end_np = crf.end_transitions.detach().numpy()

    def _logsumexp(vals: list[float]) -> float:
        m = max(vals)
        return m + math.log(sum(math.exp(v - m) for v in vals))

    expected_per_utt = []
    for b, seq_len in enumerate([5, 4]):
        em = emissions[b, :seq_len].detach().numpy()
        al = allowed_mask[b, :seq_len].detach().numpy()
        all_scores = []
        allowed_scores = []
        for seq in itertools.product((0, 1), repeat=seq_len):
            sc = _brute_force_crf_score(em, start_np, trans_np, end_np, seq)
            all_scores.append(sc)
            if all(al[t, seq[t]] for t in range(seq_len)):
                allowed_scores.append(sc)
        m_obs = sum(1 for t in range(seq_len) if al[t].sum() == 1)
        expected_per_utt.append((_logsumexp(all_scores) - _logsumexp(allowed_scores)) / m_obs)

    expected_loss = sum(expected_per_utt) / len(expected_per_utt)
    assert abs(loss_crf - expected_loss) < 1e-5, f"CRF {loss_crf} vs brute-force {expected_loss}"

    # Verify M_obs == 0 across entire batch returns exact 0.0 with finite zero gradient (no NaN!)
    emissions_req = emissions.clone().requires_grad_(True)
    all_masked_allowed = torch.ones(bsz, t_max, 2, dtype=torch.bool)
    zero_loss = crf(emissions_req, mask, all_masked_allowed)
    assert zero_loss.item() == 0.0
    zero_loss.backward()
    assert emissions_req.grad is not None and torch.isfinite(emissions_req.grad).all()

    # Verify Viterbi decoding matches brute-force argmax for every sequence in batch
    decoded = crf.decode(emissions, mask)
    for b, seq_len in enumerate([5, 4, 3]):
        em = emissions[b, :seq_len].detach().numpy()
        best_seq = max(
            itertools.product((0, 1), repeat=seq_len),
            key=lambda s: _brute_force_crf_score(em, start_np, trans_np, end_np, s),
        )
        assert decoded[b] == list(best_seq), f"Viterbi mismatch on item {b}: {decoded[b]} != {list(best_seq)}"


# ---------------------------------------------------------------------------
# 4. DownstepAuxHead Legality, Zero-Mask Guard, Grad Scaling & `emit_downstep`
# ---------------------------------------------------------------------------
def test_downstep_aux_head_legality_zero_mask_grad_scale_and_decode_modes() -> None:
    torch.manual_seed(11)
    mods = tt.get_torch_modules()
    ds_head = mods["DownstepAuxHead"](hidden_dim=16, grad_scale_factor=0.15)

    # Verify GradScaleFunction scales gradient into lstm_out by 0.15x
    lstm_a = torch.randn(2, 4, 16, requires_grad=True)
    lstm_b = lstm_a.detach().clone().requires_grad_(True)
    emit_hl = torch.randn(2, 4, 2)

    ds_head_full = mods["DownstepAuxHead"](hidden_dim=16, grad_scale_factor=1.0)
    ds_head_full.load_state_dict(ds_head.state_dict())
    ds_head.eval()
    ds_head_full.eval()

    ds_head(lstm_a, emit_hl).sum().backward()
    ds_head_full(lstm_b, emit_hl).sum().backward()
    assert torch.allclose(lstm_a.grad, lstm_b.grad * 0.15, atol=1e-5)

    # Full model zero-mask guard (all L gold -> ds_mask.sum() == 0 -> zero NaN)
    cfg = tt.ToneTaggerConfig(backbone="mock-tiny", use_wiktionary_prior=False)
    model, wrapper = tt.build_backbone_and_model(cfg)
    batch = tt.collate_tagger_batch(
        [
            {
                "untoned_text": "Kwame kɔ fie",
                "tbu_tones": ["L", "L", "L", "L", "L"],
                "tbu_confidences": [0.99] * 5,
                "source": "waxal_twi",
            }
        ],
        wrapper,
        include_targets=True,
    )
    outputs = model(
        win_input_ids=batch["win_input_ids"],
        win_attention_mask=batch["win_attention_mask"],
        char_ids=batch["char_ids"],
        tbu_char_pos=batch["tbu_char_pos"],
        tbu_win_idx=batch["tbu_win_idx"],
        tbu_tok_indices=batch["tbu_tok_indices"],
        tbu_tok_mask=batch["tbu_tok_mask"],
        tbu_char_off=batch["tbu_char_off"],
        tbu_subword_ord=batch["tbu_subword_ord"],
        tbu_subword_cnt=batch["tbu_subword_cnt"],
        tbu_micro=batch["tbu_micro"],
        tbu_mask=batch["tbu_mask"],
    )
    losses = model.compute_loss(
        outputs,
        tbu_mask=batch["tbu_mask"],
        gold_hl=batch["gold_hl"],
        gold_is_ds=batch["gold_is_ds"],
        gold_is_high_or_ds=batch["gold_is_high_or_ds"],
        tbu_conf=batch["tbu_conf"],
        is_curated=batch["is_curated"],
        is_noisy_acoustic=batch["is_noisy_acoustic"],
    )
    assert losses["loss_ds"].item() == 0.0
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()

    # Decode legality test: force H, L, H, H, H emissions and high z_ds everywhere
    fake_emit = torch.tensor(
        [[[-5.0, 5.0], [5.0, -5.0], [-5.0, 5.0], [-5.0, 5.0], [-5.0, 5.0]]]
    )
    fake_z_ds = torch.tensor([[10.0, 10.0, 10.0, 10.0, 10.0]])  # sigmoid ~ 1.0 everywhere
    fake_mask = torch.ones((1, 5), dtype=torch.bool)
    fake_out = {"emit_hl": fake_emit, "z_ds": fake_z_ds}

    # With calibrated: pos 0 (initial H) and pos 2 (post-L H) MUST NOT become !H; pos 3 & 4 CAN!
    final_cal, hl_cal, _ = model.decode_batch(
        fake_out, fake_mask, emit_downstep="calibrated", theta_ds=0.50
    )
    assert hl_cal[0] == ["H", "L", "H", "H", "H"]
    assert final_cal[0] == ["H", "L", "H", "!H", "!H"]
    assert enforce_akan_tone_phonology(final_cal[0])[1] == 0

    # With off: zero !H emitted anywhere
    final_off, _, _ = model.decode_batch(
        fake_out, fake_mask, emit_downstep="off", theta_ds=0.50
    )
    assert final_off[0] == ["H", "L", "H", "H", "H"]
    assert "!H" not in final_off[0]


# ---------------------------------------------------------------------------
# 5. 100.00% Structural Base-Text Preservation on Adversarial Inputs
# ---------------------------------------------------------------------------
def test_structural_base_text_preservation_adversarial() -> None:
    cfg = tt.ToneTaggerConfig(backbone="mock-tiny", use_wiktionary_prior=False)
    model, wrapper = tt.build_backbone_and_model(cfg)

    adversarial = [
        "Ɛdan kɛseɛ no si Ɔhene aban mu!",
        "Ɛyɛ ɔbaa fɛfɛɛfɛ a ɔhyɛ blue nose mask 2026.",
        "1234567890 !!! ??? ---",
        "",
        "MTN 4G LTE: Ɛha wɔ Wi-Fi, ɔkwan so 100%!",
        "Mmofra nnan (4) rehwɛ TV wɔ Ɛhyɛn mu.",
        "a",
        "Ɛ",
        "Ɔ",
    ]
    for style in ("unicode", "ascii"):
        preds = tt.predict_texts(
            model,
            wrapper,
            adversarial,
            target_style=style,
            emit_downstep="calibrated",
            theta_ds=0.50,
            device="cpu",
        )
        assert len(preds) == len(adversarial)
        for raw, pred in zip(adversarial, preds):
            assert pred.raw_base_preserved is True
            assert pred.raw_eps_openo_preserved is True
            assert pred.guarded_base_preserved is True
            assert pred.guard_modified is False
            assert strip_surface_tones(pred.guarded_unicode, style="unicode") == raw
            assert strip_surface_tones(pred.guarded_ascii, style="ascii") == raw
            assert len(pred.tbu_tones) == len(find_akan_tbu_positions(raw))
            assert enforce_akan_tone_phonology(pred.tbu_tones)[1] == 0


# ---------------------------------------------------------------------------
# 6. Curated Curriculum Integrity & 4-Layer `verify_zero_leakage_strict()`
# ---------------------------------------------------------------------------
def test_curated_curriculum_alignment_phonology_and_4layer_leakage_audit() -> None:
    pairs = tt.build_contextual_tone_curriculum()
    flat = tt.flatten_curated_pairs(pairs)

    assert 400 <= len(flat) <= 600
    assert len(pairs) * 2 == len(flat)

    # Check category coverage
    cat_counts: dict[str, int] = {}
    for rec_a, rec_b in pairs:
        cat = rec_a["category"]
        cat_counts[cat] = cat_counts.get(cat, 0) + 1
        assert rec_b["category"] == cat
        for rec in (rec_a, rec_b):
            tbu_pos = find_akan_tbu_positions(rec["untoned_text"])
            assert len(rec["tbu_tones"]) == len(tbu_pos)
            repaired, n_fix = enforce_akan_tone_phonology(rec["tbu_tones"])
            assert n_fix == 0 and repaired == rec["tbu_tones"]
            assert strip_surface_tones(rec["toned_unicode"]) == rec["untoned_text"]

        # Verify contrast_tbu_pairs actually contrast
        c_pairs = rec_a["contrast_tbu_pairs"]
        assert len(c_pairs) >= 1
        for ka, kb in c_pairs:
            assert rec_a["tbu_tones"][ka] != rec_b["tbu_tones"][kb]

    assert set(cat_counts.keys()) == {
        "lexical_minimal_pair",
        "grammatical_aspect",
        "negation_polarity",
        "downstep_terracing",
    }
    assert cat_counts["lexical_minimal_pair"] >= 70
    assert cat_counts["grammatical_aspect"] >= 60
    assert cat_counts["negation_polarity"] >= 50
    assert cat_counts["downstep_terracing"] >= 35

    # Clean 4-layer audit must pass with 0 violations and 27 dynamic MP tokens
    clean_audit = tt.verify_zero_leakage_strict(curated_records=flat)
    assert clean_audit["passed"] is True
    assert clean_audit["counts"]["dynamic_mp_target_tokens"] == 27
    assert clean_audit["layer1_exact_overlap"]["n_violations"] == 0
    assert clean_audit["layer2_ngram_and_clause_overlap"]["n_4gram_violations"] == 0
    assert clean_audit["layer2_ngram_and_clause_overlap"]["n_clause25_violations"] == 0
    assert clean_audit["layer3_target_and_carrier_disjointness"]["n_target_token_violations"] == 0
    assert clean_audit["layer3_target_and_carrier_disjointness"]["n_carrier_phrase_violations"] == 0
    assert clean_audit["layer4_speaker_disjointness"]["passed"] is True

    # Negative tests: intentionally inject a leak into EACH of the 4 layers!
    # Layer 1: exact sentence from minimal_pairs_40.json
    l1 = tt.verify_zero_leakage_strict(
        train_records=[{"id": "leak1", "speaker_id": "s1", "untoned_text": "Saa aduane yi yɛ papa paa."}],
    )
    assert l1["passed"] is False and l1["layer1_exact_overlap"]["n_violations"] == 1

    # Layer 2a: 4-gram from minimal_pairs_40.json
    l2_ng = tt.verify_zero_leakage_strict(
        curated_records=[{"id": "leak2a", "target_word": "x", "untoned_text": "Kwame aduane yi yɛ papa nnɛ."}],
    )
    assert l2_ng["passed"] is False and l2_ng["layer2_ngram_and_clause_overlap"]["n_4gram_violations"] == 1

    # Layer 2b: >=25-char clause from eval_sentences_30.json
    l2_cl = tt.verify_zero_leakage_strict(
        curated_records=[
            {
                "id": "leak2b",
                "target_word": "x",
                "untoned_text": "Kwame ka sɛ nnipa nnan bi gyinagyina baabi nnɛ.",
            }
        ],
    )
    assert l2_cl["passed"] is False and l2_cl["layer2_ngram_and_clause_overlap"]["n_clause25_violations"] == 1

    # Layer 3a: MP target token overlap ("kɛseɛ")
    l3_tok = tt.verify_zero_leakage_strict(
        curated_records=[{"id": "leak3a", "target_word": "Aban kɛseɛ", "untoned_text": "Aban kɛseɛ no si hɔ."}],
    )
    assert l3_tok["passed"] is False and l3_tok["layer3_target_and_carrier_disjointness"]["n_target_token_violations"] == 1

    # Layer 3b: banned carrier phrase ("da biara")
    l3_car = tt.verify_zero_leakage_strict(
        curated_records=[{"id": "leak3b", "target_word": "dɔ", "untoned_text": "Kwame dɔ afuom da biara."}],
    )
    assert l3_car["passed"] is False and l3_car["layer3_target_and_carrier_disjointness"]["n_carrier_phrase_violations"] == 1

    # Layer 4: speaker overlap between train and test
    l4 = tt.verify_zero_leakage_strict(
        train_records=[{"id": "t1", "speaker_id": "shared_spk", "untoned_text": "Kwame dɔ afuom nnɛ."}],
        test_records=[{"id": "e1", "speaker_id": "shared_spk", "untoned_text": "Yaw hu asuo nnɛ."}],
    )
    assert l4["passed"] is False and l4["layer4_speaker_disjointness"]["passed"] is False


# ---------------------------------------------------------------------------
# 7. Wiktionary Soft Prior (`WiktionarySoftPrior`)
# ---------------------------------------------------------------------------
def test_wiktionary_soft_prior_ambiguity_and_strict_exclude() -> None:
    prior_strict = tt.WiktionarySoftPrior(
        tt.DEFAULT_WIKTIONARY_JSON,
        strict_lexicon_exclude=True,
        minimal_pairs_json=tt.DEFAULT_MINIMAL_PAIRS_JSON,
    )
    prior_unfiltered = tt.WiktionarySoftPrior(
        tt.DEFAULT_WIKTIONARY_JSON,
        strict_lexicon_exclude=False,
        minimal_pairs_json=tt.DEFAULT_MINIMAL_PAIRS_JSON,
    )

    assert len(prior_strict.table) > 50
    assert prior_strict.n_excluded_lemmas > 0
    # MP target tokens must be absent under strict_lexicon_exclude=True
    for mp_tok in ("papa", "ba", "da", "tɔ", "bɔ", "sika", "dan"):
        assert mp_tok not in prior_strict.table

    # Find an unambiguous and an ambiguous entry in the strict table
    amb_word = next((w for w, v in prior_strict.table.items() if v[3] == 1.0), None)
    unamb_word = next((w for w, v in prior_strict.table.items() if v[3] == 0.0), None)
    assert amb_word is not None and unamb_word is not None

    text = f"{unamb_word} {amb_word} zzznotaword"
    tbu_pos = find_akan_tbu_positions(text)
    feats = prior_strict.extract_features(text, tbu_pos)
    assert feats.shape == (len(tbu_pos), 4)

    # First word (unambiguous): in_wikt == 1.0, is_ambiguous == 0.0, p_H + p_L == 1.0
    n_u = prior_strict.table[unamb_word][0]
    assert np.all(feats[:n_u, 0] == 1.0)
    assert np.all(feats[:n_u, 3] == 0.0)
    assert np.allclose(feats[:n_u, 1] + feats[:n_u, 2], 1.0)

    # Second word (ambiguous): in_wikt == 1.0, is_ambiguous == 1.0
    n_a = prior_strict.table[amb_word][0]
    assert np.all(feats[n_u : n_u + n_a, 0] == 1.0)
    assert np.all(feats[n_u : n_u + n_a, 3] == 1.0)
    assert np.allclose(feats[n_u : n_u + n_a, 1] + feats[n_u : n_u + n_a, 2], 1.0)

    # Unknown word: all zeros
    assert np.all(feats[n_u + n_a :] == 0.0)
    assert len(prior_unfiltered.table) > len(prior_strict.table)


# ---------------------------------------------------------------------------
# 8. Kill-Gate 2.2 v3 Metrics, Evaluator & `theta_ds` Calibration
# ---------------------------------------------------------------------------
def test_v3_metrics_kill_gate_and_calibrate_theta_ds() -> None:
    rec1 = {
        "id": "r1",
        "speaker_id": "waxal_twi_spk_2",
        "untoned_text": "Kwame kɔ",
        "tbu_tones": ["H", "H", "!H"],
        "tbu_confidences": [0.99, 0.98, 0.70],
    }
    rec2 = {
        "id": "r2",
        "speaker_id": "new_twi_spk_spk_0019",
        "untoned_text": "Abena da",
        "tbu_tones": ["L", "H", "H", "L"],
        "tbu_confidences": [0.97, 0.96, 0.80, 0.99],
    }

    # Prediction: rec1 predicts ["H", "H", "H"] (0 binary HL errors, 1 3-cl !H error on low-conf!)
    # rec2 predicts ["L", "H", "L", "L"] (1 binary HL error on low-conf idx 2, 0 on high-conf!)
    p1 = ProjectionResult(
        untoned_text="Kwame kɔ",
        raw_pred=apply_surface_tones("Kwame kɔ", ["H", "H", "H"], strict=True),
        raw_base_preserved=True,
        raw_eps_openo_preserved=True,
        guarded_unicode=apply_surface_tones("Kwame kɔ", ["H", "H", "H"], strict=True),
        guarded_ascii=apply_surface_tones("Kwame kɔ", ["H", "H", "H"], style="ascii", strict=True),
        tbu_tones=["H", "H", "H"],
        guarded_base_preserved=True,
        n_tbus=3,
        n_projected_direct=3,
        n_filled_fallback=0,
        n_phonology_repaired=0,
        guard_modified=False,
    )
    p2 = ProjectionResult(
        untoned_text="Abena da",
        raw_pred=apply_surface_tones("Abena da", ["L", "H", "L", "L"], strict=True),
        raw_base_preserved=True,
        raw_eps_openo_preserved=True,
        guarded_unicode=apply_surface_tones("Abena da", ["L", "H", "L", "L"], strict=True),
        guarded_ascii=apply_surface_tones("Abena da", ["L", "H", "L", "L"], style="ascii", strict=True),
        tbu_tones=["L", "H", "L", "L"],
        guarded_base_preserved=True,
        n_tbus=4,
        n_projected_direct=4,
        n_filled_fallback=0,
        n_phonology_repaired=0,
        guard_modified=False,
    )

    m = tt.compute_tone_tagger_metrics_v3([rec1, rec2], [p1, p2])
    assert abs(m["binary_hl_der"] - (1 / 7)) < 1e-5
    assert m["binary_hl_der_high_conf"] == 0.0
    assert m["high_conf_hl_errors"] == 0
    assert m["low_conf_tbus"] == 2
    assert m["low_conf_hl_errors"] == 1
    assert abs(m["binary_hl_der_low_conf"] - 0.5) < 1e-5
    assert "waxal_twi_spk_2" in m["per_speaker_v3"]
    assert "new_twi_spk_spk_0019" in m["per_speaker_v3"]
    assert m["per_speaker_v3"]["waxal_twi_spk_2"]["binary_hl_der"] == 0.0
    assert abs(m["per_speaker_v3"]["new_twi_spk_spk_0019"]["binary_hl_der"] - 0.25) < 1e-5

    # Calibrate theta_ds: true !H has prob 0.72, false H has prob 0.45 -> optimal theta in (0.45, 0.72]
    val_recs = [
        {"tbu_tones": ["H", "!H", "H", "L", "H", "H", "L", "L", "L", "L", "L", "L", "L", "L", "L", "L"]}
    ]
    val_hl = [["H", "H", "H", "L", "H", "H", "L", "L", "L", "L", "L", "L", "L", "L", "L", "L"]]
    val_ds_p = [[0.9, 0.72, 0.45, 0.9, 0.9, 0.42, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]]
    cal = tt.calibrate_theta_ds(val_recs, val_hl, val_ds_p, max_ds_rate=0.085)
    assert 0.46 <= cal["theta_ds"] <= 0.72
    assert cal["best_f1"] == 1.0
    assert cal["best_ds_rate"] <= 0.085
    assert cal["fallback_used"] is False

    # Kill-Gate 2.2 v3 requires ALL 4 gates (G1 H/L DER, G2 base pres, G3 MP, G4 zero leakage)
    mini_mp = [
        {
            "id": "mp_01",
            "pair_group": "lex_01",
            "category": "lexical_minimal_pair",
            "twi_text": "Saa aduane yi yɛ papa paa.",
            "target_word": "papa",
            "expected_tone_pattern": "H.H",
        },
        {
            "id": "mp_02",
            "pair_group": "lex_01",
            "category": "lexical_minimal_pair",
            "twi_text": "Me papa kɔɔ afuom anɔpa yi.",
            "target_word": "papa",
            "expected_tone_pattern": "L.L",
        },
    ]

    def _oracle_predict(texts):
        mapping = {
            "Kwame kɔ": p1,
            "Abena da": p2,
            "Saa aduane yi yɛ papa paa.": ProjectionResult(
                untoned_text="Saa aduane yi yɛ papa paa.",
                raw_pred="ok",
                raw_base_preserved=True,
                raw_eps_openo_preserved=True,
                guarded_unicode=apply_surface_tones(
                    "Saa aduane yi yɛ papa paa.",
                    ["H"] * len(find_akan_tbu_positions("Saa aduane yi yɛ papa paa.")),
                    strict=True,
                ),
                guarded_ascii=apply_surface_tones(
                    "Saa aduane yi yɛ papa paa.",
                    ["H"] * len(find_akan_tbu_positions("Saa aduane yi yɛ papa paa.")),
                    style="ascii",
                    strict=True,
                ),
                tbu_tones=["H"] * len(find_akan_tbu_positions("Saa aduane yi yɛ papa paa.")),
                guarded_base_preserved=True,
                n_tbus=len(find_akan_tbu_positions("Saa aduane yi yɛ papa paa.")),
                n_projected_direct=len(find_akan_tbu_positions("Saa aduane yi yɛ papa paa.")),
                n_filled_fallback=0,
                n_phonology_repaired=0,
                guard_modified=False,
            ),
            "Me papa kɔɔ afuom anɔpa yi.": ProjectionResult(
                untoned_text="Me papa kɔɔ afuom anɔpa yi.",
                raw_pred="ok",
                raw_base_preserved=True,
                raw_eps_openo_preserved=True,
                guarded_unicode=apply_surface_tones(
                    "Me papa kɔɔ afuom anɔpa yi.",
                    ["L"] * len(find_akan_tbu_positions("Me papa kɔɔ afuom anɔpa yi.")),
                    strict=True,
                ),
                guarded_ascii=apply_surface_tones(
                    "Me papa kɔɔ afuom anɔpa yi.",
                    ["L"] * len(find_akan_tbu_positions("Me papa kɔɔ afuom anɔpa yi.")),
                    style="ascii",
                    strict=True,
                ),
                tbu_tones=["L"] * len(find_akan_tbu_positions("Me papa kɔɔ afuom anɔpa yi.")),
                guarded_base_preserved=True,
                n_tbus=len(find_akan_tbu_positions("Me papa kɔɔ afuom anɔpa yi.")),
                n_projected_direct=len(find_akan_tbu_positions("Me papa kɔɔ afuom anɔpa yi.")),
                n_filled_fallback=0,
                n_phonology_repaired=0,
                guard_modified=False,
            ),
        }
        return [mapping[t] for t in texts]

    # Passing all 4 gates (binary_hl_der = 1/7 = 14.29% <= 15%, MP = 100%, leakage passed)
    rep_pass = tt.evaluate_kill_gate_22_v3(
        [rec1, rec2],
        _oracle_predict,
        minimal_pairs=mini_mp,
        train_speakers=["other_spk"],
        leakage_audit={"passed": True, "counts": {}},
        backbone="mock-tiny",
    )
    assert rep_pass["gates"]["g1_hl_der_pass"] is True
    assert rep_pass["gates"]["g2_base_pres_pass"] is True
    assert rep_pass["gates"]["g3_mp_pass"] is True
    assert rep_pass["gates"]["g4_zero_leakage_pass"] is True
    assert rep_pass["gates"]["overall_kill_gate_22_v3_pass"] is True

    md = tt.format_kill_gate_summary_v3_md(rep_pass)
    assert "PASS" in md and "waxal_twi_spk_2" in md and "new_twi_spk_spk_0019" in md

    # Failing leakage gate MUST fail overall v3 gate even if DER & MP pass
    rep_leak_fail = tt.evaluate_kill_gate_22_v3(
        [rec1, rec2],
        _oracle_predict,
        minimal_pairs=mini_mp,
        train_speakers=["other_spk"],
        leakage_audit={"passed": False, "counts": {}},
    )
    assert rep_leak_fail["gates"]["g4_zero_leakage_pass"] is False
    assert rep_leak_fail["gates"]["overall_kill_gate_22_v3_pass"] is False


# ---------------------------------------------------------------------------
# 9. Checkpoint Save/Resume, `--no-crf` Ablation, Stage 2 Distill & Smoke Test
# ---------------------------------------------------------------------------
def test_no_crf_ablation_distill_stage2_and_full_smoke_test(tmp_path: Path) -> None:
    # 1. Full offline smoke test (train -> resume -> distill -> eval -> infer)
    smoke_res = tt.run_smoke_test(tmp_path / "smoke")
    assert smoke_res["ok"] is True
    assert smoke_res["phase1_step"] == 2
    assert smoke_res["phase2_step"] == 4
    assert smoke_res["phase2_resumed_from"] is not None
    assert smoke_res["leakage_audit_passed"] is True
    assert smoke_res["eval_raw_base_pres"] == 1.0
    assert smoke_res["eval_guard_rate"] == 0.0
    assert smoke_res["infer_base_pres"] == 1.0

    # 2. `--no-crf` ablation + Stage 2 soft distillation (`--distill-targets-jsonl` + `--distill-hard-crf`)
    synth_recs = tt.build_synthetic_step21_dataset_v3(n_speakers=6)
    distill_path = tmp_path / "smoke" / "distill_targets.jsonl"
    assert distill_path.is_file()

    cfg_no_crf = tt.ToneTaggerTrainConfig(
        backbone="mock-tiny",
        use_crf=False,
        use_wiktionary_prior=False,
        batch_size=8,
        eval_batch_size=16,
        epochs=1,
        max_steps=2,
        eval_steps=2,
        save_steps=2,
        logging_steps=1,
        freeze_backbone_steps=0,
        curated_ratio=0.25,
        precision="fp32",
        device="cpu",
        seed=99,
        distill_targets_jsonl=str(distill_path),
        distill_hard_crf=True,
    )
    sum_nocrf = tt.train_tone_tagger(synth_recs, tmp_path / "run_nocrf", cfg_no_crf, minimal_pairs=[])
    assert sum_nocrf["use_crf"] is False
    assert sum_nocrf["n_distill_merged"] > 0
    assert sum_nocrf["kill_gate_22_v3"]["raw_base_preservation_rate"] == 1.0

    # 3. Verify StratifiedCurriculumBatchSampler always pairs (rec_a, rec_b) in same batch
    pairs = tt.build_contextual_tone_curriculum()[:10]
    sampler = tt.StratifiedCurriculumBatchSampler(
        synth_recs, pairs, batch_size=10, curated_ratio=0.20, seed=42
    )
    batches = sampler.iter_epoch_batches(epoch=0)
    assert len(batches) >= 1
    for b in batches:
        cur_items = [r for r in b if r.get("is_curated")]
        assert len(cur_items) == 2
        assert cur_items[0]["pair_id"] == cur_items[1]["pair_id"]
        assert cur_items[0]["pair_side"] != cur_items[1]["pair_side"]

    # 4. Verify CLI parser accepts all locked notebook flags cleanly
    parser = tt.build_arg_parser()
    ns_train = parser.parse_args(
        [
            "train",
            "--input-jsonl", "in.jsonl",
            "--output-dir", "out_dir",
            "--backbone", "Davlan/afro-xlmr-large-76L",
            "--no-crf",
            "--no-wiktionary-prior",
            "--no-strict-lexicon-exclude",
            "--no-curated",
            "--distill-hard-crf",
            "--resplit",
            "--resume",
            "--cu-cap", "7.5",
        ]
    )
    assert ns_train.command == "train"
    assert ns_train.no_crf is True
    assert ns_train.use_wiktionary_prior is False
    assert ns_train.strict_lexicon_exclude is False
    assert ns_train.no_curated is True
    assert ns_train.distill_hard_crf is True
    assert ns_train.cu_cap == 7.5


# ---------------------------------------------------------------------------
# 10. CANINE Tokenizer & Model Path, 4x Padding & Slow-Tokenizer Guard
# ---------------------------------------------------------------------------
def test_canine_tokenizer_and_model_path() -> None:
    from types import SimpleNamespace
    import torch.nn as nn

    class MockCanineTokenizer:
        is_fast = False
        unk_token_id = None
        pad_token_id = 0
        cls_token_id = 57344
        sep_token_id = 57345
        bos_token_id = None
        eos_token_id = None

        def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
            ids = [ord(ch) for ch in text]
            if add_special_tokens:
                return [self.cls_token_id] + ids + [self.sep_token_id]
            return ids

        def __call__(self, *args, **kwargs):
            if kwargs.get("return_offsets_mapping"):
                raise NotImplementedError("CanineTokenizer is slow and does not support return_offsets_mapping")
            raise AssertionError("CANINE path should tokenize via encode(), not __call__ with offsets")

    class MockCanineModel(nn.Module):
        def __init__(self, d_enc: int = 64) -> None:
            super().__init__()
            self.config = SimpleNamespace(
                hidden_size=d_enc,
                num_hidden_layers=2,
                model_type="canine",
            )
            self.proj = nn.Embedding(65536, d_enc)

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            output_hidden_states: bool = False,
        ) -> SimpleNamespace:
            bsz, seq_len = input_ids.shape
            assert seq_len % 4 == 0, f"CANINE requires seq_len divisible by 4, got {seq_len}"
            full_h = self.proj(input_ids.clamp(0, 65535))
            # Mirror real CanineModel: intermediate hidden_states are 4x downsampled (S // 4)
            down_h = full_h[:, ::4, :]
            return SimpleNamespace(
                last_hidden_state=full_h,
                hidden_states=(down_h, down_h),
            )

    canine_tok = MockCanineTokenizer()
    # Non-multiple-of-4 max_length (35) MUST round down to 32; tiny (2) rounds to 4
    wrapper = tt.TBUAlignmentTokenizer("google/canine-s", tokenizer=canine_tok, max_length=35)
    assert wrapper.is_canine is True
    assert wrapper.apply_eps_fold is False
    assert wrapper.max_length == 32

    wrapper_min = tt.TBUAlignmentTokenizer("google/canine-s", tokenizer=canine_tok, max_length=2)
    assert wrapper_min.max_length == 4

    # Guard against tokenizers where cls_token_id/bos_token_id and sep_token_id/eos_token_id are None
    class NoneSpecialIdsCanineTok(MockCanineTokenizer):
        cls_token_id = None
        sep_token_id = None

    wrapper_none_ids = tt.TBUAlignmentTokenizer("google/canine-s", tokenizer=NoneSpecialIdsCanineTok())
    assert isinstance(wrapper_none_ids.cls_token_id, int)
    assert isinstance(wrapper_none_ids.sep_token_id, int)

    # Tokenize both short and window-exceeding Twi text (including capital Ɛ preserved without fold)
    short_txt = "Ɛdan no si hɔ."
    long_txt = "Ɛdan kɛseɛ yi si bepɔ tenten no so wɔ kurom hɔ nnɛ."
    enc_short = wrapper.encode_example(short_txt)
    assert enc_short.encoder_text == short_txt  # no Ɛ -> ɛ fold for CANINE
    assert len(enc_short.tbu_positions) == len(find_akan_tbu_positions(short_txt))

    batch = tt.collate_tagger_batch(
        [{"untoned_text": short_txt}, {"untoned_text": long_txt}],
        wrapper,
        include_targets=False,
    )
    assert batch["win_input_ids"].shape[1] % 4 == 0
    assert batch["win_input_ids"].shape[1] <= wrapper.max_length

    # Run AkanToneTaggerModel forward + decode on mock CanineModel
    torch.manual_seed(3)
    cfg = tt.ToneTaggerConfig(
        backbone="google/canine-s",
        use_wiktionary_prior=False,
        max_length=35,
    )
    mods = tt.get_torch_modules()
    model = mods["AkanToneTaggerModel"](MockCanineModel(d_enc=64), cfg)
    model.eval()

    with torch.no_grad():
        out = model(
            win_input_ids=batch["win_input_ids"],
            win_attention_mask=batch["win_attention_mask"],
            char_ids=batch["char_ids"],
            tbu_char_pos=batch["tbu_char_pos"],
            tbu_win_idx=batch["tbu_win_idx"],
            tbu_tok_indices=batch["tbu_tok_indices"],
            tbu_tok_mask=batch["tbu_tok_mask"],
            tbu_char_off=batch["tbu_char_off"],
            tbu_subword_ord=batch["tbu_subword_ord"],
            tbu_subword_cnt=batch["tbu_subword_cnt"],
            tbu_micro=batch["tbu_micro"],
            tbu_mask=batch["tbu_mask"],
            tbu_wikt=batch["tbu_wikt"],
        )
    assert torch.isfinite(out["emit_hl"]).all()
    assert torch.isfinite(out["z_ds"]).all()

    preds = tt.predict_texts(model, wrapper, [short_txt, long_txt], device="cpu")
    assert len(preds) == 2
    for raw_t, pr in zip((short_txt, long_txt), preds):
        assert pr.raw_base_preserved is True
        assert strip_surface_tones(pr.guarded_unicode) == raw_t

    # Non-CANINE slow tokenizer MUST be rejected with ValueError
    class SlowNonCanineTokenizer(tt.MockSubwordTokenizer):
        def __init__(self) -> None:
            super().__init__()
            self.is_fast = False

    with pytest.raises(ValueError, match="slow tokenizer"):
        tt.TBUAlignmentTokenizer("Davlan/afro-xlmr-large-76L", tokenizer=SlowNonCanineTokenizer())


# ---------------------------------------------------------------------------
# 11. Stage 2 Hard-CRF Promotion (CRF Enabled) & Pairwise Margin Gradient Sign
# ---------------------------------------------------------------------------
def test_distill_hard_crf_with_crf_enabled_and_pairwise_margin_grad() -> None:
    torch.manual_seed(17)
    cfg = tt.ToneTaggerConfig(backbone="mock-tiny", use_crf=True, use_wiktionary_prior=False)
    model, wrapper = tt.build_backbone_and_model(cfg)
    assert model.crf is not None

    # Part A: CRF enabled + distill_hard_crf promotion gated on raw_p_h >= 0.95
    # Low-conf TBU at index 2 (conf=0.70 < tau_mask=0.88) has soft_p_h=0.84 (<0.95)
    # but raw_p_h=0.97 (>=0.95) -> MUST promote into CRF allowed_mask!
    rec_promote = {
        "untoned_text": "Kwame kɔ fie",
        "tbu_tones": ["H", "H", "L", "L", "H"],
        "tbu_confidences": [0.99, 0.98, 0.70, 0.97, 0.99],
        "source": "waxal_twi",
        "soft_p_h": [None, None, 0.84, None, None],
        "raw_p_h": [None, None, 0.97, None, None],
        "soft_weight": [0.0, 0.0, 0.47, 0.0, 0.0],
    }
    rec_below = dict(rec_promote)
    rec_below["raw_p_h"] = [None, None, 0.91, None, None]  # < 0.95 -> no promotion

    batch_prom = tt.collate_tagger_batch([rec_promote], wrapper, include_targets=True)
    batch_below = tt.collate_tagger_batch([rec_below], wrapper, include_targets=True)

    outputs = model(
        win_input_ids=batch_prom["win_input_ids"],
        win_attention_mask=batch_prom["win_attention_mask"],
        char_ids=batch_prom["char_ids"],
        tbu_char_pos=batch_prom["tbu_char_pos"],
        tbu_win_idx=batch_prom["tbu_win_idx"],
        tbu_tok_indices=batch_prom["tbu_tok_indices"],
        tbu_tok_mask=batch_prom["tbu_tok_mask"],
        tbu_char_off=batch_prom["tbu_char_off"],
        tbu_subword_ord=batch_prom["tbu_subword_ord"],
        tbu_subword_cnt=batch_prom["tbu_subword_cnt"],
        tbu_micro=batch_prom["tbu_micro"],
        tbu_mask=batch_prom["tbu_mask"],
    )

    loss_no_hard = model.compute_loss(
        outputs,
        tbu_mask=batch_prom["tbu_mask"],
        gold_hl=batch_prom["gold_hl"],
        gold_is_ds=batch_prom["gold_is_ds"],
        gold_is_high_or_ds=batch_prom["gold_is_high_or_ds"],
        tbu_conf=batch_prom["tbu_conf"],
        is_curated=batch_prom["is_curated"],
        is_noisy_acoustic=batch_prom["is_noisy_acoustic"],
        soft_p_h=batch_prom["soft_p_h"],
        distill_raw_p_h=batch_prom["distill_raw_p_h"],
        soft_weight=batch_prom["soft_weight"],
        distill_hard_crf=False,
    )
    loss_with_hard = model.compute_loss(
        outputs,
        tbu_mask=batch_prom["tbu_mask"],
        gold_hl=batch_prom["gold_hl"],
        gold_is_ds=batch_prom["gold_is_ds"],
        gold_is_high_or_ds=batch_prom["gold_is_high_or_ds"],
        tbu_conf=batch_prom["tbu_conf"],
        is_curated=batch_prom["is_curated"],
        is_noisy_acoustic=batch_prom["is_noisy_acoustic"],
        soft_p_h=batch_prom["soft_p_h"],
        distill_raw_p_h=batch_prom["distill_raw_p_h"],
        soft_weight=batch_prom["soft_weight"],
        distill_hard_crf=True,
        distill_hard_threshold=0.95,
    )
    loss_below_thr = model.compute_loss(
        outputs,
        tbu_mask=batch_below["tbu_mask"],
        gold_hl=batch_below["gold_hl"],
        gold_is_ds=batch_below["gold_is_ds"],
        gold_is_high_or_ds=batch_below["gold_is_high_or_ds"],
        tbu_conf=batch_below["tbu_conf"],
        is_curated=batch_below["is_curated"],
        is_noisy_acoustic=batch_below["is_noisy_acoustic"],
        soft_p_h=batch_below["soft_p_h"],
        distill_raw_p_h=batch_below["distill_raw_p_h"],
        soft_weight=batch_below["soft_weight"],
        distill_hard_crf=True,
        distill_hard_threshold=0.95,
    )

    assert torch.isfinite(loss_with_hard["loss_crf"])
    assert torch.isfinite(loss_with_hard["loss"])
    # Promoting index 2 from {L, H} to {H} MUST strictly increase CRF NLL vs marginalization
    assert abs(loss_with_hard["loss_crf"].item() - loss_no_hard["loss_crf"].item()) > 1e-4
    # Below threshold (0.91 < 0.95) MUST NOT promote
    assert abs(loss_below_thr["loss_crf"].item() - loss_no_hard["loss_crf"].item()) < 1e-6

    model.zero_grad()
    loss_with_hard["loss"].backward()
    crf_grads = [p.grad for p in model.crf.parameters() if p.grad is not None]
    assert len(crf_grads) > 0
    assert all(torch.isfinite(g).all() for g in crf_grads)

    # Part B: Pairwise contrast margin loss produces non-zero gradient with exact right sign
    pair_a, pair_b = tt.build_contextual_tone_curriculum()[0]
    pair_batch = tt.collate_tagger_batch([pair_a, pair_b], wrapper, include_targets=True)
    contrasts = pair_batch["pair_contrasts"]
    assert len(contrasts) >= 1

    bsz, t_max = pair_batch["tbu_mask"].shape
    # Zero emissions -> margin (2.0) is strictly violated so ReLU gradient is active
    emit_req = torch.zeros((bsz, t_max, 2), dtype=torch.float32, requires_grad=True)
    z_ds_zero = torch.zeros((bsz, t_max), dtype=torch.float32)

    pair_losses = model.compute_loss(
        {"emit_hl": emit_req, "z_ds": z_ds_zero},
        tbu_mask=pair_batch["tbu_mask"],
        gold_hl=pair_batch["gold_hl"],
        gold_is_ds=pair_batch["gold_is_ds"],
        gold_is_high_or_ds=pair_batch["gold_is_high_or_ds"],
        tbu_conf=pair_batch["tbu_conf"],
        is_curated=pair_batch["is_curated"],
        is_noisy_acoustic=pair_batch["is_noisy_acoustic"],
        pair_margin_weight=0.20,
        pair_margin=2.0,
        pair_contrasts=contrasts,
    )
    assert pair_losses["loss_pair"].item() > 0.0
    pair_losses["loss_pair"].backward()
    assert emit_req.grad is not None

    for idx_a, idx_b, ka, kb, sign_val in contrasts:
        # loss_pair = w * mean(relu(margin - sign_val * ((e_a1 - e_a0) - (e_b1 - e_b0))))
        # d(loss_pair)/d(e_a1) has opposite sign of sign_val; d/d(e_a0) has same sign of sign_val
        ga_l = emit_req.grad[idx_a, ka, 0].item()
        ga_h = emit_req.grad[idx_a, ka, 1].item()
        gb_l = emit_req.grad[idx_b, kb, 0].item()
        gb_h = emit_req.grad[idx_b, kb, 1].item()
        if sign_val > 0:
            assert ga_h < 0.0 and ga_l > 0.0
            assert gb_h > 0.0 and gb_l < 0.0
        else:
            assert ga_h > 0.0 and ga_l < 0.0
            assert gb_h < 0.0 and gb_l > 0.0


# ---------------------------------------------------------------------------
# 12. Curated Curriculum Carrier Consistency & Wiktionary Gold Alignment
# ---------------------------------------------------------------------------
def test_curated_curriculum_carrier_consistency_and_wiktionary_alignment() -> None:
    from collections import defaultdict

    pairs = tt.build_contextual_tone_curriculum()
    assert len(pairs) == 250

    # 1. Verify zero conflicting tone annotations on non-target carrier words across all 500 sentences
    carrier_patterns: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for rec_a, rec_b in pairs:
        # Verify ds_assoc aligns downstepped noun (!H) in A vs overt-prefix noun (L) in B
        if rec_a["pair_id"].startswith("ds_assoc_"):
            assert len(rec_a["contrast_tbu_pairs"]) == 1
            ka, kb = rec_a["contrast_tbu_pairs"][0]
            assert rec_a["tbu_tones"][ka] == "!H"
            assert rec_b["tbu_tones"][kb] == "L"

        for rec in (rec_a, rec_b):
            txt = rec["untoned_text"].rstrip(".")
            assert txt.count("fɛfɛɛfɛ") <= 1, f"Repeated fɛfɛɛfɛ in {rec['id']}: {txt}"
            words = txt.split()
            tones = rec["tbu_tones"]
            tw_toks = set(tt._ALPHA_TOKEN_RE.findall(rec["target_word"].lower()))
            cursor = 0
            for w in words:
                n_tbu = len(find_akan_tbu_positions(w))
                wt = tuple(tones[cursor : cursor + n_tbu])
                cursor += n_tbu
                if w.lower() not in tw_toks:
                    carrier_patterns[w.lower()].add(wt)
            assert cursor == len(tones)

    conflicts = {w: sorted(pats) for w, pats in carrier_patterns.items() if len(pats) > 1}
    assert conflicts == {}, f"Conflicting carrier word tones found: {conflicts}"

    # 2. Cross-check key high-frequency carriers against unambiguous Wiktionary gold entries
    wikt_raw = json.loads(tt.DEFAULT_WIKTIONARY_JSON.read_text(encoding="utf-8"))
    entries = wikt_raw if isinstance(wikt_raw, list) else wikt_raw.get("entries", wikt_raw.get("items", []))
    wikt_by_word: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for e in entries:
        orth = str(e.get("orthography") or "").strip().lower()
        tseq = e.get("tone_sequence") or []
        if orth and len(find_akan_tbu_positions(orth)) == len(tseq):
            wikt_by_word[orth].add(tuple(tseq))

    expected_key_carriers = {
        "wɔ": ("L",),
        "nsuo": ("L", "H", "H"),
        "aban": ("L", "H", "H"),
        "ɔman": ("L", "H", "H"),
        "ɛkwan": ("L", "H", "H"),
        "ma": ("L",),
        "yaw": ("L",),
        "kwan": ("H", "H"),
    }
    for word_low, expected_t in expected_key_carriers.items():
        assert word_low in wikt_by_word and expected_t in wikt_by_word[word_low]
        # Verify both _CARRIER_WORD_TONES (all casing variants) and actual carrier usages match
        for ck, cv in tt._CARRIER_WORD_TONES.items():
            if ck.lower() == word_low:
                assert tuple(cv) == expected_t, f"_CARRIER_WORD_TONES[{ck!r}]={cv} != {expected_t}"
        if word_low in carrier_patterns:
            assert carrier_patterns[word_low] == {expected_t}, (
                f"Carrier usage for {word_low!r} was {carrier_patterns[word_low]}, expected {expected_t}"
            )


# ---------------------------------------------------------------------------
# 13. Kill-Gate G4 Requires Leakage Audit & Idempotent Resume on ID-less JSONL
# ---------------------------------------------------------------------------
def test_kill_gate_g4_fails_without_leakage_audit_and_resume_idless_jsonl(tmp_path: Path) -> None:
    # Part A: evaluate_kill_gate_22_v3 MUST fail G4 when leakage_audit is None
    # even when train_speakers is disjoint and G1/G2/G3 all pass!
    rec = {
        "id": "r1",
        "speaker_id": "eval_spk_1",
        "untoned_text": "Kwame kɔ",
        "tbu_tones": ["H", "H", "H"],
        "tbu_confidences": [0.99, 0.99, 0.99],
    }
    mini_mp = [
        {
            "id": "mp_01",
            "pair_group": "lex_01",
            "category": "lexical_minimal_pair",
            "twi_text": "Saa aduane yi yɛ papa paa.",
            "target_word": "papa",
            "expected_tone_pattern": "H.H",
        },
        {
            "id": "mp_02",
            "pair_group": "lex_01",
            "category": "lexical_minimal_pair",
            "twi_text": "Me papa kɔɔ afuom anɔpa yi.",
            "target_word": "papa",
            "expected_tone_pattern": "L.L",
        },
    ]

    def _mk_proj(text: str, tone: str) -> ProjectionResult:
        n = len(find_akan_tbu_positions(text))
        ts = [tone] * n
        return ProjectionResult(
            untoned_text=text,
            raw_pred=apply_surface_tones(text, ts, strict=True),
            raw_base_preserved=True,
            raw_eps_openo_preserved=True,
            guarded_unicode=apply_surface_tones(text, ts, strict=True),
            guarded_ascii=apply_surface_tones(text, ts, style="ascii", strict=True),
            tbu_tones=ts,
            guarded_base_preserved=True,
            n_tbus=n,
            n_projected_direct=n,
            n_filled_fallback=0,
            n_phonology_repaired=0,
            guard_modified=False,
        )

    pred_map = {
        "Kwame kɔ": _mk_proj("Kwame kɔ", "H"),
        "Saa aduane yi yɛ papa paa.": _mk_proj("Saa aduane yi yɛ papa paa.", "H"),
        "Me papa kɔɔ afuom anɔpa yi.": _mk_proj("Me papa kɔɔ afuom anɔpa yi.", "L"),
    }

    rep_none = tt.evaluate_kill_gate_22_v3(
        [rec],
        lambda texts: [pred_map[t] for t in texts],
        minimal_pairs=mini_mp,
        train_speakers=["completely_disjoint_train_spk"],
        leakage_audit=None,
    )
    assert rep_none["gates"]["g1_hl_der_pass"] is True
    assert rep_none["gates"]["g2_base_pres_pass"] is True
    assert rep_none["gates"]["g3_mp_pass"] is True
    assert rep_none["gates"]["unseen_speakers_verified"] is True
    assert rep_none["gates"]["g4_zero_leakage_pass"] is False
    assert rep_none["gates"]["overall_kill_gate_22_v3_pass"] is False
    assert "missing leakage_audit.json" in tt.format_kill_gate_summary_v3_md(rep_none)

    # Part B: run_batch_jsonl_inference(..., resume=True) on id-less input must not duplicate rows
    cfg = tt.ToneTaggerConfig(backbone="mock-tiny", use_wiktionary_prior=False)
    model, _wrapper = tt.build_backbone_and_model(cfg)
    ckpt_dir = tmp_path / "mock_ckpt"
    tt.save_checkpoint(ckpt_dir, model=model, tagger_cfg=cfg, save_trainer_state=False)

    in_jsonl = tmp_path / "idless_in.jsonl"
    out_jsonl = tmp_path / "idless_out.jsonl"
    rows_3 = [
        {"untoned_text": "Kwame kɔ fie."},
        {"untoned_text": "Abena dɔ Abusua paa."},
        {"untoned_text": "12345 !!!"},
    ]
    write_jsonl_atomic(in_jsonl, rows_3)

    res1 = tt.run_batch_jsonl_inference(
        ckpt_dir, in_jsonl, out_jsonl, device="cpu", precision="fp32", resume=True
    )
    assert res1["total_input_rows"] == 3
    assert res1["newly_diacritized_rows"] == 3
    assert res1["total_output_rows"] == 3

    saved_1 = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["id"] for r in saved_1] == ["row_000000", "row_000001", "row_000002"]

    # Re-running with resume=True on identical id-less input must add 0 rows (no duplicates!)
    res2 = tt.run_batch_jsonl_inference(
        ckpt_dir, in_jsonl, out_jsonl, device="cpu", precision="fp32", resume=True
    )
    assert res2["resumed_existing_rows"] == 3
    assert res2["newly_diacritized_rows"] == 0
    assert res2["total_output_rows"] == 3

    # Appending a 4th id-less row resumes cleanly and only processes the 1 new row
    write_jsonl_atomic(in_jsonl, rows_3 + [{"untoned_text": "Yaw nom nsuo."}])
    res3 = tt.run_batch_jsonl_inference(
        ckpt_dir, in_jsonl, out_jsonl, device="cpu", precision="fp32", resume=True
    )
    assert res3["resumed_existing_rows"] == 3
    assert res3["newly_diacritized_rows"] == 1
    assert res3["total_output_rows"] == 4
    saved_3 = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [r["id"] for r in saved_3] == ["row_000000", "row_000001", "row_000002", "row_000003"]
