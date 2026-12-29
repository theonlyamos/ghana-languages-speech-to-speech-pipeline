"""Comprehensive CPU unit tests for Stage 3.2b VRPO (`APO-zero` + Real-Twi V3 Anchor) Trainer.

Runs cleanly on CPU with zero GPU / zero `torch` / zero `peft` / zero `omnivoice`:
  1. Lazy ML imports & calibrated CLI defaults (`beta=2.0`, `n_t=4`, `lambda_nll=0.20`, `lr=2e-5`).
  2. `extract-ckpt-from-tar`: selective subdir extraction from multi-checkpoint backup tar,
     optimizer-bloat skipping, path-traversal & symlink/hardlink rejection, atomic staging,
     mandatory SHA-256 verification & idempotent fast-path.
  3. VRPO antithetic shared-mask sampling: stratified `t_k`, non-empty guarantee, exact
     mask identity between `pi_theta` and `pi_ref`.
  4. Codebook-weighted (`[8,8,6,6,4,4,2,2]`) active-codebook length-normalized masked NLL/ELBO
     and strict length invariance.
  5. `APO-zero` gradient signs (`dL/dB_w < 0`, `dL/dB_l > 0`), finite-difference gradient check,
     `pair_weight`, and `chosen_delta_pos_frac`.
  6. PEFT clean wrapper-stripped state-dict extraction (`base_layer`, `lora_A/B`, `modules_to_save`,
     `original_module`, `base_model.model.`).
  7. Stage 3.2a pair shard & Real-Twi V3 anchor shard loaders + portable `.lst` resolution +
     forbidden key / degenerate pair rejection.
  8. End-to-end synthetic training loop with differentiable `FakeOmniVoiceLoRABackend` and real
     `safetensors.numpy`: step-0 identity, shared-mask identity spy, loss drop, `win_acc` rise,
     `delta_w > 0` & `delta_l < 0`, merged `model.safetensors` SHA-256 != base, live adapter
     intact after merge-save-unmerge, valid streaming JSONL metrics, Drive sync, NaN fail-fast,
     `--max-wall-seconds` graceful stop, and bit-for-bit exact `--resume` / `--resume-from`.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
import sys
import tarfile
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np
import pytest
from safetensors.numpy import load_file as st_load_file
from safetensors.numpy import save_file as st_save_file

WORKTREE_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = WORKTREE_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import wave3_vrpo_train as VRPO  # noqa: E402


REQUIRED_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "step",
        "loss_total",
        "loss_apo",
        "loss_anchor",
        "delta_w_mean",
        "delta_l_mean",
        "margin_mean",
        "u_pos_mean",
        "u_neg_mean",
        "win_acc",
        "chosen_delta_pos_frac",
        "grad_norm",
        "lr",
        "vram_gb",
        "elapsed_s",
    }
)


# ---------------------------------------------------------------------------
# Synthetic Fixtures: Base Checkpoint, Pair Shards, Anchor Shards, Fake LoRA Model
# ---------------------------------------------------------------------------
def _npy_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


def _add_tar_bytes(tf: tarfile.TarFile, name: str, data: bytes) -> None:
    ti = tarfile.TarInfo(name=name)
    ti.size = len(data)
    ti.mtime = 0
    ti.mode = 0o644
    tf.addfile(ti, io.BytesIO(data))


def _make_base_checkpoint(
    ckpt_dir: Path,
    *,
    hidden_dim: int = 16,
    vocab_size: int = VRPO.HIGGS_VOCAB_SIZE,
    seed: int = 7,
) -> tuple[Path, str, dict[str, np.ndarray]]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    weights: dict[str, np.ndarray] = {
        "llm.embed_tokens.weight": (rng.normal(0.0, 0.25, size=(vocab_size, hidden_dim))).astype(np.float32),
        "llm.layers.0.self_attn.q_proj.weight": (
            np.eye(hidden_dim, dtype=np.float32) * 0.4 + rng.normal(0.0, 0.08, size=(hidden_dim, hidden_dim)).astype(np.float32)
        ),
        "audio_embeddings.weight": (rng.normal(0.0, 0.25, size=(VRPO.HIGGS_NUM_CODEBOOKS * vocab_size, hidden_dim))).astype(np.float32),
        "audio_heads.weight": (rng.normal(0.0, 0.20, size=(hidden_dim, vocab_size))).astype(np.float32),
        "codebook_layer_offsets": (np.arange(VRPO.HIGGS_NUM_CODEBOOKS, dtype=np.int64) * vocab_size),
    }
    st_save_file(weights, str(ckpt_dir / "model.safetensors"))
    (ckpt_dir / "config.json").write_text(
        json.dumps({"model_type": "omnivoice", "audio_vocab_size": vocab_size, "num_audio_codebook": 8}),
        encoding="utf-8",
    )
    (ckpt_dir / "tokenizer.json").write_text(json.dumps({"version": "1.0"}), encoding="utf-8")
    (ckpt_dir / "special_tokens_map.json").write_text(json.dumps({"pad_token": "<|endoftext|>"}), encoding="utf-8")
    sha = VRPO.sha256_file(ckpt_dir / "model.safetensors")
    return ckpt_dir, sha, weights


def _make_synthetic_pair_shards(
    out_dir: Path,
    *,
    num_pairs: int = 8,
    num_shards: int = 2,
    seed: int = 101,
    with_ref_tokens: bool = True,
) -> dict[str, Path]:
    """Create genuine Stage 3.2a packed pair `.tar` shards matching `wave3_vrpo_pairs.py`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Create optional ref_tokens dir + refs manifest
    refs_dir = out_dir / "ref_tokens"
    refs_dir.mkdir(parents=True, exist_ok=True)
    ref_ids = ("waxal_s4_twi_968", "waxal_s4_twi_925")
    refs_manifest_obj: dict[str, Any] = {"refs": {}}
    for idx, rid in enumerate(ref_ids):
        ref_arr = rng.integers(300 + idx * 50, 340 + idx * 50, size=(8, 6), dtype=np.int16)
        ref_npy = refs_dir / f"{rid}.npy"
        np.save(ref_npy, ref_arr, allow_pickle=False)
        refs_manifest_obj["refs"][rid] = {
            "ref_id": rid,
            "ref_text": "Mèma wo àkyé pápá.",
            "ref_tokens_path": ref_npy.as_posix(),
        }
    refs_manifest_p = out_dir / "refs_manifest.json"
    refs_manifest_p.write_text(json.dumps(refs_manifest_obj, indent=2), encoding="utf-8")

    shard_buckets: list[list[tuple[str, dict[str, Any], np.ndarray, np.ndarray]]] = [
        [] for _ in range(num_shards)
    ]
    categories = ("human_ear_ab", "octave_jump", "pitch_glitch", "tone_cer")
    weights = (2.0, 1.35, 1.25, 1.0)

    for i in range(num_pairs):
        pid = f"vrpo_p{i:04d}_pair0"
        # Winner tokens live cleanly in [10, 18]; loser tokens live cleanly in [120, 128]
        # so the synthetic bidirectional context cleanly separates chosen vs rejected.
        t_w = int(rng.integers(14, 22))
        t_l = int(rng.integers(14, 22))
        w_arr = rng.integers(10, 18, size=(8, t_w), dtype=np.int16)
        l_arr = rng.integers(120, 128, size=(8, t_l), dtype=np.int16)
        cat_idx = i % len(categories)
        rid = ref_ids[i % len(ref_ids)]
        meta = {
            "pair_id": pid,
            "prompt_id": f"vrpo_p{i:04d}",
            "text": f"Kòfí kɔ̀ɔ̀ fíé ànɔ̀pá {i}.",
            "untoned_text": f"Kofi koo fie anopa {i}.",
            "language": "tw",
            "language_id": "twi-asante",
            "ref_id": rid,
            "ref_text": "Mèma wo àkyé pápá." if with_ref_tokens else None,
            "pair_category": categories[cat_idx],
            "pair_weight": weights[cat_idx],
            "w_frames": t_w,
            "l_frames": t_l,
            "w_metrics": {"cer": 0.05},
            "l_metrics": {"cer": 0.35},
            "margins": {"delta_cer": 0.30},
            "winner_cand_id": f"{pid}_cand0",
            "loser_cand_id": f"{pid}_cand1",
        }
        shard_buckets[i % num_shards].append((pid, meta, w_arr, l_arr))

    lst_lines: list[str] = []
    for s_idx, items in enumerate(shard_buckets):
        tar_p = out_dir / f"vrpo_pairs_{s_idx:04d}.tar"
        with tarfile.open(str(tar_p), "w") as tf:
            for pid, meta, w_arr, l_arr in items:
                _add_tar_bytes(tf, f"{pid}.json", json.dumps(meta, sort_keys=True, allow_nan=False).encode("utf-8"))
                _add_tar_bytes(tf, f"{pid}.w.npy", _npy_bytes(w_arr))
                _add_tar_bytes(tf, f"{pid}.l.npy", _npy_bytes(l_arr))
        lst_lines.append(tar_p.resolve().as_posix())

    lst_p = out_dir / "vrpo_pairs.lst"
    lst_p.write_text("\n".join(lst_lines) + "\n", encoding="utf-8")
    return {
        "pair_dir": out_dir,
        "pair_lst": lst_p,
        "refs_manifest": refs_manifest_p,
        "ref_tokens_dir": refs_dir,
    }


def _make_synthetic_anchor_shards(
    root_dir: Path,
    *,
    num_samples: int = 8,
    num_shards: int = 2,
    seed: int = 202,
    fake_mount_prefix: str | None = None,
) -> dict[str, Path]:
    """Create genuine Real-Twi V3 WebDataset anchor shards (`audios/`, `txts_v3_2cl/`, `data_v3_2cl.lst`)."""
    train_dir = root_dir / "train"
    audios_dir = train_dir / "audios"
    txts_dir = train_dir / "txts_v3_2cl"
    audios_dir.mkdir(parents=True, exist_ok=True)
    txts_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    buckets: list[list[tuple[str, str, np.ndarray]]] = [[] for _ in range(num_shards)]
    for i in range(num_samples):
        sid = f"waxal_twi_anchor_{i:04d}"
        t_len = int(rng.integers(14, 22))
        arr = rng.integers(10, 18, size=(8, t_len), dtype=np.int16)
        buckets[i % num_shards].append((sid, f"Àdùàné yɛ̀ dɛ̀ pápá {i}.", arr))

    lst_lines: list[str] = []
    for s_idx, items in enumerate(buckets):
        tar_name = f"shard-{s_idx:06d}.tar"
        jsonl_name = f"shard-{s_idx:06d}.jsonl"
        tar_p = audios_dir / tar_name
        jsonl_p = txts_dir / jsonl_name

        rows: list[str] = []
        secs = 0.0
        with tarfile.open(str(tar_p), "w") as tf:
            for sid, text, arr in items:
                _add_tar_bytes(tf, f"{sid}.npy", _npy_bytes(arr))
                dur = round(arr.shape[1] / VRPO.HIGGS_FRAME_RATE, 4)
                secs += dur
                rows.append(
                    json.dumps(
                        {
                            "id": sid,
                            "text": text,
                            "language_id": "twi-asante",
                            "num_tokens": int(arr.shape[1]),
                            "audio_duration": dur,
                            "duration": dur,
                            "tone_style": "unicode",
                        },
                        ensure_ascii=False,
                    )
                )
        jsonl_p.write_text("\n".join(rows) + "\n", encoding="utf-8")

        if fake_mount_prefix:
            tar_col = f"{fake_mount_prefix}/train/audios/{tar_name}"
            jsonl_col = f"{fake_mount_prefix}/train/txts_v3_2cl/{jsonl_name}"
        else:
            tar_col = tar_p.resolve().as_posix()
            jsonl_col = jsonl_p.resolve().as_posix()
        lst_lines.append(f"{tar_col} {jsonl_col} {len(items)} {secs:.3f}")

    lst_p = train_dir / "data_v3_2cl.lst"
    lst_p.write_text("\n".join(lst_lines) + "\n", encoding="utf-8")
    return {"anchor_dir": root_dir, "anchor_lst": lst_p}


class FakeOmniVoiceLoRABackend:
    """Differentiable NumPy OmniVoice+LoRA backend for end-to-end CPU training/resume tests.

    Mirrors the exact `TorchOmniVoiceBackend` contract:
      - Zero-VRAM `disable_adapter()` toggle for `pi_ref`
      - Zero-initialized `lora_B` -> exact step-0 `pi_theta == pi_ref`
      - Exact analytical backprop through masked CE + APO-zero + lambda_nll anchor
      - Real AdamW optimizer with cosine LR + gradient clipping + NaN/Inf fail-fast
      - Real `merge_adapter() -> extract_clean_merged_state_dict_from_raw() ->
        safetensors.numpy.save_file -> finally: unmerge_adapter()` verifying live adapter
        and base weights remain intact after every checkpoint save!
      - Records `(ref_masks, theta_masks)` on every pair micro-step so tests can assert
        exact VRPO antithetic mask identity!
    """

    def __init__(
        self,
        *,
        base_ckpt: Path,
        lora_r: int = 4,
        lora_alpha: int = 8,
        weight_decay: float = 0.01,
        seed: int = 42,
        inject_nan_on_step: int | None = None,
    ) -> None:
        self.base_ckpt = Path(base_ckpt).resolve()
        weights_p = self.base_ckpt / "model.safetensors"
        self.base_sha256 = VRPO.sha256_file(weights_p)
        loaded = st_load_file(str(weights_p))

        self._orig_weights: dict[str, np.ndarray] = {k: v.copy() for k, v in loaded.items()}
        self._base_keys: set[str] = set(loaded.keys())
        self.embed_audio = loaded["audio_embeddings.weight"].astype(np.float64)  # [8*V, H]
        self.w_base = loaded["llm.layers.0.self_attn.q_proj.weight"].astype(np.float64).copy()  # [H, H]
        self.w_head = loaded["audio_heads.weight"].astype(np.float64)  # [H, V]
        self.offsets = loaded["codebook_layer_offsets"].astype(np.int64)  # [8]

        H = int(self.w_base.shape[0])
        self.hidden_dim = H
        self.vocab_size = int(self.w_head.shape[1])
        self.lora_r = int(lora_r)
        self.lora_alpha = int(lora_alpha)
        self.scaling = float(lora_alpha) / float(lora_r)
        self.weight_decay = float(weight_decay)

        rng = np.random.default_rng(seed + 1337)
        self.lora_A = rng.normal(0.0, 0.35, size=(H, self.lora_r)).astype(np.float64)
        self.lora_B = np.zeros((self.lora_r, H), dtype=np.float64)  # zero-init -> exact step-0 pi_theta == pi_ref

        self.grad_A = np.zeros_like(self.lora_A)
        self.grad_B = np.zeros_like(self.lora_B)

        # AdamW state
        self.adam_t = 0
        self.m_A = np.zeros_like(self.lora_A)
        self.v_A = np.zeros_like(self.lora_A)
        self.m_B = np.zeros_like(self.lora_B)
        self.v_B = np.zeros_like(self.lora_B)

        self.adapter_disabled = False
        self.is_merged = False
        self.inject_nan_on_step = inject_nan_on_step

        self.trainable_params = int(self.lora_A.size + self.lora_B.size)
        self.total_params = int(sum(v.size for v in self._orig_weights.values()) + self.trainable_params)

        # Telemetry spies for unit test assertions
        self.recorded_pair_masks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self.merge_unmerge_events: list[str] = []

    @contextmanager
    def disable_adapter(self) -> Iterator[None]:
        prev = self.adapter_disabled
        self.adapter_disabled = True
        try:
            yield
        finally:
            self.adapter_disabled = prev

    def merge_adapter(self) -> None:
        assert not self.is_merged, "merge_adapter called while already merged"
        self.w_base = self.w_base + self.scaling * (self.lora_A @ self.lora_B)
        self.is_merged = True
        self.merge_unmerge_events.append("merge")

    def unmerge_adapter(self) -> None:
        assert self.is_merged, "unmerge_adapter called while not merged"
        self.w_base = self.w_base - self.scaling * (self.lora_A @ self.lora_B)
        self.is_merged = False
        self.merge_unmerge_events.append("unmerge")

    def _effective_weight(self) -> np.ndarray:
        if self.adapter_disabled or self.is_merged:
            return self.w_base
        return self.w_base + self.scaling * (self.lora_A @ self.lora_B)

    def _encode_features(self, corrupted_ids: np.ndarray) -> np.ndarray:
        """Bidirectional context-mixed features `[B, C, L, H]` from `[B, C, L]` audio tokens."""
        B, C, L = corrupted_ids.shape
        shifted = corrupted_ids + self.offsets[None, :, None]
        tok_emb = self.embed_audio[shifted]  # [B, C, L, H]
        # Bidirectional pooling over unmasked frames (mimics OmniVoice 4D bidirectional attention)
        unmasked = (corrupted_ids != VRPO.HIGGS_AUDIO_MASK_ID).astype(np.float64)  # [B, C, L]
        denom = np.maximum(unmasked.sum(axis=(1, 2), keepdims=True), 1.0)[..., None]  # [B, 1, 1, 1]
        ctx = (tok_emb * unmasked[..., None]).sum(axis=(1, 2), keepdims=True) / denom  # [B, 1, 1, H]
        return tok_emb + ctx

    def _forward_masked_nll(
        self,
        clean_tokens_1: np.ndarray,  # [8, L]
        masks: np.ndarray,           # [B, 8, L] bool
    ) -> tuple[np.ndarray, dict[str, Any]]:
        B, C, L = masks.shape
        clean_b = np.broadcast_to(clean_tokens_1[None, :, :], (B, C, L)).astype(np.int64)
        corrupted = np.where(masks, VRPO.HIGGS_AUDIO_MASK_ID, clean_b)
        z = self._encode_features(corrupted)  # [B, C, L, H]
        w_eff = self._effective_weight()
        u = np.einsum("bclh,hk->bclk", z, w_eff)
        logits = np.einsum("bclk,kv->bclv", u, self.w_head)  # [B, C, L, V]
        per_sample_nll, counts = VRPO.compute_per_sample_masked_nll_np(
            logits, clean_b, masks, VRPO.CODEBOOK_WEIGHTS_NORM
        )
        cache = {
            "z": z,
            "logits": logits,
            "clean_b": clean_b,
            "masks": masks,
            "counts": counts,
        }
        return per_sample_nll, cache

    def _backward_from_nll_grad(
        self,
        cache: dict[str, Any],
        d_loss_d_nll: np.ndarray,  # [B]
    ) -> None:
        z = cache["z"]              # [B, C, L, H]
        logits = cache["logits"]    # [B, C, L, V]
        clean_b = cache["clean_b"]  # [B, C, L]
        masks = cache["masks"]      # [B, C, L]
        counts = cache["counts"]    # [B, C]
        B, C, L, V = logits.shape

        w = np.asarray(VRPO.CODEBOOK_WEIGHTS_NORM, dtype=np.float64)
        active_w = w[None, :] * (counts > 0).astype(np.float64)  # [B, C]
        active_sum = np.maximum(active_w.sum(axis=-1, keepdims=True), 1e-12)  # [B, 1]
        # d(nll_b) / d(token_nll[b, c, l])
        coeff = (
            d_loss_d_nll[:, None, None]
            * (active_w / active_sum)[:, :, None]
            / np.maximum(counts, 1)[:, :, None]
            * masks.astype(np.float64)
        )  # [B, C, L]

        # Softmax probabilities
        max_l = np.max(logits, axis=-1, keepdims=True)
        ex = np.exp(logits - max_l)
        probs = ex / np.sum(ex, axis=-1, keepdims=True)

        d_logits = probs * coeff[..., None]
        b_idx, c_idx, l_idx = np.nonzero(masks)
        d_logits[b_idx, c_idx, l_idx, clean_b[b_idx, c_idx, l_idx]] -= coeff[b_idx, c_idx, l_idx]

        d_u = np.einsum("bclv,kv->bclk", d_logits, self.w_head)
        d_w_eff = np.einsum("bclh,bclk->hk", z, d_u)
        self.grad_A += self.scaling * (d_w_eff @ self.lora_B.T)
        self.grad_B += self.scaling * (self.lora_A.T @ d_w_eff)

    def _build_full_seq(self, target_tokens: np.ndarray, ref_tokens: np.ndarray | None) -> tuple[np.ndarray, int]:
        if ref_tokens is not None:
            seq = np.concatenate([ref_tokens.astype(np.int64), target_tokens.astype(np.int64)], axis=1)
            return seq, int(ref_tokens.shape[1])
        return target_tokens.astype(np.int64), 0

    def _pad_masks_for_ref(self, masks: np.ndarray, ref_len: int) -> np.ndarray:
        if ref_len <= 0:
            return masks
        B, C, T = masks.shape
        out = np.zeros((B, C, ref_len + T), dtype=np.bool_)
        out[:, :, ref_len:] = masks
        return out

    def verify_step0_identity(
        self,
        pair: VRPO.VRPOPairRecord,
        masks_w: np.ndarray,
        masks_l: np.ndarray,
    ) -> float:
        seq_w, ref_len = self._build_full_seq(pair.w_tokens, pair.ref_tokens)
        full_mw = self._pad_masks_for_ref(masks_w, ref_len)
        with self.disable_adapter():
            nll_ref, _ = self._forward_masked_nll(seq_w, full_mw)
        nll_th, _ = self._forward_masked_nll(seq_w, full_mw)
        return float(np.max(np.abs(nll_th - nll_ref)))

    def forward_backward_pair(
        self,
        pair: VRPO.VRPOPairRecord,
        masks_w: np.ndarray,
        masks_l: np.ndarray,
        *,
        beta: float,
        grad_scale: float,
    ) -> dict[str, float]:
        seq_w, ref_len_w = self._build_full_seq(pair.w_tokens, pair.ref_tokens)
        seq_l, ref_len_l = self._build_full_seq(pair.l_tokens, pair.ref_tokens)
        full_mw = self._pad_masks_for_ref(masks_w, ref_len_w)
        full_ml = self._pad_masks_for_ref(masks_l, ref_len_l)

        # Record exact masks seen by pi_ref and pi_theta
        ref_mw_seen = full_mw.copy()
        ref_ml_seen = full_ml.copy()
        with self.disable_adapter():
            nll_ref_w, _ = self._forward_masked_nll(seq_w, ref_mw_seen)
            nll_ref_l, _ = self._forward_masked_nll(seq_l, ref_ml_seen)

        theta_mw_seen = full_mw.copy()
        theta_ml_seen = full_ml.copy()
        nll_th_w, cache_w = self._forward_masked_nll(seq_w, theta_mw_seen)
        nll_th_l, cache_l = self._forward_masked_nll(seq_l, theta_ml_seen)
        self.recorded_pair_masks.append((ref_mw_seen, theta_mw_seen, ref_ml_seen, theta_ml_seen))

        b_ref_w = float(-np.mean(nll_ref_w))
        b_ref_l = float(-np.mean(nll_ref_l))
        b_th_w = float(-np.mean(nll_th_w))
        b_th_l = float(-np.mean(nll_th_l))

        apo = VRPO.compute_apo_zero_loss_np(
            b_th_w,
            b_ref_w,
            b_th_l,
            b_ref_l,
            beta=float(beta),
            pair_weight=float(pair.pair_weight),
        )
        n_t = int(masks_w.shape[0])
        # B = -mean_k(nll_k) => dB/dnll_k = -1/n_t
        d_nll_w = np.full(n_t, -float(apo["d_loss_d_bw"]) * float(grad_scale) / float(n_t), dtype=np.float64)
        d_nll_l = np.full(n_t, -float(apo["d_loss_d_bl"]) * float(grad_scale) / float(n_t), dtype=np.float64)
        self._backward_from_nll_grad(cache_w, d_nll_w)
        self._backward_from_nll_grad(cache_l, d_nll_l)

        return {
            "loss_apo": float(apo["loss"]),
            "delta_w": float(apo["delta_w"]),
            "delta_l": float(apo["delta_l"]),
            "margin": float(apo["margin"]),
            "u_pos": float(apo["u_pos"]),
            "u_neg": float(apo["u_neg"]),
            "win_acc": float(apo["win_acc"]),
            "chosen_delta_pos": float(apo["chosen_delta_pos_frac"]),
        }

    def forward_backward_anchor(
        self,
        anchor: VRPO.AnchorRecord,
        *,
        drop_cond: bool,
        lang_id: str,
        prompt_length: int,
        mask: np.ndarray,
        lambda_nll: float,
        grad_scale: float,
    ) -> float:
        seq = anchor.tokens.astype(np.int64)
        full_m = np.zeros((1, VRPO.HIGGS_NUM_CODEBOOKS, seq.shape[1]), dtype=np.bool_)
        full_m[0, :, prompt_length : prompt_length + mask.shape[1]] = mask
        nll_a, cache_a = self._forward_masked_nll(seq, full_m)
        self._backward_from_nll_grad(cache_a, np.array([float(lambda_nll) * float(grad_scale)], dtype=np.float64))
        return float(nll_a[0])

    def optimizer_step(
        self,
        *,
        lr: float,
        max_grad_norm: float,
    ) -> tuple[float, float]:
        next_step = self.adam_t + 1
        if self.inject_nan_on_step is not None and next_step == int(self.inject_nan_on_step):
            self.grad_B[0, 0] = float("nan")

        sq_norm = float(np.sum(self.grad_A ** 2) + np.sum(self.grad_B ** 2))
        grad_norm = math.sqrt(sq_norm) if math.isfinite(sq_norm) else float("nan")
        if not math.isfinite(grad_norm):
            self.grad_A.fill(0.0)
            self.grad_B.fill(0.0)
            raise FloatingPointError(f"Non-finite grad_norm={grad_norm}; aborting before step")

        if grad_norm > float(max_grad_norm) and grad_norm > 0.0:
            clip_scale = float(max_grad_norm) / grad_norm
            self.grad_A *= clip_scale
            self.grad_B *= clip_scale

        self.adam_t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for param, grad, m, v in (
            (self.lora_A, self.grad_A, self.m_A, self.v_A),
            (self.lora_B, self.grad_B, self.m_B, self.v_B),
        ):
            param *= 1.0 - float(lr) * self.weight_decay
            m[:] = b1 * m + (1.0 - b1) * grad
            v[:] = b2 * v + (1.0 - b2) * (grad * grad)
            m_hat = m / (1.0 - b1 ** self.adam_t)
            v_hat = v / (1.0 - b2 ** self.adam_t)
            param -= float(lr) * m_hat / (np.sqrt(v_hat) + eps)

        self.grad_A.fill(0.0)
        self.grad_B.fill(0.0)
        return grad_norm, 0.0

    def _peft_wrapped_state_dict(self) -> dict[str, np.ndarray]:
        """Emit a realistic PEFT-wrapped state dict (with base_layer & lora_A/B) to test unwrapping."""
        return {
            "base_model.model.llm.embed_tokens.weight": self._orig_weights["llm.embed_tokens.weight"].copy(),
            "base_model.model.llm.layers.0.self_attn.q_proj.base_layer.weight": self.w_base.astype(np.float32),
            "base_model.model.llm.layers.0.self_attn.q_proj.lora_A.default.weight": self.lora_A.astype(np.float32),
            "base_model.model.llm.layers.0.self_attn.q_proj.lora_B.default.weight": self.lora_B.astype(np.float32),
            "base_model.model.audio_embeddings.weight": self._orig_weights["audio_embeddings.weight"].copy(),
            "base_model.model.audio_heads.weight": self._orig_weights["audio_heads.weight"].copy(),
            "base_model.model.codebook_layer_offsets": self._orig_weights["codebook_layer_offsets"].copy(),
        }

    def export_merged_checkpoint(
        self,
        out_dir: Path,
        *,
        base_ckpt: Path,
    ) -> dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.merge_adapter()
        try:
            raw_sd = self._peft_wrapped_state_dict()
            clean_sd = VRPO.extract_clean_merged_state_dict_from_raw(
                raw_sd,
                active_adapter="default",
                expected_keys=self._base_keys,
            )
            st_save_file(clean_sd, str(out_dir / "model.safetensors"))
        finally:
            self.unmerge_adapter()

        copied = VRPO.copy_base_checkpoint_sidecars(base_ckpt, out_dir)
        exported_sha = VRPO.sha256_file(out_dir / "model.safetensors")
        if exported_sha == self.base_sha256:
            raise AssertionError("Exported checkpoint SHA-256 equals base_sha256!")
        return {
            "checkpoint_dir": out_dir.resolve().as_posix(),
            "model_safetensors_sha256": exported_sha,
            "sidecars_copied": copied,
            "num_tensors": len(clean_sd),
        }

    def save_adapter_state(self, adapter_dir: Path) -> None:
        adapter_dir.mkdir(parents=True, exist_ok=True)
        st_save_file(
            {
                "lora_A": self.lora_A,
                "lora_B": self.lora_B,
                "m_A": self.m_A,
                "v_A": self.v_A,
                "m_B": self.m_B,
                "v_B": self.v_B,
                "adam_t": np.array([self.adam_t], dtype=np.int64),
            },
            str(adapter_dir / "adapter_model.safetensors"),
        )

    def load_adapter_state(self, adapter_dir: Path) -> None:
        sd = st_load_file(str(adapter_dir / "adapter_model.safetensors"))
        self.lora_A = sd["lora_A"].astype(np.float64).copy()
        self.lora_B = sd["lora_B"].astype(np.float64).copy()
        self.m_A = sd["m_A"].astype(np.float64).copy()
        self.v_A = sd["v_A"].astype(np.float64).copy()
        self.m_B = sd["m_B"].astype(np.float64).copy()
        self.v_B = sd["v_B"].astype(np.float64).copy()
        self.adam_t = int(sd["adam_t"][0])


# ---------------------------------------------------------------------------
# Test 1: Lazy ML Imports & Calibrated CLI Defaults
# ---------------------------------------------------------------------------
def test_lazy_ml_imports_and_cli_defaults() -> None:
    src = (SCRIPTS_DIR / "wave3_vrpo_train.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    top_level_imports: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level_imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level_imports.add(node.module.split(".")[0])

    forbidden = {"torch", "peft", "omnivoice", "safetensors", "transformers"}
    assert forbidden.isdisjoint(top_level_imports), f"Heavy ML imports at top level: {forbidden & top_level_imports}"

    parser = VRPO.build_parser()
    args = parser.parse_args(
        [
            "train-vrpo",
            "--base-ckpt",
            "/tmp/base",
            "--out-dir",
            "/tmp/out",
            "--pair-shards-dir",
            "/tmp/pairs",
        ]
    )
    assert args.lora_r == 16
    assert args.lora_alpha == 32
    assert args.lora_dropout == 0.0
    assert args.n_t == 4
    assert args.beta == pytest.approx(2.0)
    assert args.lambda_nll == pytest.approx(0.20)
    assert args.lr == pytest.approx(2e-5)
    assert args.weight_decay == pytest.approx(0.01)
    assert args.warmup_ratio == pytest.approx(0.10)
    assert args.steps == 300
    assert args.save_steps == 100
    assert args.grad_accum == 4
    assert args.max_grad_norm == pytest.approx(1.0)
    assert args.mixed_precision == "bf16"
    assert args.seed == 42


# ---------------------------------------------------------------------------
# Test 2: `extract-ckpt-from-tar` (Selective, Security, SHA-256, Atomic)
# ---------------------------------------------------------------------------
def test_extract_ckpt_from_tar_selective_and_sha256(tmp_path: Path) -> None:
    tar_p = tmp_path / "ckpt_backup_a.tar"
    w100 = b"checkpoint-100-weights-payload"
    w200 = b"checkpoint-200-weights-payload-verified"
    w300 = b"checkpoint-300-weights-payload"
    sha200 = hashlib.sha256(w200).hexdigest()

    with tarfile.open(str(tar_p), "w") as tf:
        _add_tar_bytes(tf, "raft_run/checkpoint-100/model.safetensors", w100)
        _add_tar_bytes(tf, "raft_run/checkpoint-100/config.json", b'{"step":100}')
        _add_tar_bytes(tf, "raft_run/checkpoint-200/model.safetensors", w200)
        _add_tar_bytes(tf, "raft_run/checkpoint-200/config.json", b'{"step":200}')
        _add_tar_bytes(tf, "raft_run/checkpoint-200/tokenizer.json", b'{"tok":1}')
        _add_tar_bytes(tf, "raft_run/checkpoint-200/optimizer.bin", b"HUGE_OPTIMIZER_BLOAT")
        _add_tar_bytes(tf, "raft_run/checkpoint-300/model.safetensors", w300)

    out_dir = tmp_path / "extracted_200"
    rc = VRPO.main(
        [
            "extract-ckpt-from-tar",
            "--tar-path",
            str(tar_p),
            "--member-prefix",
            "checkpoint-200",
            "--out-dir",
            str(out_dir),
            "--expected-sha256",
            sha200,
        ]
    )
    assert rc == 0
    assert (out_dir / "model.safetensors").read_bytes() == w200
    assert json.loads((out_dir / "config.json").read_text(encoding="utf-8")) == {"step": 200}
    assert (out_dir / "tokenizer.json").is_file()
    # Unrelated checkpoints & optimizer bloat MUST NOT be unpacked
    assert not (out_dir / "optimizer.bin").exists()
    assert not (out_dir / "checkpoint-100").exists()
    assert not (out_dir / "checkpoint-300").exists()

    # Idempotent fast-path on second call
    res2 = VRPO.extract_ckpt_from_tar(
        tar_path=tar_p,
        member_prefix="checkpoint-200",
        out_dir=out_dir,
        expected_sha256=sha200,
    )
    assert res2["status"] == "already_present_verified"

    # Wrong SHA-256 MUST fail and leave no partial destination
    bad_out = tmp_path / "extracted_bad_sha"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        VRPO.extract_ckpt_from_tar(
            tar_path=tar_p,
            member_prefix="checkpoint-200",
            out_dir=bad_out,
            expected_sha256="0" * 64,
        )
    assert not bad_out.exists()


@pytest.mark.parametrize("attack_kind", ["dotdot_global", "dotdot_inside", "abs_path", "symlink", "hardlink"])
def test_extract_ckpt_from_tar_blocks_traversal_and_links(tmp_path: Path, attack_kind: str) -> None:
    tar_p = tmp_path / f"evil_{attack_kind}.tar"
    weights = b"fake-weights"
    sha = hashlib.sha256(weights).hexdigest()

    with tarfile.open(str(tar_p), "w") as tf:
        _add_tar_bytes(tf, "checkpoint-200/model.safetensors", weights)
        if attack_kind == "dotdot_global":
            _add_tar_bytes(tf, "../escape.txt", b"pwn")
        elif attack_kind == "dotdot_inside":
            _add_tar_bytes(tf, "checkpoint-200/../../escape.txt", b"pwn")
        elif attack_kind == "abs_path":
            _add_tar_bytes(tf, "/etc/evil.txt", b"pwn")
        elif attack_kind == "symlink":
            ti = tarfile.TarInfo(name="checkpoint-200/link_out")
            ti.type = tarfile.SYMTYPE
            ti.linkname = "/etc/passwd"
            tf.addfile(ti)
        elif attack_kind == "hardlink":
            ti = tarfile.TarInfo(name="checkpoint-200/hard_out")
            ti.type = tarfile.LNKTYPE
            ti.linkname = "checkpoint-200/model.safetensors"
            tf.addfile(ti)

    out_dir = tmp_path / f"out_{attack_kind}"
    with pytest.raises(ValueError, match="Unsafe"):
        VRPO.extract_ckpt_from_tar(
            tar_path=tar_p,
            member_prefix="checkpoint-200",
            out_dir=out_dir,
            expected_sha256=sha,
        )
    assert not out_dir.exists()


# ---------------------------------------------------------------------------
# Test 3: VRPO Antithetic Stratified Masks & Non-Empty Guarantee
# ---------------------------------------------------------------------------
def test_vrpo_stratified_antithetic_masks() -> None:
    rng = np.random.default_rng(123)
    for n_t in (1, 2, 4, 8):
        for _ in range(10):
            t_vals, mw, ml = VRPO.sample_vrpo_antithetic_masks(
                rng, n_t=n_t, t_w=17, t_l=23, t_min=0.05, t_max=0.95
            )
            assert t_vals.shape == (n_t,)
            assert mw.shape == (n_t, 8, 17) and mw.dtype == np.bool_
            assert ml.shape == (n_t, 8, 23) and ml.dtype == np.bool_
            for k in range(n_t):
                lo = max(0.05, k / n_t)
                hi = min(0.95, (k + 1) / n_t)
                assert lo - 1e-12 <= t_vals[k] <= hi + 1e-12
                assert int(mw[k].sum()) >= 1
                assert int(ml[k].sum()) >= 1

    # Extreme tiny mask probability & T=1 still guarantees non-empty mask
    rng_ext = np.random.default_rng(999)
    for _ in range(30):
        _, mw1, ml1 = VRPO.sample_vrpo_antithetic_masks(
            rng_ext, n_t=4, t_w=1, t_l=1, t_min=0.001, t_max=0.002
        )
        assert np.all(mw1.sum(axis=(1, 2)) >= 1)
        assert np.all(ml1.sum(axis=(1, 2)) >= 1)

    with pytest.raises(ValueError, match="n_t"):
        VRPO.sample_vrpo_antithetic_masks(rng, n_t=0, t_w=10, t_l=10)
    with pytest.raises(ValueError, match="n_t"):
        VRPO.sample_vrpo_antithetic_masks(rng, n_t=9, t_w=10, t_l=10)


# ---------------------------------------------------------------------------
# Test 4: Codebook-Weighted Length-Normalized ELBO Length Invariance
# ---------------------------------------------------------------------------
def test_codebook_weighted_elbo_length_invariance_and_active_renorm() -> None:
    rng = np.random.default_rng(77)
    base_logits = rng.normal(0.0, 1.2, size=(1, 8, 10, 32))
    base_targets = rng.integers(0, 31, size=(1, 8, 10), dtype=np.int64)
    base_mask = np.zeros((1, 8, 10), dtype=np.bool_)
    base_mask[:, :, ::2] = True  # 50% masked per codebook

    nll_10, _ = VRPO.compute_per_sample_masked_nll_np(base_logits, base_targets, base_mask)
    # Repeat sequence 2x (T=20) and 7x (T=70): length-normalized ELBO must be invariant!
    for rep in (2, 7):
        rep_logits = np.tile(base_logits, (1, 1, rep, 1))
        rep_targets = np.tile(base_targets, (1, 1, rep))
        rep_mask = np.tile(base_mask, (1, 1, rep))
        nll_rep, _ = VRPO.compute_per_sample_masked_nll_np(rep_logits, rep_targets, rep_mask)
        assert float(abs(nll_rep[0] - nll_10[0])) < 1e-12

    # Codebook weighting check: uniform constant error e_c = c+1 across codebooks
    logits_cb = np.zeros((1, 8, 4, 4), dtype=np.float64)
    targets_cb = np.zeros((1, 8, 4), dtype=np.int64)
    # Set logit of target 0 to a_c, others to 0 => NLL_c = log(exp(a_c) + 3) - a_c
    expected_cb_nll = []
    for c in range(8):
        a_c = float(c) * 0.5
        logits_cb[0, c, :, 0] = a_c
        expected_cb_nll.append(math.log(math.exp(a_c) + 3.0) - a_c)

    all_mask = np.ones((1, 8, 4), dtype=np.bool_)
    nll_all, _ = VRPO.compute_per_sample_masked_nll_np(logits_cb, targets_cb, all_mask)
    expected_weighted = sum(w * e for w, e in zip(VRPO.CODEBOOK_WEIGHTS_NORM, expected_cb_nll))
    assert float(nll_all[0]) == pytest.approx(expected_weighted, rel=1e-12, abs=1e-12)

    # Active-codebook renormalization when only codebooks 0 and 7 have masked frames
    sparse_mask = np.zeros((1, 8, 4), dtype=np.bool_)
    sparse_mask[0, 0, 0] = True
    sparse_mask[0, 7, 1] = True
    nll_sparse, counts = VRPO.compute_per_sample_masked_nll_np(logits_cb, targets_cb, sparse_mask)
    assert int(counts[0, 0]) == 1 and int(counts[0, 7]) == 1 and int(counts[0, 1:7].sum()) == 0
    # Raw weights 8 vs 2 => normalized 0.8 vs 0.2
    expected_sparse = 0.8 * expected_cb_nll[0] + 0.2 * expected_cb_nll[7]
    assert float(nll_sparse[0]) == pytest.approx(expected_sparse, rel=1e-12, abs=1e-12)

    # Empty mask rejected
    with pytest.raises(ValueError, match="Empty mask"):
        VRPO.compute_per_sample_masked_nll_np(logits_cb, targets_cb, np.zeros_like(all_mask))


# ---------------------------------------------------------------------------
# Test 5: APO-zero Gradient Signs, Finite-Diff Check, Pair Weight & Pos Frac
# ---------------------------------------------------------------------------
def test_apo_zero_gradients_pair_weight_and_metrics() -> None:
    # Step-0 identity: B_theta == B_ref => L_apo = pair_weight * 1.0
    r0 = VRPO.compute_apo_zero_loss_np(-2.5, -2.5, -3.1, -3.1, beta=2.0, pair_weight=1.35)
    assert r0["loss"] == pytest.approx(1.35, abs=1e-12)
    assert float(r0["d_loss_d_bw"]) < 0.0
    assert float(r0["d_loss_d_bl"]) > 0.0

    # Central finite-difference verification across diverse points & weights
    eps = 1e-6
    for btw, brw, btl, brl, beta, pw in (
        (-2.0, -2.3, -2.9, -2.5, 2.0, 1.0),
        (-2.8, -2.2, -2.1, -2.4, 2.0, 2.0),
        (-1.5, -1.5, -1.5, -1.5, 1.5, 1.25),
    ):
        res = VRPO.compute_apo_zero_loss_np(btw, brw, btl, brl, beta=beta, pair_weight=pw)
        l_wp = VRPO.compute_apo_zero_loss_np(btw + eps, brw, btl, brl, beta=beta, pair_weight=pw)["loss"]
        l_wm = VRPO.compute_apo_zero_loss_np(btw - eps, brw, btl, brl, beta=beta, pair_weight=pw)["loss"]
        l_lp = VRPO.compute_apo_zero_loss_np(btw, brw, btl + eps, brl, beta=beta, pair_weight=pw)["loss"]
        l_lm = VRPO.compute_apo_zero_loss_np(btw, brw, btl - eps, brl, beta=beta, pair_weight=pw)["loss"]
        fd_w = (l_wp - l_wm) / (2.0 * eps)
        fd_l = (l_lp - l_lm) / (2.0 * eps)
        assert float(res["d_loss_d_bw"]) == pytest.approx(fd_w, abs=1e-8)
        assert float(res["d_loss_d_bl"]) == pytest.approx(fd_l, abs=1e-8)
        # Strict sign law: minimizing L_apo pushes chosen UP (dL/dB_w < 0) and rejected DOWN (dL/dB_l > 0)
        assert fd_w < 0.0
        assert fd_l > 0.0

    # Batch pair_weight scaling & chosen_delta_pos_frac / win_acc
    b_res = VRPO.compute_apo_zero_loss_np(
        np.array([-2.0, -2.6, -1.8, -2.4]),
        np.array([-2.2, -2.5, -2.0, -2.1]),  # delta_w = [+0.2, -0.1, +0.2, -0.3] -> 2/4 positive
        np.array([-2.5, -2.9, -1.7, -2.5]),
        np.array([-2.3, -2.4, -1.8, -2.4]),  # delta_l = [-0.2, -0.5, +0.1, -0.1] -> wins: T, T, T, F (3/4)
        beta=2.0,
        pair_weight=np.array([2.0, 1.0, 1.35, 1.25]),
    )
    assert b_res["chosen_delta_pos_frac"] == pytest.approx(0.5)
    assert b_res["win_acc"] == pytest.approx(0.75)

    res_w1 = VRPO.compute_apo_zero_loss_np(-2.1, -2.3, -2.6, -2.4, beta=2.0, pair_weight=1.0)
    res_w2 = VRPO.compute_apo_zero_loss_np(-2.1, -2.3, -2.6, -2.4, beta=2.0, pair_weight=2.0)
    assert res_w2["loss"] == pytest.approx(2.0 * res_w1["loss"], abs=1e-12)
    assert float(res_w2["d_loss_d_bw"]) == pytest.approx(2.0 * float(res_w1["d_loss_d_bw"]), abs=1e-12)


# ---------------------------------------------------------------------------
# Test 6: PEFT Clean Unwrapped State-Dict Extraction
# ---------------------------------------------------------------------------
def test_peft_state_dict_unwrapping_strips_all_wrapper_keys() -> None:
    raw_sd = {
        "base_model.model.llm.layers.0.self_attn.q_proj.base_layer.weight": np.ones((4, 4), dtype=np.float32),
        "base_model.model.llm.layers.0.self_attn.q_proj.lora_A.default.weight": np.zeros((2, 4), dtype=np.float32),
        "base_model.model.llm.layers.0.self_attn.q_proj.lora_B.default.weight": np.zeros((4, 2), dtype=np.float32),
        "base_model.model.audio_heads.original_module.weight": np.zeros((4, 8), dtype=np.float32),
        "base_model.model.audio_heads.modules_to_save.default.weight": np.full((4, 8), 3.0, dtype=np.float32),
        "base_model.model.audio_heads.modules_to_save.other.weight": np.full((4, 8), 9.0, dtype=np.float32),
        "base_model.model.codebook_layer_offsets": np.arange(8, dtype=np.int64),
    }
    expected = {
        "llm.layers.0.self_attn.q_proj.weight",
        "audio_heads.weight",
        "codebook_layer_offsets",
    }
    clean = VRPO.extract_clean_merged_state_dict_from_raw(
        raw_sd, active_adapter="default", expected_keys=expected
    )
    assert set(clean.keys()) == expected
    assert float(clean["audio_heads.weight"][0, 0]) == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# Test 7: Pair & Real-Twi V3 Anchor Shard Loaders + Validation Guards
# ---------------------------------------------------------------------------
def test_pair_and_anchor_shard_loaders_and_guards(tmp_path: Path) -> None:
    pair_bundle = _make_synthetic_pair_shards(tmp_path / "pairs", num_pairs=6, num_shards=2)
    refs_cat = VRPO._load_refs_catalog(
        refs_manifest=pair_bundle["refs_manifest"],
        ref_tokens_dir=pair_bundle["ref_tokens_dir"],
    )
    pairs, p_stats = VRPO.load_vrpo_pair_shards(
        pair_lst=pair_bundle["pair_lst"], refs_catalog=refs_cat
    )
    assert len(pairs) == 6
    assert p_stats["refs_with_audio_tokens"] == 6
    assert all(p.ref_tokens is not None and p.ref_tokens.shape[0] == 8 for p in pairs)

    # Portable mount-root fallback for Real-Twi V3 anchor data_v3_2cl.lst
    anchor_bundle = _make_synthetic_anchor_shards(
        tmp_path / "anchor",
        num_samples=6,
        num_shards=2,
        fake_mount_prefix="/content/drive/MyDrive/nonexistent_mount",
    )
    anchors, a_stats = VRPO.load_real_v3_anchor_shards(anchor_shards_dir=anchor_bundle["anchor_dir"])
    assert len(anchors) == 6
    assert a_stats["num_shards"] == 2

    # Forbidden anchor key (`clean_start_token_idx`) MUST fail fast
    bad_jsonl = anchor_bundle["anchor_dir"] / "train" / "txts_v3_2cl" / "shard-000000.jsonl"
    first_row = json.loads(bad_jsonl.read_text(encoding="utf-8").splitlines()[0])
    first_row["clean_start_token_idx"] = 0
    bad_jsonl.write_text(json.dumps(first_row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden OmniVoice processor keys"):
        VRPO.load_real_v3_anchor_shards(anchor_lst=anchor_bundle["anchor_lst"])


# ---------------------------------------------------------------------------
# Test 8: End-to-End Synthetic VRPO Training, Merge-Save-Unmerge, Metrics, Drive Sync & Resume
# ---------------------------------------------------------------------------
def test_end_to_end_synthetic_vrpo_training_and_resume(tmp_path: Path) -> None:
    base_ckpt, base_sha, base_weights = _make_base_checkpoint(tmp_path / "base_ckpt")
    pair_bundle = _make_synthetic_pair_shards(tmp_path / "pairs", num_pairs=8, num_shards=2)
    anchor_bundle = _make_synthetic_anchor_shards(tmp_path / "anchor", num_samples=8, num_shards=2)
    drive_sync = tmp_path / "drive_sync"

    backend = FakeOmniVoiceLoRABackend(base_ckpt=base_ckpt, lora_r=4, lora_alpha=8, seed=42)
    out_dir = tmp_path / "vrpo_run"

    summary = VRPO.train_vrpo(
        base_ckpt=base_ckpt,
        expected_base_sha256=base_sha,
        out_dir=out_dir,
        pair_lst=pair_bundle["pair_lst"],
        anchor_lst=anchor_bundle["anchor_lst"],
        refs_manifest=pair_bundle["refs_manifest"],
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        n_t=4,
        beta=2.0,
        lambda_nll=0.20,
        lr=6e-2,
        weight_decay=0.01,
        warmup_ratio=0.10,
        steps=16,
        save_steps=8,
        grad_accum=2,
        max_grad_norm=1.0,
        seed=42,
        drive_sync_dir=drive_sync,
        backend=backend,
    )

    assert summary["status"] == "ok"
    assert summary["stopped_reason"] == "completed"
    assert summary["steps_completed"] == 16
    assert summary["step0_identity_diff"] == pytest.approx(0.0, abs=1e-12)

    # 1. Antithetic shared-mask identity on EVERY micro-step (16 steps * 2 grad_accum = 32 calls)
    assert len(backend.recorded_pair_masks) == 32
    for ref_mw, th_mw, ref_ml, th_ml in backend.recorded_pair_masks:
        assert np.array_equal(ref_mw, th_mw)
        assert np.array_equal(ref_ml, th_ml)

    # 2. Metrics JSONL schema & optimization dynamics (loss drops, win_acc rises, delta_w > 0, delta_l < 0)
    metrics_lines = [
        json.loads(line)
        for line in (out_dir / "vrpo_train_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(metrics_lines) == 16
    for idx, row in enumerate(metrics_lines, 1):
        assert row["step"] == idx
        assert REQUIRED_METRIC_KEYS <= set(row.keys())
        assert "loss_anchor_weighted" in row and "beta_margin_mean" in row
        assert row["loss_anchor_weighted"] == pytest.approx(round(0.20 * row["loss_anchor"], 6), abs=1e-5)
        assert row["beta_margin_mean"] == pytest.approx(round(2.0 * row["margin_mean"], 6), abs=1e-5)
        assert row["loss_total"] == pytest.approx(row["loss_apo"] + row["loss_anchor_weighted"], abs=2e-6)
        for k in REQUIRED_METRIC_KEYS | {"loss_anchor_weighted", "beta_margin_mean"}:
            assert math.isfinite(float(row[k]))

    first3_apo = float(np.mean([r["loss_apo"] for r in metrics_lines[:3]]))
    last3_apo = float(np.mean([r["loss_apo"] for r in metrics_lines[-3:]]))
    assert last3_apo < first3_apo - 0.10, f"APO loss did not drop: {first3_apo} -> {last3_apo}"

    last3_dw = float(np.mean([r["delta_w_mean"] for r in metrics_lines[-3:]]))
    last3_dl = float(np.mean([r["delta_l_mean"] for r in metrics_lines[-3:]]))
    last3_win = float(np.mean([r["win_acc"] for r in metrics_lines[-3:]]))
    last3_pos = float(np.mean([r["chosen_delta_pos_frac"] for r in metrics_lines[-3:]]))
    assert last3_dw > 0.0, f"Expected delta_w > 0, got {last3_dw}"
    assert last3_dl < 0.0, f"Expected delta_l < 0, got {last3_dl}"
    assert last3_win >= 0.90, f"Expected win_acc >= 0.90, got {last3_win}"
    assert last3_pos >= 0.90, f"Expected chosen_delta_pos_frac >= 0.90, got {last3_pos}"

    # 3. Merged checkpoints valid, clean keys, sidecars copied, SHA-256 != base_sha256
    assert len(summary["checkpoints"]) == 2
    for ckpt_entry in summary["checkpoints"]:
        ckpt_p = Path(ckpt_entry["checkpoint_dir"])
        st_p = ckpt_p / "model.safetensors"
        assert st_p.is_file()
        assert ckpt_entry["model_safetensors_sha256"] == VRPO.sha256_file(st_p)
        assert ckpt_entry["model_safetensors_sha256"] != base_sha
        assert (ckpt_p / "config.json").is_file()
        assert (ckpt_p / "tokenizer.json").is_file()
        exported_sd = st_load_file(str(st_p))
        assert set(exported_sd.keys()) == set(base_weights.keys())
        for k in exported_sd:
            assert "lora_A" not in k and "lora_B" not in k and "base_layer" not in k

    # 4. Live LoRA training state completely intact after merge-save-unmerge cycles
    assert backend.merge_unmerge_events == ["merge", "unmerge", "merge", "unmerge"]
    assert not backend.is_merged
    np.testing.assert_allclose(
        backend.w_base,
        base_weights["llm.layers.0.self_attn.q_proj.weight"].astype(np.float64),
        atol=1e-12,
    )
    assert float(np.linalg.norm(backend.lora_B)) > 0.0

    # 5. Drive sync mirrored metrics, summary, adapters, and merged checkpoints
    assert (drive_sync / "vrpo_train_metrics.jsonl").is_file()
    assert (drive_sync / "vrpo_train_summary.json").is_file()
    assert (drive_sync / "checkpoint-16" / "model.safetensors").is_file()
    assert (drive_sync / "adapter_ckpt" / "step-016" / "trainer_meta.json").is_file()

    # 6. Exact resume equivalence: 12 continuous steps == resuming from step-006 (`--resume` & `--resume-from`)
    full_dir = tmp_path / "run_full_12"
    full_backend = FakeOmniVoiceLoRABackend(base_ckpt=base_ckpt, lora_r=4, lora_alpha=8, seed=99)
    full_sum = VRPO.train_vrpo(
        base_ckpt=base_ckpt,
        out_dir=full_dir,
        pair_lst=pair_bundle["pair_lst"],
        anchor_lst=anchor_bundle["anchor_lst"],
        refs_manifest=pair_bundle["refs_manifest"],
        lora_r=4,
        lora_alpha=8,
        n_t=4,
        beta=2.0,
        lambda_nll=0.20,
        lr=5e-2,
        steps=12,
        save_steps=6,
        grad_accum=2,
        seed=99,
        backend=full_backend,
    )

    # 6a. Explicit `--resume-from` step-006 into a fresh output dir
    res_explicit_dir = tmp_path / "run_resumed_explicit"
    part2_backend = FakeOmniVoiceLoRABackend(base_ckpt=base_ckpt, lora_r=4, lora_alpha=8, seed=99)
    res_sum = VRPO.train_vrpo(
        base_ckpt=base_ckpt,
        out_dir=res_explicit_dir,
        pair_lst=pair_bundle["pair_lst"],
        anchor_lst=anchor_bundle["anchor_lst"],
        refs_manifest=pair_bundle["refs_manifest"],
        lora_r=4,
        lora_alpha=8,
        n_t=4,
        beta=2.0,
        lambda_nll=0.20,
        lr=5e-2,
        steps=12,
        save_steps=6,
        grad_accum=2,
        seed=99,
        resume_from=full_dir / "adapter_ckpt" / "step-006",
        backend=part2_backend,
    )
    assert res_sum["resumed_from"] == (full_dir / "adapter_ckpt" / "step-006").resolve().as_posix()
    full_rows = [json.loads(l) for l in (full_dir / "vrpo_train_metrics.jsonl").read_text().splitlines() if l.strip()]
    res_rows = [json.loads(l) for l in (res_explicit_dir / "vrpo_train_metrics.jsonl").read_text().splitlines() if l.strip()]
    assert len(full_rows) == 12 and len(res_rows) == 6
    for f_row, r_row in zip(full_rows[6:], res_rows):
        for k in ("step", "loss_total", "loss_apo", "loss_anchor", "delta_w_mean", "delta_l_mean", "grad_norm", "lr"):
            assert r_row[k] == pytest.approx(f_row[k], abs=1e-6)
    assert full_sum["checkpoints"][-1]["model_safetensors_sha256"] == res_sum["checkpoints"][-1]["model_safetensors_sha256"]

    # 6b. Auto `--resume` inside an output dir that stopped after step-006 (with prior metrics intact)
    import shutil

    auto_dir = tmp_path / "run_resumed_auto"
    shutil.copytree(full_dir / "adapter_ckpt" / "step-006", auto_dir / "adapter_ckpt" / "step-006")
    # Seed metrics JSONL with steps 1..6 + an extra stale step 7 line to verify clean truncation
    (auto_dir / "vrpo_train_metrics.jsonl").write_text(
        "\n".join(json.dumps(r) for r in full_rows[:7]) + "\n",
        encoding="utf-8",
    )
    auto_backend = FakeOmniVoiceLoRABackend(base_ckpt=base_ckpt, lora_r=4, lora_alpha=8, seed=99)
    auto_sum = VRPO.train_vrpo(
        base_ckpt=base_ckpt,
        out_dir=auto_dir,
        pair_lst=pair_bundle["pair_lst"],
        anchor_lst=anchor_bundle["anchor_lst"],
        refs_manifest=pair_bundle["refs_manifest"],
        lora_r=4,
        lora_alpha=8,
        n_t=4,
        beta=2.0,
        lambda_nll=0.20,
        lr=5e-2,
        steps=12,
        save_steps=6,
        grad_accum=2,
        seed=99,
        resume=True,
        backend=auto_backend,
    )
    assert auto_sum["resumed_from"] == (auto_dir / "adapter_ckpt" / "step-006").resolve().as_posix()
    auto_rows = [json.loads(l) for l in (auto_dir / "vrpo_train_metrics.jsonl").read_text().splitlines() if l.strip()]
    assert len(auto_rows) == 12
    for f_row, a_row in zip(full_rows, auto_rows):
        for k in ("step", "loss_total", "loss_apo", "loss_anchor", "delta_w_mean", "delta_l_mean", "grad_norm", "lr"):
            assert a_row[k] == pytest.approx(f_row[k], abs=1e-6)
    assert full_sum["checkpoints"][-1]["model_safetensors_sha256"] == auto_sum["checkpoints"][-1]["model_safetensors_sha256"]


# ---------------------------------------------------------------------------
# Test 9: NaN/Inf Fail-Fast & Graceful `--max-wall-seconds` Stop
# ---------------------------------------------------------------------------
def test_nan_fail_fast_and_max_wall_seconds(tmp_path: Path) -> None:
    base_ckpt, _, _ = _make_base_checkpoint(tmp_path / "base_ckpt")
    pair_bundle = _make_synthetic_pair_shards(tmp_path / "pairs", num_pairs=4, num_shards=1)
    anchor_bundle = _make_synthetic_anchor_shards(tmp_path / "anchor", num_samples=4, num_shards=1)

    # 1. NaN gradient on step 2 fails fast BEFORE stepping weights
    nan_backend = FakeOmniVoiceLoRABackend(
        base_ckpt=base_ckpt, lora_r=4, lora_alpha=8, seed=7, inject_nan_on_step=2
    )
    with pytest.raises(FloatingPointError, match="Non-finite grad_norm"):
        VRPO.train_vrpo(
            base_ckpt=base_ckpt,
            out_dir=tmp_path / "nan_run",
            pair_lst=pair_bundle["pair_lst"],
            anchor_lst=anchor_bundle["anchor_lst"],
            lora_r=4,
            lora_alpha=8,
            n_t=2,
            steps=4,
            save_steps=2,
            grad_accum=1,
            lr=5e-2,
            seed=7,
            backend=nan_backend,
        )
    assert nan_backend.adam_t == 1
    assert np.all(np.isfinite(nan_backend.lora_A)) and np.all(np.isfinite(nan_backend.lora_B))

    # 2. Graceful `--max-wall-seconds` stop
    wall_backend = FakeOmniVoiceLoRABackend(base_ckpt=base_ckpt, lora_r=4, lora_alpha=8, seed=7)
    wall_sum = VRPO.train_vrpo(
        base_ckpt=base_ckpt,
        out_dir=tmp_path / "wall_run",
        pair_lst=pair_bundle["pair_lst"],
        anchor_lst=anchor_bundle["anchor_lst"],
        lora_r=4,
        lora_alpha=8,
        n_t=2,
        steps=100,
        save_steps=50,
        grad_accum=1,
        lr=5e-2,
        seed=7,
        max_wall_seconds=1e-9,
        backend=wall_backend,
    )
    assert wall_sum["stopped_reason"] == "max_wall_seconds"
    assert wall_sum["steps_completed"] == 0
    assert (tmp_path / "wall_run" / "vrpo_train_summary.json").is_file()


# ---------------------------------------------------------------------------
# Test 10 (P0): `_maybe_encode_missing_refs` & `_load_refs_catalog`
# ---------------------------------------------------------------------------
def test_maybe_encode_missing_refs_uses_create_voice_clone_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    wav_a = tmp_path / "ref_a.wav"
    wav_b = tmp_path / "ref_b.wav"
    wav_a.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
    wav_b.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")

    manifest_p = tmp_path / "refs_manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "refs": {
                    "ref_a": {
                        "ref_wav": str(wav_a),
                        "ref_text": "Mèma wo àkyé",
                    },
                    "ref_b": {
                        "ref_wav": str(wav_b),
                        "ref_text": "Kòfí bà fíé",
                        "preprocess_prompt": False,
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    catalog = VRPO._load_refs_catalog(refs_manifest=manifest_p)
    assert catalog["ref_a"]["ref_audio"] == wav_a.as_posix()
    assert catalog["ref_a"]["preprocess_prompt"] is True
    assert catalog["ref_b"]["ref_audio"] == wav_b.as_posix()
    assert catalog["ref_b"]["preprocess_prompt"] is False

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def detach(self) -> "_FakeTensor":
            return self

        def cpu(self) -> "_FakeTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    @dataclass
    class _FakeVoiceClonePrompt:
        ref_audio_tokens: Any
        ref_text: str

    vcp_calls: list[dict[str, Any]] = []
    tok_events: list[str] = []
    from_pretrained_calls: list[dict[str, Any]] = []

    class _FakeAudioTokenizer:
        def to(self, dev: Any) -> "_FakeAudioTokenizer":
            tok_events.append(f"to:{getattr(dev, 'type', dev)}")
            return self

        def eval(self) -> "_FakeAudioTokenizer":
            tok_events.append("eval")
            return self

        def encode(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("audio_tokenizer.encode(str_path) must never be called")

    expected_toks = {
        str(wav_a): np.arange(8 * 40, dtype=np.int32).reshape(8, 40) % 1024,
        str(wav_b): ((np.arange(8 * 40, dtype=np.int32) + 7) % 1024).reshape(8, 40),
    }

    class _FakeOmniVoiceModel:
        def __init__(self, has_tokenizer: bool = True, return_missing_tokens: bool = False) -> None:
            self.audio_tokenizer = _FakeAudioTokenizer() if has_tokenizer else None
            self._return_missing_tokens = return_missing_tokens

        def create_voice_clone_prompt(
            self,
            ref_audio: str,
            ref_text: str | None = None,
            preprocess_prompt: bool = True,
        ) -> _FakeVoiceClonePrompt:
            vcp_calls.append(
                {
                    "ref_audio": ref_audio,
                    "ref_text": ref_text,
                    "preprocess_prompt": preprocess_prompt,
                }
            )
            if self._return_missing_tokens:
                return _FakeVoiceClonePrompt(ref_audio_tokens=None, ref_text=ref_text or "")
            punct_text = f"{ref_text}." if ref_text and not ref_text.endswith(".") else (ref_text or "")
            return _FakeVoiceClonePrompt(
                ref_audio_tokens=_FakeTensor(expected_toks[ref_audio]),
                ref_text=punct_text,
            )

    model_factory_state: dict[str, Any] = {"has_tokenizer": True, "return_missing_tokens": False}

    class _FakeOmniVoice:
        @staticmethod
        def from_pretrained(ckpt_path: str, **kwargs: Any) -> _FakeOmniVoiceModel:
            from_pretrained_calls.append({"ckpt_path": ckpt_path, **kwargs})
            return _FakeOmniVoiceModel(
                has_tokenizer=model_factory_state["has_tokenizer"],
                return_missing_tokens=model_factory_state["return_missing_tokens"],
            )

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"  # type: ignore[attr-defined]
    fake_torch.inference_mode = lambda: nullcontext()  # type: ignore[attr-defined]

    fake_ov_pkg = types.ModuleType("omnivoice")
    fake_ov_models = types.ModuleType("omnivoice.models")
    fake_ov_mod = types.ModuleType("omnivoice.models.omnivoice")
    fake_ov_mod.OmniVoice = _FakeOmniVoice  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "omnivoice", fake_ov_pkg)
    monkeypatch.setitem(sys.modules, "omnivoice.models", fake_ov_models)
    monkeypatch.setitem(sys.modules, "omnivoice.models.omnivoice", fake_ov_mod)

    backend = object.__new__(VRPO.TorchOmniVoiceBackend)
    backend.device = SimpleNamespace(type="cpu")

    backend._maybe_encode_missing_refs(tmp_path / "base_ckpt", catalog)

    assert len(from_pretrained_calls) == 1
    assert from_pretrained_calls[0]["train"] is False
    assert tok_events == ["to:cpu", "eval"]
    assert vcp_calls == [
        {"ref_audio": wav_a.as_posix(), "ref_text": "Mèma wo àkyé", "preprocess_prompt": True},
        {"ref_audio": wav_b.as_posix(), "ref_text": "Kòfí bà fíé", "preprocess_prompt": False},
    ]
    for rid, wav_p, expected_txt in (
        ("ref_a", wav_a, "Mèma wo àkyé."),
        ("ref_b", wav_b, "Kòfí bà fíé."),
    ):
        tok_arr = catalog[rid]["ref_tokens"]
        assert isinstance(tok_arr, np.ndarray)
        assert tok_arr.shape == (8, 40)
        assert tok_arr.dtype == np.int16
        np.testing.assert_array_equal(tok_arr, expected_toks[str(wav_p)].astype(np.int16))
        assert catalog[rid]["ref_text"] == expected_txt

    # audio_tokenizer is None MUST raise RuntimeError (never silently return with ref_tokens=None)
    cat_no_tok = {"ref_a": {"ref_audio": wav_a.as_posix(), "ref_text": "Mèma wo àkyé"}}
    model_factory_state["has_tokenizer"] = False
    with pytest.raises(RuntimeError, match="audio_tokenizer"):
        backend._maybe_encode_missing_refs(tmp_path / "base_ckpt", cat_no_tok)
    assert cat_no_tok["ref_a"].get("ref_tokens") is None

    # Missing ref_audio_tokens on returned prompt MUST raise RuntimeError
    model_factory_state["has_tokenizer"] = True
    model_factory_state["return_missing_tokens"] = True
    with pytest.raises(RuntimeError, match="ref_audio_tokens"):
        backend._maybe_encode_missing_refs(tmp_path / "base_ckpt", cat_no_tok)


# ---------------------------------------------------------------------------
# Test 11 (P1): `--gradient-checkpointing` non-reentrant kwargs & TypeError fallback
# ---------------------------------------------------------------------------
def test_gradient_checkpointing_uses_non_reentrant_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_ckpt, base_sha, _ = _make_base_checkpoint(tmp_path / "base_ckpt")

    def _run_init(*, legacy_gc_signature: bool, base_enable_raises_not_impl: bool) -> dict[str, Any]:
        gc_calls: list[Any] = []
        base_grad_calls: list[str] = []
        llm_grad_calls: list[str] = []

        class _FakeLLM:
            if legacy_gc_signature:

                def gradient_checkpointing_enable(self) -> None:
                    gc_calls.append("no_kwargs")
            else:

                def gradient_checkpointing_enable(
                    self, gradient_checkpointing_kwargs: dict[str, Any] | None = None
                ) -> None:
                    gc_calls.append(gradient_checkpointing_kwargs)

            def enable_input_require_grads(self) -> None:
                llm_grad_calls.append("llm")

        class _FakeParam:
            def __init__(self, requires_grad: bool = True, num: int = 8) -> None:
                self.requires_grad = requires_grad
                self._num = num

            def numel(self) -> int:
                return self._num

        class _FakeBaseModel:
            def __init__(self) -> None:
                self.llm = _FakeLLM()
                self._params = [_FakeParam(True, 16)]

            def enable_input_require_grads(self) -> None:
                base_grad_calls.append("base")
                if base_enable_raises_not_impl:
                    raise NotImplementedError("get_input_embeddings not implemented")

            def to(self, _dev: Any) -> "_FakeBaseModel":
                return self

            def eval(self) -> "_FakeBaseModel":
                return self

            def parameters(self) -> list[_FakeParam]:
                return self._params

        class _FakeOmniVoice:
            @staticmethod
            def from_pretrained(_ckpt: str, **_kwargs: Any) -> _FakeBaseModel:
                return _FakeBaseModel()

        class _FakeSafeFile:
            def __enter__(self) -> "_FakeSafeFile":
                return self

            def __exit__(self, *_args: Any) -> None:
                return None

            def keys(self) -> list[str]:
                return ["llm.layers.0.self_attn.q_proj.weight"]

            def get_tensor(self, _k: str) -> Any:
                return SimpleNamespace(is_floating_point=lambda: True, dtype="float32")

        fake_torch = types.ModuleType("torch")
        fake_torch.float32 = "float32"  # type: ignore[attr-defined]
        fake_torch.device = lambda s: SimpleNamespace(type=s)  # type: ignore[attr-defined]
        fake_torch.cuda = SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
        fake_torch.manual_seed = lambda _seed: None  # type: ignore[attr-defined]
        fake_torch.tensor = lambda data, **_kw: list(data)  # type: ignore[attr-defined]
        fake_torch.optim = SimpleNamespace(AdamW=lambda params, **kw: SimpleNamespace(params=params, **kw))  # type: ignore[attr-defined]

        fake_peft = types.ModuleType("peft")
        fake_peft.LoraConfig = lambda **kw: kw  # type: ignore[attr-defined]
        fake_peft.get_peft_model = lambda m, _cfg: m  # type: ignore[attr-defined]

        fake_st = types.ModuleType("safetensors")
        fake_st.safe_open = lambda *_a, **_kw: _FakeSafeFile()  # type: ignore[attr-defined]

        fake_tf = types.ModuleType("transformers")
        fake_tf.AutoTokenizer = SimpleNamespace(  # type: ignore[attr-defined]
            from_pretrained=lambda _p: SimpleNamespace(pad_token="<pad>", eos_token="<eos>", pad_token_id=0)
        )

        fake_ov_pkg = types.ModuleType("omnivoice")
        fake_ov_models = types.ModuleType("omnivoice.models")
        fake_ov_mod = types.ModuleType("omnivoice.models.omnivoice")
        fake_ov_mod.OmniVoice = _FakeOmniVoice  # type: ignore[attr-defined]
        fake_ov_mod._combine_text = lambda text, ref_text=None: text  # type: ignore[attr-defined]
        fake_ov_mod._tokenize_with_nonverbal_tags = lambda text, tok: [1]  # type: ignore[attr-defined]

        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "peft", fake_peft)
        monkeypatch.setitem(sys.modules, "safetensors", fake_st)
        monkeypatch.setitem(sys.modules, "transformers", fake_tf)
        monkeypatch.setitem(sys.modules, "omnivoice", fake_ov_pkg)
        monkeypatch.setitem(sys.modules, "omnivoice.models", fake_ov_models)
        monkeypatch.setitem(sys.modules, "omnivoice.models.omnivoice", fake_ov_mod)

        VRPO.TorchOmniVoiceBackend(
            base_ckpt=base_ckpt,
            expected_base_sha256=base_sha,
            lora_r=8,
            lora_alpha=16,
            lora_dropout=0.0,
            modules_to_save=None,
            attn_implementation="sdpa",
            lr=2e-5,
            weight_decay=0.01,
            mixed_precision="bf16",
            export_dtype="auto",
            gradient_checkpointing=True,
            seed=42,
            refs_catalog=None,
            encode_refs_if_needed=False,
        )
        return {
            "gc_calls": gc_calls,
            "base_grad_calls": base_grad_calls,
            "llm_grad_calls": llm_grad_calls,
        }

    # Case 1: Modern transformers accepts gradient_checkpointing_kwargs={"use_reentrant": False}
    res_modern = _run_init(legacy_gc_signature=False, base_enable_raises_not_impl=False)
    assert res_modern["gc_calls"] == [{"use_reentrant": False}]
    assert res_modern["base_grad_calls"] == ["base"]
    assert res_modern["llm_grad_calls"] == []

    # Case 2: Older transformers raises TypeError on kwargs -> falls back cleanly & enables input grads
    res_legacy = _run_init(legacy_gc_signature=True, base_enable_raises_not_impl=True)
    assert res_legacy["gc_calls"] == ["no_kwargs"]
    assert res_legacy["base_grad_calls"] == ["base"]
    assert res_legacy["llm_grad_calls"] == ["llm"]


# ---------------------------------------------------------------------------
# Test 12 (P2): `_sync_file_atomic` Colab Drive FUSE Overwrite Fallback
# ---------------------------------------------------------------------------
def test_sync_file_atomic_drive_fuse_overwrite_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "src_metrics.jsonl"
    dst = tmp_path / "drive_dir" / "vrpo_train_metrics.jsonl"
    dst.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(b'{"step": 2, "loss_total": 0.42}\n')
    dst.write_bytes(b'{"step": 1, "loss_total": 0.99}\n')

    real_replace = os.replace
    calls: list[tuple[str, str]] = []

    def _flaky_fuse_replace(s: os.PathLike[str] | str, d: os.PathLike[str] | str) -> None:
        calls.append((str(s), str(d)))
        if len(calls) == 1 and Path(d).exists():
            raise OSError("Simulated Colab Drive FUSE overwrite failure")
        real_replace(s, d)

    monkeypatch.setattr(os, "replace", _flaky_fuse_replace)

    VRPO._sync_file_atomic(src, dst)

    assert len(calls) == 2
    assert dst.read_bytes() == src.read_bytes()
    leftover_tmps = [p for p in dst.parent.iterdir() if ".sync_tmp." in p.name]
    assert leftover_tmps == []


# ---------------------------------------------------------------------------
# Test 13 (Stage 3.2c): `--codebook-weights` Parsing, Validation & Weighting
# ---------------------------------------------------------------------------
def test_codebook_weights_parsing_validation_cli_and_weighting(tmp_path: Path) -> None:
    # Default None -> exact CODEBOOK_WEIGHTS_NORM
    assert VRPO.parse_codebook_weights(None) == VRPO.CODEBOOK_WEIGHTS_NORM

    # Comma-separated string normalized to sum to 1.0
    parsed_default_str = VRPO.parse_codebook_weights("8,8,6,6,4,4,2,2")
    assert len(parsed_default_str) == 8
    assert sum(parsed_default_str) == pytest.approx(1.0, abs=1e-12)
    assert parsed_default_str == pytest.approx(VRPO.CODEBOOK_WEIGHTS_NORM, abs=1e-12)

    parsed_uniform = VRPO.parse_codebook_weights("1, 1, 1, 1, 1, 1, 1, 1")
    assert parsed_uniform == pytest.approx((0.125,) * 8, abs=1e-12)

    parsed_seq = VRPO.parse_codebook_weights([10.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0])
    assert sum(parsed_seq) == pytest.approx(1.0, abs=1e-12)
    assert parsed_seq[0] == pytest.approx(0.5, abs=1e-12)

    # Validation errors: wrong count, empty, non-float, non-positive, non-finite, bool
    for bad in (
        "",
        "8,8,6,6,4,4,2",
        "8,8,6,6,4,4,2,2,1",
        "8,8,6,6,4,4,2,0",
        "8,8,6,6,4,4,2,-1",
        "8,8,6,6,4,4,2,nan",
        "8,8,6,6,4,4,2,inf",
        "8,8,6,6,4,4,2,abc",
        "8,8,,6,4,4,2,2",
        [1.0] * 7,
        [1.0] * 9,
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, float("nan")],
        [True, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    ):
        with pytest.raises(ValueError):
            VRPO.parse_codebook_weights(bad)

    # CLI default is None; custom string parses cleanly
    parser = VRPO.build_parser()
    args_def = parser.parse_args(
        ["train-vrpo", "--base-ckpt", "/tmp/b", "--out-dir", "/tmp/o", "--pair-shards-dir", "/tmp/p"]
    )
    assert args_def.codebook_weights is None
    args_custom = parser.parse_args(
        [
            "train-vrpo",
            "--base-ckpt", "/tmp/b",
            "--out-dir", "/tmp/o",
            "--pair-shards-dir", "/tmp/p",
            "--codebook-weights", "16,8,4,4,2,2,2,2",
        ]
    )
    assert args_custom.codebook_weights == "16,8,4,4,2,2,2,2"

    # Weighting effect on masked NLL: CB0-heavy weights emphasize CB0 error over CB7 error
    logits = np.zeros((1, 8, 4, 4), dtype=np.float64)
    targets = np.zeros((1, 8, 4), dtype=np.int64)
    logits[0, 0, :, 0] = 3.0   # low NLL on CB0
    logits[0, 7, :, 0] = -3.0  # high NLL on CB7
    mask = np.ones((1, 8, 4), dtype=np.bool_)
    w_cb0_heavy = VRPO.parse_codebook_weights("100,1,1,1,1,1,1,1")
    w_cb7_heavy = VRPO.parse_codebook_weights("1,1,1,1,1,1,1,100")
    nll_cb0_heavy, _ = VRPO.compute_per_sample_masked_nll_np(logits, targets, mask, w_cb0_heavy)
    nll_cb7_heavy, _ = VRPO.compute_per_sample_masked_nll_np(logits, targets, mask, w_cb7_heavy)
    assert float(nll_cb0_heavy[0]) < float(nll_cb7_heavy[0]) - 2.0

    # Recorded in run_config inside vrpo_train_summary.json
    base_ckpt, base_sha, _ = _make_base_checkpoint(tmp_path / "base_ckpt")
    pair_bundle = _make_synthetic_pair_shards(tmp_path / "pairs", num_pairs=4, num_shards=1)
    anchor_bundle = _make_synthetic_anchor_shards(tmp_path / "anchor", num_samples=4, num_shards=1)
    backend = FakeOmniVoiceLoRABackend(base_ckpt=base_ckpt, lora_r=4, lora_alpha=8, seed=42)
    summary = VRPO.train_vrpo(
        base_ckpt=base_ckpt,
        expected_base_sha256=base_sha,
        out_dir=tmp_path / "run_cbw",
        pair_lst=pair_bundle["pair_lst"],
        anchor_lst=anchor_bundle["anchor_lst"],
        codebook_weights="10,6,4,4,2,2,1,1",
        lora_r=4,
        lora_alpha=8,
        n_t=2,
        steps=2,
        save_steps=2,
        grad_accum=1,
        lr=5e-2,
        seed=42,
        backend=backend,
    )
    expected_norm = list(VRPO.parse_codebook_weights("10,6,4,4,2,2,1,1"))
    assert summary["config"]["codebook_weights"] == pytest.approx(expected_norm, abs=1e-12)
    assert sum(summary["config"]["codebook_weights"]) == pytest.approx(1.0, abs=1e-12)

    # Invalid codebook_weights fails fast in train_vrpo before touching backend
    with pytest.raises(ValueError, match="codebook_weights"):
        VRPO.train_vrpo(
            base_ckpt=base_ckpt,
            out_dir=tmp_path / "run_bad_cbw",
            pair_lst=pair_bundle["pair_lst"],
            anchor_lst=anchor_bundle["anchor_lst"],
            codebook_weights="1,2,3",
            steps=1,
            save_steps=1,
            grad_accum=1,
            backend=backend,
        )


# ---------------------------------------------------------------------------
# Test 14 (Stage 3.2c): Calibration Telemetry & `calibration_health` (Incl. Resume)
# ---------------------------------------------------------------------------
def test_calibration_telemetry_and_health_summary_including_resume(tmp_path: Path) -> None:
    expected_health_keys = {
        "n_rows",
        "initial_loss_apo",
        "mean_loss_apo_last100",
        "loss_apo_drop_pct",
        "mean_win_acc_last100",
        "mean_chosen_delta_pos_last100",
        "mean_margin_last100",
        "mean_beta_margin_last100",
        "mean_loss_anchor_weighted_last100",
    }

    # 1. Empty rows -> n_rows=0, all metric fields None
    empty_h = VRPO.compute_calibration_health([], beta=30.0, lambda_nll=0.03)
    assert set(empty_h.keys()) == expected_health_keys
    assert empty_h["n_rows"] == 0
    for k in expected_health_keys - {"n_rows"}:
        assert empty_h[k] is None

    # 2. >100 rows windowing (150 rows: step 1 loss_apo=1.0, steps 51..150 loss_apo=0.4)
    synth_rows = []
    for s in range(1, 151):
        is_tail = s > 50
        loss_apo = 0.40 if is_tail else (1.00 if s == 1 else 0.80)
        margin = 0.05 if is_tail else 0.01
        loss_anc = 2.0
        synth_rows.append(
            {
                "step": s,
                "loss_apo": loss_apo,
                "loss_anchor": loss_anc,
                "loss_anchor_weighted": round(0.03 * loss_anc, 6),
                "margin_mean": margin,
                "beta_margin_mean": round(30.0 * margin, 6),
                "win_acc": 0.90 if is_tail else 0.50,
                "chosen_delta_pos_frac": 0.80 if is_tail else 0.50,
            }
        )
    h150 = VRPO.compute_calibration_health(synth_rows, beta=30.0, lambda_nll=0.03)
    assert h150["n_rows"] == 150
    assert h150["initial_loss_apo"] == pytest.approx(1.0, abs=1e-6)
    assert h150["mean_loss_apo_last100"] == pytest.approx(0.4, abs=1e-6)
    assert h150["loss_apo_drop_pct"] == pytest.approx(60.0, abs=1e-4)
    assert h150["mean_win_acc_last100"] == pytest.approx(0.9, abs=1e-6)
    assert h150["mean_chosen_delta_pos_last100"] == pytest.approx(0.8, abs=1e-6)
    assert h150["mean_margin_last100"] == pytest.approx(0.05, abs=1e-6)
    assert h150["mean_beta_margin_last100"] == pytest.approx(1.5, abs=1e-6)
    assert h150["mean_loss_anchor_weighted_last100"] == pytest.approx(0.06, abs=1e-6)

    # 3. End-to-end calibrated training + in-place `--resume` + fresh `--resume-from` + 0-step stop
    base_ckpt, base_sha, _ = _make_base_checkpoint(tmp_path / "base_ckpt")
    pair_bundle = _make_synthetic_pair_shards(tmp_path / "pairs", num_pairs=8, num_shards=2)
    anchor_bundle = _make_synthetic_anchor_shards(tmp_path / "anchor", num_samples=8, num_shards=2)

    full_dir = tmp_path / "cal_full_12"
    full_backend = FakeOmniVoiceLoRABackend(base_ckpt=base_ckpt, lora_r=4, lora_alpha=8, seed=77)
    full_sum = VRPO.train_vrpo(
        base_ckpt=base_ckpt,
        expected_base_sha256=base_sha,
        out_dir=full_dir,
        pair_lst=pair_bundle["pair_lst"],
        anchor_lst=anchor_bundle["anchor_lst"],
        refs_manifest=pair_bundle["refs_manifest"],
        lora_r=4,
        lora_alpha=8,
        n_t=4,
        beta=30.0,
        lambda_nll=0.03,
        lr=4e-2,
        steps=12,
        save_steps=6,
        grad_accum=2,
        seed=77,
        backend=full_backend,
    )
    full_health = full_sum["calibration_health"]
    assert set(full_health.keys()) == expected_health_keys
    assert full_health["n_rows"] == 12
    assert full_health["loss_apo_drop_pct"] > 0.0
    assert full_health["mean_beta_margin_last100"] == pytest.approx(
        30.0 * full_health["mean_margin_last100"], abs=1e-4
    )

    # Verify JSON persisted on disk matches returned summary
    disk_sum = json.loads((full_dir / "vrpo_train_summary.json").read_text(encoding="utf-8"))
    assert disk_sum["calibration_health"] == full_health

    # Verify metrics JSONL rows carry exact Stage 3.2c fields
    full_rows = [
        json.loads(ln)
        for ln in (full_dir / "vrpo_train_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(full_rows) == 12
    for row in full_rows:
        assert row["loss_anchor_weighted"] == pytest.approx(round(0.03 * row["loss_anchor"], 6), abs=1e-5)
        assert row["beta_margin_mean"] == pytest.approx(round(30.0 * row["margin_mean"], 6), abs=1e-4)

    # 3a. In-place `--resume` from step-006 (with steps 1..6 metrics preserved) matches continuous calibration_health bit-for-bit
    import shutil

    auto_dir = tmp_path / "cal_resumed_auto"
    shutil.copytree(full_dir / "adapter_ckpt" / "step-006", auto_dir / "adapter_ckpt" / "step-006")
    (auto_dir / "vrpo_train_metrics.jsonl").write_text(
        "\n".join(json.dumps(r) for r in full_rows[:6]) + "\n",
        encoding="utf-8",
    )
    auto_backend = FakeOmniVoiceLoRABackend(base_ckpt=base_ckpt, lora_r=4, lora_alpha=8, seed=77)
    auto_sum = VRPO.train_vrpo(
        base_ckpt=base_ckpt,
        out_dir=auto_dir,
        pair_lst=pair_bundle["pair_lst"],
        anchor_lst=anchor_bundle["anchor_lst"],
        refs_manifest=pair_bundle["refs_manifest"],
        lora_r=4,
        lora_alpha=8,
        n_t=4,
        beta=30.0,
        lambda_nll=0.03,
        lr=4e-2,
        steps=12,
        save_steps=6,
        grad_accum=2,
        seed=77,
        resume=True,
        backend=auto_backend,
    )
    assert auto_sum["calibration_health"] == full_health

    # 3b. Explicit `--resume-from` into a fresh directory computes calibration_health cleanly from its 6 recorded rows
    fresh_res_dir = tmp_path / "cal_resumed_fresh"
    fresh_backend = FakeOmniVoiceLoRABackend(base_ckpt=base_ckpt, lora_r=4, lora_alpha=8, seed=77)
    fresh_sum = VRPO.train_vrpo(
        base_ckpt=base_ckpt,
        out_dir=fresh_res_dir,
        pair_lst=pair_bundle["pair_lst"],
        anchor_lst=anchor_bundle["anchor_lst"],
        refs_manifest=pair_bundle["refs_manifest"],
        lora_r=4,
        lora_alpha=8,
        n_t=4,
        beta=30.0,
        lambda_nll=0.03,
        lr=4e-2,
        steps=12,
        save_steps=6,
        grad_accum=2,
        seed=77,
        resume_from=full_dir / "adapter_ckpt" / "step-006",
        backend=fresh_backend,
    )
    assert fresh_sum["calibration_health"]["n_rows"] == 6
    assert fresh_sum["calibration_health"]["initial_loss_apo"] == pytest.approx(full_rows[6]["loss_apo"], abs=1e-6)

    # 3c. Zero-step wall-clock stop emits clean empty calibration_health
    zero_backend = FakeOmniVoiceLoRABackend(base_ckpt=base_ckpt, lora_r=4, lora_alpha=8, seed=77)
    zero_sum = VRPO.train_vrpo(
        base_ckpt=base_ckpt,
        out_dir=tmp_path / "cal_zero_step",
        pair_lst=pair_bundle["pair_lst"],
        anchor_lst=anchor_bundle["anchor_lst"],
        lora_r=4,
        lora_alpha=8,
        n_t=2,
        beta=30.0,
        lambda_nll=0.03,
        steps=10,
        save_steps=5,
        grad_accum=1,
        lr=4e-2,
        max_wall_seconds=1e-9,
        backend=zero_backend,
    )
    assert zero_sum["calibration_health"]["n_rows"] == 0
    assert zero_sum["calibration_health"]["loss_apo_drop_pct"] is None
