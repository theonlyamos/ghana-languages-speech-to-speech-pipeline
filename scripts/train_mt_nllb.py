"""Fine-tune NLLB-200 1.3B on English<->Twi (aka_Latn<->eng_Latn), both directions in one model.

Colab-ready (A100 first, L4 fallback). Run from the repo root on the VM:

    python scripts/train_mt_nllb.py --mode probe --data DATA_DIR --out /content/drive/MyDrive/ghana_sts/mt_ft/probe
    python scripts/train_mt_nllb.py --mode full  --data DATA_DIR --out /content/drive/MyDrive/ghana_sts/mt_ft/run1 --cu-cap 45

DATA_DIR holds train.tsv / val.tsv / manifest.json from scripts/mt_data.py; the
sha256 in the manifest is checked before training. --out is on Drive:

- checkpoint (fp32 weights + Adafactor + scheduler + data position + CU spent) is
  written to local disk and copied to OUT/ckpt every --backup-minutes (30) in a
  background thread, so a dropped session resumes from OUT/ckpt on re-launch;
- OUT/train.log and OUT/status.json are mirrored every 5 minutes;
- the run stops itself, saving first, when the CU spent (all sessions, at the
  GPU's rate) plus the reserve for the final evaluation reaches --cu-cap.

At the end the model is evaluated on crowd674, akuapem150, flores_aka and
flores_twi in both directions exactly as results/mt_benchmark_2026-12-13 did
(fp16, beam 4, max_length 200, mean sentence chrF, sacrebleu 2.4.3) and
compared with that benchmark's 1.3B aka_Latn row in OUT/eval/comparison.md.

--mode probe: 100 updates, a 50-sentence-per-set eval, one checkpoint save, and a
measured speed/CU projection for the full run. --mode smoke: CPU, tiny random
model with the NLLB tokenizer, a few steps (checks the code path only).
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import sys
import threading
import time
import unicodedata
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mt_data  # noqa: E402  (same test-set loader and normalisation as the overlap check)

CU_PER_HOUR = {"A100": 9.6, "L4": 2.73, "cpu": 0.0}  # A100 from one measurement; L4 from earlier runs
BASELINE = {  # results/mt_benchmark_2026-12-13/ranking.md, nllb-200-1.3B, aka_Latn
    "en2tw": {"crowd674": 43.49, "akuapem150": 54.96, "flores_aka": 36.30, "flores_twi": 39.60, "macro": 43.587},
    "tw2en": {"crowd674": 48.36, "akuapem150": 58.02, "flores_aka": 45.15, "flores_twi": 46.80, "macro": 49.582},
}
ENG = "eng_Latn"
NUM_BEAMS, GEN_MAX_LENGTH = 4, 200  # utils/pipeline.py think() and the benchmark
LOG_SYNC_SECONDS = 300
SETUP_HOURS_PER_SESSION = 0.25  # VM start, installs, Drive mount, model download: billed but before this script


# ---------------------------------------------------------------- small helpers
class Log:
    def __init__(self, local: Path, mirror: Path | None):
        self.local, self.mirror, self.last_sync = local, mirror, 0.0
        local.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, *msg):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(m) for m in msg)
        print(line, flush=True)
        with open(self.local, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def sync(self, status: dict, force=False):
        if self.mirror is None or (not force and time.time() - self.last_sync < LOG_SYNC_SECONDS):
            return
        self.last_sync = time.time()
        self.mirror.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.local, self.mirror / "train.log")
        tmp = self.mirror / "status.json.tmp"
        tmp.write_text(json.dumps(status, indent=1), "utf-8")
        os.replace(tmp, self.mirror / "status.json")


def gpu_info():
    if not torch.cuda.is_available():
        return "cpu", "cpu", 0.0
    name = torch.cuda.get_device_name(0)
    kind = next((k for k in ("A100", "L4") if k in name), name)
    return name, kind, torch.cuda.get_device_properties(0).total_memory / 2**30


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def load_pairs(path: Path) -> list[tuple[str, str]]:
    return [(r["en"], r["tw"]) for r in mt_data.read_tsv(path)]


# ---------------------------------------------------------------- model / tokenizer
def tok_name(args) -> str:
    return args.tokenizer or ("facebook/nllb-200-distilled-600M" if args.model == "tiny-random" else args.model)


def load_model_and_tok(args, weights: Path | None = None):
    """Model in fp32 (from `weights` if given, e.g. a checkpoint folder) and the NLLB tokenizer."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    if weights is not None:
        tok = AutoTokenizer.from_pretrained(tok_name(args))
        return AutoModelForSeq2SeqLM.from_pretrained(weights, low_cpu_mem_usage=True).float(), tok
    if args.model == "tiny-random":  # CPU smoke test: NLLB tokenizer, 2-layer random M2M100
        from transformers import M2M100Config, M2M100ForConditionalGeneration
        tok = AutoTokenizer.from_pretrained(tok_name(args))
        cfg = M2M100Config(vocab_size=len(tok), d_model=32, encoder_layers=1, decoder_layers=1,
                           encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=64,
                           decoder_ffn_dim=64, max_position_embeddings=256, pad_token_id=tok.pad_token_id,
                           bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                           decoder_start_token_id=tok.eos_token_id)
        torch.manual_seed(0)
        return M2M100ForConditionalGeneration(cfg), tok
    tok = AutoTokenizer.from_pretrained(tok_name(args))
    return AutoModelForSeq2SeqLM.from_pretrained(args.model, low_cpu_mem_usage=True).float(), tok


def encode_batch(tok, examples, max_len):
    """examples: [(src_text, tgt_text, src_lang, tgt_lang)] -> input_ids, attention_mask, labels.

    Same layout as NllbTokenizer(src, text_target=tgt) (non-legacy): [lang] tokens </s> on
    both sides; the model shifts labels right with decoder_start_token_id (</s>)."""
    pad, eos = tok.pad_token_id, tok.eos_token_id
    src = tok([e[0] for e in examples], add_special_tokens=False)["input_ids"]
    tgt = tok([e[1] for e in examples], add_special_tokens=False)["input_ids"]
    ins, labs = [], []
    for s, t, (_, _, sl, tl) in zip(src, tgt, examples):
        ins.append([tok.convert_tokens_to_ids(sl)] + s[: max_len - 2] + [eos])
        labs.append([tok.convert_tokens_to_ids(tl)] + t[: max_len - 2] + [eos])
    n, m = max(map(len, ins)), max(map(len, labs))
    input_ids = torch.tensor([x + [pad] * (n - len(x)) for x in ins])
    labels = torch.tensor([y + [-100] * (m - len(y)) for y in labs])
    return {"input_ids": input_ids, "attention_mask": (input_ids != pad).long(), "labels": labels}


def epoch_batches(pairs, twi_code, batch_size, seed, epoch):
    """Deterministic for (seed, epoch): both directions of every pair, shuffled, bucketed by length."""
    ex = [(en, tw, ENG, twi_code) for en, tw in pairs] + [(tw, en, twi_code, ENG) for en, tw in pairs]
    rng = random.Random(seed * 1000 + epoch)
    rng.shuffle(ex)
    chunk = batch_size * 50
    batches = []
    for i in range(0, len(ex), chunk):
        part = sorted(ex[i:i + chunk], key=lambda e: len(e[0]) + len(e[1]))
        batches += [part[j:j + batch_size] for j in range(0, len(part), batch_size)]
    rng.shuffle(batches)
    return batches


# ---------------------------------------------------------------- evaluation (as the benchmark)
def translate(tok, model, texts, src, tgt, bs, num_beams=NUM_BEAMS, max_length=GEN_MAX_LENGTH):
    tok.src_lang = src
    bos = tok.convert_tokens_to_ids(tgt)
    order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
    out, i = [None] * len(texts), 0
    while i < len(order):
        idx = order[i:i + bs]
        enc = tok([texts[j] for j in idx], return_tensors="pt", padding=True, truncation=True,
                  max_length=max_length).to(model.device)
        try:
            with torch.inference_mode():
                gen = model.generate(**enc, forced_bos_token_id=bos, num_beams=num_beams, max_length=max_length)
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
            bs //= 2
            torch.cuda.empty_cache()
            continue
        for j, t in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            out[j] = t
        i += len(idx)
    return out


def chrf_rows(srcs, refs, hyps):
    from sacrebleu.metrics import CHRF
    chrf = CHRF()  # char_order 6, word_order 0, beta 2: ghanaian-language-eval score.py
    nfc = lambda s: unicodedata.normalize("NFC", (s or "").strip())  # noqa: E731
    return [dict(source=s, reference=nfc(r), hypothesis=nfc(h), chrf=round(chrf.sentence_score(nfc(h), [nfc(r)]).score, 4))
            for s, r, h in zip(srcs, refs, hyps)]


def evaluate_sets(tok, model, sets, twi_code, bs, out_dir: Path, log, tag):
    """Four test sets x two directions; per-sentence CSVs + summary rows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for direction in ("en2tw", "tw2en"):
        for name, rows in sets.items():
            sk, rk = ("en", "tw") if direction == "en2tw" else ("tw", "en")
            src, tgt = (ENG, twi_code) if direction == "en2tw" else (twi_code, ENG)
            t0 = time.time()
            hyps = translate(tok, model, [r[sk] for r in rows], src, tgt, bs)
            scored = chrf_rows([r[sk] for r in rows], [r[rk] for r in rows], hyps)
            for r, s in zip(rows, scored):
                s.update(id=r["id"], direction=direction, test_set=name)
            path = out_dir / f"{tag}__{direction}__{twi_code}__{name}.csv"
            with open(path, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(scored[0]))
                w.writeheader()
                w.writerows(scored)
            mean = statistics.mean(s["chrf"] for s in scored)
            summary.append(dict(model=tag, direction=direction, test_set=name, n=len(scored),
                                mean_chrf=round(mean, 2), seconds=round(time.time() - t0, 1)))
            log(f"  eval {tag} {direction} {name:10s} n={len(scored):<4} chrF {mean:.2f}  ({summary[-1]['seconds']}s)")
    return summary


def comparison_md(summary, full_sets: bool) -> str:
    lines = ["# Fine-tuned NLLB-200 1.3B vs pretrained (aka_Latn), mean sentence chrF", ""]
    if not full_sets:
        lines += ["**Subset eval (probe/smoke): not comparable with the full-set baseline.**", ""]
    for direction in ("en2tw", "tw2en"):
        got = {r["test_set"]: r["mean_chrf"] for r in summary if r["direction"] == direction}
        macro = round(statistics.mean(got.values()), 3) if got else float("nan")
        lines += [f"## {direction}", "", "| test set | baseline 1.3B | fine-tuned | delta |", "|---|---|---|---|"]
        for name in mt_data.EVAL_SETS:
            if name in got:
                lines.append(f"| {name} | {BASELINE[direction][name]:.2f} | {got[name]:.2f} | {got[name] - BASELINE[direction][name]:+.2f} |")
        lines += [f"| **macro** | **{BASELINE[direction]['macro']:.3f}** | **{macro:.3f}** | **{macro - BASELINE[direction]['macro']:+.3f}** |", ""]
    return "\n".join(lines)


def val_chrf(tok, model, val_pairs, twi_code, bs):
    """Quick validation (greedy) on the held-out MAFAND sample, both directions."""
    model.eval()
    res = {}
    for direction, (sk, src, tgt) in {"en2tw": (0, ENG, twi_code), "tw2en": (1, twi_code, ENG)}.items():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            hyps = translate(tok, model, [p[sk] for p in val_pairs], src, tgt, bs, num_beams=1, max_length=128)
        rows = chrf_rows([p[sk] for p in val_pairs], [p[1 - sk] for p in val_pairs], hyps)
        res[direction] = round(statistics.mean(r["chrf"] for r in rows), 2)
    model.train()
    return res


# ---------------------------------------------------------------- checkpointing
def save_checkpoint(model, opt, sched, state, local: Path, bf16=False):
    tmp = local.with_name(local.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    sd = {k: v.detach().to("cpu", torch.bfloat16) for k, v in model.state_dict().items()} if bf16 else None
    model.save_pretrained(tmp, safe_serialization=True, state_dict=sd)
    torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(),
                "rng": {"torch": torch.get_rng_state(), "python": random.getstate()}}, tmp / "trainer.pt")
    (tmp / "state.json").write_text(json.dumps(state, indent=1), "utf-8")
    shutil.rmtree(local, ignore_errors=True)
    os.replace(tmp, local)


class DriveBackup:
    """Copies the local checkpoint to Drive in the background: OUT/ckpt.tmp, then swap into OUT/ckpt."""

    def __init__(self, out: Path, log):
        self.out, self.log, self.thread = out, log, None

    def start(self, local: Path):
        """Call wait() before rewriting `local`; the copy reads it in the background."""
        self.wait()
        self.thread = threading.Thread(target=self._copy, args=(local,), daemon=True)
        self.thread.start()

    def _copy(self, snap: Path):
        t0 = time.time()
        dst, tmp, old = self.out / "ckpt", self.out / "ckpt.tmp", self.out / "ckpt.old"
        try:
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.copytree(snap, tmp)
            shutil.rmtree(old, ignore_errors=True)
            if dst.exists():
                os.replace(dst, old)
            os.replace(tmp, dst)
            shutil.rmtree(old, ignore_errors=True)  # the old copy is deleted only after the new one is complete
            step = json.loads((dst / "state.json").read_text())["step"]
            self.log(f"drive backup done: step {step} -> {dst} ({time.time() - t0:.0f}s)")
        except Exception as e:  # a failed backup must not kill training; the next one retries
            self.log(f"drive backup FAILED: {e!r}")

    def wait(self):
        if self.thread is not None:
            self.thread.join()
            self.thread = None


# ---------------------------------------------------------------- main
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["probe", "full", "smoke", "eval"], required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="Drive folder (checkpoints, logs, eval)")
    p.add_argument("--local", type=Path, default=None, help="local scratch (default /content/mt_local or OUT/local)")
    p.add_argument("--model", default="facebook/nllb-200-1.3B")
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--twi-code", default="aka_Latn")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--max-steps", type=int, default=None, help="optimizer updates; overrides --epochs")
    p.add_argument("--batch-size", type=int, default=None, help="examples per micro-batch (auto by GPU)")
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--max-len", type=int, default=128, help="training truncation, tokens per side")
    p.add_argument("--grad-checkpointing", action="store_true", help="on by default for GPUs under 40 GB")
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--backup-minutes", type=float, default=30.0)
    p.add_argument("--cu-cap", type=float, default=45.0, help="stop when CU spent (all sessions) + eval reserve reaches this")
    p.add_argument("--cu-rate", type=float, default=None, help="CU per hour (default: A100 9.6, L4 2.73)")
    p.add_argument("--drive-bf16", action="store_true",
                   help="back up weights in bf16 (2.7 GB instead of 5.5 GB; resume is then not bit-exact)")
    p.add_argument("--eval-limit", type=int, default=None, help="first N sentences per test set (probe: 50)")
    p.add_argument("--eval-batch", type=int, default=None)
    p.add_argument("--baseline-eval", action="store_true", help="also score the pretrained model with this code")
    p.add_argument("--weights", type=Path, default=None, help="--mode eval: model folder to score")
    p.add_argument("--train-limit", type=int, default=None, help="use only the first N training pairs")
    p.add_argument("--cache", type=Path, default=Path("/content/mt_dl" if Path("/content").exists() else "mt_dl"))
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args(argv)
    if a.mode == "smoke":
        a.model = "tiny-random"
        a.max_steps = a.max_steps or 6
        a.batch_size, a.grad_accum = a.batch_size or 4, a.grad_accum or 2
        a.eval_limit = a.eval_limit or 4
        a.val_every = min(a.val_every, 3)
        a.warmup = min(a.warmup, 2)
    if a.mode == "probe":
        a.max_steps = a.max_steps or 100
        a.eval_limit = a.eval_limit or 50
    return a


def main(argv=None):
    args = parse_args(argv)
    t_start = time.time()
    gpu_name, gpu_kind, gpu_gb = gpu_info()
    rate = args.cu_rate if args.cu_rate is not None else CU_PER_HOUR.get(gpu_kind)
    if rate is None:
        rate = 9.6
        print(f"unknown GPU {gpu_name}: counting CU at the A100 rate {rate}/h")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    local = args.local or (Path("/content/mt_local") if Path("/content").exists() else args.out / "local")
    local.mkdir(parents=True, exist_ok=True)
    log = Log(local / "train.log", args.out)
    log(f"mode={args.mode} gpu={gpu_name} ({gpu_gb:.0f} GB, {rate} CU/h) model={args.model} out={args.out}")
    if gpu_kind != "A100" and device == "cuda":
        log("NOTE: not an A100 (A100 first, L4 fallback): record why in the run notes")

    # data, checked against the manifest that the overlap check was run on
    manifest = json.loads((args.data / "manifest.json").read_text("utf-8"))
    for split in ("train", "val"):
        got = sha256(args.data / f"{split}.tsv")
        if got != manifest[f"{split}_sha256"]:
            sys.exit(f"{split}.tsv sha256 {got} does not match manifest.json: rebuild with scripts/mt_data.py")
    train_pairs = load_pairs(args.data / "train.tsv")[: args.train_limit]
    val_pairs = load_pairs(args.data / "val.tsv")[: (20 if args.mode == "smoke" else None)]
    sets = {k: v[: args.eval_limit] for k, v in mt_data.load_eval_sets(args.cache).items()}
    log(f"data: {len(train_pairs)} train pairs (x2 directions), {len(val_pairs)} val, test sets {[len(v) for v in sets.values()]}")

    big = gpu_gb >= 39
    bs = args.batch_size or (32 if big else 16)
    accum = args.grad_accum or (1 if big else 2)
    eval_bs = args.eval_batch or (64 if big else 48)
    per_epoch = math.ceil(2 * len(train_pairs) / bs)
    total_updates = args.max_steps or math.ceil(args.epochs * per_epoch / accum)

    ckpt_drive, ckpt_local = args.out / "ckpt", local / "ckpt"
    resume = (ckpt_drive / "state.json").exists() and args.mode in ("probe", "full")
    if args.mode == "eval":
        model, tok = load_model_and_tok(args, args.weights)
        return run_eval(args, model, tok, sets, eval_bs, device, log)
    model, tok = load_model_and_tok(args, ckpt_drive if resume else None)
    model.to(device).train()
    if args.grad_checkpointing or (device == "cuda" and not big):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        log("gradient checkpointing on")

    from transformers.optimization import Adafactor
    opt = Adafactor(model.parameters(), lr=args.lr, scale_parameter=False, relative_step=False, warmup_init=False,
                    clip_threshold=1.0, weight_decay=0.0)
    floor = 0.1
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup)) *
                                              max(floor, 1 - (1 - floor) * s / max(1, total_updates)))

    state = dict(step=0, epoch=0, batch_pos=0, cu_spent_before=0.0, sessions=0, val=[], losses=[],
                 total_updates=total_updates, batch_size=bs, grad_accum=accum)
    if resume:
        log(f"resuming from {ckpt_drive}")
        tr = torch.load(ckpt_drive / "trainer.pt", map_location="cpu", weights_only=False)
        opt.load_state_dict(tr["opt"])
        sched.load_state_dict(tr["sched"])
        torch.set_rng_state(tr["rng"]["torch"])
        random.setstate(tr["rng"]["python"])
        state.update(json.loads((ckpt_drive / "state.json").read_text()))
        if (state["batch_size"], state["grad_accum"]) != (bs, accum):
            log(f"WARNING: batch {bs}x{accum} differs from the checkpoint's {state['batch_size']}x{state['grad_accum']}")
    state["sessions"] += 1
    start_step = state["step"]
    # Colab bills the whole session: count SETUP_HOURS_PER_SESSION on top of this script's wall clock.
    cu = lambda: state["cu_spent_before"] + ((time.time() - t_start) / 3600 + SETUP_HOURS_PER_SESSION) * rate  # noqa: E731
    # reserve for the final eval: ~5.7k beam-4 translations (A100 ~6 min, L4 ~12 min measured at 13 Dec scale)
    eval_reserve = (0.1 if gpu_kind == "A100" else 0.2) * rate * (1 if args.eval_limit is None else 0.1)
    log(f"batch {bs} x accum {accum} = {bs * accum} examples/update; {per_epoch} micro-batches/epoch; "
        f"{total_updates} updates planned; resume at update {state['step']}; CU so far {cu():.2f} (cap {args.cu_cap})")

    backup = DriveBackup(args.out, log)
    last_backup = time.time()
    status = lambda **kw: dict(step=state["step"], total=total_updates, cu_spent=round(cu(), 3), gpu=gpu_name,  # noqa: E731
                               val=state["val"][-1:] or None, time=time.strftime("%Y-%m-%d %H:%M:%S"), **kw)
    stop_reason = "done"
    batches = epoch_batches(train_pairs, args.twi_code, bs, args.seed, state["epoch"])
    t_train, ex_seen, tok_seen, losses = time.time(), 0, 0, []
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    while state["step"] < total_updates:
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            if state["batch_pos"] >= len(batches):
                state["epoch"] += 1
                state["batch_pos"] = 0
                batches = epoch_batches(train_pairs, args.twi_code, bs, args.seed, state["epoch"])
                log(f"epoch {state['epoch']} starts")
            enc = encode_batch(tok, batches[state["batch_pos"]], args.max_len)
            state["batch_pos"] += 1
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = model(**enc).loss / accum
            loss.backward()
            losses.append(loss.item() * accum)
            ex_seen += enc["input_ids"].shape[0]
            tok_seen += int(enc["attention_mask"].sum()) + int((enc["labels"] != -100).sum())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        state["step"] += 1
        s = state["step"]

        if s % 25 == 0 or s == total_updates:
            el = time.time() - t_train
            mean_loss = statistics.mean(losses[-25 * accum:])
            state["losses"].append([s, round(mean_loss, 4)])
            log(f"update {s}/{total_updates} loss {mean_loss:.4f} lr {sched.get_last_lr()[0]:.2e} "
                f"{(s - start_step) / el:.2f} upd/s {ex_seen / el:.1f} ex/s {tok_seen / el:.0f} tok/s CU {cu():.2f}")
            log.sync(status())
        if val_pairs and (s % args.val_every == 0 or s == total_updates):
            v = val_chrf(tok, model, val_pairs, args.twi_code, eval_bs)
            state["val"].append([s, v])
            log(f"val (MAFAND test sample, greedy) at {s}: {v}")
        if cu() + eval_reserve >= args.cu_cap and s < total_updates:
            stop_reason = f"CU cap: {cu():.2f} spent + {eval_reserve:.2f} eval reserve >= {args.cu_cap}"
            break
        if time.time() - last_backup >= args.backup_minutes * 60:
            backup.wait()
            save_checkpoint(model, opt, sched, {**state, "cu_spent_before": cu()},
                            ckpt_local, args.drive_bf16)
            backup.start(ckpt_local)
            last_backup = time.time()

    el = time.time() - t_train
    measured = dict(updates=state["step"] - start_step, train_seconds=round(el, 1), examples_per_s=round(ex_seen / el, 2),
                    tokens_per_s=round(tok_seen / el), updates_per_s=round((state["step"] - start_step) / el, 3),
                    peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1) if device == "cuda" else None,
                    gpu=gpu_name, cu_rate=rate)
    log(f"training stopped ({stop_reason}): {measured}")
    backup.wait()
    save_checkpoint(model, opt, sched, {**state, "cu_spent_before": cu(),
                                        "stop_reason": stop_reason}, ckpt_local, args.drive_bf16)
    if args.mode != "smoke":
        backup.start(ckpt_local)

    if args.mode in ("probe", "smoke"):
        full_updates = math.ceil(args.epochs * math.ceil(2 * len(load_pairs(args.data / "train.tsv")) / bs) / accum)
        hours = full_updates / max(measured["updates_per_s"], 1e-9) / 3600
        proj = dict(full_run_updates=full_updates, train_hours=round(hours, 2), train_cu=round(hours * rate, 1),
                    plus_eval_and_setup_cu=round((hours + 0.1 + 0.35) * rate, 1), gpu=gpu_kind, epochs=args.epochs)
        log(f"projection for --mode full at the measured speed: {proj}")
        (args.out / "probe_projection.json").write_text(json.dumps({"measured": measured, "projection": proj}, indent=1))

    # final evaluation with the benchmark's settings (fp16, beam 4)
    model.eval()
    if device == "cuda":
        model.half()
        gc.collect()
        torch.cuda.empty_cache()
    model.config.use_cache = True
    summary = evaluate_sets(tok, model, sets, args.twi_code, eval_bs, args.out / "eval", log, "finetuned")
    if args.baseline_eval:
        del model, opt
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        base, _ = load_model_and_tok(args)
        base = (base.half() if device == "cuda" else base).to(device).eval()
        summary += evaluate_sets(tok, base, sets, args.twi_code, eval_bs, args.out / "eval", log, "pretrained")
    write_summary(args, summary, measured, stop_reason, cu(), state)
    backup.wait()
    if args.mode == "full":
        export_final(args, local, log)
    log(f"finished; CU spent (all sessions, by wall clock) {cu():.2f}")
    log.sync(status(finished=True, stop_reason=stop_reason), force=True)


def write_summary(args, summary, measured, stop_reason, cu_spent, state):
    ev = args.out / "eval"
    ev.mkdir(parents=True, exist_ok=True)
    with open(ev / "summary.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    full = args.eval_limit is None
    md = comparison_md([r for r in summary if r["model"] == "finetuned"], full)
    base_rows = [r for r in summary if r["model"] == "pretrained"]
    if base_rows:
        md += "\n## pretrained re-scored with this script (should reproduce the baseline on full sets)\n\n"
        md += "\n".join(f"- {r['direction']} {r['test_set']}: {r['mean_chrf']:.2f} (benchmark {BASELINE[r['direction']][r['test_set']]:.2f})"
                        for r in base_rows) + "\n"
    md += (f"\nupdates {state['step']}, stop: {stop_reason}, CU spent {cu_spent:.2f}, "
           f"val curve {state['val']}, speed {measured}\n")
    (ev / "comparison.md").write_text(md, "utf-8")
    print(md)


def export_final(args, local: Path, log):
    """bf16 model + tokenizer for inference (utils/pipeline.py can load it with from_pretrained)."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    src = args.out / "ckpt"
    m = AutoModelForSeq2SeqLM.from_pretrained(src).to(torch.bfloat16)
    dst = args.out / "final_bf16"
    m.save_pretrained(dst, safe_serialization=True)
    AutoTokenizer.from_pretrained(tok_name(args)).save_pretrained(dst)
    log(f"exported {dst}")


def run_eval(args, model, tok, sets, eval_bs, device, log):
    model = (model.half() if device == "cuda" else model).to(device).eval()
    summary = evaluate_sets(tok, model, sets, args.twi_code, eval_bs, args.out / "eval", log,
                            "finetuned" if args.weights else "pretrained")
    write_summary(args, summary, {}, "eval only", 0.0, {"step": 0, "val": []})


if __name__ == "__main__":
    main()
