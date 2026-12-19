"""Before/after table for the F5 batching sweep, with GPU clock/power per batch size.

Usage: python analyze.py RUN_DIR [RUN_DIR ...]   (each holds f5/throughput/*.json, run.log, smi.csv)
The window of batch size B ends at its "B=..." line in run.log and lasts run_secs."""
import csv, json, re, sys
from datetime import datetime, timezone
from pathlib import Path


def smi_rows(path):
    out = []
    with open(path, newline="") as f:
        for r in csv.reader(f):
            if len(r) < 7 or r[0].startswith("timestamp"):
                continue
            try:
                ts = datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()
                num = lambda s: float(re.sub(r"[^0-9.]", "", s) or "nan")
                out.append((ts, num(r[1]), num(r[2]), num(r[3]), num(r[4]), num(r[5]), r[6].strip()))
            except ValueError:
                continue
    return out


def end_times(log):
    """{(ckpt, mode, B): time the B line was printed} from run.log; window = (end - run_secs, end)."""
    ends, mode = {}, None
    for line in Path(log).read_text().splitlines():
        m = re.match(r"([\d.]+) (.*)", line)
        if not m:
            continue
        t, msg = float(m.group(1)), m.group(2)
        if msg.startswith("START"):
            mode = msg.split()[2]
        b = re.match(r"\[f5\] (\S+) B=(\d+): ok", msg)
        if b:
            ends[(b.group(1), mode, int(b.group(2)))] = t
    return ends


def main(dirs):
    print("| ckpt | batching | B | RTF | audio-h/GPU-h | CU/100 h audio | pad_waste_frac | ms_per_kframe "
          "| mean SM MHz | mean W | W limit | GPU util % | throttle (most common) | peak VRAM MB |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for d in map(Path, dirs):
        smi = smi_rows(d / "smi.csv") if (d / "smi.csv").exists() else []
        win = end_times(d / "run.log") if (d / "run.log").exists() else {}
        recs = [json.loads(p.read_text()) for p in sorted((d / "f5" / "throughput").glob("*.json"))]
        recs.sort(key=lambda r: (r.get("ckpt_name"), not r.get("bucketed"), r.get("batch_size")))
        for r in recs:
            if r.get("status") != "ok":
                print(f"| {r.get('ckpt_name')} | {'bucketed' if r.get('bucketed') else 'input order'} "
                      f"| {r.get('batch_size')} | {r.get('status')} | | | | | | | | | | |")
                continue
            mode = "bucketed" if r.get("bucketed") else "nobucket"
            e = win.get((r["ckpt_name"], mode, r["batch_size"]))
            w = (e - r["run_secs"], e) if e else None
            s = [x for x in smi if w and w[0] <= x[0] <= w[1] and x[5] > 50] if w else []
            mean = lambda i: f"{sum(x[i] for x in s) / len(s):.0f}" if s else "-"
            thr = max({x[6] for x in s}, key=[x[6] for x in s].count) if s else "-"
            print(f"| {r['ckpt_name']} | {'bucketed' if r.get('bucketed') else 'input order'} | {r['batch_size']} "
                  f"| {r['rtf']:.3f} | {r['audio_hours_per_gpu_hour']:.2f} | {r['cu_per_100h_audio']:.1f} "
                  f"| {r.get('pad_waste_frac', float('nan')):.3f} | {r.get('ms_per_kframe', float('nan')):.2f} "
                  f"| {mean(1)} | {mean(2)} | {mean(3)} | {mean(5)} | {thr} | {r.get('peak_vram_mb', 0):.0f} |")


if __name__ == "__main__":
    main(sys.argv[1:])
