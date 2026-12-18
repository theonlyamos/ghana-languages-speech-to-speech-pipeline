"""Resample every BibleTTS clip to 24 kHz FLAC in parallel (prepare's --copy-folder-audio then finds
them done). argv: bible_root out_wavs_dir workers"""
import sys
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, "/content/ghana/scripts")
import train_tts_f5 as T
root, out, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
files = sorted(root.rglob("*.flac"))
def one(p):
    T.copy_resampled(p, out / f"{p.stem}.flac")
if __name__ == "__main__":
    with Pool(n) as pool:
        for i, _ in enumerate(pool.imap_unordered(one, files, chunksize=32)):
            if i % 2000 == 0:
                print("prepass", i, len(files), flush=True)
    print("prepass done", len(files), flush=True)
