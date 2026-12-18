import random, pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
hf = HfFileSystem()
t = pq.read_table(hf.open("datasets/ghanaopenai/loud-lounge-twi-tts/data/train-00003-of-00028.parquet"), columns=["text", "has_digits"]).to_pylist()
no = [r["text"] for r in t if not r["has_digits"] and not set(r["text"] or "") & set("ɛɔƐƆεͻ")]
random.seed(0)
for s in random.sample(no, 12): print("-", s[:140])
