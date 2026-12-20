"""CPU smoke-test helper: a randomly initialised, tiny NLLB-architecture model (M2M100) with
the real NLLB-200 tokenizer, so synth_pairs.py's NLLB code path (src_lang, forced target BOS,
aka_Latn/eng_Latn codes) runs in ~50 MB of RAM. Its translations are noise; never use it for data.

    python scripts/synth_make_tiny_nllb.py --out smoke/models/tiny-nllb
"""
import argparse

from transformers import AutoTokenizer, M2M100Config, M2M100ForConditionalGeneration

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
p.add_argument("--tokenizer", default="facebook/nllb-200-distilled-600M")
a = p.parse_args()
tok = AutoTokenizer.from_pretrained(a.tokenizer)
cfg = M2M100Config(vocab_size=len(tok), d_model=32, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
                   decoder_attention_heads=2, encoder_ffn_dim=64, decoder_ffn_dim=64, max_position_embeddings=1024,
                   pad_token_id=tok.pad_token_id, bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                   decoder_start_token_id=tok.eos_token_id)
M2M100ForConditionalGeneration(cfg).save_pretrained(a.out)
tok.save_pretrained(a.out)
print("saved", a.out)
