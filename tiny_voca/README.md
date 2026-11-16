# tiny_voca (Twi)

A copy of [n4ze3m/tiny-voca](https://github.com/n4ze3m/tiny-voca) (Apache-2.0, see `LICENSE`),
commit `62e2adef158bc997042cc6234f541f1e0e4cd55d`, adapted for Twi. Run it through
`scripts/train_tts_tiny.py` or the `train_tts_tiny.ipynb` notebook.

Changes from the original:

- `text.py`: a Twi front end. One token per letter of the Twi alphabet (no phonemizer), foreign
  letters spelled with Twi letters, digits written out as Twi number words, tone marks dropped.
- `align.py`: forced alignment with `facebook/mms-1b-all` and its Akan adapter (character CTC)
  instead of an English phoneme recognizer.
- `config.py`, `model.py`, `train.py`, `infer.py`: a `head` option. `"vocos"` predicts 100-band
  mels for the pretrained `charactr/vocos-mel-24khz` vocoder (mel loss only, no GAN);
  `"source_filter"` is the original synthesizer.
- `prepare.py`: feature extraction runs in parallel processes and stores the waveform as 16-bit PCM.
- `train.py`: a short progress line every `--print-every` steps instead of the full metrics record.
- `annotate.py`: `--onset-offset` option. `export.py`: source_filter head only.
- Dropped: `evaluate.py` (Whisper, English), `inspect.py`. Evaluation is in `scripts/train_tts_tiny.py evaluate`.
