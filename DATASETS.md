# Speech dataset log

Candidate Twi/Akan speech datasets for TTS and ASR training. Add new entries as rows at the bottom of the table.

For direct download links to UGSpeechData and FISD, see [dataset_download_urls.md](dataset_download_urls.md).

## Licensing note

CC BY-NC 4.0 datasets are for non-commercial use only. For a commercial product (for example InsyteAI), only the BibleTTS Asante Twi set (CC BY-SA 4.0) and KasaSpeech (Apache 2.0) can be used as is. CC BY-SA also requires derived datasets to be shared under the same license.

## Datasets

| # | Dataset | Link | Hours / size | License | Commercial use OK? | Notes | Date added |
|---|---------|------|--------------|---------|--------------------|-------|------------|
| 1 | ghanaopenai/twi-multispeaker-tts | [HF](https://huggingface.co/datasets/ghanaopenai/twi-multispeaker-tts) | 91.33 h, 10,960 single-speaker clips | CC BY-NC 4.0 | No | Built for multi-speaker TTS (VITS, Piper, F5-TTS and others) and ASR. Each clip has UTMOS and DNSMOS quality scores, so low-quality clips can be filtered. Best starting point for the F5-TTS run. | 2026-12-11 |
| 2 | hci-lab-dcug/bibletts-asante-twi-max29secs-total9hrs-sr22050 | [HF](https://huggingface.co/datasets/hci-lab-dcug/bibletts-asante-twi-max29secs-total9hrs-sr22050) | About 9 h, 22,050 Hz, clips up to 29 s | CC BY-SA 4.0 | Yes (share-alike) | Asante Twi subset of BibleTTS. Clean studio-quality read speech, but Bible domain only. | 2026-12-11 |
| 3 | Kennethdot/Ghana_English-Twi_Code-switching_Speech (KasaSpeech) | [HF](https://huggingface.co/datasets/Kennethdot/Ghana_English-Twi_Code-switching_Speech) | Over 95 h, 54,855 transcribed recordings | Apache 2.0 | Yes | English-Twi code-switching from speakers across Ghana, on everyday topics. Closest to how students actually speak. | 2026-12-11 |
| 4 | ghanaopenai/new-twi-tts-aligned-ipa | [HF](https://huggingface.co/datasets/ghanaopenai/new-twi-tts-aligned-ipa) | 172.45 h: train 145,258 clips / 155.21 h, test 16,140 clips / 17.24 h | CC BY-NC 4.0 | No | Machine-generated IPA phoneme transcript for every clip. Useful for phoneme-based training. Audio included. | 2026-12-11 |
| 5 | ghananlpcommunity/ghana-speech | [HF](https://huggingface.co/datasets/ghananlpcommunity/ghana-speech) | Asante Twi 200.02 h, Akuapem Twi 63.25 h, plus about 40 other Ghanaian languages | CC BY-NC 4.0 | No | Large multilingual set, good for pretraining. | 2026-12-11 |
| 6 | google/WaxalNLP, ASR config `aka_asr` (v1 splits) | [HF](https://huggingface.co/datasets/google/WaxalNLP) | train 10,107 clips / 55.03 h, validation 1,123 / 6.15 h, test 1,522 / 8.36 h (44.1 kHz MP3) | CC BY 4.0 | Yes (attribution) | University of Ghana part of WAXAL (= UGSpeechData Akan). Used for the MMS aka adapter fine-tune (`scripts/train_asr_mms.py`). Keep the v1 test split held out (TTS eval texts come from it); v3 moves 1,260 of its rows into train. | 2026-12-19 |
| 7 | Lagyamfi/fisd-asanti-twi-100p (mirror of Ashesi FISD, Asante Twi) | [HF](https://huggingface.co/datasets/Lagyamfi/fisd-asanti-twi-100p) | train 28,064 / test 3,187 clips (FISD lists about 30 h of Asante Twi) | CC BY 4.0 (FISD, per its GitHub repo) | Yes (attribution) | Gated: manual approval on HF. Financial-domain conversational speech. The original FISD S3 links return 404 as of 19 Dec 2026. Optional source `fisd_asante` in `scripts/train_asr_mms.py`. | 2026-12-19 |
