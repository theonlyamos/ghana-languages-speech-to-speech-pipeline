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
