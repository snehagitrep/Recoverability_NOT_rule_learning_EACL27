# Data

No speech audio, speaker identifiers or participant metadata are distributed with this repository.
Scripts read inputs from the paths in `configs/config.yaml`; the default layout is below.

## Human Assamese corpus (available on request)

The human recordings, their vowel annotations and the speaker map are available from the authors on
request for research use. Place them as follows:

```
data/human/
  audio/                      # 16 kHz mono WAVs, one word token per file, e.g. alax_1.wav
  vowel_boundaries.json       # per token: lexeme, word_type, vowels[{label, atr, start, end, position}], ...
  master_ground_truth.json    # per lexeme: ipa_transcription, vowels, atr_labels, ...
  annotations_master.csv      # per token: token, lexeme, speaker_id, word_type, trigger_position, ...
```

The corpus has 2,422 annotated word tokens (53 lexemes, 7,155 vowels). One token (`bogori_.wav`) has no
audio file, leaving 2,421 words and 7,152 vowels for every analysis.

## Synthetic nonwords

`stimuli/nonwords.csv` (in the repository) defines the 192 nonwords, their design labels and the exact
text given to each synthesiser. `scripts/00_generate_tts.py` writes audio and one generation manifest per
system to `data/tts/audio/`. The feature extraction additionally needs forced alignments and, for
MMS-TTS, target-only clips cut from the carrier-phrase utterances:

```
data/tts/
  audio/
    generation_manifest_indic_parler.csv
    generation_manifest_mms.csv
    {assamese,bengali,english}/indic_parler/male_{Amit,Arjun,Thoma}/item###_<roman>_seed###.wav
    with_carrier/{assamese,bengali,english}/mms/male_default/item###_<roman>_seed###.wav
    target_only_mms/{assamese,bengali,english}/mms/male_default/item###_<roman>_seed###.wav
  textgrids/
    indic_parler/{assamese,bengali}/item###_<roman>_seed###.TextGrid   # tier "vowels_ipa"
    indic_parler/english/item###_<roman>_seed###.TextGrid              # tier "phones" (ARPAbet)
    mms_target_only/{assamese,bengali,english}/item###_<roman>_seed###.TextGrid   # tier "vowels_ipa"
```

Alignments were produced with the Montreal Forced Aligner; a `vowels_ipa` tier marks vowel intervals with
a non-empty label. Target-only MMS clips are exact sample slices of the carrier utterances, with the
alignment shifted to the clip. The alignment and clipping steps are not part of this repository; the
synthetic audio and alignments used in the paper are available from the authors.

## Derived files

All derived files are written to `work/` (manifests, cached features, out-of-fold predictions) and are
not distributed, because the human ones contain token and speaker identifiers. Aggregate results behind
every table and figure are in `results/`.
