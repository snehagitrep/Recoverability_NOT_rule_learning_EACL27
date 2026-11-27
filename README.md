# Recoverability Is Not Rule Learning

Code and aggregate results for the EACL 2027 paper *Recoverability Is Not Rule Learning*.

The paper asks whether frozen self-supervised speech models (S3Ms: XLS-R-300m, MMS-300m, wav2vec2-large,
HuBERT-large) encode Assamese ATR vowel harmony as a rule or only make vowel ATR recoverable from the signal.
Experiment 1 probes every layer for vowel ATR and word harmony against acoustic baselines. Experiment 2 masks
the target vowel before or after encoding and asks how much of its ATR value the context still carries, by
direction and distance, against a target-free symbolic control. Experiment 3 probes synthetic nonwords from
two TTS systems in three languages, transfers the human-trained probe to them, and tests matched /ɑ/
blocker pairs.

## Repository layout

```
configs/config.yaml          paths, model IDs, layers, seeds, CV and bootstrap settings
configs/paper_values.yaml    values reported in the paper, checked by step 06
src/recoverability/          shared code: pooling, CV and probes, bootstrap, metrics, masking, I/O
scripts/00_generate_tts.py   nonword synthesis (Indic Parler-TTS, MMS-TTS; 5 seeded realisations each)
scripts/01_extract_features.py  frozen S3M hidden states (all layers), mean-pooled over vowels and words
scripts/02_baselines.py      majority, stratified random, F1-only, 39-D MFCC (+ speaker normalisation), composition
scripts/03_exp1_probing.py   layerwise vowel-ATR and word-harmony probes, peak layers, permutation control
scripts/04_exp2_masking.py   pre-/post-encoding masking, directionality, distance, symbolic control
scripts/05_exp3_synthetic.py within-TTS probes, human-to-TTS transfer (S3M and MFCC), /ɑ/ blocker pairs
scripts/06_make_tables_figures.py  all tables and figures from results/*.csv
stimuli/nonwords.csv         192 nonwords: design labels and the exact synthesiser input texts
results/                     CSVs behind every table and figure; results/tables, results/figures
data/README.md               expected data layout and data access
run_all.sh                   runs steps 00-06 in order
```

## Installation

Python 3.13.5 was used for every analysis.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Step 00 additionally needs Parler-TTS (`pip install git+https://github.com/huggingface/parler-tts.git`).
S3M and TTS checkpoints are downloaded from the Hugging Face Hub on first use; set
`ssl_extraction.local_files_only: true` in the config to require a local cache.

## Data access

Human speech is not distributed. The Assamese recordings, vowel annotations and speaker map are available
from the authors on request; `data/README.md` gives the layout the scripts expect. The synthetic audio and
its alignments are also available on request, or the audio can be regenerated with step 00.

## Running

Run every step from the repository root:

```bash
./run_all.sh
```

or one step at a time (each step writes to `work/` and `results/`):

| Step | Command | Needs | Writes |
|---|---|---|---|
| 00 | `python scripts/00_generate_tts.py --config configs/config.yaml` | stimuli, GPU recommended | `data/tts/audio/` |
| 01 | `python scripts/01_extract_features.py --config configs/config.yaml` | human audio + annotations, TTS audio + alignments | `work/features/{human,tts}/`, `work/manifests/` |
| 02 | `python scripts/02_baselines.py --config configs/config.yaml` | 01 | `results/baselines_*.csv` |
| 03 | `python scripts/03_exp1_probing.py --config configs/config.yaml` | 01 | `results/exp1_*.csv` |
| 04 | `python scripts/04_exp2_masking.py --config configs/config.yaml` | 01 | `results/exp2_*.csv` |
| 05 | `python scripts/05_exp3_synthetic.py --config configs/config.yaml` | 01, 02 | `results/exp3_*.csv` |
| 06 | `python scripts/06_make_tables_figures.py --config configs/config.yaml` | results/*.csv | `results/tables/`, `results/figures/` |

Step 01 accepts `--steps human manifests tts` and `--models`; finished feature sets are reused unless
`--force` is given. Step 04 encodes each masked word once per target and caches the pooled contexts in
`work/features/masked/`; `--skip-extraction` reuses an existing cache. Step 06 also writes
`results/tables/paper_value_check.csv`, comparing regenerated values with `configs/paper_values.yaml`.

Analysis settings: 5-fold GroupKFold by lexeme (one fold map shared by every human analysis), standardised
L2 logistic regression (C = 1, lbfgs, 1,000 iterations), seed 42; 10,000-replicate percentile bootstrap
CIs resampling lexemes (human) or design families (synthetic), seed 2025; masking noise seed 314159.
Stored layer 0 is the post-feature-projection output and layers 1-24 are Transformer blocks. Reported
layers: vowel ATR XLS-R 22, MMS 22, wav2vec2 7, HuBERT 2; word harmony 18, 6, 7, 14.

## Runtime and hardware

Measured on a 40-core Intel Xeon E5-2630 v4 with 377 GB RAM, CPU only:

| Step | Time |
|---|---|
| 00 synthesis | not timed here; GPU recommended (5,760 files) |
| 01 human features | about 15-25 min per model on CPU, about 3 min on a GPU |
| 01 TTS features | a few minutes per model and condition on a GPU |
| 02 baselines (incl. MFCC and F1 extraction) | under 1 min |
| 03 Experiment 1 (200 layer probes + permutations) | about 1 min with 20 workers |
| 04 masked extraction | about 7 min per model on CPU (batch 64) |
| 04 analyses | about 3 min |
| 05 Experiment 3 (incl. TTS MFCC extraction) | about 2 min |
| 06 tables and figures | under 1 min |

The masked representations in the paper were extracted on CPU with batch size 64 (the config default).
Padding makes batched encodings depend slightly on batch composition, so other batch sizes or devices give
numerically close but not bit-identical caches. Feature caches need about 35 GB of disk.

## Paper tables and figures

| Paper element | Script | Results file(s) | Generated table / figure |
|---|---|---|---|
| Layerwise vowel-ATR and word-harmony probes (Figure 1) | 03, 06 | `exp1_layerwise_vowel_atr.csv`, `exp1_layerwise_word_harmony.csv`, `baselines_vowel_atr.csv` | `figures/fig1_layerwise_trajectory.pdf` |
| Peak layers, vowel-ATR probes and baselines, word composition, direct word probe | 02, 03, 06 | `exp1_peak_layers.csv`, `baselines_vowel_atr.csv`, `baselines_word_composition.csv` | `tables/table_exp1_probes_and_baselines.csv` |
| Direct word probe versus composed vowel predictions | 02 | `baselines_direct_word_vs_composition.csv` | |
| Label-permutation control | 03, 06 | `exp1_permutation_control.csv` | `tables/table_exp1_permutation_control.csv` |
| Pre- versus post-encoding masking, symbolic control | 04, 06 | `exp2_preencoding.csv`, `exp2_postencoding.csv`, `exp2_pre_vs_post.csv`, `exp2_symbolic.csv`, `exp2_symbolic_vs_masked.csv` | `tables/table_exp2_masking.csv`, `tables/table_exp2_symbolic_control.csv` |
| Directionality (Figure 2) | 04, 06 | `exp2_directionality.csv` | `figures/fig2_exp2_directionality.pdf`, `tables/table_exp2_directionality.csv` |
| Distance bins with balanced accuracy | 04, 06 | `exp2_distance.csv` | `tables/table_exp2_distance.csv` |
| Within-TTS and human-to-TTS transfer, MFCC transfer control (Figure 3) | 05, 06 | `exp3_within_tts.csv`, `exp3_transfer_s3m.csv`, `exp3_transfer_mfcc.csv` | `figures/fig3_exp3_paired_dot.pdf`, `tables/table_exp3_within_and_transfer.csv` |
| Matched /ɑ/ blocker pairs | 05, 06 | `exp3_blocker.csv`, `exp3_blocker_pairs.csv` | `tables/table_exp3_blocker.csv` |
| Synthetic token coverage | 05, 06 | `exp3_tts_realization_counts.csv` | `tables/table_exp3_tts_coverage.csv` |

All paths are relative to `results/`. Every table is written as `.csv` and `.tex`.
