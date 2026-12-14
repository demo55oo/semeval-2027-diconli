# SemEval-2027 Task 2: DiCo-NLI, Track 1 (English)

Directional consistency for fine-grained phrase-level natural language inference.

This repository is a course system for [SemEval-2027 Task 2](https://inigolopezgazpio.net/SemEval-2027-Task-2-DiCo-NLI/). The chosen subtask is **Track 1, English**. The model reads an ordered pair of phrases and predicts one of `EQUIVALENCE`, `FORWARD_ENTAILMENT`, `BACKWARD_ENTAILMENT`, or `NEGATIVE_OTHER`. Official scores are weighted F1, SoftCons, and HardCons, computed by the organizers' scorer.

The precommitted system is `encoder_consistency_decode`: a 4-layer BERT cross-encoder trained with a symmetric KL penalty on reversed phrase order, then decoded by averaging each pair with its reverse. Baselines and ablations are in the same run so each score difference has one cause. Development numbers are in `results/summary.md`. They are produced by the commands below. They are not typed in by hand.

The completed development run is summarized below. `python reproduce.py verify` recomputes every score from the saved prediction files. The official test window opens on 10 January 2027, so there is no test number and no leaderboard submission in this repository.

### Track 1 development

Means for the encoder rows are over seeds 42, 43, and 44. The interval is the standard deviation.

| System | Weighted F1 | SoftCons | HardCons | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| majority | 0.1287 | 0.0000 | 0.0000 | 0.2879 |
| length_direction | 0.4206 | 1.0000 | 0.6318 | 0.5303 |
| tfidf_concat | 0.3868 | 0.3357 | 0.2094 | 0.3833 |
| tfidf_directional | 0.6134 | 0.7653 | 0.5993 | 0.6121 |
| encoder_ce | 0.6419 ± 0.0149 | 0.7413 ± 0.0110 | 0.6318 ± 0.0217 | 0.6434 ± 0.0174 |
| encoder_consistency | 0.6488 ± 0.0141 | 0.7593 ± 0.0163 | 0.6402 ± 0.0150 | 0.6470 ± 0.0145 |
| encoder_consistency_decode | 0.6533 ± 0.0217 | 0.8556 ± 0.0157 | 0.6919 ± 0.0199 | 0.6505 ± 0.0221 |
| encoder_consistency_decode_forced | 0.7103 ± 0.0228 | 1.0000 | 0.7714 ± 0.0199 | 0.7172 ± 0.0212 |

`encoder_consistency_decode_forced` has the highest development weighted F1. That name is stored in `results/summary.json` as `best_on_dev_weighted_f1`. The primary system stays `encoder_consistency_decode`. A test submission after the window opens should use the system named in that field and should say so.

On this CPU, the three trainings that remained after seeds 42 and 43 of `encoder_ce` were already saved finished in about 14 minutes. A cold `python reproduce.py run` is still on the order of 60 to 90 minutes. The consistency step encodes the swapped pair in the same forward as the original pair.

## What is not in this repository

- Test labels. The loader refuses a split named `test`.
- The original PhrasIS release. The task rules forbid training on it.
- A leaderboard submission. The official evaluation window opens on 10 January 2027. Until then there is no hidden test file to score. `python reproduce.py run` writes development predictions in the official `instance_id,label` format. The same command scores a future unlabeled test file once that file is placed next to the other splits and the split guard is updated for an unlabeled file only. Do not point training at any file that contains test labels.

## Layout

| Path | Role |
| --- | --- |
| `src/diconli/` | Data loading, baselines, encoder, agreement decoding, scoring, error analysis |
| `third_party/SemEval-2027-Task-2-DiCo-NLI/` | Organizers' train/dev CSV files and official scorer, pinned commit `2c3e909bfa263a583976d30e2f3fcfc43fedff20` |
| `pretrained/bert_uncased_L-4_H-256_A-4/` | Public BERT-mini checkpoint used by the encoder (Turc et al., 2019; Apache-2.0) |
| `results/` | Prediction CSV files, official `scores.json` files, `summary.md`, error analysis |
| `paper/` | System-description paper |
| `slides/` | Short presentation |
| `tests/test_core.py` | Split integrity, label reversal, decoding, and a live scorer check |

The files under `third_party/SemEval-2027-Task-2-DiCo-NLI/` are the organizers' GPL-3.0 code and data. Do not edit them. This repository is GPL-3.0 because it redistributes that scorer. See `third_party/PROVENANCE.md`.

## Reproduce the reported scores without retraining

This checks that every saved prediction file still receives the scores stored next to it. It does not need a GPU and it does not download a model. On a machine with the packages in `requirements.txt` already installed, it finishes in about a minute.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py verify
```

`verify` checks the pinned data files, runs `tests/test_core.py`, and rescores every `*_predictions.csv` under `results/` with `python -m evaluation_functions`. A mismatch exits with status 1.

`requirements.txt` installs the CPU wheel of PyTorch from the official CPU index. The rescore itself only needs Python 3.10 or newer, pandas, and the standard library. The encoder training needs the full file, including PyTorch and Transformers.

## Retrain

```bash
python reproduce.py run
```

What this does, in order:

1. Loads the official train and development CSV files. Train and development source-pair ids must be disjoint, or the run stops.
2. Fits four lexical systems on Tracks 1–4: majority class, a character-length direction rule, concatenated TF-IDF logistic regression, and directional TF-IDF logistic regression.
3. Fine-tunes the English cross-encoder on Track 1 only, for seeds 42, 43, and 44. One run uses cross-entropy. One run adds the consistency penalty. Both use the full official training split. Development labels are not read until scoring.
4. Writes argmax predictions, agreement-decoded predictions, and forced-reversible predictions from the consistency model's logits.
5. Scores every prediction file with the organizers' scorer.
6. Writes `results/summary.md`, `results/summary.json`, and `results/track1/error_analysis.md`.

Fixed recipe, also recorded in `results/summary.json` after a run:

| Setting | Value |
| --- | --- |
| Encoder | `google/bert_uncased_L-4_H-256_A-4` (local copy under `pretrained/`) |
| Epochs | 8 |
| Batch size | 32 |
| Max length | 64 |
| Learning rate | 5e-5, linear warmup for 10% of steps, then linear decay |
| Weight decay | 0.01, not applied to biases or layer-norm scales |
| Loss | balanced-class cross-entropy, plus `0.5 * symmetric KL` when consistency is on |
| Gradient clip | 1.0 |
| Seeds | 42, 43, 44 |
| TF-IDF seed | 42 |
| Device | CPU |

On the machine used for the submitted run (AMD Ryzen 5 PRO 4650G, 6 cores, no CUDA GPU), one cross-entropy epoch takes about 40 seconds and the consistency run takes about twice that, because each step also encodes the swapped pair. A full `python reproduce.py run` is on the order of one hour. Checkpoints are written under `results/checkpoints/` and are gitignored. If a run stops, start the same command again: a seed that already has `metrics.json` and, for the consistency model, `dev_logits.npy`, is not retrained. Pass `--force` to retrain anyway.

Useful smaller commands:

```bash
python reproduce.py download          # confirm the pinned official files
python reproduce.py run --skip-neural # lexical systems only
python reproduce.py run --smoke       # 40 source pairs, 1 epoch, not a reported result
python reproduce.py rescore           # official scorer only
python reproduce.py demo              # print a few development predictions
```

`--smoke` writes to `results/smoke/`, which is gitignored, so it cannot overwrite the reported tables.

## Systems

The controlled change is the only thing that differs from the previous row, except the two TF-IDF models, which differ from each other, and the length rule, which is not a trained model.

| System | Controlled change |
| --- | --- |
| `majority` | Most frequent training label. Forward and backward entailment are tied in the Track 1 training counts (881 each); the tie breaks toward the earlier official label, `FORWARD_ENTAILMENT`. |
| `length_direction` | Longer `text1` predicts `FORWARD_ENTAILMENT`, shorter `text1` predicts `BACKWARD_ENTAILMENT`, equal character length predicts `EQUIVALENCE`. No training labels. |
| `tfidf_concat` | Word unigrams and bigrams plus character n-grams of the two phrases joined into one string, logistic regression, `class_weight='balanced'`. |
| `tfidf_directional` | The phrases are not joined. Each phrase has its own TF-IDF vector, with token overlap and length features added. Same classifier. |
| `encoder_ce` | Fine-tuned 4-layer uncased BERT cross-encoder. Token-type ids keep the phrases distinct. Cross-entropy only. |
| `encoder_consistency` | Same encoder, data, and optimization as `encoder_ce`, plus a symmetric KL term that pulls `P(label \| text1, text2)` toward the label-reversed distribution of `P(label \| text2, text1)`. |
| `encoder_consistency_decode` | Same logits as `encoder_consistency`. For each linked pair the two distributions are averaged in one label space, and the partner is assigned the reversed label. This is the primary system. |
| `encoder_consistency_decode_forced` | Same averaging, with `NEGATIVE_OTHER` masked, so every linked pair gets a reversible label. Reported as a stress test, not selected as the primary system. |

Agreement decoding uses the phrase strings and the `pair_id` field. Both are model inputs on the unlabeled trial files. It does not read gold labels or `reverse_pair_id`.

`best_on_dev_weighted_f1` in `results/summary.json` names the highest development weighted F1 after the run. Hyperparameters were not changed because of it. The primary system stays `encoder_consistency_decode`.

## Individual contribution statement

The course brief says this table is used in the individual discussion. Every member's row has to be modeling or experiment work. Replace each placeholder with the legal name of a team member before submission. Do not leave a row that only says visualization, evaluation, or writing.

| Member | Experiments and model work owned |
| --- | --- |
| _Name required_ | Official data loader, split-leakage checks, and scorer wiring |
| _Name required_ | Majority, length, and TF-IDF baselines, including the directional feature change |
| _Name required_ | Cross-encoder fine-tuning and the symmetric KL consistency penalty |
| _Name required_ | Agreement decoding, the forced-reversible ablation, and the error analysis |

## Declaration of AI-tool use

An AI coding assistant (Cursor, Grok) was used to implement this repository, run the experiments, and draft the system-description paper and the slides. Every score in `results/` comes from executing this code and from the organizers' scorer. No score was entered by hand. The team is responsible for the submission and has to be able to explain the loader, the loss, the decoding rule, and the tables.

## External material

- Task site and data: Lopez-Gazpio, Apaolaza, Soroa, and Agerri, SemEval-2027 Task 2, https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI, commit `2c3e909bfa263a583976d30e2f3fcfc43fedff20`. GPL-3.0.
- Pilot metrics: Apaolaza Larraya, Altuna, Soroa, and Lopez-Gazpio (2026), *Assessing Logical Coherence of LLMs via Fine-Grained NLI*, LREC, https://aclanthology.org/2026.lrec-1.423/.
- Reversal Curse: Berglund et al. (2024), ICLR.
- Encoder: `google/bert_uncased_L-4_H-256_A-4`, from Turc, Chang, Lee, and Toutanova (2019), *Well-Read Students Learn Better*.
- PhrasIS is the source of the phrases. It was not used for training. DOI: https://doi.org/10.1093/jigpal/jzae037.

## Registration

Performance marks in the course require a CodaBench registration. The development competition is https://www.codabench.org/competitions/18038/. This repository does not contain a registration screenshot. Register the team with a name that includes the course code, and keep the confirmation.

## Tests

```bash
python -m unittest discover -s tests -v
```
