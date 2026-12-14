# Track 1 development error analysis

Predictions: `C:/Users/Adham/Pictures/college/results/track1/encoder_consistency_decode/seed42/dev_predictions.csv`

## Pair outcomes

Reversible development pairs: 277

| Outcome | Pairs |
| --- | ---: |
| hard_correct | 186 |
| consistent_wrong | 42 |
| swapped_direction | 7 |
| same_direction_both_ways | 0 |
| false_other | 42 |
| other_inconsistent | 0 |

## Per-label F1

| Label | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| EQUIVALENCE | 0.6081 | 0.5172 | 0.5590 | 174 |
| FORWARD_ENTAILMENT | 0.7421 | 0.7421 | 0.7421 | 190 |
| BACKWARD_ENTAILMENT | 0.7194 | 0.7421 | 0.7306 | 190 |
| NEGATIVE_OTHER | 0.3333 | 0.3962 | 0.3621 | 106 |

## Confusion matrix

Rows are gold labels and columns are predictions.

| gold \\ pred | EQUIVALENCE | FORWARD_ENTAILMENT | BACKWARD_ENTAILMENT | NEGATIVE_OTHER |
| --- | ---: | ---: | ---: | ---: |
| EQUIVALENCE | 90 | 22 | 22 | 40 |
| FORWARD_ENTAILMENT | 20 | 141 | 7 | 22 |
| BACKWARD_ENTAILMENT | 20 | 7 | 141 | 22 |
| NEGATIVE_OTHER | 18 | 20 | 26 | 42 |

## Length cue on the development split

| Label | n | Mean len(text1)-len(text2) | Fraction text1 longer |
| --- | ---: | ---: | ---: |
| EQUIVALENCE | 174 | 0.00 | 0.460 |
| FORWARD_ENTAILMENT | 190 | 6.32 | 0.884 |
| BACKWARD_ENTAILMENT | 190 | -6.32 | 0.084 |
| NEGATIVE_OTHER | 106 | -0.64 | 0.406 |

## Examples

### consistent_wrong

- `US` → `the U.S.`: gold EQUIVALENCE, predicted BACKWARD_ENTAILMENT; reverse gold EQUIVALENCE, predicted FORWARD_ENTAILMENT.
- `Pile` → `a heap`: gold EQUIVALENCE, predicted BACKWARD_ENTAILMENT; reverse gold EQUIVALENCE, predicted FORWARD_ENTAILMENT.
- `fall sick` → `ill`: gold EQUIVALENCE, predicted FORWARD_ENTAILMENT; reverse gold EQUIVALENCE, predicted BACKWARD_ENTAILMENT.

### swapped_direction

- `Two girls` → `Girls`: gold BACKWARD_ENTAILMENT, predicted FORWARD_ENTAILMENT; reverse gold FORWARD_ENTAILMENT, predicted BACKWARD_ENTAILMENT.
- `Saudi Women` → `Saudis`: gold BACKWARD_ENTAILMENT, predicted FORWARD_ENTAILMENT; reverse gold FORWARD_ENTAILMENT, predicted BACKWARD_ENTAILMENT.
- `Two cows` → `Three cows`: gold BACKWARD_ENTAILMENT, predicted FORWARD_ENTAILMENT; reverse gold FORWARD_ENTAILMENT, predicted BACKWARD_ENTAILMENT.

### false_other

- `clash` → `Brief clashes`: gold BACKWARD_ENTAILMENT, predicted NEGATIVE_OTHER; reverse gold FORWARD_ENTAILMENT, predicted NEGATIVE_OTHER.
- `on Thursday` → `Thursday`: gold FORWARD_ENTAILMENT, predicted NEGATIVE_OTHER; reverse gold BACKWARD_ENTAILMENT, predicted NEGATIVE_OTHER.
- `upside-down` → `inverted`: gold EQUIVALENCE, predicted NEGATIVE_OTHER; reverse gold EQUIVALENCE, predicted NEGATIVE_OTHER.

Hard-correct pairs are counted above and omitted from the example list so the discussion stays on failures.
