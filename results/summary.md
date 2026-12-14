# DiCo-NLI development results

Track 1. Primary system: `encoder_consistency_decode`.
Best weighted F1 on this development run: `encoder_consistency_decode_forced`.
That label is descriptive. Hyperparameters were fixed before these scores were read.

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

## Lexical systems on the other tracks

| Track | System | Weighted F1 | SoftCons | HardCons |
| --- | --- | ---: | ---: | ---: |
| 2 | majority | 0.1287 | 0.0000 | 0.0000 |
| 2 | length_direction | 0.4326 | 1.0000 | 0.6462 |
| 2 | tfidf_concat | 0.3547 | 0.3141 | 0.1913 |
| 2 | tfidf_directional | 0.5744 | 0.7473 | 0.5668 |
| 3 | majority | 0.1287 | 0.0000 | 0.0000 |
| 3 | length_direction | 0.4182 | 1.0000 | 0.6245 |
| 3 | tfidf_concat | 0.3690 | 0.3502 | 0.2094 |
| 3 | tfidf_directional | 0.5863 | 0.7581 | 0.5704 |
| 4 | majority | 0.1287 | 0.0000 | 0.0000 |
| 4 | length_direction | 0.3759 | 1.0000 | 0.5866 |
| 4 | tfidf_concat | 0.3673 | 0.3767 | 0.2148 |
| 4 | tfidf_directional | 0.5573 | 0.8099 | 0.5854 |

## What each system changes

- `majority`: Most frequent training label. Exact ties break toward the earlier official label.
- `length_direction`: Longer text1 is FORWARD_ENTAILMENT, shorter text1 is BACKWARD_ENTAILMENT, equal character length is EQUIVALENCE. Uses no training labels.
- `tfidf_concat`: Word and character TF-IDF of the two phrases joined into one string, then logistic regression.
- `tfidf_directional`: Separate TF-IDF vectors for each phrase, plus overlap and length features, then logistic regression.
- `encoder_ce`: Fine-tuned 4-layer uncased BERT cross-encoder with cross-entropy only.
- `encoder_consistency`: Same cross-encoder recipe as encoder_ce, plus a symmetric KL penalty that ties a pair to its reversed order.
- `encoder_consistency_decode`: encoder_consistency logits after agreement decoding. The two directions are averaged in one label space, then the partner receives the reversed label.
- `encoder_consistency_decode_forced`: Same agreement decoding, with NEGATIVE_OTHER masked out so every linked pair receives a reversible label.
