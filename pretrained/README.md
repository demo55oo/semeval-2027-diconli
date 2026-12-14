# BERT-mini checkpoint

These files are a local copy of the public checkpoint `google/bert_uncased_L-4_H-256_A-4`.

They are the pretrained weights released with Turc, Chang, Lee, and Toutanova (2019), *Well-Read Students Learn Better: On the Importance of Pre-training Compact Models*. The original checkpoint is Apache-2.0. This project does not change the checkpoint files. Fine-tuned weights are not stored here; training writes them under `results/checkpoints/`, which is gitignored.

`config.json`, `pytorch_model.bin`, and `vocab.txt` are enough for `BertTokenizer` and `BertForSequenceClassification` in Transformers 4.46. The classification head is created at training time and is not part of this checkpoint.
