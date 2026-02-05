# Improvement Ideas for Cloze Reading Comprehension Project

## Critical: Modernization

### 1. Upgrade from TensorFlow R0.12 to TF2 (or PyTorch)
The codebase depends on APIs removed years ago (`tf.concat(0, ...)`, `tf.batch_matmul`, `tf.nn.seq2seq.sequence_loss_by_example`, `tf.contrib`, etc.). The code won't run on any modern TF installation. Migrating to TF2/Keras or PyTorch would unlock GPU improvements, better debugging (eager execution), and access to pretrained models.

### 2. Add a `requirements.txt`
There is no dependency manifest. Anyone cloning this repo has no idea what to install.

---

## High Impact: Model & Data Quality

### 3. Use pretrained word embeddings or language models
Both models train embeddings from scratch on a tiny corpus. Using pretrained embeddings (GloVe, word2vec) or fine-tuning a pretrained language model (BERT) would dramatically improve performance, especially given the small dataset (127 clozes + synthetic).

### 4. Improve synthetic cloze generation
The distractor generation in `makeCloze.py` has a fallback that pads with the *correct answer* when it can't find enough synonyms/antonyms (line 136). This means some questions have the correct answer appearing multiple times in the choices, making them trivially solvable and adding noise to training.

### 5. Add a proper validation split
Currently there's only train/test (113/14). Without validation data, there's no way to tune hyperparameters without leaking information from the test set.

### 6. Expand the vocabulary beyond test-specific word lists
`vocab_builder.py` only sources vocabulary from 4 specific test files (`NewConcepts`, `T1`, `T2`, `CST4`). Building vocabulary from the full book corpus would give much better coverage and reduce UNK tokens.

---

## Medium Impact: Code Quality

### 7. Separate concerns (model, data, training, evaluation)
Both `LSTM_bigram.py` (416 lines) and `aoa/model.py` (246 lines) mix model definition, data loading, training loops, and evaluation in single files. Splitting into `model.py`, `data.py`, `train.py`, `evaluate.py` would improve maintainability.

### 8. Remove magic numbers and document unexplained code
- `LSTM_bigram.py:108` has an unexplained transformation with weights shaped `[bsz * 5, bsz]` (batch size used in weight dimensions, undocumented).
- TODOs saying "ask TA" at lines 113 and 125 that were never resolved.
- Hardcoded vocab ID `14060` filter at line 284 is unexplained.

### 9. Add error handling and input validation
No try/except anywhere. A missing file crashes with an opaque traceback. Data shapes are never validated after loading.

### 10. Replace global state with proper configuration
All data is loaded at module level (`LSTM_bigram.py:309-316`). Hyperparameters are scattered across `tf.app.flags` definitions. A centralized config (YAML or dataclass) would make experiments reproducible.

---

## Medium Impact: Training & Experimentation

### 11. Add proper experiment tracking
There's commented-out TensorBoard code but no structured logging. Adding Weights & Biases, MLflow, or structured JSON logging would make it possible to compare runs.

### 12. Implement learning rate scheduling
Both models use fixed learning rates (1e-4 for LSTM, 5e-4 for AoA). Adding warmup + decay or cosine annealing could improve convergence.

### 13. Add data augmentation
Beyond synonym/antonym swapping, consider: paraphrase-based augmentation, back-translation, context window variation, or using a language model to generate harder distractors.

### 14. Cross-validation
With only 127 clozes, a single train/test split is noisy. K-fold cross-validation would give more reliable performance estimates.

---

## Lower Priority but Valuable

### 15. Add unit tests for preprocessing
The text preprocessing pipeline applies 10 sequential regex patterns that are order-dependent and fragile. Tests would catch regressions.

### 16. Standardize data formats
The project mixes pickle files and TFRecords inconsistently. Standardizing on one format (or HuggingFace Datasets) would simplify the pipeline.

### 17. Update the README
The current README is 5 lines. It should document: what the project does, setup, preprocessing, training/evaluation, and expected results.

### 18. Use a proper project structure
```
cloze/
├── src/
│   ├── models/
│   ├── data/
│   ├── training/
│   └── evaluation/
├── tests/
├── configs/
├── scripts/
├── requirements.txt
└── README.md
```

---

## Highest ROI (if picking just 3)

1. **Migrate to modern framework** - nothing else matters if the code can't run
2. **Use pretrained embeddings/models** - biggest accuracy win for least effort
3. **Fix distractor generation** - currently injecting noise into training data
