# Performance baseline

Run `python benchmark.py` from a clean checkout. Stdlib + numpy only.
`--repeat N` sets timed repeats (default 3), `--only <stage>` runs a subset,
`--json out.json` records machine-readable results.

## Why the graph itself is not benchmarked

Neither entry point runs on any installable TensorFlow. The README pins TF
r0.12, and both models use APIs deleted in TF 1.0: `tf.scalar_summary`,
`tf.histogram_summary`, `tf.merge_all_summaries`, `tf.nn.rnn_cell`,
`tf.nn.seq2seq`, `tf.initialize_all_variables`, `tf.train.SummaryWriter`,
`tf.concat(axis, values)` in the old argument order, and `tf.pack` /
`tf.unpack` / `tf.batch_matmul`. So `benchmark.py` measures the host-side work
that surrounds every `sess.run` — loading, preprocessing, vocabulary mapping,
per-step batch assembly, TFRecord decoding — and reports the tensor shapes
that determine the graph-side cost. Graph-side numbers below are derived from
those measured shapes, and are labelled as derived.

Two things also block a run even with a working TF 0.12 (both verified against
the committed data, not just read off the source):

- `LSTM_bigram.py`: `NUM_TRAINING_CLOZES` is 128 but `read_training_cloze`
  routes every `i <= 127` to `clozes_data[i]`, and `clozes` holds 113 entries.
  Training raises `IndexError` at `i = 113`, and the `more_generated_clozes`
  branch is unreachable.
- `aoa/model.py`: `read_records` opens `validation.tfrecords` and
  `test.tfrecords`. The repo ships `clozes.tfrecords`, `test_clozes.tfrecords`
  and `books.tfrecords` only, so the queue runners fail.

## Baseline numbers

Python 3.11.15, numpy 2.4.6, Linux x86_64, 4 CPUs, `--repeat 5`, best of 5.

| stage | best (s) | rate | what it covers |
|---|---|---|---|
| `pickle_load` | 0.1036 | 51.0 MB/s | the four pickles `LSTM_bigram.py` loads at import (5.3 MB) |
| `text_regex_clozes` | 0.0211 | 8.9 MB/s | `proces_text` over 128 raw passages (0.19 MB) |
| `text_regex_books` | 0.6857 | 9.0 MB/s | `proces_text` over the 19-book corpus (6.2 MB) |
| `vocab_map` | 0.0898 | 15.2 Mtok/s | `vocab.get(word, UNK)` over 1,363,168 tokens |
| `lstm_batch_assembly` | 0.4036 | 4.73 ksteps/s | `LSTM_bigram`'s `np.append` loop, 1,911 steps = 1 epoch over `clozes` |
| `lstm_relabel` | 0.0062 | 5.9 Mtok/s | `read_training_cloze`'s per-token BLANK→key loop (36,732 tokens) |
| `tfrecord_query_scan` | 0.0076 | 297 kblanks/s | the two `next(...)` scans per blank in `convert_to_tfrecord` |
| `tfrecord_decode` | 0.0970 | 23.3 krec/s | read + parse `clozes.tfrecords` (2,260 records, 1.9 MB) |

Shapes:

| file | records | document med/max | query med/max | empty queries |
|---|---|---|---|---|
| `clozes.tfrecords` | 2,260 | 344 / 482 | 29 / 95 | 113 |
| `test_clozes.tfrecords` | 280 | 375 / 429 | 29 / 73 | 14 |
| `books.tfrecords` | 53,019 | 400 / 400 | 40 / 91 | 15 |

| pickle | articles | tokens min/med/max |
|---|---|---|
| `clozes` | 113 | 227 / 344 / 482 |
| `test_clozes` | 14 | 241 / 375 / 429 |
| `more_generated_clozes` | 15 | 24,126 / 65,416 / 141,954 |

## Where the time goes

**AoA (`aoa/model.py`) is dominated by the document encoder, and it runs 20×
more of it than the data requires.** `clozes.tfrecords` holds 2,260 records =
113 articles × 20 blanks, and each record carries the *whole* article in
`document` (measured median 344 tokens, equal to the article median). Every
epoch therefore encodes each article 20 times through a bidirectional GRU.
Derived from those shapes: per direction the GRU is
`3 × (384×256 + 256×256) ≈ 4.9e5` MAC/timestep, so a batch of 20 at ~470
padded timesteps is ~18.5 GFLOP forward, ~55 GFLOP with the backward pass, and
113 steps per epoch ≈ 6.2 TFLOP. Everything else in the graph — the
`batch_matmul` attention (~0.26 GMAC), the 20 `unsorted_segment_sum` calls
into a 14,061-wide vocabulary — is under 5% of that.

**`LSTM_bigram.py` is dominated by session round trips, not by arithmetic.**
`num_steps = 1` and `batch_size = 20`, so one `sess.run` covers 20 tokens:
measured 1,911 launches per epoch over `clozes` and 53,213 over the generated
corpus. Host-side batch assembly alone (the `np.append` loop) costs a measured
0.40 s and 11.4 s per epoch respectively, before any TF launch cost. The
assembly is also quadratic by construction — it re-slices `x[start:end]` 100
times per step and grows `newx` one `np.append` at a time to 100 elements.

**Preprocessing is a one-time 0.7 s** for the book corpus, through eleven
sequential `re.sub` passes at 9 MB/s. It is currently commented out in
`preprocessing.py`'s `__main__` and is not on any training path.

## Three most promising speedups

Ranked by expected gain against risk.

### 1. Write one AoA record per article, not per blank — ~20× less encoder work

Measured: 2,260 records over 113 unique articles, each carrying the full
article. Encoding each article once and running all 20 of its queries against
the shared document encoding is the same attention math the model already
computes, so per-epoch document-encoder cost drops by ~20× — from a derived
6.2 TFLOP/epoch to ~0.31 TFLOP/epoch. This is by far the largest single win
available.

*Gain:* very high. *Risk:* medium. It changes the TFRecord schema
(`convert_to_tfrecord.py`) and the batching in `read_records`/`inference`, and
requires a retrain. One real behaviour change: today the 20 copies each get an
independent embedding-dropout mask, and a shared encoding would share one mask
across an article's queries.

### 2. Unroll more than one timestep per `sess.run`, and drop `FULL_TRACE` from `test()`

Two independent changes to `LSTM_bigram.py`:

- `test()` passes `options=tf.RunOptions(trace_level=FULL_TRACE)` and a fresh
  `RunMetadata` on *every* `sess.run`, in both branches, and `test()` is called
  every 1,000 training steps for ~250 runs each time. Full tracing is a
  per-op-instrumentation mode meant for one-off profiling; leaving it on for
  every step is pure overhead. Deleting the two lines is a one-line-each,
  zero-behaviour-change fix. (I could not measure the multiplier here without a
  working TF, so treat the size of this win as unquantified — only its
  direction is certain.)
- Raising `num_steps` from 1 cuts launches and host assembly proportionally:
  at 64, the generated corpus goes from 53,213 launches and a measured 11.4 s
  of assembly per epoch to ~830 launches and ~0.2 s.

*Gain:* high on the launch-bound path. *Risk:* low for the tracing removal,
medium for `num_steps` — `bm_w` is shaped `[bsz*5, bsz]`, the state feeding and
the `newx.reshape(bsz, 5 * steps)` all assume `steps = 1`, and it is entangled
with the bug in §3 below.

While in that loop, replacing the `np.append` chain with one preallocated
`(bsz, 5)` array is a contained ~50× win on a measured 0.40 s/epoch (11.4 s on
the generated corpus).

### 3. Fold the AoA summary fetch into the training step, and bucket batches by length

Two cheap, mechanical changes to `aoa/model.py`:

- `summary_op` is run as a *separate* `sess.run` every 3 steps. Because the
  summaries depend on `loss` and `accuracy`, which depend on `document_batch`,
  that second call re-executes the whole forward pass *and dequeues a fresh
  batch from the shuffle queue*. So one batch in four is consumed without ever
  receiving a gradient — 25% of the data per epoch — plus roughly a tenth of
  the wall time. Fetching `summary_op` in the same `sess.run` as `train_op`
  removes both.
- Document lengths run 227–482. Simulating 200 shuffled epochs over the actual
  2,260 lengths, `shuffle_batch` pads to a per-batch max that leaves **23.1%**
  of document-encoder timesteps computing on padding. Bucketing by length
  recovers nearly all of it.

*Gain:* ~10% wall time, 25% more gradient steps per epoch, and ~23% of the
encoder's timesteps. *Risk:* low. The summary change is mechanical; bucketing
only reorders examples.

## Correctness issues found while profiling

Not speedups, but they change what any measurement means:

- `LSTM_bigram.inference` passes `sequence_length = np.ones(bsz)` to
  `bidirectional_dynamic_rnn` over an input whose time dimension is 5 (the
  context token plus four choice ids). `dynamic_rnn` zero-fills outputs past
  `sequence_length`, so slots 1–4 come back as zeros and the four choices never
  reach the RNN at all.
- `convert_to_tfrecord.py` sets `STOP = vocab['BLANK']`, so the query window is
  cut at the neighbouring *blanks* rather than at sentence boundaries. Measured
  consequence: median query length 29 tokens, and the first blank of every
  article gets an empty query (113 of 2,260 records in `clozes.tfrecords`, 14
  of 280 in `test_clozes.tfrecords`).
- The two blockers listed at the top (`IndexError` at `i = 113`; missing
  `validation.tfrecords` / `test.tfrecords`).
