"""Reproducible CPU baseline for the Cloze pipeline.

Runs with `python benchmark.py` from a clean checkout. Depends only on the
standard library and numpy -- deliberately *not* on TensorFlow, because the
two models target TF r0.12 (see README) whose APIs (tf.scalar_summary,
tf.nn.rnn_cell, tf.concat(axis_first), tf.nn.seq2seq, tf.pack/tf.batch_matmul)
were removed in TF 1.x, so neither model.py nor LSTM_bigram.py can be executed
on any pip-installable TensorFlow. Everything measured here is the host-side
work that surrounds the graph: file loading, text preprocessing, vocabulary
mapping, per-step batch assembly and TFRecord decoding.

Usage:
    python benchmark.py                 # every stage, 3 repeats
    python benchmark.py --repeat 5
    python benchmark.py --only lstm_batch_assembly vocab_map
    python benchmark.py --json baseline.json
"""

import argparse
import json
import os
import pickle
import platform
import re
import statistics
import struct
import sys
import time

import numpy as np

from preprocessing import proces_text

ROOT = os.path.dirname(os.path.abspath(__file__))

# Mirrors of the constants the two entry points run with.
BATCH_SIZE = 20      # LSTM_bigram FLAGS.batch_size
NUM_STEPS = 1        # LSTM_bigram FLAGS.num_steps
EX_BSZ = BATCH_SIZE * NUM_STEPS

STAGES = []


def stage(name, unit):
    """Register a benchmark stage. The function returns (seconds, work, note)."""
    def wrap(fn):
        STAGES.append((name, unit, fn))
        return fn
    return wrap


def path(*parts):
    return os.path.join(ROOT, *parts)


def load_pickle(name):
    with open(path(name), 'rb') as f:
        return pickle.load(f)


# --------------------------------------------------------------------------
# Minimal pure-python TFRecord / tf.train.Example reader.
#
# Only used to report the shapes the AoA graph actually sees; avoids taking a
# TensorFlow dependency just to read our own fixtures.
# --------------------------------------------------------------------------

def _varint(buf, i):
    result = shift = 0
    while True:
        b = buf[i]
        i += 1
        result |= (b & 0x7f) << shift
        if not b & 0x80:
            return result, i
        shift += 7


def _count_packed(buf):
    return sum(1 for b in buf if not b & 0x80)


def _feature_len(buf):
    """Length of the int64_list inside a serialized Feature."""
    i = 0
    while i < len(buf):
        tag, i = _varint(buf, i)
        size, i = _varint(buf, i)
        payload = buf[i:i + size]
        i += size
        if tag >> 3 != 3:  # not int64_list
            continue
        j = n = 0
        while j < len(payload):
            t, j = _varint(payload, j)
            if t & 7 == 2:
                size2, j = _varint(payload, j)
                n += _count_packed(payload[j:j + size2])
                j += size2
            else:
                _, j = _varint(payload, j)
                n += 1
        return n
    return 0


def parse_example(buf):
    """Serialized tf.train.Example -> {feature name: number of int64 values}."""
    out = {}
    i = 0
    while i < len(buf):
        tag, i = _varint(buf, i)
        size, i = _varint(buf, i)
        features = buf[i:i + size]
        i += size
        if tag >> 3 != 1:  # not Example.features
            continue
        j = 0
        while j < len(features):
            _, j = _varint(features, j)
            size, j = _varint(features, j)
            entry = features[j:j + size]
            j += size
            k = 0
            key = None
            while k < len(entry):
                t, k = _varint(entry, k)
                size2, k = _varint(entry, k)
                payload = entry[k:k + size2]
                k += size2
                if t >> 3 == 1:
                    key = payload.decode()
                elif t >> 3 == 2:
                    out[key] = _feature_len(payload)
    return out


def tfrecords(fname):
    with open(path(fname), 'rb') as f:
        while True:
            header = f.read(8)
            if len(header) < 8:
                return
            size = struct.unpack('<Q', header)[0]
            f.read(4)                 # crc of the length
            data = f.read(size)
            f.read(4)                 # crc of the payload
            yield data


# --------------------------------------------------------------------------
# Stages
# --------------------------------------------------------------------------

@stage('pickle_load', 'MB/s')
def bench_pickle_load():
    """Startup cost paid on every run: LSTM_bigram.py loads these at import."""
    names = ['vocab', 'clozes', 'test_clozes', 'more_generated_clozes']
    nbytes = sum(os.path.getsize(path(n)) for n in names)
    t = time.perf_counter()
    for n in names:
        load_pickle(n)
    elapsed = time.perf_counter() - t
    return elapsed, nbytes / 1e6, '4 files, %.1f MB' % (nbytes / 1e6)


@stage('text_regex_clozes', 'MB/s')
def bench_text_regex_clozes():
    """preprocessing.proces_text over the raw cloze passages."""
    blobs = []
    for name in sorted(os.listdir(path('cloze_data'))):
        if name.endswith('_a'):
            with open(path('cloze_data', name)) as f:
                blobs.append(f.read())
    nbytes = sum(len(b) for b in blobs)
    t = time.perf_counter()
    for b in blobs:
        proces_text(b)
    elapsed = time.perf_counter() - t
    return elapsed, nbytes / 1e6, '%d passages, %.2f MB' % (len(blobs), nbytes / 1e6)


@stage('text_regex_books', 'MB/s')
def bench_text_regex_books():
    """preprocessing.preprocess_books: the same 11-regex pipeline over the corpus."""
    blobs = []
    for name in sorted(os.listdir(path('books'))):
        p = path('books', name)
        if os.path.isfile(p):
            with open(p, errors='replace') as f:
                blobs.append(f.read())
    nbytes = sum(len(b) for b in blobs)
    t = time.perf_counter()
    for b in blobs:
        proces_text(b)
    elapsed = time.perf_counter() - t
    return elapsed, nbytes / 1e6, '%d books, %.1f MB' % (len(blobs), nbytes / 1e6)


@stage('vocab_map', 'Mtok/s')
def bench_vocab_map():
    """The `vocab.get(word, UNK)` comprehension in preprocess_books."""
    vocab = load_pickle('vocab')
    unk = vocab['UNK']
    # books_training is the id stream; invert it back to words so the lookup
    # exercises the same hit/miss mix preprocess_books sees.
    inverse = {v: k for k, v in vocab.items()}
    words = [inverse[i] for i in load_pickle('books_training')]
    t = time.perf_counter()
    [vocab.get(w, unk) for w in words]
    elapsed = time.perf_counter() - t
    return elapsed, len(words) / 1e6, '%d tokens (full books corpus)' % len(words)


@stage('lstm_batch_assembly', 'ksteps/s')
def bench_lstm_batch_assembly():
    """LSTM_bigram's per-sess.run input assembly (the np.append loop).

    Faithful copy of the body of the training/test loops, minus the sess.run:
    for every EX_BSZ=20 tokens it re-slices x and grows `newx` one np.append
    at a time until it holds 100 ids, then reshapes to (bsz, 5 * steps).
    """
    clozes = load_pickle('clozes')
    generated = load_pickle('more_generated_clozes')
    vocab = load_pickle('vocab')
    blank = vocab['BLANK']

    articles = []
    for entry in clozes:
        x = np.array(entry['text_v'][:-1], dtype=int)
        articles.append((x, entry['choices_v'],
                         list(zip(range(0, len(x) - EX_BSZ, EX_BSZ),
                                  range(EX_BSZ, len(x), EX_BSZ)))))
    steps = sum(len(a[2]) for a in articles)

    t = time.perf_counter()
    for x, choices, windows in articles:
        count_i = 0
        for start, end in windows:
            newx = x[start:end]
            for batch in range(BATCH_SIZE):
                if x[start:end][batch] == blank:
                    newx = np.append(newx, choices[count_i])
                    count_i += 1
                else:
                    newx = np.append(newx, x[start:end][batch])
                    newx = np.append(newx, x[start:end][batch])
                    newx = np.append(newx, x[start:end][batch])
                    newx = np.append(newx, x[start:end][batch])
            newx.reshape(BATCH_SIZE, 5 * NUM_STEPS)
    elapsed = time.perf_counter() - t

    per_step = elapsed / steps
    gen_steps = sum(len(e['text_v']) for e in generated) // EX_BSZ
    note = ('%d sess.run steps of %d tokens = 1 epoch over clozes (%.2f s host '
            'overhead); the generated corpus is %d steps (%.1f s)'
            % (steps, EX_BSZ, elapsed, gen_steps, gen_steps * per_step))
    return elapsed, steps / 1e3, note


@stage('lstm_relabel', 'Mtok/s')
def bench_lstm_relabel():
    """read_training_cloze's per-token python loop that swaps BLANK for the key."""
    generated = load_pickle('more_generated_clozes')
    vocab = load_pickle('vocab')
    blank = vocab['BLANK']

    entry = generated[0]
    y = np.array(entry['text_v'][1:], dtype=int)
    keys = entry['keys_v']

    t = time.perf_counter()
    res = []
    blank_i = 0
    for i in y:
        if i == blank:
            res.append(keys[blank_i])
            blank_i += 1
        else:
            res.append(i)
    np.array(res, dtype=int)
    elapsed = time.perf_counter() - t
    return elapsed, len(y) / 1e6, '%d tokens (1 of %d generated clozes)' % (
        len(y), len(generated))


@stage('tfrecord_query_scan', 'kblanks/s')
def bench_tfrecord_query_scan():
    """convert_to_tfrecord's two linear `next(...)` scans per blank."""
    clozes = load_pickle('clozes')
    vocab = load_pickle('vocab')
    blank = vocab['BLANK']
    stop = vocab['BLANK']   # matches convert_to_tfrecord.py as committed

    t = time.perf_counter()
    n = 0
    for article in clozes:
        text = article['text_v']
        blank_loc = [i for i, x in enumerate(text) if x == blank]
        for b in blank_loc:
            stop_prev = next(i for i in range(b - 1, -2, -1)
                             if i == -1 or text[i] == stop)
            stop_next = next(i for i in range(b + 1, len(text) + 1)
                             if i == len(text) or text[i] == stop)
            text[stop_prev:stop_next]
            n += 1
    elapsed = time.perf_counter() - t
    return elapsed, n / 1e3, '%d blanks over %d articles' % (n, len(clozes))


@stage('tfrecord_decode', 'krec/s')
def bench_tfrecord_decode():
    """Read + parse clozes.tfrecords -- proxy for the AoA input pipeline."""
    nbytes = os.path.getsize(path('clozes.tfrecords'))
    t = time.perf_counter()
    n = 0
    for rec in tfrecords('clozes.tfrecords'):
        parse_example(rec)
        n += 1
    elapsed = time.perf_counter() - t
    return elapsed, n / 1e3, '%d records, %.1f MB' % (n, nbytes / 1e6)


# --------------------------------------------------------------------------
# Shapes -- not timed, but they determine the model-side cost.
# --------------------------------------------------------------------------

def report_shapes():
    print('\ncorpus shapes (drive the graph cost, not timed)')
    print('-' * 74)

    for name in ['clozes', 'test_clozes', 'more_generated_clozes']:
        data = load_pickle(name)
        lengths = sorted(len(e['text_v']) for e in data)
        print('  %-22s %4d articles  tokens min/med/max %6d %6d %6d'
              % (name, len(data), lengths[0],
                 lengths[len(lengths) // 2], lengths[-1]))

    for name in ['clozes.tfrecords', 'test_clozes.tfrecords', 'books.tfrecords']:
        if not os.path.exists(path(name)):
            continue
        docs, queries = [], []
        for rec in tfrecords(name):
            ex = parse_example(rec)
            docs.append(ex['document'])
            queries.append(ex['query'])
        docs.sort()
        queries.sort()
        print('  %-22s %4d records   document med/max %4d %4d   '
              'query med/max %3d %3d   empty queries %d'
              % (name, len(docs), docs[len(docs) // 2], docs[-1],
                 queries[len(queries) // 2], queries[-1],
                 sum(1 for q in queries if q == 0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeat', type=int, default=3,
                        help='timed repeats per stage (after one warmup)')
    parser.add_argument('--only', nargs='+', default=None,
                        help='run only these stages')
    parser.add_argument('--json', default=None, help='also write results here')
    parser.add_argument('--no-shapes', action='store_true')
    args = parser.parse_args()

    print('cloze baseline benchmark')
    print('  python   %s' % sys.version.split()[0])
    print('  numpy    %s' % np.__version__)
    print('  platform %s %s' % (platform.system(), platform.machine()))
    print('  cpus     %s' % (os.cpu_count(),))
    print()
    print('%-22s %10s %10s %12s' % ('stage', 'best (s)', 'median (s)', 'rate'))
    print('-' * 74)

    results = {}
    for name, unit, fn in STAGES:
        if args.only and name not in args.only:
            continue
        fn()                                    # warmup
        samples = [fn() for _ in range(args.repeat)]
        times = [s[0] for s in samples]
        work, note = samples[-1][1], samples[-1][2]
        best, median = min(times), statistics.median(times)
        print('%-22s %10.4f %10.4f %8.2f %s'
              % (name, best, median, work / best, unit))
        print('%-22s %s' % ('', note))
        results[name] = {'best_s': best, 'median_s': median,
                         'rate': work / best, 'unit': unit, 'note': note}

    if not args.no_shapes:
        report_shapes()

    if args.json:
        with open(args.json, 'w') as f:
            json.dump({'python': sys.version.split()[0],
                       'numpy': np.__version__,
                       'platform': platform.platform(),
                       'repeat': args.repeat,
                       'stages': results}, f, indent=2)
        print('\nwrote %s' % args.json)


if __name__ == '__main__':
    main()
