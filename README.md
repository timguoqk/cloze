# Cloze

## Web demo

An interactive, no-build web demo of the cloze task lives in [`demo/`](demo/):
read a passage and guess the missing word, with scoring and a light/dark theme.
To try it: `cd demo && python3 -m http.server 8000`, then open
<http://localhost:8000>. See [`demo/README.md`](demo/README.md) for details and
how to regenerate the quiz data.

## Models

To run LSTM ngram model: `python LSTM_bigram.py`.

To run AoA model: `python aoa/model.py`.

The code requires TF R0.12
