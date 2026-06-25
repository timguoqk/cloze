# Cloze — interactive web demo

A small, self-contained web app that turns the project's cloze dataset into a
playable quiz: read a short passage, guess the word that fills each blank, and
track your accuracy as you go.

It is **static** — plain HTML, CSS and a single ES module. There is no build
step, no framework and no bundler. The quiz data is pre-extracted into
`clozes.json`, which is committed to the repo.

![Cloze demo](https://github.com/timguoqk/cloze) <!-- screenshot in the PR -->

## Run it

```bash
cd demo
python3 -m http.server 8000
```

Then open <http://localhost:8000>.

(Any static file server works; `python3 -m http.server` just avoids needing a
toolchain. Opening `index.html` directly via `file://` will not work because
the app `fetch`es `clozes.json`.)

## Features

- One passage at a time, blanks rendered inline. The active blank is
  highlighted; solved blanks show your answer in green (correct) or a red
  strike-through with the correct word (wrong).
- Four shuffled choices per blank. Click them or press keys **1–4**.
- Running score: correct / attempted / accuracy, plus a progress bar.
- "Skip · reveal answer" to give up on a blank, and "Restart & shuffle" to
  start a fresh randomized run.
- Light/dark theme toggle that persists to `localStorage` and respects your
  `prefers-color-scheme` by default.
- Keyboard: **1–4** pick a choice, **Enter** / **→** advance to the next
  passage on the completion screen.
- Graceful loading and error states if the data fails to load.

## Regenerating the data

`clozes.json` is produced from the repository's `clozes` pickle by
`build_data.py` (Python 3 standard library only):

```bash
# from the demo/ directory
python3 build_data.py
```

The script detokenizes each passage (handling the dataset's special tokens —
`STOP`, `BLANK`, `NUM`, `EXCLAMATION`, `QUESTION`, `CHINESE`, `UNK`), then
extracts clean, reasonably sized windows of consecutive sentences, each holding
a handful of blanks with four distinct candidate words. It selects ~20 of the
cleanest windows and writes them to `clozes.json` as
`{ "clozes": [ { "id", "parts", "blanks" }, ... ] }`.

The ML code in the repository root is **not** modified or imported.

## Data source

The passages, blanks and candidate words come from the cloze dataset in this
repository (`../clozes`). See the root [README](../README.md) for context on the
broader project.
