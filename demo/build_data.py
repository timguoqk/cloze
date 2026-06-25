#!/usr/bin/env python3
"""Build a curated clozes.json for the static web demo.

Loads the ``clozes`` pickle from the repository root, detokenizes each
passage into readable text, and extracts clean, reasonably sized windows
of consecutive sentences (each window holding a handful of blanks). The
windows become the quiz passages used by the front-end.

Run with:  python3 demo/build_data.py
Stdlib only; does not touch the ML code.
"""

import json
import os
import pickle

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
CLOZES_PATH = os.path.join(REPO_ROOT, "clozes")
OUT_PATH = os.path.join(HERE, "clozes.json")

# Punctuation tokens that attach to the preceding word with no leading space.
ATTACH_PUNCT = {"EXCLAMATION": "!", "QUESTION": "?"}
# Word-like substitutions for special tokens.
WORD_SUB = {"NUM": "a number", "CHINESE": "…", "UNK": "—"}

TARGET = 20
WORD_LO, WORD_HI = 40, 160          # target window length in words
MIN_BLANKS, MAX_BLANKS = 2, 5       # target blanks per window
SPECIAL = {"CHINESE", "UNK"}


def strip_trailing_stops(tokens):
    """Drop the long run of right-padding STOP tokens at the end."""
    i = len(tokens) - 1
    while i >= 0 and tokens[i] == "STOP":
        i -= 1
    return tokens[: i + 1]


def split_sentences(tokens):
    """Split a token list into sentences.

    Returns a list of (token_list, end_punct) where end_punct is the
    sentence-final punctuation ('.', '!' or '?'). Runs of STOP collapse.
    The global blank ordering is preserved because BLANK tokens stay in
    place inside each sentence's token list.
    """
    tokens = strip_trailing_stops(tokens)
    sentences = []
    cur = []
    for tok in tokens:
        if tok == "STOP":
            if cur:
                sentences.append((cur, "."))
                cur = []
            # collapse consecutive STOPs (empty cur -> skip)
        elif tok in ATTACH_PUNCT:
            if cur:
                sentences.append((cur, ATTACH_PUNCT[tok]))
                cur = []
        else:
            cur.append(tok)
    if cur:
        sentences.append((cur, "."))
    return sentences


def render_sentence(sent_tokens, end_punct, blank_counter):
    """Render one sentence into parts, consuming global blank indices.

    blank_counter is a one-element list acting as a mutable int.
    Returns (parts, blanks_used) where parts is a list of
    {"t": ...} / {"blank": n} and blanks_used is the count of blanks here.
    """
    parts = []
    words = []  # buffered plain words for the current text run
    first_word_done = False
    blanks_used = 0

    def flush():
        nonlocal words
        if words:
            parts.append({"t": " ".join(words)})
            words = []

    for tok in sent_tokens:
        if tok == "BLANK":
            flush()
            parts.append({"blank": blank_counter[0]})
            blank_counter[0] += 1
            blanks_used += 1
            first_word_done = True
        else:
            word = WORD_SUB.get(tok, tok)
            if word == "i":
                word = "I"
            if not first_word_done and word and word[0].isalpha():
                word = word[0].upper() + word[1:]
                first_word_done = True
            elif not first_word_done:
                # first slot was a blank or non-alpha; still mark started
                first_word_done = True
            words.append(word)
    flush()

    # Attach end punctuation to the last text part, or glue it to a
    # trailing blank so the front-end renders e.g. "[blank]." with no gap.
    if parts and "t" in parts[-1]:
        parts[-1]["t"] = parts[-1]["t"] + end_punct
    elif parts and "blank" in parts[-1]:
        parts.append({"t": end_punct, "glue": True})
    else:
        parts.append({"t": end_punct})
    return parts, blanks_used


def merge_text_parts(parts):
    """Join adjacent text parts with a single space; tidy spacing."""
    out = []
    for p in parts:
        if "t" in p:
            t = " ".join(p["t"].split())
            t = (
                t.replace(" .", ".")
                .replace(" !", "!")
                .replace(" ?", "?")
                .replace(" ,", ",")
            )
            if not t:
                continue
            if p.get("glue"):
                # Glued punctuation follows a blank; emit it as a standalone
                # text part that the front-end renders with no leading space.
                out.append({"t": t, "glue": True})
            elif out and "t" in out[-1] and not out[-1].get("glue"):
                out[-1]["t"] = out[-1]["t"] + " " + t
            else:
                out.append({"t": t})
        else:
            out.append(p)
    return out


def word_count(parts):
    n = 0
    for p in parts:
        n += len(p["t"].split()) if "t" in p else 1
    return n


def has_special(sent_tokens):
    return any(t in SPECIAL for t in sent_tokens)


def good_blanks(blanks):
    if not blanks:
        return False
    for b in blanks:
        if len(b["choices"]) != 4 or len(set(b["choices"])) != 4:
            return False
        if b["answer"] not in b["choices"]:
            return False
    return True


def build_windows(cloze, allow_special=False):
    """Yield candidate windows (dicts) from one cloze passage."""
    tokens = cloze["text"].split()
    choices = cloze["choices"]
    keys = cloze["keys"]
    sentences = split_sentences(tokens)

    # Render every sentence once, tracking which global blank indices it owns.
    rendered = []
    bc = [0]
    for sent_tokens, end in sentences:
        start_blank = bc[0]
        parts, used = render_sentence(sent_tokens, end, bc)
        rendered.append(
            {
                "parts": parts,
                "blank_start": start_blank,
                "blank_count": used,
                "special": has_special(sent_tokens),
                "wc": word_count(parts),
                # A blank-less, <3-word "sentence" is usually a tokenizer
                # artifact (a stray STOP mid-clause); avoid windows with one.
                "tiny": used == 0 and len(sent_tokens) < 3,
            }
        )

    n = len(rendered)
    windows = []
    used_blank_ids = set()  # avoid overlapping windows from same passage

    i = 0
    while i < n:
        # Grow a window from sentence i until it has enough blanks / words.
        wc = 0
        blanks_here = 0
        j = i
        bad = False
        while j < n:
            s = rendered[j]
            if (s["special"] and not allow_special) or s["tiny"]:
                bad = True
                break
            wc += s["wc"]
            blanks_here += s["blank_count"]
            j += 1
            if blanks_here >= MIN_BLANKS and wc >= WORD_LO:
                break
            if wc > WORD_HI or blanks_here > MAX_BLANKS:
                break
        if bad:
            i = j + 1
            continue
        if (
            MIN_BLANKS <= blanks_here <= MAX_BLANKS
            and WORD_LO <= wc <= WORD_HI
        ):
            sel = rendered[i:j]
            blank_ids = []
            parts = []
            for s in sel:
                parts.extend(s["parts"])
                for k in range(s["blank_start"], s["blank_start"] + s["blank_count"]):
                    blank_ids.append(k)
            if not (used_blank_ids & set(blank_ids)):
                # Re-index blanks within the window to 0..m-1.
                remap = {gid: idx for idx, gid in enumerate(blank_ids)}
                merged = merge_text_parts(parts)
                fixed = []
                for p in merged:
                    if "blank" in p:
                        fixed.append({"blank": remap[p["blank"]]})
                    else:
                        fixed.append(p)
                blanks = []
                ok = True
                for gid in blank_ids:
                    if gid >= len(choices) or gid >= len(keys):
                        ok = False
                        break
                    blanks.append(
                        {
                            "choices": [str(c) for c in choices[gid]],
                            "answer": str(keys[gid]),
                        }
                    )
                if ok and good_blanks(blanks):
                    windows.append({"parts": fixed, "blanks": blanks})
                    used_blank_ids |= set(blank_ids)
                    i = j
                    continue
        i += 1
    return windows


def main():
    with open(CLOZES_PATH, "rb") as f:
        data = pickle.load(f)

    selected = []

    # Pass 1: clean windows (no CHINESE/UNK), one per passage for variety.
    for cloze in data:
        if len(selected) >= TARGET:
            break
        wins = build_windows(cloze, allow_special=False)
        if wins:
            selected.append(wins[0])

    # Pass 2: relax (allow more windows per passage) to reach the target.
    if len(selected) < TARGET:
        for cloze in data:
            if len(selected) >= TARGET:
                break
            for w in build_windows(cloze, allow_special=False)[1:]:
                selected.append(w)
                if len(selected) >= TARGET:
                    break

    # Pass 3: allow special tokens if still short.
    if len(selected) < TARGET:
        for cloze in data:
            if len(selected) >= TARGET:
                break
            for w in build_windows(cloze, allow_special=True):
                selected.append(w)
                if len(selected) >= TARGET:
                    break

    selected = selected[:TARGET]

    out = {"clozes": []}
    for new_id, w in enumerate(selected):
        out["clozes"].append(
            {"id": new_id, "parts": w["parts"], "blanks": w["blanks"]}
        )

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    with open(OUT_PATH, "r", encoding="utf-8") as f:
        check = json.load(f)
    c = len(check["clozes"])
    b = sum(len(x["blanks"]) for x in check["clozes"])
    print(f"Wrote {OUT_PATH}")
    print(f"clozes: {c}")
    print(f"total blanks: {b}")


if __name__ == "__main__":
    main()
