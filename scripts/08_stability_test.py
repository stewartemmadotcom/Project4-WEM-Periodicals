#!/usr/bin/env python3
"""
Step 8: How stable are the nearest neighbors under different training settings?
================================================================================

word2vec gives slightly different results every time it trains, and on
corpora this size (about 0.9-1.5 million words each) the difference can be
enough to change which words appear in a neighbor list. This script measures
that, so the training settings in 01_train_model.py can be chosen on evidence.

For each SETTING, it trains each periodical's model RUNS times (each run with a
different random seed) and finds the TOP_N nearest neighbors of every word in
TEST_WORDS. Stability is the share of neighbors two runs have in common
(1.0 = the same TOP_N words, 0.5 = half the same), averaged over every pair of
runs. A setting whose neighbors agree more from run to run is the more reliable
one. (After Antoniak & Mimno 2018, "Evaluating the Stability of Embedding-based
Word Similarities.")

Each setting changes one thing from BASELINE, so each result shows the effect
of that one change. The text is read and split exactly as 01 does it.

Results go to stability/:
    neighbors.csv   every run's neighbor lists: setting, periodical, run, word,
                    rank, neighbor, similarity. Read these, not just the scores.
    summary.csv     for each setting, periodical and word: the average, lowest
                    and highest overlap between runs

The models themselves aren't saved. This takes hours (every setting x every
periodical x RUNS trainings). It saves after every training, so if it stops,
run it again and it carries on where it left off. To start over, delete
stability/neighbors.csv.
"""

import csv
import importlib
import itertools
import os
import time
from pathlib import Path

from gensim.models import Word2Vec

PROJECT_DIR = Path(__file__).resolve().parent.parent   # the project folder, one above scripts/
read_corpus = importlib.import_module("01_train_model").read_corpus   # 01's exact text processing

# --- Settings ------------------------------------------------------------------

TEST_WORDS = ["lesbian", "women", "land", "rural", "community", "separatism", "men", "sex",
              "spirituality", "feminist", "children", "mother", "trust", "farm", "sexuality",
              "political", "movement", "matriarchal", "environment", "structure", "collective"]

PERIODICALS = ["country-women", "lesbian-connection", "maize"]   # folders in corpus/

RUNS = 5        # trainings per setting per periodical
TOP_N = 20      # neighbors compared for each word

# The current settings in 01_train_model.py
BASELINE = {"vector_size": 100, "window": 5, "min_count": 10, "sg": 1, "epochs": 15}

# Each setting: a name, and what it changes from BASELINE
# The first test (Nov 21, before the Maize changes) ran all of the settings below;
# its results are in stability/2026-11-21_before-maize-changes/. Remove the # to
# run a setting again.
SETTINGS = [
    ("baseline", {}),
    # ("epochs 20", {"epochs": 20}),
    # ("epochs 25", {"epochs": 25}),
    # ("window 2", {"window": 2}),
    # ("window 7", {"window": 7}),
    # ("min_count 10", {"min_count": 10}),   # now the baseline
    # ("min_count 20", {"min_count": 20}),   # the baseline until Nov 22, 2026
    # ("min_count 15", {"min_count": 15}),
    # ("min_count 35", {"min_count": 35}),
]

# -------------------------------------------------------------------------------

CORPUS_FOLDER = PROJECT_DIR / "corpus"
OUTPUT_FOLDER = PROJECT_DIR / "stability"
NEIGHBORS_CSV = OUTPUT_FOLDER / "neighbors.csv"
SUMMARY_CSV = OUTPUT_FOLDER / "summary.csv"
NEIGHBOR_COLUMNS = ["setting", "periodical", "run", "word", "rank", "neighbor", "similarity"]
MISSING = ""   # the neighbor column for a word that isn't in that model's vocabulary


def load_neighbors():
    """{(setting, periodical, run): {word: [neighbors] or None}} from earlier runs."""
    done = {}
    if not NEIGHBORS_CSV.exists():
        return done
    with NEIGHBORS_CSV.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["setting"], row["periodical"], int(row["run"]))
            words = done.setdefault(key, {})
            if row["neighbor"] == MISSING:
                words[row["word"]] = None
            else:
                words.setdefault(row["word"], []).append(row["neighbor"])
    return done


def train_and_save(setting, changes, periodical, run, sentences):
    """Train one model, write its neighbor lists to neighbors.csv, return {word: [neighbors] or None}."""
    params = {**BASELINE, **changes}
    model = Word2Vec(sentences=sentences, workers=os.cpu_count(), seed=run, **params)
    rows, result = [], {}
    for word in TEST_WORDS:
        if word not in model.wv:
            rows.append([setting, periodical, run, word, "", MISSING, ""])
            result[word] = None
            continue
        neighbors = model.wv.most_similar(word, topn=TOP_N)
        for rank, (neighbor, score) in enumerate(neighbors, start=1):
            rows.append([setting, periodical, run, word, rank, neighbor, f"{score:.4f}"])
        result[word] = [n for n, _ in neighbors]

    new_file = not NEIGHBORS_CSV.exists()
    with NEIGHBORS_CSV.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(NEIGHBOR_COLUMNS)
        writer.writerows(rows)
    return result


def overlaps(lists):
    """The share of neighbors in common for every pair of runs."""
    return [len(set(a) & set(b)) / TOP_N for a, b in itertools.combinations(lists, 2)]


def main():
    OUTPUT_FOLDER.mkdir(exist_ok=True)
    done = load_neighbors()
    total = len(SETTINGS) * len(PERIODICALS) * RUNS
    if done:
        print(f"Found {len(done)} of {total} trainings from an earlier run; carrying on.\n")

    for periodical in PERIODICALS:
        folder = CORPUS_FOLDER / periodical
        if not folder.exists():
            print(f"Can't find {folder.relative_to(PROJECT_DIR)}. Check PERIODICALS.")
            return
        _, sentences = read_corpus(folder)
        for setting, changes in SETTINGS:
            for run in range(1, RUNS + 1):
                key = (setting, periodical, run)
                if key in done:
                    continue
                start = time.time()
                done[key] = train_and_save(setting, changes, periodical, run, sentences)
                print(f"[{len(done):>3}/{total}] {periodical:20} {setting:14} run {run}  "
                      f"({time.time() - start:.0f} s)")

    # --- Summary -----------------------------------------------------------------
    summary, missing = [], []
    print(f"\nAverage share of the top {TOP_N} neighbors two runs have in common "
          "(1.00 = identical lists):\n")
    print(f"{'setting':16}" + "".join(f"{p:>20}" for p in PERIODICALS))
    for setting, _ in SETTINGS:
        cells = []
        for periodical in PERIODICALS:
            runs = [done[(setting, periodical, run)] for run in range(1, RUNS + 1)]
            scores = []
            for word in TEST_WORDS:
                lists = [r[word] for r in runs]
                if any(l is None for l in lists):
                    missing.append(f"{setting} / {periodical}: {word}")
                    continue
                pair_scores = overlaps(lists)
                mean = sum(pair_scores) / len(pair_scores)
                scores.append(mean)
                summary.append([setting, periodical, word, f"{mean:.3f}",
                                f"{min(pair_scores):.3f}", f"{max(pair_scores):.3f}"])
            cells.append(f"{sum(scores) / len(scores):.3f} ({len(scores)} words)" if scores else "-")
        print(f"{setting:16}" + "".join(f"{c:>20}" for c in cells))

    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["setting", "periodical", "word", "mean_overlap", "lowest", "highest"])
        writer.writerows(summary)

    if missing:
        print("\nNot in the vocabulary, so not scored:")
        for line in sorted(set(missing)):
            print(f"  {line}")
    print(f"\nSaved {SUMMARY_CSV.relative_to(PROJECT_DIR)} and {NEIGHBORS_CSV.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    main()
