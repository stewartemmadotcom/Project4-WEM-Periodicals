#!/usr/bin/env python3
"""
Step 6: Build the paragraph index for the site's Context page
=============================================================

Splits every issue in corpus/ into paragraphs, exactly the way
01_train_model.py does (blank lines between paragraphs, words split by
wem_common.tokenize), and saves them in a SQLite database:

    data/paragraphs.sqlite
      paragraphs:  one row per paragraph: periodical, issue, paragraph number, text,
                   and its words in order (tokens), as the model read them
      words:       one row per word per paragraph, with how many times it appears there
      vocab:       how many times each word appears in each periodical

The Context page looks a word up in `words` to find its paragraphs. The
"Two words" mode uses `tokens` to find which words appear within 5 positions
of each word (the training window), and `vocab` for the PMI weights.

At the end it CHECKS the index against the aligned models: for every word in a
periodical's vocabulary, the number of times the index counted it should equal
the number of times the model counted it in training. If they differ, the index
and the models were split into words differently (for example, wem_common.py
changed but the models weren't retrained), and the Context page won't match.

Rerun this whenever corpus/ or wem_common.py changes. It rebuilds the
database from scratch.
"""

import sqlite3
import time
from collections import Counter
from pathlib import Path

from gensim.models import KeyedVectors

from wem_common import tokenize   # what counts as a word (shared with 01 and the site)

PROJECT_DIR = Path(__file__).resolve().parent.parent   # the project folder, one above scripts/

# --- Settings ------------------------------------------------------------------

CORPUS_FOLDER = PROJECT_DIR / "corpus"
PERIODICALS = ["country-women", "lesbian-connection", "maize"]   # folders in corpus/
DB_PATH = PROJECT_DIR / "data" / "paragraphs.sqlite"
# For the check. Word counts don't depend on the window, so any window's models will do.
ALIGNED_FOLDER = PROJECT_DIR / "models" / "window-5" / "aligned"

SHOW_MISMATCHES = 10   # how many mismatched words to list, per periodical

# -------------------------------------------------------------------------------


def build(db):
    """Fill the database. Returns {periodical: Counter of every word's count}."""
    db.executescript("""
        CREATE TABLE paragraphs (
            id INTEGER PRIMARY KEY,
            periodical TEXT,      -- folder name, e.g. "maize"
            issue TEXT,           -- file name without .txt, e.g. "maize-01-springsummer1983"
            para_num INTEGER,     -- 1 = the first paragraph of the issue
            text TEXT,            -- as it appears in corpus/
            tokens TEXT           -- its words in order, separated by spaces (wem_common.tokenize)
        );
        CREATE TABLE words (
            word TEXT,
            paragraph_id INTEGER,
            count INTEGER         -- times the word appears in that paragraph
        );
        CREATE TABLE vocab (
            periodical TEXT,
            word TEXT,
            count INTEGER         -- times the word appears in the whole periodical
        );
    """)
    totals = {}
    for periodical in PERIODICALS:
        totals[periodical] = Counter()
        files = sorted((CORPUS_FOLDER / periodical).glob("*.txt"))
        paragraph_count = 0
        for path in files:
            # The same split as read_corpus() in 01_train_model.py
            for number, paragraph in enumerate(path.read_text(encoding="utf-8").split("\n\n"), start=1):
                tokens = tokenize(paragraph)
                words = Counter(tokens)
                totals[periodical].update(words)
                if not paragraph.strip():
                    continue
                paragraph_id = db.execute(
                    "INSERT INTO paragraphs (periodical, issue, para_num, text, tokens) VALUES (?, ?, ?, ?, ?)",
                    (periodical, path.stem, number, paragraph.strip(), " ".join(tokens))).lastrowid
                db.executemany("INSERT INTO words (word, paragraph_id, count) VALUES (?, ?, ?)",
                               [(w, paragraph_id, c) for w, c in words.items()])
                paragraph_count += 1
        db.executemany("INSERT INTO vocab (periodical, word, count) VALUES (?, ?, ?)",
                       [(periodical, w, c) for w, c in totals[periodical].items()])
        print(f"  {periodical:20} {len(files):3} issues  {paragraph_count:7,} paragraphs  "
              f"{sum(totals[periodical].values()):10,} words")

    # Indexes make lookups fast
    db.executescript("""
        CREATE INDEX words_by_word ON words (word, paragraph_id);
        CREATE INDEX paragraphs_by_issue ON paragraphs (periodical, issue, para_num);
    """)
    return totals


def check_against_models(totals):
    """Every vocabulary word: index count == model count? Returns True if all match."""
    print("\nChecking the index against the aligned models ...")
    all_match = True
    for periodical in PERIODICALS:
        path = ALIGNED_FOLDER / f"{periodical}.kv"
        if not path.exists():
            print(f"  {periodical}: no {path.relative_to(PROJECT_DIR)}, skipped (run 03_align_models.py)")
            continue
        kv = KeyedVectors.load(str(path))
        mismatches = [(w, kv.get_vecattr(w, "count"), totals[periodical][w])
                      for w in kv.index_to_key
                      if kv.get_vecattr(w, "count") != totals[periodical][w]]
        if mismatches:
            all_match = False
            print(f"  {periodical}: {len(mismatches):,} of {len(kv):,} words DON'T match. For example:")
            for word, model_count, index_count in mismatches[:SHOW_MISMATCHES]:
                print(f"     {word:20} model {model_count:,}   index {index_count:,}")
        else:
            print(f"  {periodical}: all {len(kv):,} vocabulary words match")
    if not all_match:
        print("\nWARNING: the index and the models split the text differently, so the Context")
        print("page won't match the models. Did corpus/ or wem_common.py change since training?")
        print("Retrain with 01 (and realign with 03), or rebuild from the same corpus.")
    return all_match


def main():
    DB_PATH.parent.mkdir(exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()      # rebuild from scratch

    print(f"Building {DB_PATH.relative_to(PROJECT_DIR)} ...")
    start = time.time()
    db = sqlite3.connect(DB_PATH)
    totals = build(db)
    db.commit()
    db.close()
    print(f"  done in {time.time() - start:.0f} seconds")

    check_against_models(totals)


if __name__ == "__main__":
    main()
