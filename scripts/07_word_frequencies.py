#!/usr/bin/env python3
"""
Step 7: The most common words in each periodical
================================================

Counts every word in corpus/, split the same way the models read them
(wem_common.tokenize), leaves out stopwords, and lists the most common
remaining words in each periodical.

  - Stopwords: scikit-learn's English list (318 words, from the Glasgow
    Information Retrieval Group). It includes the pronouns. KEEP_WORDS puts
    words back in; EXTRA_STOPWORDS takes more out.
  - Rates, not raw counts: each word's count per RATE_PER words in its own
    periodical, so the periodicals can be compared despite their sizes
    (Maize is about two-thirds the size of the other two).
  - "All three" is the average of the three periodicals' rates, each weighted
    equally, so the larger periodicals don't outweigh Maize.

At the end it lists the most common words that the stopword list removed, so
you can see what it takes out and decide what belongs in KEEP_WORDS.

It reads corpus/ directly, so it doesn't need the models or the paragraph
index. Change the settings and run it again.
"""

from collections import Counter
from pathlib import Path

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from wem_common import tokenize   # what counts as a word (shared with 00, 01, 06 and the site)

PROJECT_DIR = Path(__file__).resolve().parent.parent   # the project folder, one above scripts/

# --- Settings ------------------------------------------------------------------

PERIODICALS = ["country-women", "lesbian-connection", "maize"]   # folders in corpus/

# Words on scikit-learn's list to count anyway
KEEP_WORDS = ["bill", "system"]

# Words to leave out on top of scikit-learn's list (e.g. "don't", "it's")
EXTRA_STOPWORDS = []

TOP_N = 30            # words to list for each periodical
RATE_PER = 10_000     # rates are "times per this many words"
SHOW_REMOVED = 30     # most common stopword-list words to list at the end (0 = skip)

# -------------------------------------------------------------------------------

CORPUS_FOLDER = PROJECT_DIR / "corpus"


def count_words(folder):
    """A Counter of every word in every issue in `folder`."""
    counts = Counter()
    for path in sorted(folder.glob("*.txt")):
        counts.update(tokenize(path.read_text(encoding="utf-8")))
    return counts


def rates(counts):
    """{word: times per RATE_PER words}."""
    total = sum(counts.values())
    return {word: count / total * RATE_PER for word, count in counts.items()}


def top(word_rates, keep, n):
    """The n highest-rate words for which keep(word) is true: [(word, rate), ...]."""
    ranked = sorted(word_rates.items(), key=lambda item: -item[1])
    return [(word, rate) for word, rate in ranked if keep(word)][:n]


def print_table(columns, n):
    """columns: {heading: [(word, rate), ...]}, printed side by side."""
    width = 24
    print("     " + "".join(f"{heading:<{width}}" for heading in columns))
    for i in range(n):
        cells = []
        for rows in columns.values():
            cells.append(f"{rows[i][0]} {rows[i][1]:.1f}" if i < len(rows) else "")
        print(f"{i + 1:>3}  " + "".join(f"{cell:<{width}}" for cell in cells))


def main():
    stopwords = (set(ENGLISH_STOP_WORDS) - set(KEEP_WORDS)) | set(EXTRA_STOPWORDS)
    not_on_list = [w for w in KEEP_WORDS if w not in ENGLISH_STOP_WORDS]
    if not_on_list:
        print(f"(Not on scikit-learn's list anyway, so KEEP_WORDS changes nothing for: {not_on_list})\n")

    per_periodical = {}
    for name in PERIODICALS:
        folder = CORPUS_FOLDER / name
        if not folder.exists():
            print(f"Can't find {folder.relative_to(PROJECT_DIR)}. Check PERIODICALS "
                  "(and run 00_prepare_country_women.py).")
            return
        counts = count_words(folder)
        print(f"{name:20} {sum(counts.values()):>10,} words")
        per_periodical[name] = rates(counts)

    # All three: each periodical's rate counts equally (a word missing from one counts as 0)
    every_word = set().union(*per_periodical.values())
    combined = {word: sum(r.get(word, 0) for r in per_periodical.values()) / len(PERIODICALS)
                for word in every_word}

    columns = {name: top(r, lambda w: w not in stopwords, TOP_N) for name, r in per_periodical.items()}
    columns["all three (equal weight)"] = top(combined, lambda w: w not in stopwords, TOP_N)

    print(f"\nMost common words without stopwords, per {RATE_PER:,} words:\n")
    print_table(columns, TOP_N)

    if SHOW_REMOVED:
        removed = top(combined, lambda w: w in stopwords, SHOW_REMOVED)
        print(f"\nThe {SHOW_REMOVED} most common words the stopword list took out "
              f"(all three, per {RATE_PER:,} words):")
        print("  " + ", ".join(f"{word} {rate:.1f}" for word, rate in removed))


if __name__ == "__main__":
    main()
