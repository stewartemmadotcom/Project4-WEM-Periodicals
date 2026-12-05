"""
Paragraph lookups for the Context page
======================================

Reads data/paragraphs.sqlite, built by 06_build_index.py. Words were split
there with wem_common.tokenize, the same way the models were trained, so a
search here finds exactly the occurrences the models learned from.
"""

import sqlite3
from pathlib import Path

from wem_common import WORD, normalize

PROJECT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = PROJECT_DIR / "data" / "paragraphs.sqlite"

PER_PAGE = 25

# Sort order: periodical (in date order), then issue (file name), then paragraph.
# Each periodical's file names already sort chronologically, undated issues last.
ORDER = """CASE periodical WHEN 'country-women' THEN 1 WHEN 'lesbian-connection' THEN 2
           ELSE 3 END, issue, para_num"""


def available():
    return DB_PATH.exists()


def _connect():
    # Read-only: the site never changes the index
    db = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def search(word, with_word, periodicals, page):
    """Paragraphs containing `word` (and `with_word`, if given, in the same
    paragraph), in the chosen periodicals.

    Returns {"counts": {periodical: paragraphs}, "total": int,
             "rows": [paragraph rows for this page], "pages": int}."""
    marks = ",".join("?" * len(periodicals))
    where = f"w.word = ? AND p.periodical IN ({marks})"
    args = [word, *periodicals]
    if with_word:
        where += " AND p.id IN (SELECT paragraph_id FROM words WHERE word = ?)"
        args.append(with_word)

    with _connect() as db:
        counts = {row["periodical"]: row["n"] for row in db.execute(
            f"SELECT p.periodical, COUNT(*) AS n FROM paragraphs p "
            f"JOIN words w ON w.paragraph_id = p.id WHERE {where} GROUP BY p.periodical", args)}
        total = sum(counts.values())
        rows = db.execute(
            f"SELECT p.* FROM paragraphs p JOIN words w ON w.paragraph_id = p.id "
            f"WHERE {where} ORDER BY {ORDER} LIMIT ? OFFSET ?",
            [*args, PER_PAGE, (page - 1) * PER_PAGE]).fetchall()
    return {"counts": counts, "total": total, "rows": rows,
            "pages": max(1, -(-total // PER_PAGE))}


def issue(periodical, issue_name):
    """Every paragraph of one issue, in order (an empty list if there's no such issue)."""
    with _connect() as db:
        return db.execute("SELECT * FROM paragraphs WHERE periodical = ? AND issue = ? "
                          "ORDER BY para_num", (periodical, issue_name)).fetchall()


def highlight(text, words):
    """Split a paragraph into pieces for the template: [(text, mark), ...], where
    mark is 1 for the first search word, 2 for the second, None otherwise.
    Words are found with the same pattern as training, so the highlights are
    exactly the occurrences the search matched."""
    lowered = normalize(text)
    if len(lowered) != len(text):        # rare characters change length when lowercased
        return [(text, None)]
    pieces, last = [], 0
    for match in WORD.finditer(lowered):
        if match.group() in words:
            if match.start() > last:
                pieces.append((text[last:match.start()], None))
            pieces.append((text[match.start():match.end()], words.index(match.group()) + 1))
            last = match.end()
    pieces.append((text[last:], None))
    return pieces


# --- Second-order evidence: shared contexts weighted by PPMI ------------------------
#
# Two words are similar in the model when they appear in similar surroundings.
# Here we look at those surroundings directly. For each word, count the words
# within WINDOW positions of it (its "contexts"), weight each context by positive
# pointwise mutual information (PPMI), and compare the two words' weighted
# context lists with cosine similarity. The cosine splits into one contribution
# per shared context word, so we can list which shared surroundings carry it.
#
# Skip-gram word2vec is closely related to this table (Levy & Goldberg 2014),
# but not identical: the model also generalizes through chains of similar words,
# shrinks its window at random, and down-samples very frequent words. So this is
# evidence for a similarity in the text, not a readout of the model's reasoning.

import math                                  # noqa: E402
from collections import Counter              # noqa: E402

DEFAULT_WINDOW = 5  # words on each side; the site passes in the selected training window
SMOOTHING = 0.75  # context counts are raised to this power (Levy, Goldberg & Dagan 2015)
CHUNK = 1000      # 01 splits paragraphs into 1,000-word pieces; windows don't cross them
DEFAULT_MIN_COUNT = 5
LINES_SHOWN = 25


def _vocab_counts():
    """{periodical: Counter of every word's count}, plus the smoothed total
    sum(count ** SMOOTHING) for each periodical. Loaded once, at startup."""
    counts, smoothed_totals = {}, {}
    if not available():
        return counts, smoothed_totals
    with _connect() as db:
        for row in db.execute("SELECT periodical, word, count FROM vocab"):
            counts.setdefault(row["periodical"], Counter())[row["word"]] = row["count"]
    for periodical, counter in counts.items():
        smoothed_totals[periodical] = sum(c ** SMOOTHING for c in counter.values())
    return counts, smoothed_totals


VOCAB, SMOOTHED_TOTALS = _vocab_counts()


def _windows(tokens, window):
    """Yield (index, start, end) for every word: the positions within `window` of
    it, never crossing a 1,000-word chunk boundary (as in training)."""
    for chunk_start in range(0, len(tokens), CHUNK):
        chunk_end = min(chunk_start + CHUNK, len(tokens))
        for i in range(chunk_start, chunk_end):
            yield i, max(chunk_start, i - window), min(chunk_end, i + window + 1)


def _paragraphs_with(periodical, word):
    with _connect() as db:
        return db.execute(
            f"SELECT p.* FROM paragraphs p JOIN words w ON w.paragraph_id = p.id "
            f"WHERE w.word = ? AND p.periodical = ? ORDER BY {ORDER}", (word, periodical)).fetchall()


def context_counts(periodical, word, window):
    """Counter: how many times each word appears within `window` positions of `word`."""
    counts = Counter()
    for row in _paragraphs_with(periodical, word):
        tokens = row["tokens"].split()
        for i, start, end in _windows(tokens, window):
            if tokens[i] == word:
                counts.update(tokens[start:i] + tokens[i + 1:end])
    return counts


def ppmi(periodical, counts):
    """Turn a word's context counts into PPMI weights:
       PMI = log( P(word, context) / (P(word) * P_smoothed(context)) ), negatives -> 0."""
    total = sum(counts.values())
    vocab, smoothed_total = VOCAB[periodical], SMOOTHED_TOTALS[periodical]
    weights = {}
    for context, n in counts.items():
        p_context = vocab[context] ** SMOOTHING / smoothed_total
        value = math.log(n / (total * p_context))
        if value > 0:
            weights[context] = value
    return weights


def pair(periodical, a, b, min_count, window):
    """Everything the "Two words" mode shows about words a and b in one periodical.

    Returns:
      "similarity":  cosine similarity of the two PPMI context lists (0 to 1)
      "contexts":    shared contexts near each word at least min_count times, by
                     contribution: [{"word", "weight_a", "weight_b", "near_a",
                     "near_b", "share"}, ...]   (share = % of the similarity)
      "listed_share": % of the similarity the listed contexts account for
      "hidden":      how many shared contexts min_count left out
    """
    counts_a, counts_b = context_counts(periodical, a, window), context_counts(periodical, b, window)
    weights_a, weights_b = ppmi(periodical, counts_a), ppmi(periodical, counts_b)
    norm = (math.sqrt(sum(v * v for v in weights_a.values())) *
            math.sqrt(sum(v * v for v in weights_b.values())))
    shared = set(weights_a) & set(weights_b)
    contributions = {c: weights_a[c] * weights_b[c] / norm for c in shared} if norm else {}
    similarity = sum(contributions.values())

    listed = [c for c in shared if counts_a[c] >= min_count and counts_b[c] >= min_count]
    listed.sort(key=lambda c: contributions[c], reverse=True)
    rows = [{"word": c, "weight_a": weights_a[c], "weight_b": weights_b[c],
             "near_a": counts_a[c], "near_b": counts_b[c],
             "share": 100 * contributions[c] / similarity} for c in listed]
    return {"similarity": similarity, "contexts": rows,
            "listed_share": sum(r["share"] for r in rows),
            "hidden": len(shared) - len(listed)}


def lines(periodical, word, window, near=None, limit=LINES_SHOWN, offset=0):
    """Concordance lines for `word`: `window` words each side, as in the original
    text. With `near`, only lines where that word falls inside the window.
    Returns (total number of lines, [line dicts for this page])."""
    found, total = [], 0
    for row in _paragraphs_with(periodical, word):
        tokens = row["tokens"].split()
        spans = None
        for i, start, end in _windows(tokens, window):
            if tokens[i] != word:
                continue
            surrounding = tokens[start:i] + tokens[i + 1:end]
            if near and near not in surrounding:
                continue
            total += 1
            if offset < total <= offset + limit:
                if spans is None:
                    spans = _token_spans(row["text"], len(tokens))
                found.append(_line(row, spans, i, start, end, near))
    return total, found


def _token_spans(text, expected):
    """Character positions of each word in the paragraph text (None if the
    text can't be matched up word for word)."""
    lowered = normalize(text)
    spans = [m.span() for m in WORD.finditer(lowered)]
    return spans if len(lowered) == len(text) and len(spans) == expected else None


def _line(row, spans, i, start, end, near):
    """One concordance line: the text before, the word, the text after."""
    line = {"periodical": row["periodical"], "issue": row["issue"], "para_num": row["para_num"]}
    text = row["text"]
    if spans is None:   # fall back to the words alone
        tokens = row["tokens"].split()
        line.update(left=" ".join(tokens[start:i]), word=tokens[i], right=" ".join(tokens[i + 1:end]))
    else:
        line.update(left=text[spans[start][0]:spans[i][0]],
                    word=text[spans[i][0]:spans[i][1]],
                    right=text[spans[i][1]:spans[end - 1][1]])
    line["left_pieces"] = highlight(line["left"], [near]) if near else [(line["left"], None)]
    line["right_pieces"] = highlight(line["right"], [near]) if near else [(line["right"], None)]
    return line
