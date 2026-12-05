"""
The word embedding models, for the site
=======================================

Loads the three periodicals' aligned models for every training window
(models/window-<N>/aligned/) once, when the site starts, and answers
questions about them. Every function takes the window first. The functions here are the
calculations from 02_explore_model.py, rewritten to return their results
instead of printing them.

Rotation (03_align_models.py) doesn't change distances within a model, so
the neighbors from these aligned files are the same as from the original
per-periodical models.
"""

from pathlib import Path

from gensim.models import KeyedVectors

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_FOLDER = PROJECT_DIR / "models"   # models/window-<N>/aligned/, one folder per training window

WINDOWS = [2, 5, 7, 10]   # training windows offered on the site
DEFAULT_WINDOW = 5

MODEL_KEYS = ["country-women", "lesbian-connection", "maize"]

# Loaded once, when the site starts: {5: {"country-women": KeyedVectors, ...}, 2: {...}, ...}
MODELS = {window: {key: KeyedVectors.load(str(MODEL_FOLDER / f"window-{window}" / "aligned" / f"{key}.kv"))
                   for key in MODEL_KEYS}
          for window in WINDOWS}


def count(window, key, word):
    """How many times `word` appears in that periodical's training text
    (None if it isn't in the vocabulary)."""
    kv = MODELS[window][key]
    return kv.get_vecattr(word, "count") if word in kv else None


def nearest_words(window, key, word, n):
    """The n words closest to one word (02, part 1).
    Returns {"found": bool, "count": int or None, "rows": [(word, score), ...]}."""
    kv = MODELS[window][key]
    if word not in kv:
        return {"found": False, "count": None, "rows": []}
    return {"found": True, "count": count(window, key, word), "rows": kv.most_similar(word, topn=n)}


def nearest_to_several(window, key, seeds, n):
    """Average several seed words into one vector and find what's near it (02, part 2).
    Seeds missing from this periodical's vocabulary are skipped and listed.
    Returns {"used": [...], "missing": [...], "rows": [(word, score), ...]}."""
    kv = MODELS[window][key]
    used = [w for w in seeds if w in kv]
    missing = [w for w in seeds if w not in kv]
    rows = kv.most_similar(positive=used, topn=n) if used else []
    return {"used": used, "missing": missing, "rows": rows}


# --- Comparing across periodicals (04_explore_change.py) -----------------------

import numpy as np   # noqa: E402

# The pairs that get a distance: consecutive periodicals in date order, then
# first to last (as in script 04).
PAIRS = [("country-women", "lesbian-connection"),
         ("lesbian-connection", "maize"),
         ("country-women", "maize")]

# The baseline compares a word's distance with words used this often in BOTH
# periodicals of a pair (COMPARE_MIN_COUNT in script 04).
COMPARE_MIN_COUNT = 200


def cosine_distance(a, b):
    """0 = pointing the same way (no change); higher = more change.
    The aligned vectors all have length 1, so this is 1 - their dot product
    (the same calculation as script 04)."""
    return 1 - float(a @ b)


def _baseline_distances(window, first, last):
    """The distances of every common word between two periodicals, sorted.
    Computed once, when the site starts, so each search stays fast."""
    a, b = MODELS[window][first], MODELS[window][last]
    common = [w for w in a.index_to_key if w in b
              and a.get_vecattr(w, "count") >= COMPARE_MIN_COUNT
              and b.get_vecattr(w, "count") >= COMPARE_MIN_COUNT]
    return np.sort([cosine_distance(a[w], b[w]) for w in common])


# {window: {pair: sorted distances}}
BASELINES = {window: {pair: _baseline_distances(window, *pair) for pair in PAIRS}
             for window in WINDOWS}


def compare(window, word, n):
    """Everything the Compare page shows for one word.

    Returns:
      "present":   the periodicals whose vocabulary has the word
      "counts":    {key: count or None}
      "neighbors": {key: [(neighbor, score, shared_in), ...]} for present periodicals,
                   where shared_in = how many of the shown lists include that neighbor
      "pairs":     [{"first", "last", "distance", "moved_more_than", "common"}, ...]
                   for each pair where both periodicals have the word
    """
    present = [key for key in MODEL_KEYS if word in MODELS[window][key]]
    counts = {key: count(window, key, word) for key in MODEL_KEYS}

    lists = {key: MODELS[window][key].most_similar(word, topn=n) for key in present}
    shown = {key: {w for w, _ in rows} for key, rows in lists.items()}
    neighbors = {key: [(w, score, sum(w in s for s in shown.values())) for w, score in rows]
                 for key, rows in lists.items()}

    pairs = []
    for first, last in PAIRS:
        if first in present and last in present:
            d = cosine_distance(MODELS[window][first][word], MODELS[window][last][word])
            baseline = BASELINES[window][(first, last)]
            pairs.append({
                "first": first, "last": last, "distance": d,
                # what share of common words moved less than this one (script 04)
                "moved_more_than": float(np.mean(baseline < d) * 100),
                "common": len(baseline),
            })

    return {"present": present, "counts": counts, "neighbors": neighbors, "pairs": pairs}


# --- Plot coordinates (step 4) ---------------------------------------------------
# Flattening 100 dimensions to 2 with PCA, as in scripts 02 and 04. Python only
# works out the x/y positions; Plotly draws them in the browser (static/plots.js).

from sklearn.decomposition import PCA   # noqa: E402

PATH_NEIGHBORS = 25   # neighbors drawn per periodical on the Compare path plot (PLOT_NEIGHBORS in 04)


def _flatten(vectors):
    """PCA: the 2 directions that spread these vectors out the most."""
    return PCA(n_components=2).fit_transform(np.array(vectors))


def _padded_range(values, share=0.12):
    low, high = float(np.min(values)), float(np.max(values))
    pad = (high - low) * share or 1.0
    return [low - pad, high + pad]


def neighbor_plots(window, results, query_words):
    """Coordinates for the Plot tab on the Neighbors page.

    results:      {key: result} from nearest_words or nearest_to_several
    query_words:  {key: [the search word] or [the seeds used in that periodical]}

    With more than one periodical, ONE PCA is fitted on every point from all of
    them (the search words plus every shown neighbor), so the plots share axes
    and positions can be compared. With one periodical, it gets its own PCA.

    Returns {"plots": {key: {x, y, labels, kinds, scores}}, "xrange", "yrange"},
    or None if there is nothing to plot.
    """
    points = []   # (key, word, kind, score)
    for key, result in results.items():
        for word in query_words.get(key, []):
            points.append((key, word, "query", None))
        for word, score in result["rows"]:
            points.append((key, word, "neighbor", score))
    if len(points) < 3:
        return None

    # Each word's vector comes from its own periodical's (aligned) model
    xy = _flatten([MODELS[window][key][word] for key, word, _, _ in points])

    plots = {}
    for (key, word, kind, score), (x, y) in zip(points, xy):
        plot = plots.setdefault(key, {"x": [], "y": [], "labels": [], "kinds": [], "scores": []})
        plot["x"].append(float(x)); plot["y"].append(float(y))
        plot["labels"].append(word); plot["kinds"].append(kind)
        plot["scores"].append(None if score is None else round(float(score), 3))
    return {"plots": plots, "xrange": _padded_range(xy[:, 0]), "yrange": _padded_range(xy[:, 1])}


def path_plot(window, word):
    """Coordinates for the path plot on the Compare page (04's plot_path).

    The word's position in each periodical (in date order) plus each
    periodical's PATH_NEIGHBORS nearest neighbors, all flattened by one PCA.
    A neighbor shared by several periodicals is drawn once, at its position in
    the first periodical that lists it (as in script 04).
    """
    present = [key for key in MODEL_KEYS if word in MODELS[window][key]]
    if len(present) < 2:
        return None

    vectors = [MODELS[window][key][word] for key in present]
    neighbors, seen = [], set()
    for key in present:
        for neighbor, _ in MODELS[window][key].most_similar(word, topn=PATH_NEIGHBORS):
            if neighbor not in seen:
                seen.add(neighbor)
                neighbors.append(neighbor)
                vectors.append(MODELS[window][key][neighbor])

    xy = _flatten(vectors)
    return {
        "word": word,
        "steps": [{"key": key, "x": float(x), "y": float(y)} for key, (x, y) in zip(present, xy)],
        "neighbors": {"labels": neighbors,
                      "x": [float(v) for v in xy[len(present):, 0]],
                      "y": [float(v) for v in xy[len(present):, 1]]},
    }


# --- Semantic axis (step 6, after 05_gender_and_a_word.py) ---------------------------
#
# An axis is a direction in the model: the average of pole A's seed vectors minus
# the average of pole B's (two poles), or minus the average of the periodical's
# common vocabulary (one pole against the baseline). A word's score is the cosine
# between its vector and that direction: + leans toward pole A, - toward pole B
# (or, with the baseline, toward the periodical's ordinary vocabulary).
#
#   separate: each periodical's axis is built from its own vectors
#   shared:   one axis, built from all three periodicals' (aligned) vectors together

AXIS_MIN_COUNT = 50   # words in the automatic lists must appear this often (MIN_COUNT in 05)
AXIS_SHOW = 20        # words listed toward each end (SHOW in 05)
TARGET_NEAR_DEFAULT = 100   # with a target word: how many of its nearest neighbors to sort by lean
TARGET_NEAR_MAX = 300


def _unit(v):
    return v / np.linalg.norm(v)


def _common_words(window, key):
    kv = MODELS[window][key]
    return [w for w in kv.index_to_key if kv.get_vecattr(w, "count") >= AXIS_MIN_COUNT]


# The baseline: each periodical's average common word, computed once
BASELINE = {window: {key: np.mean([_unit(MODELS[window][key][w]) for w in _common_words(window, key)], axis=0)
                     for key in MODEL_KEYS}
            for window in WINDOWS}


def _pole_vectors(window, key, seeds):
    return [_unit(MODELS[window][key][w]) for w in seeds if w in MODELS[window][key]]


def axis_directions(window, pole_a, pole_b, shared):
    """{key: direction (length 1) or None if a pole has no seeds in that periodical}.
    pole_b = None means one pole against the baseline."""
    def direction(a_vectors, b_mean):
        if not a_vectors or b_mean is None:
            return None
        return _unit(np.mean(a_vectors, axis=0) - b_mean)

    def b_mean_for(keys):
        if pole_b is None:
            return np.mean([BASELINE[window][k] for k in keys], axis=0)
        b = [v for k in keys for v in _pole_vectors(window, k, pole_b)]
        return np.mean(b, axis=0) if b else None

    if shared:
        a = [v for k in MODEL_KEYS for v in _pole_vectors(window, k, pole_a)]
        d = direction(a, b_mean_for(MODEL_KEYS))
        return {key: d for key in MODEL_KEYS}
    return {key: direction(_pole_vectors(window, key, pole_a), b_mean_for([key])) for key in MODEL_KEYS}


def axis(window, pole_a, pole_b, shared, place, target=None, near_n=TARGET_NEAR_DEFAULT):
    """Everything the Axis page shows.

    Returns:
      "seeds":    [{"word", "pole", "counts": {key: count or None}}, ...]
      "placed":   {key: [(word, score or None), ...]} for the words to place
      "toward_a", "toward_b": {key: [(word, score), ...]}: the AXIS_SHOW common words
                  furthest toward each end (seeds left out)
      "missing_axis": periodicals where a pole had no seeds, so no axis

    With a target word (as in script 05), also:
      "target":      the target word
      "target_info": {key: {"count", "score"} or None if it isn't in that vocabulary}
      "near":        {key: [(word, closeness, score), ...]}: the target's near_n nearest
                     common words (seeds and the target left out), closest first
      "near_a", "near_b": {key: [(word, score), ...]}: the AXIS_SHOW of those leaning
                     furthest toward each end
    """
    directions = axis_directions(window, pole_a, pole_b, shared)
    seeds = [{"word": w, "pole": pole, "counts": {k: count(window, k, w) for k in MODEL_KEYS}}
             for pole, words in (("A", pole_a), ("B", pole_b or [])) for w in words]
    seed_set = set(pole_a) | set(pole_b or [])

    placed, toward_a, toward_b, missing_axis = {}, {}, {}, []
    target_info, near, near_a, near_b = {}, {}, {}, {}
    for key in MODEL_KEYS:
        d = directions[key]
        if d is None:
            missing_axis.append(key)
            continue
        kv = MODELS[window][key]
        placed[key] = [(w, float(_unit(kv[w]) @ d) if w in kv else None) for w in place]
        words = [w for w in _common_words(window, key) if w not in seed_set]
        vectors = np.array([_unit(kv[w]) for w in words])
        scores = vectors @ d
        order = np.argsort(scores)
        toward_a[key] = [(words[i], float(scores[i])) for i in order[::-1][:AXIS_SHOW]]
        toward_b[key] = [(words[i], float(scores[i])) for i in order[:AXIS_SHOW]]

        if target:
            if target not in kv:
                target_info[key] = None
                continue
            t = _unit(kv[target])
            target_info[key] = {"count": count(window, key, target), "score": float(t @ d)}
            closeness = vectors @ t
            closest = [i for i in np.argsort(-closeness) if words[i] != target][:near_n]
            rows = [(words[i], float(closeness[i]), float(scores[i])) for i in closest]
            near[key] = rows
            by_score = sorted(rows, key=lambda r: r[2])
            near_a[key] = [(w, s) for w, _, s in by_score[::-1][:AXIS_SHOW]]
            near_b[key] = [(w, s) for w, _, s in by_score[:AXIS_SHOW]]

    return {"seeds": seeds, "placed": placed, "toward_a": toward_a,
            "toward_b": toward_b, "missing_axis": missing_axis,
            "target": target, "target_info": target_info,
            "near": near, "near_a": near_a, "near_b": near_b}


# --- Adding and subtracting words (vector arithmetic) ---------------------------------

def add_and_subtract(window, key, plus, minus, n):
    """The n words closest to (the words in `plus`) minus (the words in `minus`).

    gensim's standard method ("3CosAdd"): every word's vector is scaled to length 1,
    the `plus` vectors are added, the `minus` vectors subtracted, and the words
    closest to the result are listed. They are similar to the added words AND
    dissimilar to the subtracted ones. The typed words themselves are left out.
    Words missing from this periodical's vocabulary are skipped and listed.
    Returns {"plus": [...], "minus": [...], "missing": [...], "rows": [(word, score), ...]}."""
    kv = MODELS[window][key]
    used_plus = [w for w in plus if w in kv]
    used_minus = [w for w in minus if w in kv]
    missing = [w for w in plus + minus if w not in kv]
    rows = kv.most_similar(positive=used_plus, negative=used_minus, topn=n) if used_plus else []
    return {"plus": used_plus, "minus": used_minus, "missing": missing, "rows": rows}
