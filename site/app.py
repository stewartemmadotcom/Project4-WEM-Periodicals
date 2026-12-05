"""
The Lesbian Feminist Periodicals research site (Flask)
======================================================

Run it from the project folder, with the venv active:

    flask --app site/app run --debug

then open http://127.0.0.1:5000 in a browser. --debug reloads the site
whenever you save a file and shows detailed error pages. Use it only on
your own computer, never on a public server.

Pages: Neighbors, Compare, Context (needs scripts/06_build_index.py),
Semantic Axis, and About.
"""

import sys
from pathlib import Path

from flask import Flask, abort, redirect, render_template, request, url_for

# wem_common.py lives in scripts/, next to site/.
# Python only looks for imports in site/ by default, so add scripts/.
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "scripts"))

from wem_common import tokenize   # noqa: E402  (must come after the line above)
import wem                         # noqa: E402
import context as paragraphs       # noqa: E402  (site/context.py)

app = Flask(__name__)


# --- The three periodicals ----------------------------------------------------
# One entry per aligned model in models/window-<N>/aligned/. The pages use these names,
# dates and colors (colorblind-safe, after Okabe & Ito; the same as script 04's plots).

PERIODICALS = [
    {"key": "country-women", "name": "Country Women", "dates": "1972–79", "color": "#0072B2"},
    {"key": "lesbian-connection", "name": "Lesbian Connection", "dates": "1974–89", "color": "#B34700"},
    {"key": "maize", "name": "Maize", "dates": "1983–98", "color": "#00785A"},
]


@app.context_processor
def shared_values():
    """Make PERIODICALS, the training windows and the chosen window available in every template."""
    return {"periodicals": PERIODICALS, "windows": wem.WINDOWS, "window": read_window()}


def read_window():
    """The training window chosen in the URL (?window=2), else the default (5).
    It picks which set of models every page uses, and the Context page's window."""
    try:
        window = int(request.args.get("window", wem.DEFAULT_WINDOW))
    except ValueError:
        return wem.DEFAULT_WINDOW
    return window if window in wem.WINDOWS else wem.DEFAULT_WINDOW


# --- Pages --------------------------------------------------------------------

@app.route("/")
def home():
    return redirect(url_for("neighbors"))


# --- Neighbors settings ---------------------------------------------------------

DEFAULT_N = 15   # neighbors to show, as in script 02
MAX_N = 50       # the most anyone can ask for, to keep the page readable


def read_n(value, default=DEFAULT_N):
    """The "How many" box: a whole number from 1 to MAX_N, else the default."""
    try:
        return max(1, min(MAX_N, int(value)))
    except (TypeError, ValueError):
        return default


@app.route("/neighbors")
def neighbors():
    # Everything comes from the URL, e.g. /neighbors?word=land&periodical=all&n=15
    mode = request.args.get("mode")
    if mode not in ("field", "arith"):        # arith = "Add and subtract"
        mode = "word"
    periodical = request.args.get("periodical", "all")
    if periodical not in wem.MODEL_KEYS:
        periodical = "all"
    n = read_n(request.args.get("n"))
    word_box = request.args.get("word", "").strip()
    seeds_box = request.args.get("seeds", "").strip()
    add_box = request.args.get("add", "").strip()
    subtract_box = request.args.get("subtract", "").strip()

    view = "plot" if request.args.get("view") == "plot" else "list"   # the List / Plot tab

    keys = wem.MODEL_KEYS if periodical == "all" else [periodical]
    problem = None      # a message about what was typed
    results = None      # {periodical key: result}, once there's something to search
    query_words = {}    # {key: the words searched for, as they'll be highlighted on the plot}

    if mode == "word" and word_box:
        words = tokenize(word_box)
        if not words:
            problem = ("No word there: words are letters only. Numbers and "
                       "punctuation are dropped, as they were in training.")
        elif len(words) > 1:
            problem = ("Please type one word. For several words at once, "
                       "use “Several words”.")
        else:
            word = words[0]
            results = {key: wem.nearest_words(read_window(), key, word, n) for key in keys}
            query_words = {key: [word] for key in keys if results[key]["found"]}

    if mode == "field" and seeds_box:
        # Seeds are separated by commas; each piece must be one word
        seeds, not_single = [], []
        for piece in seeds_box.split(","):
            if not piece.strip():
                continue
            piece_words = tokenize(piece)
            if len(piece_words) == 1:
                seeds.append(piece_words[0])
            else:
                not_single.append(piece.strip())
        if not_single:
            problem = ("Separate the words with commas. These aren't single words: "
                       + ", ".join(f"“{p}”" for p in not_single))
        elif seeds:
            results = {key: wem.nearest_to_several(read_window(), key, seeds, n) for key in keys}
            query_words = {key: results[key]["used"] for key in keys}

    if mode == "arith" and (add_box or subtract_box):
        # Both boxes take comma-separated words; at least one word to add
        plus, bad_plus = word_list(add_box)
        minus, bad_minus = word_list(subtract_box)
        bad = bad_plus + bad_minus
        both = sorted(set(plus) & set(minus))
        if bad:
            problem = ("Separate the words with commas. These aren’t single words: "
                       + ", ".join(f"“{p}”" for p in bad))
        elif both:
            problem = "These words are in both boxes: " + ", ".join(both)
        elif not plus:
            problem = "Type at least one word to add."
        else:
            results = {key: wem.add_and_subtract(read_window(), key, plus, minus, n) for key in keys}
            query_words = {key: results[key]["plus"] for key in keys}

    # Plot coordinates, only when the Plot tab is open
    plot_data = None
    if results and view == "plot":
        plot_data = wem.neighbor_plots(
            read_window(),
            {key: r for key, r in results.items() if r["rows"]}, query_words)

    return render_template("neighbors.html", page="neighbors", mode=mode,
                           periodical=periodical, n=n, max_n=MAX_N,
                           word_box=word_box, seeds_box=seeds_box,
                           add_box=add_box, subtract_box=subtract_box,
                           problem=problem, results=results, view=view,
                           plot_data=plot_data,
                           word=(tokenize(word_box) or [""])[0])


COMPARE_DEFAULT_N = 10   # neighbors per periodical, as in script 04


@app.route("/compare")
def compare():
    # e.g. /compare?word=land&n=10
    word_box = request.args.get("word", "").strip()
    n = read_n(request.args.get("n"), default=COMPARE_DEFAULT_N)
    problem, word, result, path = None, "", None, None

    if word_box:
        words = tokenize(word_box)
        if not words:
            problem = ("No word there: words are letters only. Numbers and "
                       "punctuation are dropped, as they were in training.")
        elif len(words) > 1:
            problem = "Please type one word."
        else:
            word = words[0]
            result = wem.compare(read_window(), word, n)
            path = wem.path_plot(read_window(), word)

    names = {p["key"]: p["name"] for p in PERIODICALS}
    return render_template("compare.html", page="compare", word_box=word_box,
                           word=word, n=n, max_n=MAX_N, problem=problem,
                           result=result, names=names, path=path,
                           path_neighbors=wem.PATH_NEIGHBORS,
                           min_count=wem.COMPARE_MIN_COUNT)


def one_word(box):
    """Tokenize a search box that should hold one word: (word, problem message)."""
    words = tokenize(box)
    if not words:
        return None, ("No word there: words are letters only. Numbers and "
                      "punctuation are dropped, as they were in training.")
    if len(words) > 1:
        return None, "Please type one word in each box."
    return words[0], None


CONTEXTS_SHOWN = 30   # shared contexts listed before "show all"


def page_number_from(value):
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return 1


@app.route("/context")
def context():
    """Two modes:
      One word   /context?word=land&periodical=maize&view=paragraphs (or view=lines)
      Two words  /context?mode=pair&word=land&with=acres&periodical=maize&min=5&near=farm
    """
    if not paragraphs.available():
        return render_template("needs_index.html", page="context", title="Words in context")
    mode = "pair" if request.args.get("mode") == "pair" else "word"
    word_box = request.args.get("word", "").strip()
    with_box = request.args.get("with", "").strip()
    page_number = page_number_from(request.args.get("page"))
    problem, word, with_word, found, analysis = None, "", "", None, None

    if mode == "word":
        chosen = [k for k in request.args.getlist("periodical") if k in wem.MODEL_KEYS] or wem.MODEL_KEYS
        view = "lines" if request.args.get("view") == "lines" else "paragraphs"
        if word_box:
            word, problem = one_word(word_box)
        if word and view == "paragraphs":
            found = paragraphs.search(word, "", chosen, page_number)
            found["rows"] = [dict(row, pieces=paragraphs.highlight(row["text"], [word]))
                             for row in found["rows"]]
        elif word:
            # Concordance lines, one periodical after another, 50 per page
            per_page, skip, total, rows, counts = 50, (page_number - 1) * 50, 0, [], {}
            for key in chosen:
                n, page_rows = paragraphs.lines(key, word, read_window(), limit=max(0, per_page - len(rows)),
                                                offset=max(0, skip - total))
                counts[key] = n
                total += n
                rows += page_rows
            found = {"counts": counts, "total": total, "rows": rows,
                     "pages": max(1, -(-total // per_page))}
        return render_template("context.html", page="context", mode=mode, view=view,
                               word_box=word_box, word=word, chosen=chosen,
                               page_number=page_number, problem=problem, found=found)

    # --- Two words ---
    periodical = request.args.get("periodical", "")
    if periodical not in wem.MODEL_KEYS:
        periodical = wem.MODEL_KEYS[0]
    min_count = read_n(request.args.get("min"), default=paragraphs.DEFAULT_MIN_COUNT)
    near = request.args.get("near", "").strip().lower()
    show_all = request.args.get("show") == "all"

    if word_box or with_box:
        word, problem = one_word(word_box)
        if not problem:
            with_word, problem = one_word(with_box)
        if not problem and word == with_word:
            problem = "Please choose two different words."
        if not problem:
            missing = [w for w in (word, with_word) if wem.count(read_window(), periodical, w) is None]
            if missing:
                name = next(p["name"] for p in PERIODICALS if p["key"] == periodical)
                problem = (" and ".join(f"“{w}”" for w in missing)
                           + f" isn't in {name}'s vocabulary (fewer than 10 times there).")
    if word and with_word and not problem:
        analysis = paragraphs.pair(periodical, word, with_word, min_count, read_window())
        analysis["model_similarity"] = float(wem.MODELS[read_window()][periodical].similarity(word, with_word))
        analysis["total_listed"] = len(analysis["contexts"])
        if not show_all:
            analysis["contexts"] = analysis["contexts"][:CONTEXTS_SHOWN]
        # The two columns of concordance lines (all lines, or only those near `near`)
        analysis["lines_a"] = paragraphs.lines(periodical, word, read_window(), near=near or None)
        analysis["lines_b"] = paragraphs.lines(periodical, with_word, read_window(), near=near or None)

    return render_template("context.html", page="context", mode=mode,
                           word_box=word_box, with_box=with_box, word=word,
                           with_word=with_word, periodical=periodical,
                           min_count=min_count, near=near, show_all=show_all,
                           problem=problem, analysis=analysis,
                           lines_shown=paragraphs.LINES_SHOWN)


@app.route("/issue/<periodical>/<issue_name>")
def issue(periodical, issue_name):
    # The whole issue; ?p=12 highlights paragraph 12, ?word= and ?with= highlight words
    if periodical not in wem.MODEL_KEYS or not paragraphs.available():
        abort(404)
    rows = paragraphs.issue(periodical, issue_name)
    if not rows:
        abort(404)
    words = [w for w in (request.args.get("word", ""), request.args.get("with", "")) if w]
    try:
        current = int(request.args.get("p", 0))
    except ValueError:
        current = 0
    rows = [dict(row, pieces=paragraphs.highlight(row["text"], words)) for row in rows]
    name = next(p["name"] for p in PERIODICALS if p["key"] == periodical)
    return render_template("issue.html", page="context", periodical_name=name,
                           periodical=periodical, issue_name=issue_name, rows=rows,
                           current=current, word=request.args.get("word", ""),
                           with_word=request.args.get("with", ""))


def word_list(box):
    """A comma-separated box -> (list of single words, pieces that weren't single words)."""
    words, not_single = [], []
    for piece in box.split(","):
        if not piece.strip():
            continue
        piece_words = tokenize(piece)
        if len(piece_words) == 1:
            if piece_words[0] not in words:
                words.append(piece_words[0])
        else:
            not_single.append(piece.strip())
    return words, not_single


LABEL_MAX = 40   # longest pole label, in characters


def read_label(value):
    """A pole's label box: plain text, trimmed, at most LABEL_MAX characters ("" = no label)."""
    return " ".join((value or "").split())[:LABEL_MAX]


def read_near(value):
    """The "Neighbors to sort" box on the Axis page: 10 to TARGET_NEAR_MAX, else the default."""
    try:
        return max(10, min(wem.TARGET_NEAR_MAX, int(value)))
    except (TypeError, ValueError):
        return wem.TARGET_NEAR_DEFAULT


@app.route("/axis")
def axis():
    """e.g. /axis?poles=two&a=word1, word2&b=word3, word4&build=separate&place=word5, word6
    poles=baseline uses pole A against the periodical's average common word.
    a_label and b_label (optional) name the two ends of the axis on the page."""
    poles = "baseline" if request.args.get("poles") == "baseline" else "two"
    build = "shared" if request.args.get("build") == "shared" else "separate"
    a_box = request.args.get("a", "").strip()
    b_box = request.args.get("b", "").strip()
    place_box = request.args.get("place", "").strip()
    a_label = read_label(request.args.get("a_label"))
    b_label = read_label(request.args.get("b_label")) if poles == "two" else ""
    target_box = request.args.get("target", "").strip()
    near_n = read_near(request.args.get("near"))

    problems, result, target = [], None, None
    if target_box:
        target, problem = one_word(target_box)
        if problem:
            problems.append("Target word: " + problem)
    pole_a, bad_a = word_list(a_box)
    pole_b, bad_b = word_list(b_box) if poles == "two" else ([], [])
    place, bad_place = word_list(place_box)
    for bad in (bad_a, bad_b, bad_place):
        if bad:
            problems.append("Separate the words with commas. These aren’t single words: "
                            + ", ".join(f"“{p}”" for p in bad))
    both = set(pole_a) & set(pole_b)
    if both:
        problems.append("These words are in both poles: " + ", ".join(sorted(both)))

    ready = pole_a and (pole_b or poles == "baseline")
    if (a_box or b_box) and not ready and not problems:
        problems.append("Type at least one word for each pole."
                        if poles == "two" else "Type at least one word for the pole.")
    if ready and not problems:
        result = wem.axis(read_window(), pole_a, pole_b if poles == "two" else None, build == "shared", place,
                          target=target, near_n=near_n)

    return render_template("axis.html", page="axis", poles=poles, build=build,
                           a_box=a_box, b_box=b_box, place_box=place_box,
                           a_label=a_label, b_label=b_label, label_max=LABEL_MAX,
                           target_box=target_box, near_n=near_n,
                           pole_a=pole_a, pole_b=pole_b, place=place,
                           problems=problems, result=result,
                           min_count=wem.AXIS_MIN_COUNT)


@app.route("/about")
def about():
    return render_template("about.html", page="about")
