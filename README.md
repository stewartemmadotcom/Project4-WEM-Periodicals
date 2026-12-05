# Word Embeddings: Lesbian and Rural Periodicals

word2vec models of three periodicals, and a Flask site for exploring and comparing them:

| Folder | Periodical | Issues | Words |
|---|---|---|---|
| `corpus/country-women` | *Country Women* (1972–79) | 31 | ~1.29 million |
| `corpus/lesbian-connection` | *Lesbian Connection* (1974–89) | 78 | ~1.49 million |
| `corpus/maize` | *Maize* (1983–98) | 54 | ~0.95 million |

## What's here

```
scripts/    the numbered scripts (run them from the project folder) and wem_common.py
site/       the Flask site
```

Not in the repository (see `.gitignore`): the periodical texts (`corpus/`, `raw/`), which come from
JSTOR and archive scans and can't be shared publicly, and everything the scripts build from them
(`models/`, `data/`, `plots/`, `stability/`).

| Script | What it does | What you change |
|---|---|---|
| `00_prepare_country_women.py` | Cleans `raw/country-women/` into `corpus/country-women/` | `KEEP_WORDS`, `DROP` |
| `01_train_model.py` | Trains a model on one folder of text | `CORPUS_FOLDER`, `MODEL_NAME`, `WINDOW` |
| `02_explore_model.py` | Nearest words, a semantic field, a 2D plot | `MODEL_NAME`, `WORD`, `SEED_WORDS` |
| `03_align_models.py` | Aligns the per-periodical models so they can be compared | `MODEL_NAMES`, `WINDOW` |
| `04_explore_change.py` | Traces one word across the periodicals | `WORD`, `MODEL_NAMES` |
| `05_gender_and_a_word.py` | Which words near a target word lean toward women vs. men | `MODEL_NAME`, `TARGET` |
| `06_build_index.py` | Builds the paragraph index the site's Context page reads | |
| `07_word_frequencies.py` | The most common words in each periodical, without stopwords, per 10,000 words | `KEEP_WORDS`, `EXTRA_STOPWORDS` |
| `08_stability_test.py` | Trains each model several times per setting and measures how much the neighbors change | `TEST_WORDS`, `RUNS`, `SETTINGS` |

`wem_common.py` defines what counts as a word; the scripts and the site all use it, so the models,
the paragraph index and the site's search box split text the same way.

## Where the texts came from

The texts were transcribed and cleaned in separate projects, then copied into `corpus/` and `raw/`:

- *Lesbian Connection*: already cleaned. `LC-1974-08.txt` is really the February 1985 issue
  (Vol. VII, no. 5): a 10th-anniversary reprint of parts of Vol. I, nos. 1–2 (Oct. and Dec. 1974)
  and the August 3, 1974 announcement letter, with a 1985 introduction and back matter. The original
  1974 issues aren't in the corpus.
- *Maize*: already cleaned, both periods (1983–1989 and 1990–1998). 54 of issues #1–59: #41, #47,
  #48, #50 and #52 are missing. Gale's citation page and #26's repeated scan of pp. 1–7 were left out.
- *Country Women*: the OCR is in `raw/country-women/`; `00` cleans it into `corpus/country-women/` in
  the same layout as the other two (one paragraph per line, blank lines between).

## Setup (once)

Needs Python 3.13 (gensim doesn't support 3.14 yet).

```bash
python3.13 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Running the scripts

From the project folder, with the venv active:

1. `python scripts/00_prepare_country_women.py`. It also prints the size of each periodical.
2. `python scripts/01_train_model.py` once per periodical (set `CORPUS_FOLDER` and `MODEL_NAME` to
   `corpus/maize` and `maize`, and so on), and once per training window the site offers (2, 5, 7, 10).
   Models are saved to `models/window-<WINDOW>/`.
3. `python scripts/03_align_models.py` for each window.
4. `python scripts/06_build_index.py` once.
5. `02`, `04`, `05` and `07` explore the models and the texts; plots go to `plots/`.

## Running the site

```bash
source venv/bin/activate
flask --app site/app run --debug
```

Then open http://127.0.0.1:5000. Press Ctrl+C in the terminal to stop it.

- `--debug` reloads the site when you save a file and shows detailed error pages. Use it only on your own computer.
- The site reads the aligned models (from `03`) and `data/paragraphs.sqlite` (from `06`). After
  retraining, rerun 03 for each window and 06 once, or those pages will show the old data.

## Things to keep in mind

- **The sources differ in size.** Maize is the smallest (about 0.95 million words, against 1.29 and
  1.49 million), so its model has the smallest vocabulary. Use the same settings for every model you compare.
- **They differ in time too.** Country Women (1972–79) overlaps LC (1974–89) in the 1970s, and Maize
  (1983–98) overlaps LC in the 1980s, but Country Women and Maize never overlap, and most of Maize
  (32 of 54 issues) is from the 1990s. A difference between periodicals may be a difference between
  decades, not between magazines.
- **They differ in OCR.** LC and Country Women were OCR'd with Gemini, Maize with Claude (and
  Tesseract for a few pages). Country Women has many `[illegible]` spots (about 9,400), which 00
  drops; check the neighbors for OCR fragments.
- **41 Country Women pages are Tesseract OCR**, not Gemini (pages Gemini refused, 22 of them in
  `CountryWomen-undated-v1-no3`). They keep printed line breaks and are rougher.
- **Repeated material** (mastheads, subscription blurbs, LC's contact listings) can pull the
  neighbors of words in it.
- **Results change a little every time you train.** `08` measures how much.
