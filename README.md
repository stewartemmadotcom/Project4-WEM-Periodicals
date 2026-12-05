# Word Embeddings: Lesbian and Rural Periodicals

Train word2vec models on three periodicals together, using the scripts from
`lc-word-embeddings` as a template:

| Folder | Periodical | Issues | Words |
|---|---|---|---|
| `corpus/country-women` | *Country Women* (1972–79) | 31 | ~1.29 million |
| `corpus/lesbian-connection` | *Lesbian Connection* (1974–89) | 78 | ~1.49 million |
| `corpus/maize` | *Maize* (1983–98) | 54 | ~0.95 million |

| Script | What it does | What you change |
|---|---|---|
| `00_prepare_country_women.py` | Cleans `raw/country-women/` into `corpus/country-women/` | `KEEP_WORDS`, `DROP` |
| `01_train_model.py` | Trains a model on one folder of text | `CORPUS_FOLDER`, `MODEL_NAME` |
| `02_explore_model.py` | Nearest words, a semantic field, a 2D plot | `MODEL_NAME`, `WORD`, `SEED_WORDS` |
| `03_align_models.py` | Aligns the per-periodical models so they can be compared | `MODEL_NAMES` |
| `04_explore_change.py` | Traces one word across the periodicals | `WORD`, `MODEL_NAMES` |
| `05_gender_and_a_word.py` | Which words near a target word lean toward women vs. men | `MODEL_NAME`, `TARGET` |
| `07_word_frequencies.py` | The most common words in each periodical, without stopwords, per 10,000 words | `KEEP_WORDS`, `EXTRA_STOPWORDS` |
| `08_stability_test.py` | Trains each model several times per setting and measures how much the neighbors change | `TEST_WORDS`, `RUNS`, `SETTINGS` |

## Where the texts came from

- `corpus/lesbian-connection/`: copies of `lc-word-embeddings/lc-clean/1974-1989/`, already cleaned.
  `LC-1974-08.txt` is really the February 1985 issue (Vol. VII, no. 5): a 10th-anniversary reprint of
  parts of Vol. I, nos. 1-2 (Oct. and Dec. 1974) and the August 3, 1974 announcement letter, with a
  1985 introduction and back matter. The original 1974 issues aren't in the corpus.
- `corpus/maize/`: copies of `maize-word-embeddings/maize-clean/` (both periods, 1983-1989 and
  1990-1998), already cleaned. 54 of issues #1-59: #10, #23, #36 and #40 were added from Gale in
  November 2026; #41, #47, #48, #50 and #52 are missing (Gale's run stops at #40). `00_prepare_corpus.py`
  in maize-word-embeddings leaves out Gale's citation page and #26's repeated scan of pp. 1-7.
- `raw/country-women/`: copies of `country-women-ocr/combined/`, the Gemini OCR. `00` cleans
  them into `corpus/country-women/` in the same layout as the other two (one paragraph per
  line, blank lines between).

They're copies: re-OCRing or re-cleaning in the original folders doesn't change them. Copy the
new files over and rerun `00` if that happens.

## Setup (done once)

Needs Python 3.13 (gensim doesn't support 3.14 yet). The `venv` is already set up:

```bash
python3.13 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Running it

1. `python 00_prepare_country_women.py`. It also prints the size of each periodical.
2. `python 01_train_model.py`. The default trains one pooled model, `all`, on everything in `corpus/`.
3. `python 02_explore_model.py` and `05_gender_and_a_word.py` on `all`.
4. To compare the periodicals, train one model per folder with 01 (`CORPUS_FOLDER` =
   `corpus/maize`, `MODEL_NAME` = `maize`, and so on), then run `03_align_models.py` and
   `04_explore_change.py`.

## Running the site

From this folder, with this folder's venv active:

```bash
cd ~/Desktop/WEM-Periodicals
source venv/bin/activate
flask --app site/app run --debug
```

Then open http://127.0.0.1:5000. Press Ctrl+C in the terminal to stop it.

- Check that `which flask` points into `WEM-Periodicals/venv`, not a venv in another folder.
- `--debug` reloads the site when you save a file and shows detailed error pages. Use it only on your own computer.
- The site reads the aligned models (from `03`) and `data/paragraphs.sqlite` (from `06`). After retraining, rerun 03 for each
  window and 06 once, or those pages will show the old data.

## Things to keep in mind

- **The sources differ in size.** Maize is the smallest (about 0.95 million words, against 1.29 and 1.49 million), so the
  pooled model leans toward LC's and Country Women's usage. The per-periodical Maize model will have
  the smallest vocabulary. Use the same settings for every model you compare.
- **They differ in time too.** Country Women (1972–79) overlaps LC (1974–89) in the 1970s,
  and Maize (1983–98) overlaps LC in the 1980s, but Country Women and Maize never overlap, and
  most of Maize (32 of 54 issues) is from the 1990s. A difference between periodicals may be a
  difference between decades, not between magazines.
- **They differ in OCR.** LC and Country Women were OCR'd with Gemini, Maize with Claude (and
  Tesseract for a few pages). Country Women has many `[illegible]` spots (about 9,400), which
  00 drops; check the neighbors for OCR fragments.
- **Repeated material** (mastheads, subscription blurbs, LC's contact listings) can pull the
  neighbors of words in it. The text reuse scripts can find it if it gets in the way.
- **41 Country Women pages are Tesseract OCR**, not Gemini (pages Gemini refused, 22 of them in
  `CountryWomen-undated-v1-no3`). They keep printed line breaks and are rougher; see
  `country-women-ocr/ocr-results/<issue>/tesseract-log.csv`.
- **Results change a little every time you train.**
