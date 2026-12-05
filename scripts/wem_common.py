"""
Shared definitions for the scripts and the site
===============================================

What counts as a word. 00_prepare_country_women.py, 01_train_model.py,
06_build_index.py and the Flask site all import this, so the models, the
paragraph index and the search box split text the same way. Change it here
and every one of them changes together (then retrain with 01 and rebuild
the index with 06).
"""

import re

# A "word" is a run of letters, optionally joined by an apostrophe or hyphen
# (so "women's" and "self-control" stay whole). Numbers are dropped.
WORD = re.compile(r"[a-z]+(?:['-][a-z]+)*")

# Curly apostrophes count as straight ones, so "women’s" is one word, "women's",
# not "women" + "s". Each is swapped for a single character, so the text keeps its
# length and the site can still find each word's position in the original text.
APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'"})


def normalize(text):
    """Lowercase the text and straighten curly apostrophes (same length as `text`)."""
    return text.lower().translate(APOSTROPHES)


def tokenize(text):
    """Lowercase the text and split it into words."""
    return WORD.findall(normalize(text))
