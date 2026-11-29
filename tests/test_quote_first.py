"""experiments/post/quote_first.py: facts are read line by line from what the model writes, kept only when they appear
word for word in the given paragraphs, and written back in one layout."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "post"))
from quote_first import facts_block, quotes_of, sentences, verbatim  # noqa: E402


def test_quotes_are_read_line_by_line():
    text = ' - "The model was trained for 3 days on 8 GPUs."\n2. It uses a vocabulary of 30,522 tokens.\nshort\n* “Another quoted fact of enough length.”'
    assert quotes_of(text) == ["The model was trained for 3 days on 8 GPUs.", "It uses a vocabulary of 30,522 tokens.",
                               "Another quoted fact of enough length."]


def test_only_word_for_word_quotes_are_kept():
    head = "We trained the model   for 3 days on 8 GPUs.\n\nThe vocabulary has 30,522 tokens."
    qs = ["We trained the model for 3 days on 8 GPUs.", "The vocabulary has 40,000 tokens in all."]
    assert verbatim(qs, head) == qs[:1]                              # spacing and case do not matter, words do


def test_layout_and_sentences():
    assert facts_block([]) == " none"
    assert facts_block(["a fact"]) == '\n- "a fact"'
    s = sentences(["First sentence is long enough here. Short. Third sentence is also long enough."])
    assert s == ["First sentence is long enough here.", "Third sentence is also long enough."]
