"""TrOCR handwriting backend. Skipped when the model has not been downloaded."""
import cv2
import numpy as np
import pytest

from gradify.processing.trocr import TrOCRRecognizer, Vocab, _byte_decoder, model_dir

needs_model = pytest.mark.skipif(not TrOCRRecognizer("small").available(),
                                 reason="run `python -m gradify.processing.trocr --download small` first")


def test_byte_decoder_is_a_full_inverse_table():
    bd = _byte_decoder()
    assert len(bd) == 256 and sorted(bd.values()) == list(range(256))
    assert bd["Ġ"] == 32  # GPT-2 encodes a space as Ġ


@needs_model
def test_vocab_decodes_sentencepiece_pieces():
    v = Vocab(model_dir("small") / "tokenizer.json")
    the = next(i for i, p in v.pieces.items() if p == "\u2581the")
    assert v.decode([2, the]) == "the"  # special tokens dropped, word-start marker becomes a space


def _render(text: str) -> np.ndarray:
    img = np.full((70, 40 + 30 * len(text)), 255, np.uint8)
    cv2.putText(img, text, (15, 50), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.4, 0, 2, cv2.LINE_AA)
    return img


@needs_model
def test_reads_a_written_word_and_respects_letter_constraint():
    r = TrOCRRecognizer("small")
    out = r.recognize(_render("water"), "text")
    assert out is not None and out.text.lower().strip(" .") == "water"
    letter = r.recognize(_render("B"), "letter")
    assert letter is not None and letter.text and all(c.isalpha() or c == " " for c in letter.text)


def test_trocr_is_not_used_for_numbers():
    assert "number" not in TrOCRRecognizer.kinds
