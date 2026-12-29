"""Arabic hamza normalization in MTLTokenizer preprocessing (issue #555).

Run with PYTHONPATH=src/chatterbox python -m unittest discover tests.
"""

import unittest

from models.tokenizers.tokenizer import MTLTokenizer, normalize_arabic_hamza


class ArabicHamzaTest(unittest.TestCase):
    def preprocess(self, text):
        # preprocess_text needs no instance state; skip __init__ downloads.
        tokenizer = MTLTokenizer.__new__(MTLTokenizer)
        return tokenizer.preprocess_text(text, language_id="ar")

    def test_hamza_alefs_become_plain_alef(self):
        self.assertEqual(
            self.preprocess("أهلا بكم أحب أن أرحب بكم وأتمنى لكم التوفيق"),
            "اهلا بكم احب ان ارحب بكم واتمنى لكم التوفيق",
        )
        self.assertEqual(self.preprocess("قرآن إسلام ٱلله"), "قران اسلام الله")

    def test_no_combining_hamza_marks_survive_nfkd(self):
        out = self.preprocess("أ إ آ ؤ ئ رئيس مؤمن")
        self.assertFalse(any(ord(c) in (0x653, 0x654, 0x655) for c in out))
        self.assertEqual(out, "ا ا ا و ي رييس مومن")

    def test_decomposed_input_is_normalized_too(self):
        self.assertEqual(normalize_arabic_hamza("\u0627\u0654هلا ر\u064a\u0654يس"), "اهلا رييس")

    def test_non_arabic_text_unchanged(self):
        self.assertEqual(normalize_arabic_hamza("Hello, café!"), "Hello, café!")
        self.assertEqual(self.preprocess("Hello"), "hello")


if __name__ == "__main__":
    unittest.main()
