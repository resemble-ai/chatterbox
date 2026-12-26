import unittest

from chatterbox import mtl_tts, tts, tts_turbo


class TestPunctuationNormalization(unittest.TestCase):
    def test_whitespace(self):
        for engine in (tts, mtl_tts, tts_turbo):
            normalize = engine.punc_norm
            for raw, expected in (
                ("  ", normalize("")),
                ("\t\n\u00a0", normalize("")),
                ("  hello", "Hello."),
                ("\nhello   there!  ", "Hello there!"),
                ("hello", "Hello."),
                ("  नमस्ते?", "नमस्ते?"),
            ):
                with self.subTest(engine=engine.__name__, raw=raw):
                    self.assertEqual(normalize(raw), expected)
