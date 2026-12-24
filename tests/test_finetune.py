"""Run with PYTHONPATH=src/chatterbox python -m unittest discover tests."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from finetune import (
    check_base,
    preview_settings,
    read_examples,
    select_pair,
    speech_loss,
    validate_audio,
)
from models.t3.t3 import LLAMA_CONFIGS, T3, T3Cond, T3Config
from safetensors.torch import load_file, save_file


class TrainingTest(unittest.TestCase):
    def test_audio_gate(self):
        for signal in [
            torch.zeros(16000),
            torch.ones(16000),
            torch.full((16000,), float("nan")),
            torch.randn(12),
        ]:
            with self.assertRaises(ValueError):
                validate_audio(signal, 16000)
        validate_audio(torch.randn(16000) * 0.1, 16000)

    def test_custom_manifest(self):
        import json

        import soundfile as sf

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "train.jsonl"
            rows = []
            for name in ["a.wav", "b.wav"]:
                sf.write(root / name, (torch.randn(32000) * 0.1).numpy(), 16000)
                rows.append(
                    {"audio_filepath": name, "text": "Example.", "speaker": "one"}
                )
            manifest.write_text("\n".join(map(json.dumps, rows)))
            self.assertEqual(len(read_examples(manifest)), 2)
            supported = {"es", "fr"}
            with self.assertRaisesRegex(ValueError, "train.jsonl:1:.*language_id"):
                read_examples(manifest, supported, None)
            rows[1].update(language_id="FR", text="Bonjour, ça va ?")
            manifest.write_text("\n".join(map(json.dumps, rows)))
            mixed = read_examples(manifest, supported, "es")
            self.assertEqual([item.language_id for item in mixed], ["es", "fr"])
            self.assertEqual(
                preview_settings(mixed, "fr", supported), ("fr", mixed[1].path)
            )
            with self.assertRaisesRegex(ValueError, "preview-language"):
                preview_settings(mixed, None, supported)
            with self.assertRaisesRegex(ValueError, "train.jsonl:2:"):
                read_examples(manifest)
            first, second = mixed
            third = first._replace(path=root / "c.wav")
            with patch("finetune.random.choice", side_effect=lambda items: items[0]):
                self.assertEqual(select_pair(mixed), (first, second))
                self.assertEqual(select_pair(mixed + [third]), (first, third))
            del rows[1]["language_id"]
            rows[1]["speaker"] = "two"
            manifest.write_text("\n".join(map(json.dumps, rows)))
            with self.assertRaises(ValueError):
                read_examples(manifest)

    def test_tiny_t3_update_and_reload(self):
        self._check_update(T3Config(), 9)
        self._check_update(T3Config.multilingual(), 1200)

    def test_offline_multilingual_tokenizer(self):
        import json

        from models.tokenizers.tokenizer import ChineseCangjieConverter, MTLTokenizer
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(ChineseCangjieConverter, "_init_segmenter"),
            patch("models.tokenizers.tokenizer.hf_hub_download") as download,
        ):
            root = Path(tmp)
            (root / "Cangjie5_TC.json").write_text(json.dumps(["日\ta"]))
            vocab = {"[UNK]": 0, "[START]": 1, "[STOP]": 2, "hola": 3}
            tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
            tokenizer.add_special_tokens(["[es]", "[fr]"])
            path = str(root / "tokenizer.json")
            tokenizer.save(path)
            mtl = MTLTokenizer(path)
            download.assert_not_called()
            self.assertEqual(mtl.cangjie_converter.word2cj["日"], "a")
            self.assertEqual(mtl.encode("Hola", language_id="es"), [4, 3])
            self.assertEqual(mtl.encode("Hola", language_id="fr"), [5, 3])

    def test_init_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.safetensors"
            save_file(
                {"a": torch.zeros(1)},
                str(path),
                metadata={"base_model": "multilingual-v3"},
            )
            check_base(path, "multilingual-v3")
            with self.assertRaisesRegex(ValueError, "multilingual-v3"):
                check_base(path, "multilingual-v2")

    def _check_update(self, hp, token):
        hp.use_perceiver_resampler = False
        cfg = dict(
            LLAMA_CONFIGS[hp.llama_config_name],
            num_hidden_layers=1,
            hidden_size=32,
            head_dim=8,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=4,
        )
        with (
            patch.dict(LLAMA_CONFIGS, {hp.llama_config_name: cfg}),
            tempfile.TemporaryDirectory() as tmp,
        ):
            model = T3(hp).train()
            cond = T3Cond(
                torch.randn(1, 256),
                emotion_adv=torch.ones(1, 1, 1),
                cond_prompt_speech_tokens=torch.tensor([[5, 6]]),
            )
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
            before = model.speech_head.weight.detach().clone()
            loss = speech_loss(
                model, cond, torch.tensor([[8, token]]), torch.tensor([[1, 2, 3]])
            )
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertIsNotNone(model.speech_emb.weight.grad)
            optimizer.step()
            self.assertFalse(torch.equal(before, model.speech_head.weight))
            path = str(Path(tmp) / "t3.safetensors")
            save_file(model.state_dict(), path)
            restored = T3(hp)
            restored.load_state_dict(load_file(path))
            torch.testing.assert_close(
                restored.speech_head.weight, model.speech_head.weight
            )
