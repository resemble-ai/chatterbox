"""Turbo vocabulary placement tests without checkpoints or CUDA hardware."""
import tempfile
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from torch import nn

from chatterbox import tts_turbo
from chatterbox.models.t3 import T3
from chatterbox.models.t3.modules.cond_enc import T3Cond


class TurboVocabularyMemoryTests(unittest.TestCase):
    def test_loader_keeps_turbo_text_weights_on_cpu_for_cuda(self):
        # Use meta in place of accelerators: a table moved there cannot be
        # brought back to CPU, so this also catches move-then-offload behavior.
        module_to = nn.Module.to

        def to(module, device):
            return module_to(module, "meta" if torch.device(device).type != "cpu" else device)

        tokenizer = MagicMock(pad_token=0)
        tokenizer.__len__.return_value = 50276
        for device, nano, text_device in (
            ("cuda", False, "cpu"),
            (torch.device("cuda:1"), False, "cpu"),
            ("cuda", True, "meta"),
            ("cpu", False, "cpu"),
            ("mps", False, "meta"),
        ):
            with (
                self.subTest(device=device, nano=nano),
                tempfile.TemporaryDirectory() as ckpt_dir,
                ExitStack() as stack,
            ):
                t3 = nn.Module()
                t3.tfmr = nn.Module()
                t3.tfmr.wte = nn.Embedding(4, 2)
                t3.tfmr.wpe = nn.Embedding(4, 2)
                t3.text_emb = nn.Embedding(4, 2)
                t3.text_head = nn.Linear(2, 4, bias=False)
                t3.speech_emb = nn.Embedding(4, 2)
                t3.speech_head = nn.Linear(2, 4)
                tensors = t3.state_dict()
                loaded = {name: torch.full_like(weight, 0.25) for name, weight in tensors.items()}

                stack.enter_context(patch.object(nn.Module, "to", to))
                stack.enter_context(patch.object(tts_turbo, "T3", return_value=t3))
                stack.enter_context(patch.object(tts_turbo, "VoiceEncoder", side_effect=nn.Module))
                stack.enter_context(patch.object(tts_turbo, "S3Gen", side_effect=lambda **_: nn.Module()))
                stack.enter_context(patch.object(tts_turbo, "load_file", side_effect=[{}, loaded, {}]))
                stack.enter_context(patch.object(tts_turbo, "AutoTokenizer"))
                stack.enter_context(patch.object(tts_turbo.perth, "PerthImplicitWatermarker"))
                tts_turbo.AutoTokenizer.from_pretrained.return_value = tokenizer

                model = tts_turbo.ChatterboxTurboTTS.from_local(ckpt_dir, device, nano=nano)

                compute_device = "meta" if torch.device(device).type != "cpu" else "cpu"
                self.assertFalse(model.t3.training)
                self.assertFalse(hasattr(model.t3.tfmr, "wte"))
                for name, weight in model.t3.named_parameters():
                    expected_device = text_device if name.startswith(("text_emb.", "text_head.")) else compute_device
                    self.assertEqual(weight.device.type, expected_device, name)
                    self.assertEqual(weight.dtype, loaded[name].dtype, name)
                    if expected_device == "cpu":
                        torch.testing.assert_close(weight, loaded[name], rtol=0, atol=0)

    def test_turbo_prefill_moves_only_selected_text_embeddings_to_compute_device(self):
        model = T3.__new__(T3)
        nn.Module.__init__(model)
        model.hp = SimpleNamespace(input_pos_emb=None, start_speech_token=1)
        model.text_emb = nn.Embedding(8, 2, dtype=torch.float64)
        model.speech_emb = nn.Embedding(4, 2, device="meta", dtype=torch.float64)
        model.speech_head = nn.Linear(2, 4, device="meta", dtype=torch.float64)
        t3_cond = T3Cond(speaker_emb=torch.empty(1, 1, 2, device="meta", dtype=torch.float64))
        model.cond_enc = lambda cond: cond.speaker_emb
        text_tokens = torch.tensor([[3, 1, 3]])
        selected = []
        model.text_emb.register_forward_hook(lambda _, args, output: selected.append(output))
        speech_ids = []
        model.speech_emb.register_forward_pre_hook(lambda _, args: speech_ids.append(args[0]))

        class PrefillReached(Exception):
            pass

        def prefill(*, inputs_embeds, use_cache):
            self.assertEqual(inputs_embeds.device.type, "meta")
            self.assertEqual(inputs_embeds.shape, (1, 5, 2))
            self.assertEqual(inputs_embeds.dtype, model.text_emb.weight.dtype)
            raise PrefillReached

        model.tfmr = prefill
        with self.assertRaises(PrefillReached):
            model.inference_turbo(t3_cond, text_tokens)
        self.assertEqual(len(speech_ids), 1)
        self.assertEqual(speech_ids[0].device.type, "meta")
        self.assertEqual(len(selected), 1)
        torch.testing.assert_close(selected[0], model.text_emb.weight[text_tokens], rtol=0, atol=0)
