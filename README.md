![Chatterbox Multilingual Image](./Chatterbox-Multilingual.png)


# Chatterbox TTS

> [!IMPORTANT]
> **As of August 2026, Chatterbox is retired research and is no longer maintained.**
>
> Resemble AI does not sell text-to-speech, voice cloning, or any other voice AI product, and this repository is not a Resemble AI product. The code stays public as an archive under the MIT license, with no support, updates, or paid tier.
>
> Resemble AI now builds AI detection models for deepfakes, synthetic media, and AI agents. [Read why we went all in on deepfake detection.](https://www.resemble.ai/resources/why-a-former-voice-ai-company-went-all-in-on-deepfake-detection)

[![Alt Text](https://img.shields.io/badge/listen-demo_samples-blue)](https://resemble-ai.github.io/chatterbox_demopage/)
[![Alt Text](https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-sm.svg)](https://huggingface.co/spaces/ResembleAI/Chatterbox-Multilingual-TTS)
[![Alt Text](https://static-public.podonos.com/badges/insight-on-pdns-sm-dark.svg)](https://podonos.com/resembleai/chatterbox)
[![Discord](https://img.shields.io/discord/1377773249798344776?label=join%20discord&logo=discord&style=flat)](https://discord.gg/rJq9cRJBJ6)

*Made with ♥️ by* <a href="https://resemble.ai" target="_blank"><img width="100" alt="resemble-logo-horizontal" src="https://github.com/user-attachments/assets/35cf756b-3506-4943-9c72-c05ddfa4e525" /></a>

**Chatterbox** is a family of state-of-the-art, open-source text-to-speech models by Resemble AI.

## Latest Release: Chatterbox Multilingual V3

**Chatterbox Multilingual V3** is the latest general-purpose multilingual TTS model in the Chatterbox family. It keeps the same 0.5B model size while improving speaker similarity, reducing hallucinations, and producing more natural, conversational speech across languages.

V3 is designed for broad language coverage like V2, but with stronger stability and more expressive generation. It is the recommended multilingual model for users who want one voice cloning model that works across many languages.

Alongside V3, we are releasing the **Single Language Pack**: dedicated finetunes for priority languages where tighter quality control, stronger language-specific behavior, and more specialized speech generation are valuable.

- **Broad Multilingual Coverage:** Designed as the main general-purpose multilingual Chatterbox model, supporting wide language coverage similar to V2.
- **Single Language Pack:** Dedicated single-language models provide stronger specialization and quality control where language- and regional-dialect-specific performance matters most.
- **More Consistent Speaker Similarity:** Improves voice identity and accent preservation across languages, making cross-language voice cloning more stable and reliable.
- **Reduced Hallucination:** V3 is optimized to reduce unwanted continuation, repetition, and off-prompt speech, especially in cases where earlier multilingual models were less stable.

For low-latency English voice agents, **Chatterbox-Turbo** is our most efficient model. Built on a streamlined 350M parameter architecture, **Turbo** delivers high-quality speech with less compute and VRAM than our previous models. We have also distilled the speech-token-to-mel decoder, previously a bottleneck, reducing generation from 10 steps to just **one**, while retaining high-fidelity audio output.

**Paralinguistic tags** are now native to the Turbo model, allowing you to use `[cough]`, `[laugh]`, `[chuckle]`, and more to add distinct realism. While Turbo was built primarily for low-latency voice agents, it excels at narration and creative workflows.

For the most resource-constrained deployments, **Chatterbox-Nano** shares Turbo's architecture in an even smaller 110M parameter package. It targets on-device and CPU inference — running **3x faster than realtime on 8 CPU cores** — while keeping the same single-step decoder and native paralinguistic tag support. Nano is the recommended model when memory and latency budgets are tightest.

If you like the model but need to scale or tune it for higher accuracy, check out our competitively priced TTS service (<a href="https://resemble.ai">link</a>). It delivers reliable performance with ultra-low latency of sub 200ms—ideal for production use in agents, applications, or interactive media.

<img width="1200" height="600" alt="Podonos Turbo Eval" src="https://storage.googleapis.com/chatterbox-demo-samples/turbo/podonos_turbo.png" />

### ⚡ Model Zoo

Choose the right model for your application.

| Model                                                                                                           | Size | Languages | Key Features                                            | Best For                                     | 🤗                                                                  | Examples |
|:----------------------------------------------------------------------------------------------------------------| :--- | :--- |:--------------------------------------------------------|:---------------------------------------------|:--------------------------------------------------------------------------| :--- |
| **Chatterbox-Turbo**                                                                                            | **350M** | **English** | Paralinguistic Tags (`[laugh]`), Lower Compute and VRAM | Zero-shot voice agents,  Production          | [Demo](https://huggingface.co/spaces/ResembleAI/chatterbox-turbo-demo)        | [Listen](https://resemble-ai.github.io/chatterbox_turbo_demopage/) |
| **Chatterbox-Nano**                                                                                             | **110M** | **English** | Same architecture as Turbo, Paralinguistic Tags, Runs on CPU (3x realtime on 8 cores) | On-device / CPU inference, tight latency & memory budgets | [Model](https://huggingface.co/ResembleAI/chatterbox-nano)        | — |
| **Chatterbox-Multilingual V3** [(Language list)](#supported-languages)                                          | **500M** | **23+** | Improved speaker similarity, reduced hallucinations, more natural multilingual speech | Global applications, localization, cross-language voice cloning | [Demo](https://huggingface.co/spaces/ResembleAI/Chatterbox-Multilingual-TTS) | [Listen](https://resemble-ai.github.io/chatterbox_demopage/) |
| **Single Language Pack** [(Models)](#single-language-pack)                                                      | 500M each | 6 dedicated finetunes | Language- and region-specific quality control           | Priority languages and dialect-sensitive applications | [Models](#single-language-pack) | [Demos](#single-language-pack) |
| Chatterbox [(Tips and Tricks)](#original-chatterbox-tips)                                                       | 500M | English | CFG & Exaggeration tuning                               | General zero-shot TTS with creative controls | [Demo](https://huggingface.co/spaces/ResembleAI/Chatterbox)              | [Listen](https://resemble-ai.github.io/chatterbox_demopage/) |

## Installation
```shell
pip install chatterbox-tts
```

Alternatively, you can install from source:
```shell
# conda create -yn chatterbox python=3.11
# conda activate chatterbox

git clone https://github.com/resemble-ai/chatterbox.git
cd chatterbox
pip install -e .
```
We developed and tested Chatterbox on Python 3.11 on Debian 11 OS; the versions of the dependencies are pinned in `pyproject.toml` to ensure consistency. You can modify the code or dependencies in this installation mode.

### RTX 50-series (Blackwell) GPUs

The pinned `torch==2.6.0` contains no `sm_120` kernels, so RTX 50-series cards (5060 Ti / 5070 / 5070 Ti / 5080 / 5090) install fine and then fail at generation with `CUDA error: no kernel image is available for execution on the device`.

Install a cu128 build of torch first, then install Chatterbox without letting pip downgrade it:

```shell
# Python 3.11 or 3.12
python -m venv .venv
# activate: .venv\Scripts\activate  (Windows)  |  source .venv/bin/activate  (Linux/macOS)

pip install torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128
pip install --no-deps chatterbox-tts
pip install "numpy>=1.24.0,<2.0.0" "librosa==0.11.0" "transformers==5.2.0" "diffusers==0.29.0" \
            "conformer==0.3.2" "safetensors==0.5.3" "pykakasi==2.3.0" s3tokenizer \
            spacy-pkuseg pyloudnorm omegaconf "git+https://github.com/resemble-ai/Perth.git"
```

pip will warn that the installed `torch 2.9.1+cu128` is "incompatible" and that `gradio` is missing. Both warnings are expected — `--no-deps` is what keeps torch from being downgraded, and `gradio` is only needed for the Gradio apps. Downgrading torch to silence the warning undoes the fix.

Two further notes for this configuration:

- **Use `soundfile`, not `torchaudio.save()`.** On torchaudio 2.9, `save()` delegates to TorchCodec and raises `RuntimeError: TorchCodec is required for save_with_torchcodec`. `librosa` already depends on `soundfile`, so:
  ```python
  import soundfile as sf
  sf.write("out.wav", wav.squeeze(0).cpu().numpy(), int(model.sr))
  ```
- **`get_device_capability()` is not a reliable check.** It reports `(12, 0)` correctly even on a torch build that has no `sm_120` kernels, so the failure only surfaces at the first kernel launch. Use `"sm_120" in torch.cuda.get_arch_list()` instead.

*Verified on an RTX 5080, Windows 11, Python 3.12, `chatterbox-tts` 0.1.7.*

## Usage

##### Chatterbox-Turbo

```python
import torchaudio as ta
import torch
from chatterbox.tts_turbo import ChatterboxTurboTTS

# Load the Turbo model
model = ChatterboxTurboTTS.from_pretrained(device="cuda")

# Generate with Paralinguistic Tags
text = "Hi there, Sarah here from MochaFone calling you back [chuckle], have you got one minute to chat about the billing issue?"

# Generate audio (requires a reference clip for voice cloning)
wav = model.generate(text, audio_prompt_path="your_10s_ref_clip.wav")

ta.save("test-turbo.wav", wav, model.sr)
```

##### Chatterbox-Nano

Nano shares Turbo's architecture and is loaded through the same `ChatterboxTurboTTS` class by passing `nano=True`:

```python
import torchaudio as ta
import torch
from chatterbox.tts_turbo import ChatterboxTurboTTS

# Load the Nano model (also runs on CPU: device="cpu")
model = ChatterboxTurboTTS.from_pretrained(device="cuda", nano=True)

# Generate with Paralinguistic Tags
text = "Hi there, Sarah here from MochaFone calling you back [chuckle], have you got one minute to chat about the billing issue?"

# Generate audio (requires a reference clip for voice cloning)
wav = model.generate(text, audio_prompt_path="your_10s_ref_clip.wav")

ta.save("test-nano.wav", wav, model.sr)
```

##### Chatterbox and Chatterbox-Multilingual

```python

import torchaudio as ta
from chatterbox.tts import ChatterboxTTS
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

device = "cuda"  # or "cpu" / "mps"

# English example
model = ChatterboxTTS.from_pretrained(device=device)

text = "Ezreal and Jinx teamed up with Ahri, Yasuo, and Teemo to take down the enemy's Nexus in an epic late-game pentakill."
wav = model.generate(text)
ta.save("test-english.wav", wav, model.sr)

# Multilingual V3 examples
multilingual_model = ChatterboxMultilingualTTS.from_pretrained(device=device, t3_model="v3")
# To use the legacy V2 multilingual checkpoint, omit t3_model or pass t3_model="v2".

french_text = "Bonjour, comment ça va? Ceci est le modèle de synthèse vocale multilingue Chatterbox, il prend en charge 23 langues."
wav_french = multilingual_model.generate(french_text, language_id="fr")
ta.save("test-french.wav", wav_french, multilingual_model.sr)

chinese_text = "你好，今天天气真不错，希望你有一个愉快的周末。"
wav_chinese = multilingual_model.generate(chinese_text, language_id="zh")
ta.save("test-chinese.wav", wav_chinese, multilingual_model.sr)

# If you want to synthesize with a different voice, specify the audio prompt
AUDIO_PROMPT_PATH = "YOUR_FILE.wav"
wav = model.generate(text, audio_prompt_path=AUDIO_PROMPT_PATH)
ta.save("test-2.wav", wav, model.sr)
```
See `example_tts.py`, `example_tts_turbo.py`, `example_tts_nano.py`, and `example_vc.py` for more examples.

## Train an English Chatterbox variant

Install this checkout with `pip install .`. Prepare a JSONL file with different 2–20 second recordings of **one consenting speaker**. Use paths relative to the manifest and accurate English transcripts. Two clips are the minimum for separate reference and target examples. Use a larger dataset and keep separate evaluation scripts for quality checks.

```jsonl
{"audio_filepath":"a.wav","text":"Did you hear the rain last night?"}
{"audio_filepath":"b.wav","text":"It stopped just before sunrise."}
```

```sh
python -m chatterbox.finetune data/train.jsonl runs/alex.safetensors --steps 500 --device cuda \
  --preview-text "The sun is shining through the kitchen window."
```

The optional preview reloads the checkpoint into a fresh T3, uses the first clip as reference, checks the signal, and writes `runs/alex.wav`. Use a sentence absent from training. Listen and check the words against the prompt. Signal checks alone cannot establish intelligibility or speaker similarity. For offline use add `--base-dir` pointing to the downloaded model files.

The default trains the speech output head using next-token cross-entropy. Add `--full` to update the entire T3 model, or `--fresh-t3` to initialize T3 randomly for a large training run. The latter requires substantially more data and steps. Both keep the pretrained speaker encoder, tokenizer and waveform generator. Use `--init runs/alex.safetensors` with a new output path to continue from saved weights with a fresh optimizer. Checkpoints contain all T3 weights. This trainer supports English, Nano and the general-purpose multilingual models. Turbo and single-language packs are outside this recipe.

```python
from chatterbox.tts import ChatterboxTTS
from safetensors.torch import load_file
import torchaudio

model = ChatterboxTTS.from_pretrained(device="cuda")
model.t3.load_state_dict(load_file("runs/alex.safetensors"))
audio = model.generate("A new sentence.", audio_prompt_path="data/a.wav")
torchaudio.save("preview.wav", audio, model.sr)
```

## Fine-tune Chatterbox Nano

Use the same English JSONL format with at least two recordings of one speaker. **Every clip must be longer than 5 seconds and at most 20 seconds** because each can serve as a Nano voice prompt.

```sh
python -m chatterbox.finetune data/train.jsonl runs/nano.safetensors \
  --model nano --device cuda --steps 500 \
  --preview-text "A gentle breeze moved the curtains in the kitchen."
```

For offline training, set `--base-dir` to the complete Nano snapshot. Use `--model nano --init runs/nano.safetensors` with a new output path to continue training. Add `--full` to update the full T3 transformer.

Load the saved T3 weights into a Nano instance after loading its base weights and tokenizer.

```python
from chatterbox.tts_turbo import ChatterboxTurboTTS
from safetensors.torch import load_file
import torchaudio

model = ChatterboxTurboTTS.from_pretrained(device="cuda", nano=True)
model.t3.load_state_dict(load_file("runs/nano.safetensors"))
audio = model.generate("Here is another sentence.", audio_prompt_path="data/a.wav")
torchaudio.save("nano-preview.wav", audio, model.sr)
```

## Fine-tune Chatterbox Multilingual V3 or V2

Use the same single-speaker recording requirements as above. Save transcripts in UTF-8 and specify a [supported language code](#supported-languages) for each clip.

```jsonl
{"audio_filepath":"uno.wav","language_id":"es","text":"El viernes por la mañana viajamos en tren a la montaña."}
{"audio_filepath":"dos.wav","language_id":"es","text":"Desde la estación caminamos hasta el río."}
```

```sh
python -m chatterbox.finetune data/train.jsonl runs/voz.safetensors \
  --model multilingual-v3 --steps 500 --device cuda \
  --preview-language es --preview-text "El sol brilla por la ventana de la cocina."
```

- For V2, use `--model multilingual-v2` and load with `t3_model="v2"` below. Use the same model version when continuing with `--init`. Add `--full` to train all T3 weights.
- Set `--language es` to supply a default for rows without `language_id`. Each row's language determines the tokenizer prefix. For mixed-language data the trainer prefers a different reference clip in the target language and falls back to another clip from the speaker.
- A single-language preview defaults to the training language. For mixed data, specify `--preview-language` with `--preview-text`. You can also preview another supported language. The preview uses the first matching clip or the first clip overall.
- With `--base-dir`, include the selected multilingual T3 weights, `ve.pt`, `s3gen.pt`, `grapheme_mtl_merged_expanded_v1.json` and `Cangjie5_TC.json`.

```python
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from safetensors.torch import load_file
import torchaudio

model = ChatterboxMultilingualTTS.from_pretrained(device="cuda", t3_model="v3")
model.t3.load_state_dict(load_file("runs/voz.safetensors"))
audio = model.generate("Buenas tardes, ¿cómo estás?", language_id="es", audio_prompt_path="data/uno.wav")
torchaudio.save("voz.wav", audio, model.sr)
```

## Supported Languages
The general-purpose Chatterbox Multilingual model supports the following languages:

Arabic (ar) • Danish (da) • German (de) • Greek (el) • English (en) • Spanish (es) • Finnish (fi) • French (fr) • Hebrew (he) • Hindi (hi) • Italian (it) • Japanese (ja) • Korean (ko) • Malay (ms) • Dutch (nl) • Norwegian (no) • Polish (pl) • Portuguese (pt) • Russian (ru) • Swedish (sv) • Swahili (sw) • Turkish (tr) • Chinese (zh)

## Single Language Pack

The Single Language Pack provides dedicated finetunes for priority languages and regional variants. Use these when you want stronger language-specific behavior, tighter quality control, or dialect-aware generation beyond the general multilingual model.

| Language | Model Card | Demo Space |
| --- | --- | --- |
| Chinese | [ResembleAI/Chatterbox-Multilingual-zh-cmn](https://huggingface.co/ResembleAI/Chatterbox-Multilingual-zh-cmn) | [Demo](https://huggingface.co/spaces/ResembleAI/Chatterbox-Multilingual-TTS-zh-cmn) |
| Latam Spanish | [ResembleAI/Chatterbox-Multilingual-es-mx-latam](https://huggingface.co/ResembleAI/Chatterbox-Multilingual-es-mx-latam) | [Demo](https://huggingface.co/spaces/ResembleAI/Chatterbox-Multilingual-TTS-es-mx-latam) |
| Brazilian Portuguese | [ResembleAI/Chatterbox-Multilingual-pt-br](https://huggingface.co/ResembleAI/Chatterbox-Multilingual-pt-br) | [Demo](https://huggingface.co/spaces/ResembleAI/Chatterbox-Multilingual-TTS-pt-br) |
| Spain Spanish | [ResembleAI/Chatterbox-Multilingual-es-es](https://huggingface.co/ResembleAI/Chatterbox-Multilingual-es-es) | [Demo](https://huggingface.co/spaces/ResembleAI/Chatterbox-Multilingual-TTS-es-es) |
| Portugal Portuguese | [ResembleAI/Chatterbox-Multilingual-pt-pt](https://huggingface.co/ResembleAI/Chatterbox-Multilingual-pt-pt) | [Demo](https://huggingface.co/spaces/ResembleAI/Chatterbox-Multilingual-TTS-pt-pt) |
| Hindi | [ResembleAI/Chatterbox-Multilingual-hi](https://huggingface.co/ResembleAI/Chatterbox-Multilingual-hi) | [Demo](https://huggingface.co/spaces/ResembleAI/Chatterbox-Multilingual-TTS-hi) |

## Original Chatterbox Tips
- **General Use (TTS and Voice Agents):**
  - Ensure that the reference clip matches the specified language tag. Otherwise, language transfer outputs may inherit the accent of the reference clip’s language. To mitigate this, set `cfg_weight` to `0`.
  - The default settings (`exaggeration=0.5`, `cfg_weight=0.5`) work well for most prompts across all languages.
  - If the reference speaker has a fast speaking style, lowering `cfg_weight` to around `0.3` can improve pacing.

- **Expressive or Dramatic Speech:**
  - Try lower `cfg_weight` values (e.g. `~0.3`) and increase `exaggeration` to around `0.7` or higher.
  - Higher `exaggeration` tends to speed up speech; reducing `cfg_weight` helps compensate with slower, more deliberate pacing.


## Built-in PerTh Watermarking for Responsible AI

Every audio file generated by Chatterbox includes [Resemble AI's Perth (Perceptual Threshold) Watermarker](https://github.com/resemble-ai/perth) - imperceptible neural watermarks that survive MP3 compression, audio editing, and common manipulations while maintaining nearly 100% detection accuracy.


## Watermark extraction

You can look for the watermark using the following script.

```python
import perth
import librosa

AUDIO_PATH = "YOUR_FILE.wav"

# Load the watermarked audio
watermarked_audio, sr = librosa.load(AUDIO_PATH, sr=None)

# Initialize watermarker (same as used for embedding)
watermarker = perth.PerthImplicitWatermarker()

# Extract watermark
watermark = watermarker.get_watermark(watermarked_audio, sample_rate=sr)
print(f"Extracted watermark: {watermark}")
# Output: 0.0 (no watermark) or 1.0 (watermarked)
```


## Official Discord

👋 Join us on [Discord](https://discord.gg/rJq9cRJBJ6) and let's build something awesome together!

## Evaluation
Chatterbox Turbo was evaluated using Podonos, a platform for reproducible subjective speech evaluation.

We compared Chatterbox Turbo to competitive TTS systems using Podonos' standardized evaluation suite, focusing on overall preference, naturalness, and expressiveness.

Evaluation reports:
- [Chatterbox Turbo vs ElevenLabs Turbo v2.5](https://podonos.com/resembleai/chatterbox-turbo-vs-elevenlabs-turbo)
- [Chatterbox Turbo vs Cartesia Sonic 3](https://podonos.com/resembleai/chatterbox-turbo-vs-cartesia-sonic3)
- [Chatterbox Turbo vs VibeVoice 7B](https://podonos.com/resembleai/chatterbox-turbo-vs-vibevoice7b)

These evaluations were conducted under identical conditions and are publicly accessible via Podonos.

## Acknowledgements
- [Podonos](https://podonos.com) — for supporting reproducible subjective speech evaluation
- [Cosyvoice](https://github.com/FunAudioLLM/CosyVoice)
- [Real-Time-Voice-Cloning](https://github.com/CorentinJ/Real-Time-Voice-Cloning)
- [HiFT-GAN](https://github.com/yl4579/HiFTNet)
- [Llama 3](https://github.com/meta-llama/llama3)
- [S3Tokenizer](https://github.com/xingchensong/S3Tokenizer)

## Citation
If you find this model useful, please consider citing.
```
@misc{chatterboxtts2025,
  author       = {{Resemble AI}},
  title        = {{Chatterbox-TTS}},
  year         = {2025},
  howpublished = {\url{https://github.com/resemble-ai/chatterbox}},
  note         = {GitHub repository}
}
```
## Disclaimer
Don't use this model to do bad things. Prompts are sourced from freely available data on the internet.
