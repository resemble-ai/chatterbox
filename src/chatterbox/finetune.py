"""Single-speaker English, Nano and multilingual T3 training. Keep the speech codec and vocoder frozen."""

import argparse
import json
import random
from pathlib import Path
from typing import NamedTuple

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn import functional as F


class Example(NamedTuple):
    path: Path
    text: str
    language_id: str


def language_code(value, supported):
    if not isinstance(value, str) or value.strip().lower() not in supported:
        raise ValueError(
            f"Expected a language code from {', '.join(sorted(supported))}, got {value!r}"
        )
    return value.strip().lower()


def read_examples(manifest, supported=("en",), default_language="en", *, nano=False):
    import soundfile as sf

    examples = {}
    speakers = set()
    for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line)
        try:
            if default_language is None and "language_id" not in row:
                raise ValueError("Provide language_id or set --language")
            language = language_code(
                row.get("language_id", default_language), supported
            )
        except ValueError as exc:
            raise ValueError(f"{manifest}:{number}: {exc}") from exc
        path = (manifest.parent / row["audio_filepath"]).resolve()
        speakers.add(row.get("speaker", "default"))
        text = row["text"].strip()
        duration = sf.info(path).duration
        if nano and not 5 < duration <= 20:
            raise ValueError(f"Nano requires clips longer than 5s and at most 20s: {path}")
        if path in examples or not text or not 2 <= duration <= 20:
            raise ValueError(f"Expected unique 2–20s clips with transcripts: {path}")
        signal, rate = sf.read(path, dtype="float32", always_2d=True)
        validate_audio(torch.from_numpy(signal).mean(dim=1), rate)
        examples[path] = Example(path, text, language)
    if len(examples) < 2 or len(speakers) != 1:
        raise ValueError("Provide at least two recordings of one speaker")
    return list(examples.values())


def reference_pools(examples):
    """For each clip, keep its language group and its position in that group."""
    groups = {}
    pools = []
    for row in examples:
        group = groups.setdefault(row.language_id, [])
        pools.append((group, len(group)))
        group.append(row)
    return pools


def select_pair(examples, pools=None):
    if pools is None:
        pools = reference_pools(examples)
    target = random.choice(range(len(examples)))
    candidates, skip = pools[target]
    if len(candidates) == 1:
        candidates, skip = examples, target
    # read_examples enforces unique paths. Skip the target in manifest order
    # so a fixed seed still picks the same reference as filtering the list.
    index = random.randrange(len(candidates) - 1)
    if index >= skip:
        index += 1
    return examples[target], candidates[index]


def preview_settings(examples, requested, supported):
    languages = {row.language_id for row in examples}
    if requested is None and len(languages) > 1:
        raise ValueError("Use --preview-language for a mixed-language dataset")
    language = (
        language_code(requested, supported)
        if requested is not None
        else examples[0].language_id
    )
    reference = next(
        (row for row in examples if row.language_id == language), examples[0]
    )
    return language, reference.path


def check_base(path, model):
    with safe_open(str(path), framework="pt") as checkpoint:
        base = (checkpoint.metadata() or {}).get("base_model")
    if base and base != model:
        raise ValueError(f"{path} was trained with --model {base}, got {model}")


def new_t3(t3_class, hp):
    t3 = t3_class(hp)
    if t3.is_gpt:
        # Match ChatterboxTurboTTS.from_local after loading the base checkpoint.
        del t3.tfmr.wte
    return t3


def speech_loss(t3, cond, text, codes):
    hp = t3.hp
    if not t3.is_gpt:
        text = F.pad(text, (1, 0), value=hp.start_text_token)
        text = F.pad(text, (0, 1), value=hp.stop_text_token)
    inputs = F.pad(codes, (1, 0), value=hp.start_speech_token)
    targets = F.pad(codes, (0, 1), value=hp.stop_speech_token)
    if text.size(1) > hp.max_text_tokens or inputs.size(1) > hp.max_speech_tokens:
        raise ValueError("Sample exceeds T3 context")
    out = t3(
        t3_cond=cond,
        text_tokens=text,
        speech_tokens=inputs,
        text_token_lens=text.new_tensor([text.size(1)]),
        speech_token_lens=inputs.new_tensor([inputs.size(1)]),
        training=True,
    )
    return F.cross_entropy(out.speech_logits.transpose(1, 2), targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--model",
        choices=["english", "nano", "multilingual-v3", "multilingual-v2"],
        default="english",
        help="Base model and tokenizer",
    )
    parser.add_argument(
        "--language", help="Default language_id for rows without a language code"
    )
    parser.add_argument("--preview-language", help="Language code for --preview-text")
    parser.add_argument(
        "--base-dir", type=Path, help="Offline Chatterbox checkpoint directory"
    )
    parser.add_argument(
        "--preview-text",
        help="Reload the saved weights and render a held-out sentence to a sibling WAV",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-5)
    start = parser.add_mutually_exclusive_group()
    start.add_argument(
        "--fresh-t3",
        action="store_true",
        help="Randomly initialize the entire T3 transformer",
    )
    start.add_argument("--init", type=Path, help="Start from an existing T3 variant")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Train all T3 weights instead of the speech head",
    )
    args = parser.parse_args()
    if args.steps < 1 or not 0 < args.lr < 1 or args.output.exists():
        parser.error(
            "Use positive steps, learning rate in (0,1), and a new output path"
        )
    if args.output.suffix != ".safetensors":
        parser.error("The checkpoint path must end with .safetensors")
    preview = args.output.with_suffix(".wav")
    if args.preview_text is not None and (
        not args.preview_text.strip() or preview.exists()
    ):
        parser.error("Use nonempty preview text and a new preview path")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    import librosa

    from .models.s3tokenizer import S3_SR
    from .models.t3 import T3

    nano = args.model == "nano"
    multilingual = args.model.startswith("multilingual-")
    if multilingual:
        from .mtl_tts import SUPPORTED_LANGUAGES, ChatterboxMultilingualTTS, punc_norm

        model_class = ChatterboxMultilingualTTS
        supported = SUPPORTED_LANGUAGES
        load_options = {"t3_model": args.model.removeprefix("multilingual-")}
    elif nano:
        from .tts_turbo import ChatterboxTurboTTS, punc_norm

        model_class = ChatterboxTurboTTS
        supported = {"en"}
        load_options = {"nano": True}
    else:
        from .tts import ChatterboxTTS, punc_norm

        model_class = ChatterboxTTS
        supported = {"en"}
        load_options = {}

    if args.preview_language is not None and args.preview_text is None:
        parser.error("--preview-language requires --preview-text")
    try:
        if args.init:
            check_base(args.init, args.model)
        default = None if multilingual else "en"
        if args.language is not None:
            default = language_code(args.language, supported)
        examples = read_examples(args.manifest, supported, default, nano=nano)
        if args.preview_text:
            preview_language, preview_ref = preview_settings(
                examples, args.preview_language, supported
            )
    except ValueError as exc:
        parser.error(str(exc))

    model = (
        model_class.from_local(args.base_dir, device=args.device, **load_options)
        if args.base_dir
        else model_class.from_pretrained(device=args.device, **load_options)
    )
    hp = model.t3.hp
    device = model.device
    if args.fresh_t3:
        model.t3 = new_t3(T3, hp).to(device)
    t3 = model.t3
    if args.init:
        t3.load_state_dict(load_file(str(args.init)))
    t3.train().requires_grad_(args.full or args.fresh_t3)
    t3.speech_head.requires_grad_(True)
    params = [p for p in t3.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    pools = reference_pools(examples)
    for step in range(args.steps):
        target, reference = select_pair(examples, pools)
        with torch.no_grad():
            model.prepare_conditionals(str(reference.path))
            wav, _ = librosa.load(target.path, sr=S3_SR)
            codes, lengths = model.s3gen.tokenizer([wav])
            codes = codes.reshape(1, -1)[:, : int(lengths[0])].long().to(device)
            normalized = punc_norm(target.text)
            if nano:
                text = model.tokenizer(normalized, return_tensors="pt").input_ids
            else:
                options = {"language_id": target.language_id} if multilingual else {}
                text = model.tokenizer.text_to_tokens(normalized, **options)
            text = text.long().to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = speech_loss(t3, model.conds.t3, text, codes)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 10 == 0 or step + 1 == args.steps:
            print(f"step={step + 1} loss={loss.item():.4f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        t3.state_dict(),
        str(args.output),
        metadata={
            "base_model": args.model,
            "languages": ",".join(sorted({row.language_id for row in examples})),
        },
    )
    if args.preview_text:
        import soundfile as sf

        del loss, optimizer, params, t3, model.t3
        model.t3 = new_t3(T3, hp)
        model.t3.load_state_dict(load_file(str(args.output)))
        model.t3.to(device).eval()
        preview_options = {"language_id": preview_language} if multilingual else {}
        audio = model.generate(
            args.preview_text, audio_prompt_path=str(preview_ref), **preview_options
        )
        validate_audio(audio, model.sr)
        sf.write(preview, audio.flatten().cpu().numpy(), model.sr, subtype="PCM_16")
        print(f"Preview: {preview} ({audio.numel() / model.sr:.2f}s)")


def validate_audio(audio, rate):
    if (
        audio.numel() < 2
        or not torch.isfinite(audio).all()
        or audio.numel() < rate // 4
    ):
        raise ValueError("Audio is non-finite or too short")
    if audio.float().std() < 1e-4 or (audio.abs() >= 1).float().mean() > 0.01:
        raise ValueError("Audio is silent, constant or heavily clipped")


if __name__ == "__main__":
    main()
