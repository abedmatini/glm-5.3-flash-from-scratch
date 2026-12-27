#!/usr/bin/env python3
"""Load a saved checkpoint on CPU or MPS and run greedy or sampled inference."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from glm53_flash import ByteTokenizer, GLM53FlashFromScratch, ModelConfig
from glm53_flash.runtime import load_checkpoint


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def load_any_checkpoint(path: Path, device: torch.device, config_path: Path | None) -> GLM53FlashFromScratch:
    if path.is_dir():
        return load_checkpoint(path, device)
    if path.suffix != ".pt":
        raise ValueError("checkpoint must be a checkpoint directory or a .pt weights file")
    config_file = config_path
    if config_file is None:
        sibling = path.with_name("config.json")
        directory_config = path.parent / "config.json"
        if sibling.exists():
            config_file = sibling
        elif directory_config.exists():
            config_file = directory_config
    config = ModelConfig(**json.loads(config_file.read_text())) if config_file else ModelConfig()
    model = GLM53FlashFromScratch(config).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model


@torch.no_grad()
def generate(
    model: GLM53FlashFromScratch,
    tokenizer: ByteTokenizer,
    prompt: str,
    *,
    max_new_tokens: int,
    temperature: float,
    sample: bool,
    seed: int,
    stop_on_newline: bool,
) -> str:
    ids = tokenizer.encode(prompt, bos=True)
    if len(ids) + max_new_tokens > model.config.max_sequence_length:
        raise ValueError("prompt plus generation allowance exceeds context")
    rows = torch.tensor([ids], dtype=torch.long, device=next(model.parameters()).device)
    completion: list[int] = []
    torch.manual_seed(seed)
    if rows.is_cuda:
        torch.cuda.manual_seed_all(seed)
    model.eval()
    for _ in range(max_new_tokens):
        logits, _ = model(rows)
        next_logits = logits[:, -1, :].float() / temperature
        next_logits[:, [tokenizer.pad_id, tokenizer.bos_id, tokenizer.sep_id]] = -torch.inf
        if sample:
            token = int(torch.multinomial(torch.softmax(next_logits, dim=-1), num_samples=1).item())
        else:
            token = int(next_logits.argmax(dim=-1).item())
        completion.append(token)
        rows = torch.cat([rows, torch.tensor([[token]], device=rows.device)], dim=1)
        text = tokenizer.decode(completion)
        if token == tokenizer.eos_id or (stop_on_newline and ("\n" in text or "\r" in text)):
            break
    return tokenizer.decode(completion)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint directory or model.pt file")
    parser.add_argument("--config", type=Path, default=None, help="Optional config.json when loading a bare .pt file")
    parser.add_argument("--prompt", action="append", default=[], help="Prompt text; repeat for multiple prompts")
    parser.add_argument("--prompt-file", type=Path, default=None, help="Text file with one prompt per line")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--sample", action="store_true", help="Sample instead of greedy decoding")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stop-on-newline", action="store_true", default=True)
    parser.add_argument("--no-stop-on-newline", action="store_false", dest="stop_on_newline")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    args = parser.parse_args()
    prompts = list(args.prompt)
    if args.prompt_file is not None:
        prompts.extend(line.rstrip("\n") for line in args.prompt_file.read_text().splitlines() if line.strip())
    if not prompts:
        raise ValueError("provide --prompt or --prompt-file")
    device = resolve_device(args.device)
    tokenizer = ByteTokenizer()
    model = load_any_checkpoint(args.checkpoint, device, args.config)
    for index, prompt in enumerate(prompts):
        completion = generate(
            model,
            tokenizer,
            prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            sample=args.sample,
            seed=args.seed + index,
            stop_on_newline=args.stop_on_newline,
        )
        print(json.dumps({
            "prompt": prompt,
            "completion": completion,
            "device": device.type,
            "sample": args.sample,
        }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
