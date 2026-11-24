"""Ask a question to an SFT checkpoint (single-turn: every question is independent).

  python chat.py --checkpoint checkpoints/sft_best.pt --tokenizer tokenizer.json
  python chat.py --checkpoint ... --tokenizer ... --prompt "What is photosynthesis?"
"""
import argparse

import torch
from tokenizers import Tokenizer

from model import Model

Q, A = "<|question|>", "<|answer|>"


def load(checkpoint, tokenizer_path, device):
    tok = Tokenizer.from_file(tokenizer_path)
    model = Model.from_checkpoint(checkpoint, vocab_size=tok.get_vocab_size(), device=device)
    return model.eval(), tok


def reply(model, tok, question, **kwargs):
    prompt = f"{Q}{question.strip()}{A}"                   # same layout as training
    n = len(tok.encode(prompt).ids)
    ctx = model.config.context_window
    if n >= ctx:
        raise ValueError(f"Question is {n} tokens; the limit is {ctx - 1} "
                         f"(cannot exceed context window of {ctx} tokens).")

    # Support either max_output_tokens or max_new as alias
    if "max_new" in kwargs and "max_output_tokens" not in kwargs:
        kwargs["max_output_tokens"] = kwargs.pop("max_new")

    # Forward non-None kwargs directly to model.generate so its defaults apply
    gen_kwargs = {k: v for k, v in kwargs.items() if v is not None}
    out = model.generate(prompt, tok, **gen_kwargs)
    answer = out.split(A)[-1]            # generate() returns prompt + answer (EOS is not appended)
    return answer.split(Q)[0].strip()    # cut off if the model starts inventing another question


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer", default="tokenizer.json")
    p.add_argument("--prompt", default=None)
    p.add_argument("--max_output_tokens", "--max_new", dest="max_output_tokens", type=int, default=None,
                   help="Maximum tokens to generate (default: model.generate default)")
    p.add_argument("--temperature", type=float, default=None,
                   help="Sampling temperature (default: model.generate default)")
    p.add_argument("--top_k", type=int, default=None,
                   help="Top-k sampling threshold (default: model.generate default)")
    p.add_argument("--loops", type=int, default=None,
                   help="How many times the looped core runs (default: the model's saved `loops`)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load(args.checkpoint, args.tokenizer, device)
    if args.loops is not None:
        if not 1 <= args.loops <= model.max_loops:
            raise SystemExit(f"--loops must be in [1, {model.max_loops}] for this checkpoint.")
        model.loops = args.loops

    gen_kwargs = {
        "max_output_tokens": args.max_output_tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "loops": args.loops,
    }

    if args.prompt:
        print(reply(model, tok, args.prompt, **gen_kwargs))
        return
    print("Ask a question. Empty line to quit.")
    while (msg := input("\nQ: ").strip()):
        print(f"A: {reply(model, tok, msg, **gen_kwargs)}")


if __name__ == "__main__":
    main()
