"""Ask a question to an SFT checkpoint (single-turn: every question is independent).

  python chat.py --checkpoint checkpoints/sft_best.pt --tokenizer tokenizer.json
  python chat.py --checkpoint ... --tokenizer ... --prompt "What is photosynthesis?"
"""
import argparse

import torch
from omegaconf import OmegaConf
from tokenizers import Tokenizer

from model import Model

Q, A = "<|question|>", "<|answer|>"


def load(checkpoint, tokenizer_path, device):
    tok = Tokenizer.from_file(tokenizer_path)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
    cfg = OmegaConf.create(ckpt["config"]["model"])
    cfg.vocab_size = tok.get_vocab_size()
    model = Model(cfg).to(device)
    model.load_state_dict({k.removeprefix("_orig_mod."): v for k, v in ckpt["model"].items()})
    return model.eval(), tok


def reply(model, tok, question, max_new=256, temperature=0.7, top_k=40):
    ctx = model.config.context_window
    max_new = min(max_new, ctx // 2)                       # always leave room for the question
    prompt = f"{Q}{question.strip()}{A}"                   # same layout as training
    n = len(tok.encode(prompt).ids)
    if n > ctx - max_new:
        raise ValueError(f"Question is {n} tokens; the limit is {ctx - max_new} "
                         f"(context {ctx} minus {max_new} reserved for the answer).")
    out = model.generate(prompt, tok, max_output_tokens=max_new, temperature=temperature, top_k=top_k)
    answer = out.split(A)[-1]            # generate() returns prompt + answer (EOS is not appended)
    return answer.split(Q)[0].strip()    # cut off if the model starts inventing another question


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer", default="tokenizer.json")
    p.add_argument("--prompt", default=None)
    p.add_argument("--max_new", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_k", type=int, default=40)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load(args.checkpoint, args.tokenizer, device)

    if args.prompt:
        print(reply(model, tok, args.prompt, args.max_new, args.temperature, args.top_k))
        return
    print("Ask a question. Empty line to quit.")
    while (msg := input("\nQ: ").strip()):
        print(f"A: {reply(model, tok, msg, args.max_new, args.temperature, args.top_k)}")


if __name__ == "__main__":
    main()
