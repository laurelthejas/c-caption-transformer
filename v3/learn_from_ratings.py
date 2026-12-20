"""Teaches version 3 of the model from the ratings saved by the app (feedback/ratings.jsonl).

This script is made for version 3 and tested with it. The version 1 and 2 notebooks have their own feedback cells.

HOW IT WORKS
    Each rating pairs a better answer with a worse one for the same request. The method is direct preference
    optimization (DPO, arXiv 2305.18290): small updates make the better answer more likely and the worse one less
    likely, compared with the model before the ratings. No separate reward model is needed.

    - A rating with only a right answer, or only a wrong one, has no pair to compare and is skipped.
    - Training stops as soon as every better answer is clearly preferred, so the model changes as little as possible.
    - The result is saved as a new file. The model it started from is never changed.

USAGE
    python v3/learn_from_ratings.py                         reads weights/v3 and feedback/ratings.jsonl, writes weights/rated/
    python v3/learn_from_ratings.py --steps 60 --rate 5e-6  fewer and smaller updates
    To use the result in the app, set CHECKPOINT to weights/rated/c_caption_transformer.safetensors before starting it.

Six ratings took about 70 seconds on a laptop CPU. More ratings take longer, and a GPU is faster.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent              # the main folder, which holds c_caption_model.py
sys.path.insert(0, str(ROOT))
from c_caption_model import CCaptionModel


def read_pairs(path):
    # (prompt, better answer, worse answer) for every rating that has both.
    pairs = []
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            pairs += [(r["prompt"], good, bad) for good in r["chosen"] for bad in r["rejected"]]
    return pairs


def answer_log_prob(lm, prompt, answer):
    # How likely the model finds this answer after this prompt: the sum over its sub-words, and how many there are.
    start = lm.encode(prompt)
    window = lm.model.pos_emb.num_embeddings
    ids = torch.tensor([(start + lm.encode(answer))[:window + 1]], device=lm.device)
    logits, _ = lm.model(ids[:, :-1])
    picked = F.log_softmax(logits[0].float(), dim=-1).gather(1, ids[0, 1:, None])[len(start) - 1:]
    return picked.sum(), len(picked)


def learn(lm, pairs, steps=120, rate=1e-5, beta=0.1, keep=1.0, margin=2.0, sure=0.03):
    """DPO on (prompt, better, worse) pairs. beta: how closely to stay near the starting model.
    keep: how much weight the better answer's own loss gets. margin: the preference at
    which a pair counts as learned. sure: how small the better answer's loss must also be, so that it comes out whole."""
    lm.model.eval()                                       # no dropout, so every comparison is exact
    with torch.no_grad():                                 # what the starting model thinks of each answer
        before = [(answer_log_prob(lm, p, good)[0], answer_log_prob(lm, p, bad)[0]) for p, good, bad in pairs]
    optimizer = torch.optim.AdamW(lm.model.parameters(), lr=rate, weight_decay=0.0)
    learned = [False] * len(pairs)
    waiting = []                                          # pairs still to visit in this round
    for step in range(steps):
        waiting = waiting or [i for i in range(len(pairs)) if not learned[i]] or list(range(len(pairs)))
        i = waiting.pop(0)
        prompt, good, bad = pairs[i]
        good_now, length = answer_log_prob(lm, prompt, good)
        bad_now, _ = answer_log_prob(lm, prompt, bad)
        gain = beta * ((good_now - before[i][0]) - (bad_now - before[i][1]))
        learned[i] = gain.item() > margin and -good_now.item() / length < sure
        if learned[i]:
            if all(learned):
                print(f"step {step}: every better answer is clearly preferred, so training stops")
                break
            continue                                      # already learned, so no update is needed
        loss = -F.logsigmoid(gain) - keep * good_now / length
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lm.model.parameters(), 1.0)
        optimizer.step()
        if step % 10 == 0:
            print(f"step {step}: loss {loss.item():.3f}, preference {gain.item():.2f}", flush=True)
    return lm


def save(lm, source, folder):
    folder.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous().clone() for k, v in lm.model.state_dict().items()}, folder / source.name)
    for name in ("config.json", "tokenizer.json"):
        if (source.parent / name).exists():
            shutil.copy(source.parent / name, folder / name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Teach the model from the app's ratings (DPO).")
    ap.add_argument("--ratings", type=Path, default=ROOT / "feedback" / "ratings.jsonl")
    ap.add_argument("--weights", type=Path, default=ROOT / "weights" / "v3" / "c_caption_transformer.safetensors")
    ap.add_argument("--out", type=Path, default=ROOT / "weights" / "rated")
    ap.add_argument("--steps", type=int, default=120, help="the most updates to make")
    ap.add_argument("--rate", type=float, default=1e-5, help="size of each update")
    args = ap.parse_args()
    pairs = read_pairs(args.ratings)
    if not pairs:
        raise SystemExit("No rating has both a better and a worse answer yet.")
    print(f"{len(pairs)} pairs of a better and a worse answer")
    model = learn(CCaptionModel(str(args.weights), "cuda" if torch.cuda.is_available() else "cpu"), pairs, args.steps, args.rate)
    save(model, args.weights, args.out)
    print(f"saved to {args.out}")
