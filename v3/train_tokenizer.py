"""Learn the version 3 sub-word vocabulary from the dataset file, and check it.

WHAT IT DOES
    Versions 1 and 2 read text one character at a time. Version 3 reads sub-words: common pieces of C and
    English such as "printf", " int", "    for (" or " the" become one token each, so a 2048-token window holds
    about three times more code. The pieces are learned only from the dataset file, with byte-pair encoding
    (start from single bytes, then repeatedly join the most frequent neighboring pair), using the open-source
    Hugging Face tokenizers library.
    Numbers are always split into single digits, so 120 and 125 share their first two tokens and the model can
    learn arithmetic digit by digit instead of memorizing each number.

CHECKS
    Every sampled document must come back exactly from its tokens, also when the tokens are turned back into text
    one at a time (which is how the app shows text as it is written). The report gives characters per token and
    the share of documents that fit in the 2048-token window.

USAGE
    python train_tokenizer.py c_caption_dataset_v3.txt            -> c_caption_tokenizer_v3.json
    python train_tokenizer.py c_caption_dataset_v3.txt --vocab 8192 --out my_tokenizer.json
"""
import argparse
import random

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

END = "// END"
WINDOW = 2048


def build(path, vocab_size=8192):
    """A byte-level BPE tokenizer trained on the file at path."""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True),
                                                 pre_tokenizers.ByteLevel(add_prefix_space=False)])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, show_progress=False,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train([path], trainer)
    return tok


def pieces(tok):
    """The text of every token on its own; joining the pieces of a token list gives back the text."""
    return [tok.decode([i]) for i in range(tok.get_vocab_size())]


def check(tok, docs, sample=2000, seed=0):
    """Round trips and sizes on a random sample of documents. Returns the number of failed round trips."""
    piece = pieces(tok)
    rng = random.Random(seed)
    picked = rng.sample(docs, min(sample, len(docs)))
    bad, chars, tokens, fits = 0, 0, 0, 0
    for d in picked:
        ids = tok.encode(d).ids
        if tok.decode(ids) != d or "".join(piece[i] for i in ids) != d:
            bad += 1
        chars, tokens, fits = chars + len(d), tokens + len(ids), fits + (len(ids) <= WINDOW)
    print(f"vocabulary {tok.get_vocab_size():,} pieces; {chars / tokens:.2f} characters per token; "
          f"{100 * fits / len(picked):.1f}% of documents fit in {WINDOW} tokens; round-trip failures: {bad} of {len(picked)}")
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Learn and check the version 3 sub-word vocabulary.")
    ap.add_argument("dataset")
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--out", default="c_caption_tokenizer_v3.json")
    args = ap.parse_args()
    tok = build(args.dataset, args.vocab)
    text = open(args.dataset, encoding="utf-8").read()
    docs = [d + END for d in text.split(END) if d.strip()]
    if check(tok, docs):
        raise SystemExit("some documents do not come back exactly from their tokens")
    tok.save(args.out)
    print(f"wrote {args.out}")
