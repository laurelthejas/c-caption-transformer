"""The model from c_caption_transformer.ipynb, for use outside the notebook.

The three model classes are copies of the notebook's, so a checkpoint trained there loads here. Generation follows
the notebook's generate(), with one addition: a key-value cache, which keeps the attention keys and values of the
characters already read, so each new character costs one step instead of re-reading the whole text.
"""
import json
import re
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

END = "// END"   # every document in the dataset ends with this line

# The notebook's model settings. load_model() replaces them with the checkpoint's own values.
BLOCK_SIZE = 1024
N_EMBD = 384
N_HEAD = 6
N_LAYER = 6
DROPOUT = 0.2    # only used in training; the model is always in evaluation mode here


class CausalSelfAttention(nn.Module):
    # Multi-head self-attention (MHSA): every character looks back at the earlier characters
    # and pulls in information from the ones that matter for predicting what comes next.
    # All heads at once; scaled_dot_product_attention uses fast fused kernels on the GPU.
    def __init__(self):
        super().__init__()
        # One layer makes the query, key and value vectors for all heads together:
        #   query = "what am I looking for?"  key = "what do I contain?"  value = "what I pass on"
        self.qkv = nn.Linear(N_EMBD, 3 * N_EMBD, bias=False)
        self.proj = nn.Linear(N_EMBD, N_EMBD)   # mixes the heads' outputs back together
        self.resid_drop = nn.Dropout(DROPOUT)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)                       # each (B, T, C)
        # Split C into N_HEAD heads of size C // N_HEAD: (B, T, C) -> (B, N_HEAD, T, head_size).
        # Each head can learn to attend to something different (matching braces, variable names, ...).
        q, k, v = (t.view(B, T, N_HEAD, C // N_HEAD).transpose(1, 2) for t in (q, k, v))
        # softmax(q·k / sqrt(head_size)) · v  for every head.
        # is_causal=True hides future characters: position t may only look at positions 0..t.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=DROPOUT if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)            # glue the heads back together
        return self.resid_drop(self.proj(y))


class Block(nn.Module):
    # One transformer block: attention (characters talk to each other),
    # then a small feed-forward network (each position "thinks" on its own).
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(N_EMBD)   # LayerNorm keeps the numbers in a stable range
        self.attn = CausalSelfAttention()
        self.ln2 = nn.LayerNorm(N_EMBD)
        self.mlp = nn.Sequential(nn.Linear(N_EMBD, 4 * N_EMBD), nn.GELU(),
                                 nn.Linear(4 * N_EMBD, N_EMBD), nn.Dropout(DROPOUT))

    def forward(self, x):
        # "x + ..." is a residual connection: each layer ADDS to what it received instead of
        # replacing it. That keeps information flowing and makes deep networks trainable.
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class TransformerLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, N_EMBD)   # learned vector for each character ("what")
        self.pos_emb = nn.Embedding(BLOCK_SIZE, N_EMBD)   # learned vector for each position ("where")
        self.drop = nn.Dropout(DROPOUT)
        self.blocks = nn.Sequential(*[Block() for _ in range(N_LAYER)])   # N_LAYER blocks in a row
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.head = nn.Linear(N_EMBD, vocab_size, bias=False)   # vector -> one score per possible next character
        self.apply(self._init)

    @staticmethod
    def _init(m):
        # Start with small random weights: the model knows nothing at step 0.
        # Everything it will "know" about C is learned later by adjusting these numbers during training.
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx, targets=None):
        # idx: (B, T) character ids  ->  logits: (B, T, vocab_size) scores for the next character
        B, T = idx.shape
        x = self.drop(self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device)))
        logits = self.head(self.ln_f(self.blocks(x)))
        # Cross-entropy loss: how surprised the model was by the real next character
        # (lower = better guesses). Training is all about pushing this number down.
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


class CCaptionModel:
    """A trained checkpoint with its vocabulary, ready to write, explain and answer."""

    def __init__(self, checkpoint_path, device):
        global BLOCK_SIZE, N_EMBD, N_HEAD, N_LAYER
        if str(checkpoint_path).endswith(".safetensors"):
            # The Hugging Face files: the weights in safetensors format, with config.json beside them.
            from safetensors.torch import load_file
            info = json.loads((Path(checkpoint_path).parent / "config.json").read_text(encoding="utf-8"))
            self.itos = dict(enumerate(info["vocab"]))
            self.stoi = {c: i for i, c in self.itos.items()}
            config, state = info["config"], load_file(checkpoint_path, device=device)
            self.step = info.get("training", {}).get("step")
            self.best_val = info.get("training", {}).get("best_validation_loss")
            # Measured on held-out captions after training (version 2 on): lower scores look unfamiliar.
            self.familiarity_threshold = info.get("familiarity_threshold")
            self.question_threshold = info.get("question_familiarity_threshold")   # the same, for questions
            self.code_threshold = info.get("code_familiarity_threshold")           # and for code to explain
        else:
            # A checkpoint saved by the notebook. weights_only refuses anything except tensors and plain values.
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
            self.stoi, self.itos = checkpoint["stoi"], checkpoint["itos"]
            config = checkpoint.get("config", {})   # a checkpoint from the feedback cell has no config: notebook defaults
            state = checkpoint["model"]
            self.step = checkpoint.get("iter")
            self.best_val = checkpoint.get("best_val")
            self.familiarity_threshold = checkpoint.get("familiarity_threshold")
            self.question_threshold = checkpoint.get("question_familiarity_threshold")
            self.code_threshold = checkpoint.get("code_familiarity_threshold")
        BLOCK_SIZE = config.get("BLOCK_SIZE", 1024)
        N_EMBD, N_HEAD, N_LAYER = config.get("N_EMBD", 384), config.get("N_HEAD", 6), config.get("N_LAYER", 6)
        self.model = TransformerLanguageModel(len(self.stoi)).to(device)
        self.model.load_state_dict(state)
        self.model.eval()
        self.device = device
        self.use_amp = device == "cuda"

    def encode(self, s):
        return [self.stoi[c] for c in s if c in self.stoi]   # unknown characters are skipped, as in the notebook

    @torch.no_grad()
    def _forward_cached(self, idx, cache, start):
        # Runs new characters through the model. With a cache, earlier characters' keys and values are reused,
        # and the new characters attend to them. Same layers and weights as TransformerLanguageModel.forward.
        m = self.model
        B, T = idx.shape
        x = m.tok_emb(idx) + m.pos_emb(torch.arange(start, start + T, device=idx.device))
        new_cache = []
        for layer, block in enumerate(m.blocks):
            h = block.ln1(x)
            C = h.shape[-1]
            q, k, v = block.attn.qkv(h).split(C, dim=2)
            q, k, v = (t.view(B, T, N_HEAD, C // N_HEAD).transpose(1, 2) for t in (q, k, v))
            if cache is not None:
                k = torch.cat([cache[layer][0], k], dim=2)
                v = torch.cat([cache[layer][1], v], dim=2)
            new_cache.append((k, v))
            # Without a cache, every character sees only earlier ones. With one, the single new character
            # sees everything before it, which is the same rule.
            y = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None)
            x = x + block.attn.proj(y.transpose(1, 2).contiguous().view(B, T, C))
            x = x + block.mlp(block.ln2(x))
        return m.head(m.ln_f(x)), new_cache

    @torch.no_grad()
    def generate(self, prompt, max_new_chars=2000, temperature=0.7, top_k=20, seed=1337, on_text=None):
        # Continues the prompt one character at a time until the model writes the END marker, as the notebook does.
        # on_text(text) is called now and then with the text so far.
        generator = torch.Generator(device=self.device).manual_seed(seed)
        ids = self.encode(prompt)
        text = prompt
        window = ids[-BLOCK_SIZE:]
        with torch.autocast(device_type=self.device, dtype=torch.float16, enabled=self.use_amp):
            logits, cache = self._forward_cached(torch.tensor([window], device=self.device), None, 0)
        position = len(window)
        for i in range(max_new_chars):
            scores = logits[:, -1, :].float() / temperature        # scores for the NEXT character only
            if top_k:
                kth = torch.topk(scores, min(top_k, scores.size(-1))).values[:, [-1]]
                scores[scores < kth] = -float("inf")              # remove everything outside the top k
            nxt = torch.multinomial(F.softmax(scores, dim=-1), num_samples=1, generator=generator)
            ids.append(nxt.item())
            text += self.itos[nxt.item()]
            if text.endswith(END):
                break
            if on_text and i % 25 == 0:
                on_text(text)
            with torch.autocast(device_type=self.device, dtype=torch.float16, enabled=self.use_amp):
                if position < BLOCK_SIZE:
                    logits, cache = self._forward_cached(nxt.view(1, 1), cache, position)
                    position += 1
                else:
                    # The model can only see BLOCK_SIZE characters. Like the notebook, keep the last BLOCK_SIZE
                    # and read them again from position 0, as the cached positions no longer apply.
                    logits, cache = self._forward_cached(torch.tensor([ids[-BLOCK_SIZE:]], device=self.device),
                                                         None, 0)
        return text

    @torch.no_grad()
    def generate_many(self, prompt, n, max_new_chars=2000, temperature=0.7, top_k=20, seed=1337, on_text=None):
        # n different continuations of the same prompt, written side by side as one batch (about the cost of one
        # on a GPU, and well under n times on a CPU). Each stops at the END marker. on_text shows the first one.
        generator = torch.Generator(device=self.device).manual_seed(seed)
        ids = torch.tensor([self.encode(prompt)] * n, device=self.device)
        texts, done = [prompt] * n, [False] * n
        cache, position = None, 0
        for i in range(max_new_chars):
            with torch.autocast(device_type=self.device, dtype=torch.float16, enabled=self.use_amp):
                if cache is not None and position < BLOCK_SIZE:
                    logits, cache = self._forward_cached(ids[:, -1:], cache, position)
                    position += 1
                else:   # the start, or the window is full: read the last BLOCK_SIZE characters from position 0
                    window = ids[:, -BLOCK_SIZE:]
                    logits, cache = self._forward_cached(window, None, 0)
                    position = window.shape[1]
            scores = logits[:, -1, :].float() / temperature
            if top_k:
                kth = torch.topk(scores, min(top_k, scores.size(-1))).values[:, [-1]]
                scores[scores < kth] = -float("inf")
            nxt = torch.multinomial(F.softmax(scores, dim=-1), num_samples=1, generator=generator)
            ids = torch.cat([ids, nxt], dim=1)
            for row, c in enumerate(nxt.view(-1).tolist()):
                if not done[row]:
                    texts[row] += self.itos[c]
                    done[row] = texts[row].endswith(END)
            if all(done):
                break
            if on_text and i % 25 == 0:
                on_text(texts[0])
        return texts

    @torch.no_grad()
    def code_familiarity(self, code):
        # The same score for C code: how much it resembles the programs the model learned to explain.
        ids = self.encode(code.split("/* Explanation:")[0].split(END)[0].rstrip())[:BLOCK_SIZE]
        if len(ids) < 2:
            return 0.0
        logits, _ = self._forward_cached(torch.tensor([ids], device=self.device), None, 0)
        logp = F.log_softmax(logits[0, :-1].float(), dim=-1)
        return logp.gather(1, torch.tensor(ids[1:], device=self.device)[:, None]).mean().item()

    @torch.no_grad()
    def familiarity(self, caption, kind="Caption"):
        # Average log-probability of the caption's characters: how much it resembles the captions the model learned.
        # kind="Question" scores a question the same way.
        prefix, ids = self.encode(f"/* {kind}: "), self.encode(f"/* {kind}: {caption} */\n")[:BLOCK_SIZE]
        logits, _ = self._forward_cached(torch.tensor([ids], device=self.device), None, 0)
        logp = F.log_softmax(logits[0, :-1].float(), dim=-1)
        picked = logp.gather(1, torch.tensor(ids[1:], device=self.device)[:, None])
        return picked[len(prefix) - 1:].mean().item()

    def write_program(self, caption, **settings):
        # caption -> plan, C program and English explanation
        return self.generate(f"/* Caption: {caption} */\n", **settings)

    def explain_code(self, code, **settings):
        # C code -> English explanation
        code = code.split("/* Explanation:")[0].split(END)[0].rstrip()
        return self.generate(code + "\n/* Explanation:", max_new_chars=700, **settings)[len(code) + 1:]

    def ask(self, question, **settings):
        # question -> short answer
        return self.generate(f"/* Question: {question} */\n/* Answer:", max_new_chars=700, **settings)


def tidy_question(question):
    # Write a question the way the training questions are written: capital first letter, "I", a question mark.
    # Typed in lowercase, a known question looks unfamiliar to the model even though it knows the answer.
    question = re.sub(r"\bi\b", "I", " ".join(question.split()))
    question = question[:1].upper() + question[1:]
    return question if question.endswith("?") else question + "?"


def find_compiler():
    return shutil.which("gcc") or shutil.which("cc")


def compiles(code, compiler):
    # Syntax and type check only, as in the notebook: nothing is built or run. Returns (ok, first error line).
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "prog.c")
        with open(src, "w", encoding="utf-8") as f:
            f.write(code.replace(END, ""))
        result = subprocess.run([compiler, "-std=c11", "-fsyntax-only", src], capture_output=True, text=True,
                                timeout=30)
    errors = [line for line in result.stderr.splitlines() if "error" in line]
    return result.returncode == 0, (errors[0] if errors else "")


REFUSAL_START = "I was not trained on this topic"   # how the model says it doesn't know (dataset version 2)


def is_refusal(text):
    return REFUSAL_START in text


def run_program(code, compiler, stdin="", timeout=5):
    # Builds the program and runs it. Returns (what it printed, exit code), or None if it does not build or
    # does not finish in time. A program that reads input gets stdin (empty by default).
    code = code.split("/* Explanation:")[0].replace(END, "")
    with tempfile.TemporaryDirectory() as tmp:
        src, exe = os.path.join(tmp, "prog.c"), os.path.join(tmp, "prog.exe" if os.name == "nt" else "prog")
        with open(src, "w", encoding="utf-8") as f:
            f.write(code)
        built = subprocess.run([compiler, "-std=c11", "-w", "-o", exe, src, "-lm"], capture_output=True, timeout=60)
        if built.returncode:
            return None
        try:
            result = subprocess.run([exe], input=stdin, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return None
    return result.stdout.replace("\r\n", "\n"), result.returncode


def split_program(output):
    # Splits a written program into (caption line and headers, plan, code, explanation), as the notebook's 💬 cell does.
    code, _, explanation = output.partition("/* Explanation:")
    head, _, tail = code.partition("/* Plan:")
    plan, _, body = tail.partition("*/")
    return head.rstrip(), plan.strip(), body.strip(), clean(explanation)


def clean(text):
    # Removes the comment markers and the END marker, keeping plain sentences.
    return " ".join(text.replace("/*", "").replace("*/", "").replace(END, "").split())
