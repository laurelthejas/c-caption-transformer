"""The model from c_caption_transformer.ipynb, for use outside the notebook.

The three model classes are copies of the notebook's, so a checkpoint trained there loads here. Generation follows
the notebook's generate(), with one addition: a key-value cache, which keeps the attention keys and values of the
characters already read, so each new character costs one step instead of re-reading the whole text.
Versions 1 and 2 read one character per step. Version 3 reads sub-words (a learned vocabulary stored with the
checkpoint); the code below handles both, so "character" in the comments means "token" for version 3.
"""
import difflib
import json
import re
import os
import shutil
import subprocess
import tempfile
import textwrap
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
            tokenizer = info.get("tokenizer")      # version 3: the sub-word vocabulary file next to the weights
            if tokenizer:
                if Path(tokenizer).name != tokenizer:          # a plain file name only, never a path elsewhere
                    raise ValueError(f"config.json names an unexpected tokenizer file: {tokenizer!r}")
                tokenizer = (Path(checkpoint_path).parent / tokenizer).read_text(encoding="utf-8")
            else:
                self.itos = dict(enumerate(info["vocab"]))
                self.stoi = {c: i for i, c in self.itos.items()}
            config, state = info["config"], load_file(checkpoint_path, device=device)
            self.files_match = files_match(Path(checkpoint_path).parent)
            self.step = info.get("training", {}).get("step")
            self.best_val = info.get("training", {}).get("best_validation_loss")
            # Measured on held-out captions after training (version 2 on): lower scores look unfamiliar.
            self.familiarity_threshold = info.get("familiarity_threshold")
            self.question_threshold = info.get("question_familiarity_threshold")   # the same, for questions
            self.code_threshold = info.get("code_familiarity_threshold")           # and for code to explain
        else:
            # A checkpoint saved by the notebook. weights_only refuses anything except tensors and plain values.
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
            tokenizer = checkpoint.get("tokenizer")   # version 3 stores its vocabulary as JSON text
            if not tokenizer:
                self.stoi, self.itos = checkpoint["stoi"], checkpoint["itos"]
            config = checkpoint.get("config", {})   # a checkpoint from the feedback cell has no config: notebook defaults
            state = checkpoint["model"]
            self.step = checkpoint.get("iter")
            self.best_val = checkpoint.get("best_val")
            self.familiarity_threshold = checkpoint.get("familiarity_threshold")
            self.question_threshold = checkpoint.get("question_familiarity_threshold")
            self.code_threshold = checkpoint.get("code_familiarity_threshold")
            self.files_match = None
        BLOCK_SIZE = config.get("BLOCK_SIZE", 1024)
        N_EMBD, N_HEAD, N_LAYER = config.get("N_EMBD", 384), config.get("N_HEAD", 6), config.get("N_LAYER", 6)
        self.tokenizer = None
        if tokenizer:
            from tokenizers import Tokenizer
            self.tokenizer = Tokenizer.from_str(tokenizer)
            # The text of each token on its own: joining them gives back the text, so output can be shown as it grows.
            self.itos = {i: self.tokenizer.decode([i]) for i in range(self.tokenizer.get_vocab_size())}
        self.model = TransformerLanguageModel(len(self.itos)).to(device)
        self.model.load_state_dict(state)
        self.model.eval()
        self.device = device
        self.use_amp = device == "cuda"

    def encode(self, s):
        s = s.replace("\t", "    ")                            # the training text never contains tabs
        if self.tokenizer:
            return self.tokenizer.encode(s).ids
        return [self.stoi[c] for c in s if c in self.stoi]   # unknown characters are skipped, as in the notebook

    def unknown_characters(self, s):
        # Characters a character-level model (versions 1 and 2) cannot read; encode() leaves them out.
        if self.tokenizer:
            return []
        return sorted({c for c in s.replace("\t", "    ") if c not in self.stoi})

    @staticmethod
    def _cut_at_end(text, start):
        # The text up to and including the END marker if it has appeared after position start, otherwise None.
        # A sub-word can carry END together with the next characters, so the marker is searched, not just matched
        # at the very end.
        k = text.find(END, max(start, len(text) - len(END) - 32))
        return text[:k + len(END)] if k >= 0 else None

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
            ended = self._cut_at_end(text, len(prompt))
            if ended is not None:
                text = ended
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
                    ended = self._cut_at_end(texts[row], len(prompt))
                    if ended is not None:
                        texts[row], done[row] = ended, True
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
            return None                                       # too short to say anything
        logits, _ = self._forward_cached(torch.tensor([ids], device=self.device), None, 0)
        logp = F.log_softmax(logits[0, :-1].float(), dim=-1)
        return logp.gather(1, torch.tensor(ids[1:], device=self.device)[:, None]).mean().item()

    @torch.no_grad()
    def familiarity(self, caption, kind="Caption"):
        # Average log-probability of the caption's characters: how much it resembles the captions the model learned.
        # kind="Question" scores a question the same way.
        # With sub-words the space before the caption joins its first word, so the prefix stops at the colon.
        prefix = self.encode(f"/* {kind}:" if self.tokenizer else f"/* {kind}: ")
        ids = self.encode(f"/* {kind}: {caption} */\n")[:BLOCK_SIZE]
        logits, _ = self._forward_cached(torch.tensor([ids], device=self.device), None, 0)
        logp = F.log_softmax(logits[0, :-1].float(), dim=-1)
        picked = logp.gather(1, torch.tensor(ids[1:], device=self.device)[:, None])
        return picked[len(prefix) - 1:].mean().item()

    def write_program(self, caption, **settings):
        # caption -> plan, C program and English explanation
        return self.generate(f"/* Caption: {caption} */\n", **settings)

    def explain_code(self, code, printed=None, top_k=None, **settings):
        # C code -> English explanation. The model may first follow the values in a trace, which helps it state the
        # right output, so it starts from an open comment. If something else comes out, it is asked directly.
        # printed: what the code printed when it ran, if known. When it shows each step, the model gets the real values.
        # Without them it always picks the most likely next piece (top_k=1): a random digit would spoil a calculation.
        code = code.split("/* Explanation:")[0].split(END)[0].rstrip()
        steps = printed_steps(printed)
        if steps:
            trace = "/* " + "\n   ".join(textwrap.wrap(f"Trace: {steps}", 88, break_on_hyphens=False)) + " */\n"
            return self.generate(code + "\n" + trace + "/* Explanation:", max_new_chars=700, top_k=top_k or 20, **settings)[len(code) + 1:]
        text = self.generate(code + "\n/*", max_new_chars=1400, top_k=top_k or 1, **settings)[len(code) + 1:]
        if text.startswith(("/* Trace:", "/* Explanation:")) and "/* Explanation:" in text:
            return text
        return self.generate(code + "\n/* Explanation:", max_new_chars=700, top_k=top_k or 1, **settings)[len(code) + 1:]

    def fix_code(self, code, **settings):
        # C code that does not build -> what is wrong, then "/* Fixed program: */" and the corrected code. The code is
        # shown with line numbers, as in the training data.
        code = number_lines(code.replace("\r", "").split(END)[0])
        return self.generate(code + "\n/* Error:", max_new_chars=3000, **settings)[len(code) + 1:]

    def ask(self, question, **settings):
        # question -> short answer
        return self.generate(f"/* Question: {question} */\n/* Answer:", max_new_chars=700, **settings)


def number_lines(code):
    """The code with its line number in front of each line, as a code editor shows it."""
    return "\n".join(f"{i:>2} |" + (" " + line if line else "") for i, line in enumerate(code.rstrip().split("\n"), 1))


def changed_lines(code, fixed):
    """Where the fixed program differs from the code, as (what, first, last) with the line numbers of the code:
    ("changed", 16, 16), ("removed", 7, 7), or ("added", 2, 2) for new lines after line 2 (0: at the top).
    Spaces at the ends of lines and blank lines do not count, so only real edits are found."""
    def lines(text):
        return [(i, line.strip()) for i, line in enumerate(text.replace("\r", "").split("\n"), 1) if line.strip()]
    a, b = lines(code), lines(fixed)
    found = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, [t for _, t in a], [t for _, t in b], autojunk=False).get_opcodes():
        if op == "replace":
            found.append(("changed", a[i1][0], a[i2 - 1][0]))
        elif op == "delete":
            found.append(("removed", a[i1][0], a[i2 - 1][0]))
        elif op == "insert":
            at = a[i1 - 1][0] if i1 else 0
            found.append(("added", at, at))
    return found


def without_line_numbers(text):
    """The model's explanation without the line numbers it names, which are not always the right ones.
    The app finds the changed lines itself, with changed_lines()."""
    text = re.sub(r",? (?:on|from) lines? \d+(?: and \d+)?", "", text)
    text = re.sub(r"\band line \d+", "and a later line", text)
    text = re.sub(r"\bLines? \d+(?: and \d+)?", "That line", text)
    return re.sub(r"\blines? \d+(?: and \d+)?", "that line", text)


def printed_steps(printed):
    # The output of a program that prints every step ("Start: 4 7", "After square_all: 16 49") as the model's trace:
    # "start 4 7; square_all: 16 49". Returns "" for any other program.
    if not printed or not printed.startswith("Start: "):
        return ""
    parts = []                                          # [label, values, rows printed below the label]
    for line in printed.rstrip().splitlines():
        step = re.match(r"(?:After (\w+)|(Start)): ?(.*)", line)
        if step:
            parts.append([step[1] + ": " if step[1] else "start ", step[3], 0])
        elif line.startswith("  "):
            parts[-1][2] += 1
        elif line.strip():
            parts.append(["", line.strip(), 0])
    steps = "; ".join(label + (values or (f"{rows} rows" if rows else "none")) for label, values, rows in parts)
    if len(steps) > 1000:                               # keep the start and the end of a very long one
        steps = steps[:700].rsplit("; ", 1)[0] + "; " + steps[-250:].partition("; ")[2]
    return steps.replace("*/", "* /")


def split_trace(text):
    # The result of explain_code() as (trace, explanation), without the comment marks; the trace may be empty.
    trace, _, explanation = text.replace(END, "").partition("/* Explanation:")
    tidy = lambda part: " ".join(part.replace("/*", " ").replace("*/", " ").split())
    return tidy(trace).removeprefix("Trace:").strip(), tidy(explanation)


def tidy_question(question):
    # Write a question the way the training questions are written: capital first letter, "I", a question mark.
    # Typed in lowercase, a known question looks unfamiliar to the model even though it knows the answer.
    # "i" becomes "I" only as a word on its own, so code such as i++, a[i] or i = 0 is left alone.
    question = re.sub(r"(?<!\S)i(?=\s+(?![=+\-*/<>!%&|^])|$|'|[,?](?:\s|$))", "I", " ".join(question.split()))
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
        try:
            result = subprocess.run([compiler, "-std=c11", "-fsyntax-only", src], capture_output=True, text=True,
                                    timeout=30, encoding="utf-8", errors="replace")
        except (subprocess.TimeoutExpired, OSError) as e:
            return False, f"the check could not run: {type(e).__name__}"
    errors = [line for line in result.stderr.splitlines() if "error" in line]
    return result.returncode == 0, (errors[0] if errors else "")


REFUSAL_START = "I was not trained on this topic"   # how the model says it doesn't know (dataset version 2)


def is_refusal(text):
    return REFUSAL_START in text


OUTPUT_CAP = 64 * 1024        # bytes of program output kept; a program that prints more is stopped
# On Linux and macOS the program starts through the shell with limits: CPU seconds, file size, memory and number of
# processes. A limit the system does not support is skipped. On Windows, _limit_on_windows() sets similar limits.
LIMITS = ("ulimit -t 10 2>/dev/null; ulimit -f 20000 2>/dev/null; ulimit -v 2000000 2>/dev/null; "
          "{ ulimit -u 2000 || ulimit -p 2000; } 2>/dev/null; exec \"$0\"")   # -p is the same limit in dash


def _limit_on_windows(proc):
    # Puts a just started program into a Windows job object, which limits CPU time (10 s), memory (2 GB) and the number of
    # processes (32) for the program and everything it starts. Returns the job's handle; closing it ends the whole job.
    # Returns None if the system does not allow it (or the program has already ended): the time limit still applies.
    import ctypes
    from ctypes import wintypes as w

    class Basic(ctypes.Structure):
        _fields_ = [("ProcessTime", ctypes.c_int64), ("JobTime", ctypes.c_int64), ("Flags", w.DWORD),
                    ("MinSet", ctypes.c_size_t), ("MaxSet", ctypes.c_size_t), ("ActiveProcesses", w.DWORD),
                    ("Affinity", ctypes.c_size_t), ("Priority", w.DWORD), ("Scheduling", w.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("Basic", Basic), ("IoCounters", ctypes.c_uint64 * 6), ("ProcessMemory", ctypes.c_size_t),
                    ("JobMemory", ctypes.c_size_t), ("PeakProcess", ctypes.c_size_t), ("PeakJob", ctypes.c_size_t)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype, k.CreateJobObjectW.argtypes = w.HANDLE, [w.LPVOID, w.LPCWSTR]
    k.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, w.LPVOID, w.DWORD]
    k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
    job = k.CreateJobObjectW(None, None)
    if not job:
        return None
    limits = Extended()
    limits.Basic.ProcessTime = 10 * 10_000_000           # in units of 100 nanoseconds
    limits.Basic.ActiveProcesses = 32
    limits.JobMemory = 2_000_000_000
    limits.Basic.Flags = 0x2 | 0x8 | 0x200 | 0x2000      # CPU time, process count, total memory, end all when closed
    if (k.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits))       # 9: extended limits
            and k.AssignProcessToJobObject(job, int(proc._handle))):
        return job
    _close_job(job)
    return None


def _close_job(job):
    import ctypes
    from ctypes import wintypes as w
    close = ctypes.WinDLL("kernel32").CloseHandle
    close.argtypes = [w.HANDLE]
    close(job)


def _stop_tree(proc):
    # Stops the program and every process it started: its process group on Linux and macOS, its process tree on Windows.
    if os.name == "posix":
        import signal
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    else:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
        proc.kill()


def split_files(code):
    # {file name: text}. A program written as several files marks the start of each with "/* --- file: name.c --- */";
    # any other program is one file. Names are plain words with .c or .h, so a file cannot land outside the folder.
    parts = re.split(r"^/\* --- file: (\w+\.[ch]) --- \*/\n", code, flags=re.M)
    files = dict(zip(parts[1::2], parts[2::2]))
    if not any(name.endswith(".c") for name in files):
        return {"prog.c": code}
    if parts[0].strip() and "main.c" in files:
        files["main.c"] = parts[0] + files["main.c"]
    return files


def run_program(code, compiler, stdin="", timeout=5):
    # Builds the program and runs it inside a temporary folder, so any file it writes or deletes there is removed
    # afterwards. Returns (what it printed, exit code), or None if it does not build, cannot start, or does not finish
    # in time. A program that reads input gets stdin (empty by default). This is not a sandbox: the program runs with
    # your account's rights, so only run code you trust.
    import threading
    code = code.split("/* Explanation:")[0].replace(END, "")
    tmp = tempfile.mkdtemp()
    try:
        exe = os.path.join(tmp, "prog.exe" if os.name == "nt" else "prog")
        files = split_files(code)
        for name, text in files.items():
            with open(os.path.join(tmp, name), "w", encoding="utf-8") as f:
                f.write(text)
        sources = [os.path.join(tmp, name) for name in files if name.endswith(".c")]
        try:
            built = subprocess.run([compiler, "-std=c11", "-w", "-o", exe, *sources, "-lm", "-pthread"], capture_output=True, timeout=60)
        except (subprocess.TimeoutExpired, OSError):
            return None
        if built.returncode:
            return None
        cmd = ["/bin/sh", "-c", LIMITS, exe] if os.name == "posix" else [exe]
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=tmp,
                                    start_new_session=os.name == "posix")
        except OSError:                           # for example a virus scanner blocking the new program
            return None
        job = _limit_on_windows(proc) if os.name == "nt" else None
        out, cut = bytearray(), [False]

        def feed():
            try:
                proc.stdin.write(stdin.encode("utf-8"))
                proc.stdin.close()
            except OSError:
                pass

        def read():
            while True:
                chunk = proc.stdout.read(4096)
                if not chunk:
                    return
                out.extend(chunk)
                if len(out) > OUTPUT_CAP:
                    cut[0] = True
                    _stop_tree(proc)
                    return
        threading.Thread(target=feed, daemon=True).start()
        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        # Wait for the output to end, or for the program itself to end: a process it started may keep the output open.
        import time
        deadline = time.monotonic() + timeout
        while reader.is_alive() and time.monotonic() < deadline:
            reader.join(0.05)
            if proc.poll() is not None:
                reader.join(0.2)
                break
        try:
            proc.wait(timeout=0.5 if not reader.is_alive() else 0.01)
        except subprocess.TimeoutExpired:
            pass
        finished = proc.poll() is not None
        _stop_tree(proc)                         # also ends anything the program left running
        if job:
            _close_job(job)
        reader.join(2)
        if not finished and not cut[0]:
            return None
        text = out[:OUTPUT_CAP].decode("utf-8", errors="replace").replace("\r\n", "\n")
        return (text + "\n(output cut)" if cut[0] else text), proc.returncode
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# The training explanations say what a program prints with fixed phrases, so only those sentences are compared.
OUTPUT_PHRASES = re.compile(r"\bit prints\b|\bthe output (?:is|has)\b|\brunning it shows\b|\bon the screen\b", re.I)


def output_matches(explanation, printed):
    # Explanations quote what the program prints ('it prints "Sum: 5".'). Returns None when the explanation quotes no
    # output, otherwise whether every quoted line really appears in what the program printed.
    claims = []
    for sentence in re.split(r"(?<=[.!?])\s+", explanation):
        if OUTPUT_PHRASES.search(sentence):
            claims += [q.strip().removesuffix("...").strip() for q in re.findall(r'"([^"\n]+)"', sentence)]
    claims = [c for c in claims if c]
    return all(c in printed for c in claims) if claims else None


def files_match(folder):
    # Compares the files in folder with the SHA-256 sums in its SHA256SUMS.txt, if there is one.
    # Returns True, False, or None when there is nothing to compare. A listed file that is missing, or a model file
    # (weights, config.json, tokenizer.json) that the list leaves out, counts as not matching.
    import hashlib
    sums = Path(folder) / "SHA256SUMS.txt"
    if not sums.exists():
        return None
    listed = {}
    for line in sums.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2:
            listed[Path(parts[1].lstrip("*")).name] = parts[0]
    model_files = [f.name for f in Path(folder).iterdir()
                   if f.suffix == ".safetensors" or f.name in ("config.json", "tokenizer.json")]
    if not listed or any(name not in listed for name in model_files):
        return False
    for name, digest in listed.items():
        f = Path(folder) / name
        if not f.exists():
            return False
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != digest.lower():
            return False
    return True


def split_program(output):
    # Splits a written program into (caption line and headers, plan, code, explanation), as the notebook's 💬 cell does.
    code, _, explanation = output.partition("/* Explanation:")
    head, _, tail = code.partition("/* Plan:")
    plan, _, body = tail.partition("*/")
    return head.rstrip(), plan.strip(), body.strip(), clean(explanation)


def as_completion(label, text):
    # A typed answer in the training format: what the model would have written after "/* Answer:" or
    # "/* Explanation:", wrapped at about 90 characters like the dataset, and ending with the END marker.
    import textwrap
    # A typed "*/" would end the comment early and a typed END marker the document, so neither is kept as it is.
    text = " ".join(text.replace(END, " ").replace("*/", "* /").split())
    block = "/* " + "\n   ".join(textwrap.wrap(f"{label}: {text}", 88)) + " */"
    return block[len(f"/* {label}:"):] + "\n" + END


def clean(text):
    # Removes the comment markers and the END marker, keeping plain sentences.
    return " ".join(text.replace("/*", "").replace("*/", "").replace(END, "").split())
