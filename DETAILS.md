# 📖🖋️ C-Caption Transformer: how it works inside

*How the C-Caption Transformer learns to write, plan, explain and answer in C, part by part: the data generator,
characters and sub-words, the transformer, training, generating, planning, checking, declining, the app, learning from
feedback and evaluation. Each section
covers versions 1, 2 and 3. To run the app or the notebooks, see the [README](README.md). For the history and the
measured gains, see [VERSIONS.md](VERSIONS.md).*

The whole path for version 3, with the section that explains each part:

![Training: the generator writes the dataset, the text is split into sub-words, and training produces the model, which is checked with a held-out test. Writing an answer: the text so far goes through embeddings, 12 blocks and scores to the next sub-word, which is added to the text, and this repeats until the answer is complete.](images/flow_inside.svg)

| Building the model | Using the model | Testing and more |
|---|---|---|
| [1. Model abilities](#-1-model-abilities) | [7. Generating](#️-7-generating) | [12. Feedback](#-12-learning-from-feedback) |
| [2. The dataset generator](#-2-the-dataset-generator) | [8. Planning and step-by-step reasoning](#-8-planning-and-step-by-step-reasoning) | [13. Model evaluation](#-13-model-evaluation) |
| [3. Sub-words](#-3-from-characters-to-sub-words) | [9. Checking the output](#-9-checking-the-output) | [14. Things to try](#-14-things-to-try) |
| [4. The model](#️-4-the-model-a-decoder-only-transformer) | [10. Declining](#-10-declining) | [15. Glossary](#-15-glossary) |
| [5. Training](#-5-training) | [11. The app](#-11-the-app-apppy) | [16. References](#-16-references) |
| [6. How overfitting was kept down](#️-6-how-overfitting-was-kept-down) |  |  |

## 🎯 1. Model abilities

The model learned from written examples. An example of a program has these parts, in this order:

```c
/* Caption: Write a program to add 2 numbers. */
#include <stdio.h>

/* Plan:
   1. Read first and second.
   2. Store first + second in sum.
   3. Print the calculation. */
int main(void) {
    ...
}
/* Explanation: The program reads first and second from the keyboard with scanf ... */
// END
```

From examples like this, and similar ones for questions and answers, it learned four abilities:

| Ability | What the app sends | What the model writes |
|---|---|---|
| ✍️ Write a program | `/* Caption: ... */` | the plan, the code and the explanation |
| 📖 Explain code | the code, then `/* Explanation:` | the explanation |
| 💬 Answer a question | `/* Question: ... */` then `/* Answer:` | the answer |
| 🤷 Decline | any of the above, on a topic outside its data | a fixed line saying it was not trained on the topic |

Version 3 also learned to repair programs that do not build, which the app's *Fix a build error* mode uses:

| Ability | What to send | What the model writes |
|---|---|---|
| 🔧 Fix a build error | the broken code, with its number in front of each line | what is wrong, then `/* Fixed program: */` and the corrected code |

The model was not given any rules about C. It learned them by continuing examples like the ones above.

| | Version 1 | Version 2 | Version 3 |
|---|---|---|---|
| Parameters | 11.1M | 20.3M | 99.2M |
| Reads text as | characters (92) | characters (92) | sub-words (8,192) |
| Notebook | `c_caption_transformer.ipynb` | `v2/c_caption_transformer_v2.ipynb` | `v3/c_caption_transformer_v3.ipynb` |
| Trained on | Google Colab, one T4 GPU | Google Colab, one T4 GPU | Kaggle, two T4 GPUs |
| Training time | about 28 minutes | about 2.5 hours | about 32 hours |

## 📚 2. The dataset generator

A Python script writes every training example, so the data is consistent and repeatable. In versions 2 and 3,
every program also comes with its correct output.

How an example is made:

1. A task family is a Python function, for example "insert values into a binary search tree and print it in order".
   Each call picks random values, types, names and wording.
2. The function returns the caption, the plan steps, the C code, the parts of the explanation and the output the C
   program must print. Python works out that output with C's rules (for example `7 / 2` is 3).
3. The script assembles the example, varies the names and some words, and adds the explanation, which says what
   the program prints.

*From `v3/make_c_dataset.py`: one example from one family*

```python
out = task()                                   # ask the family for one random program
if out is None:
    return None
cap, headers, code, expl, plan, stdin, expected, sig = out
```

The `sig` (signature) describes the program's combination of choices, such as "binary search tree, insert, print in
order". A fixed hash of the signature decides whether that combination is kept out of training and used only in the
test. The hash is the same on every computer, so no list has to be stored:

```python
every = 8 if sig and sig[0] == "mod" else 20      # modifiers are tested by whole task-and-modifier combinations
return int(hashlib.md5(repr(sig).encode()).hexdigest(), 16) % every == 0
```

A fixed random seed makes every run produce exactly the same file.

What the version 3 file holds:

| Kind of example | Number | What it teaches |
|---|---|---|
| ✍️ Programs with a caption | 428,490 | plan, write and explain |
| 📖 Code with an explanation only | 152,412 | explain code that has no caption |
| 💬 Questions and answers | 118,076 | 764 topics, each asked in many ways |
| 🔧 Program repair | 16,497 | find and fix build errors, across 15 kinds of mistakes |
| 🤷 "Not trained on this topic" answers | 7,309 | decline requests and questions outside the data |

[VERSIONS.md](VERSIONS.md) lists the topics that each version added.

Three more kinds of variety, so the model does not tie a task to one way of writing it:

- 🎨 Plans come in several layouts (numbered, dashes, "First, Then, Finally"), and code in more than one style.
- ⌨️ More than 22,000 programs read typed input, and many are checked with several different inputs.
- 📂 More than 600 programs are split into `.c` and `.h` files. Each file starts with a line such as `/* --- file: stack.h --- */`, and
  the checker splits the text at these lines before building.

Every different program in the version 3 dataset and its test file, about 506,000 in all, went through these checks:

- 🔨 Building: each one is compiled with `gcc -std=c11 -Wall -Werror`, so it has to build without a single warning.
- ▶️ Running: each one is run, and its output must match the output Python worked out. A few kinds have no fixed output to
  compare, such as programs that show the current time. Programs that open a window are built, but not run.
- 🛡️ Memory: the runs on Linux use gcc's AddressSanitizer and UndefinedBehaviorSanitizer, which stop a program on a
  memory error, a memory leak or undefined behavior, even when its output looks right.
- 🐧 Systems: programs that need Linux (processes, networking) are checked on Linux. Network programs talk only to
  this computer's own address, 127.0.0.1, so they are safe to run anywhere.
- ⚖️ A separate script, `v3/check_dataset.py`, counts where the data is one-sided: caption openers, value ranges,
  data types, repeated explanation shapes. One-sided data teaches shortcuts, so these counts were used to rebalance it.

| | Version 1 | Version 2 | Version 3 |
|---|---|---|---|
| Script | `make_c_dataset.py` | `v2/make_c_dataset.py` | `v3/make_c_dataset.py` |
| Programs | 10,000 from 36 task families | about 141,000 from 62 families | about 581,000 from more than 470 families |
| Correct output known | no | yes, worked out in Python | yes, worked out in Python |
| Checked by running | compiled only | 3,000 sampled programs run, all matched | every different program, about 506,000, nearly all with memory checks |
| Kept out for the test | six test captions | 1 in 20 combinations (1 in 8 for twists) | the same, plus whole topic pairs for hybrid programs |
| Q&A | 876 examples, 73 topics | the same, repeated 6 times | 118,076 examples, 764 topics |

## 🔤 3. From characters to sub-words

The model calculates with numbers, so text must first become a list of IDs.

Versions 1 and 2 give each character its own ID. There are 92 different characters in the data:

```python
chars = sorted(set(train_text + val_text))
stoi = {ch: i for i, ch in enumerate(chars)}     # e.g. {'a': 52, ...}
```

Version 3 uses sub-words: pieces of text that appear often in the data, learned from the data itself with byte-pair
encoding (start from single bytes, then keep merging the most frequent neighboring pair until there are 8,192
pieces). Two settings matter:

*From `v3/train_tokenizer.py`*

```python
tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True),
                                             pre_tokenizers.ByteLevel(add_prefix_space=False)])
```

- 🔢 Digits stay single, so `120` and `125` share their first two pieces, and the model works with values digit by
  digit instead of memorizing each number.
- 🔡 Byte level means every character can still be written, piece by piece from its bytes, so no input is unreadable.

The same line of code, as each version reads it:

```text
    printf("Sum: %d\n", total);

Versions 1 and 2: 31 units, one per character
Version 3:        12 units  [   ][ printf][("][Sum][:][ %][d][\][n][",][ total][);]
```

A window of 2,048 sub-words holds about 2.8 times more text than 2,048 characters, so whole long programs fit and
training costs less per program. 2,000 samples were turned into sub-words and back, and all 2,000 came out
identical.

## 🏗️ 4. The model: a decoder-only transformer

Every ID goes through the same path:

IDs → embeddings → a stack of transformer blocks → one score for every possible next unit

Some numbers are chosen by a person before training. They are called hyperparameters, and these four set the size of the
model:

| Setting | Version 1 | Version 2 | Version 3 | What it does |
|---|---|---|---|---|
| 📏 Window (`BLOCK_SIZE`) | 1,024 | 2,048 | 2,048 | how many units the model sees at once. A larger window fits longer programs |
| 🔢 Width (`N_EMBD`) | 384 | 448 | 768 | how many numbers describe each position. More numbers hold finer detail |
| 👀 Heads (`N_HEAD`) | 6 | 7 | 12 | how many things each block can follow at once, with 64 numbers per head |
| 🧱 Blocks (`N_LAYER`) | 6 | 8 | 12 | how many transformer blocks are stacked. More blocks allow more steps of processing |

The hyperparameters of training are in [section 5.4](#54-training-in-stages), and those of writing an answer in
[section 7](#️-7-generating).

### 4.1 Embeddings: token and position

```python
x = self.drop(self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device)))
```

Each unit gets a learned list of numbers that says what it is, and each position gets one that says where it is.
Adding the two gives every position both facts.

### 4.2 Multi-head self-attention: looking back

Attention lets every position collect information from earlier positions:

- 🙋 Each position makes a query (what it is looking for), a key (what it contains) and a value (what it passes on).
- 🎯 A query is compared with every earlier key. Good matches get more weight, and the position collects a weighted
  mix of their values.
- ⏪ The causal mask hides later positions, so a position only looks back. That is what decoder-only means, and it is
  what lets the same model write text one unit at a time.
- 👀 Several heads run side by side, each with its own queries and keys, so they can follow different things at once:
  one head can match a closing `}` with its opening `{`, another can track a variable's name, another can look back
  at the plan step being coded.

*From `c_caption_model.py`*

```python
q, k, v = self.qkv(x).split(C, dim=2)                       # each (B, T, C)
q, k, v = (t.view(B, T, N_HEAD, C // N_HEAD).transpose(1, 2) for t in (q, k, v))
y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=DROPOUT if self.training else 0.0)
y = y.transpose(1, 2).contiguous().view(B, T, C)            # glue the heads back together
```

Line by line, with version 3's sizes (768 numbers per sub-word, 12 heads of 64 numbers each):

- 📐 `B, T, C`: B is how many text windows are processed together, T how many sub-words each window holds (up to
  2,048), and C how many numbers describe each sub-word (768).
- 🔑 `q, k, v`: one layer turns each sub-word's 768 numbers into three sets of 768, the query, key and value. In
  `count++;`, the query of `count` can ask "where was this variable declared?", and the key of `count` in
  `int count = 0;` can answer it.
- 🍰 `view(...).transpose(1, 2)`: cuts the 768 numbers into 12 heads of 64 and moves the head number forward, to
  (B, 12, T, 64), so each head works on its own.
- 🧮 `scaled_dot_product_attention`: in every head, each query is compared with the keys, softmax turns the scores
  into weights, and the values are mixed by those weights. `is_causal=True` hides later sub-words, so a `}` can look
  back at its `{` but never ahead.
- 🕳️ `dropout_p`: in training, a random share of the attention weights is set to zero, so the model cannot lean on
  one single match. Version 3 sets it to 0, because its data is large and varied, and it is always 0 when the model
  writes code.
- 🧵 `transpose(1, 2).contiguous().view(B, T, C)`: undoes the split, placing the 12 heads' 64 numbers side by side
  again as 768 per sub-word. `contiguous()` first copies the numbers into that order in memory, which `view` needs.

The match score is the dot product of query and key, divided by the square root of the head size (8 for 64
numbers) so the scores stay in a range where softmax still spreads the weight.

### 4.3 Feed-forward layer, residual connections and LayerNorm

```python
x = x + self.attn(self.ln1(x))     # look back at earlier positions
return x + self.mlp(self.ln2(x))   # think about what was found
```

- 💡 Feed-forward layer: after attention has collected information, a small two-layer network works on each position
  on its own. It widens the numbers four times (768 to 3,072 in version 3), applies GELU, a smooth version of "keep
  positive values, shrink negative ones", and narrows them back.
- ➕ Residual connections (the `x +`): each layer adds its result to what it received instead of replacing it. The
  signal and the training feedback can flow straight through all blocks, which is what makes a deep stack trainable.
- 📏 LayerNorm: before each layer, the numbers at each position are rescaled to a steady range. Without it, values
  can grow or shrink from block to block and training becomes unstable.

Why LayerNorm and not batch normalization? Both keep the numbers in a steady range. The difference is where they look:

| | What it looks at | What that means |
|---|---|---|
| Batch normalization | many examples at once | the result for one text depends on the other texts in the group |
| LayerNorm | one position of one text | the result is the same, whether the model reads many texts or one |

In training, the model reads many texts at a time. In the app, it writes one answer at a time. LayerNorm works the same way
in both, so it suits a model that writes text.

LayerNorm step by step, for one sub-word such as the `{` after `int main(void)`:

- ➗ Center and scale: its 768 numbers have their average subtracted and are divided by their spread, so they sit
  around 0 with a spread of about 1.
- 🎚️ Learned adjustment: two learned sets of 768 numbers, a scale and a shift, then set the range that suits each
  layer best.
- 🔁 Where it is used: each of the 12 blocks has two, `ln1` before attention and `ln2` before the feed-forward layer,
  and `ln_f` comes once more before the final layer. A program of 2,000 sub-words and a one-line answer get exactly
  the same treatment, one position at a time.

### 4.4 The final layer and softmax

The last layer works out how likely each possible next unit is, in two steps:

1. 🔢 Scores: the final layer gives every possible next unit a score, called a logit. A higher score means a better fit.
   There are 92 scores in versions 1 and 2, one per character, and 8,192 in version 3, one per sub-word.
2. 📊 Probabilities: softmax turns the scores into probabilities, which are all positive and add up to 1.

A small example with three units. A lower temperature makes the best choice stand out more:

| | Unit A | Unit B | Unit C |
|---|---|---|---|
| Raw score | 2.0 | 1.0 | 0.1 |
| After softmax | 0.66 | 0.24 | 0.10 |
| After softmax, temperature 0.7 | 0.77 | 0.18 | 0.05 |

The same with C code. After `for (int i = 0; i < n; i`, suppose the three likeliest next sub-words get these scores
(the probabilities are rounded, and all other sub-words get almost nothing):

| | `++` | `+=` | `--` |
|---|---|---|---|
| Raw score | 9.1 | 6.0 | 4.2 |
| After softmax | 0.95 | 0.04 | 0.01 |

- 🪄 How: each score becomes e to the power of that score, and each result is divided by the sum of them all. A score
  3 points higher ends up about 20 times more likely, so the best fit stands out.
- 🥇 Writing: the next sub-word is picked from these probabilities, here almost always `++`. Temperature and top-k
  ([section 7](#️-7-generating)) shape that pick.
- 🔬 Training: the loss looks at the probability given to the real next sub-word. If the real one is `++`, 0.95 gives
  a small loss (0.05). With only 0.01, the loss would be large (4.6), and the weights would move to raise it.

### 4.5 Where the 99.2M parameters are (version 3)

| Part | Parameters |
|---|---|
| 12 blocks (attention and feed-forward) | 84.9M |
| Sub-word table (8,192 × 768) | 6.3M |
| Position table (2,048 × 768) | 1.6M |
| Final layer (768 → 8,192) | 6.3M |
| Biases and LayerNorm | 0.1M |
| Total | 99.2M |

### 4.6 What 11.1M, 20.3M and 99.2M parameters mean

Parameters are the numbers the model learns during training. Together they hold everything it knows about C, plans and
explanations. A larger model can hold more patterns, and needs more varied examples to fill that space well.

| | Version 1 | Version 2 | Version 3 |
|---|---|---|---|
| 🧠 Parameters | 11.1M | 20.3M | 99.2M |
| 📚 Dataset size | 9 MB | 166 MB | 977 MB |
| 🧩 Kinds of tasks | 36 | 62 | more than 470 |
| ⚖️ Characters of text per parameter | about 0.9 | about 8 | about 10 |
| 🎯 What the size is suited to | short, familiar tasks | more topics, and twists on known tasks | many topics, longer programs, and tasks that bring several skills together |

The model and the dataset grew together:

- 📈 From version 1 to 2, the dataset grew most, about 18 times. The new examples brought the variety that version 1 did not have.
- 🚀 From version 2 to 3, the model grew about 5 times, the dataset about 6 times and the kinds of tasks more than 7 times, so
  there is a little more text per parameter than before.
- 🎨 Variety counts as much as size. Many copies of similar programs add little, so each version also adds new topics, wordings
  and program structures.

The results improved as all of these grew. Several things changed at once, so the tests show the gain of each version as a
whole, not the share of one setting. 99.2M parameters is also a practical size: it trains on free GPUs and runs on a laptop.

## 🚀 5. Training

Training shows the model windows of real text and asks it to predict every next unit. The target is the same
window shifted by one, so one window holds thousands of small tasks at once. Versions 1 and 2 read characters, so
each unit is one character:

| Input (x) | i | n | t | ␣ | m | a | i | n |
|---|---|---|---|---|---|---|---|---|
| Target (y) | n | t | ␣ | m | a | i | n | ( |

Version 3 reads sub-words, so the same idea works on larger pieces. `int main(void) {` is 16 characters but only
6 sub-words, so each prediction covers more text, and a window of the same length holds about 2.8 times more code:

| Input (x) | int | ␣main | ( | void | ) |
|---|---|---|---|---|---|
| Target (y) | ␣main | ( | void | ) | ␣{ |

A sub-word can start with a space, as in ␣main: the space belongs to the word that follows it.

Every training step does four things.

1. ➡️ Forward pass: the model scores every possible next unit at every position.
2. 📉 Loss: cross-entropy measures how unlikely the model found the real next unit, averaged over all positions. 0
   would be a perfect prediction.
3. ↩️ Backpropagation: working backwards from the loss through every layer, the chain rule gives each of the millions
   of weights its gradient, which says how the loss changes if that weight changes a little.
4. 👣 Optimizer step: AdamW moves every weight a small step against its gradient, the direction that lowers the loss.
   Gradients that are too large are first scaled down (clipping), so one unusual batch cannot push the weights too far.

*From the version 3 training script*

```python
with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
    loss = model(x, y)[1] / S["ACCUM"]
scaler.scale(loss).backward()
scaler.unscale_(opt)
torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
scaler.step(opt)
```

### 5.1 AdamW

The optimizer decides how far each weight moves in every training step. The basic method, gradient descent, uses the same
step size for all weights. AdamW gives each weight its own step size:

- 🧭 Steady direction: when a weight's last few steps all point the same way, it moves faster.
- 🌊 Changing direction: when its steps keep flipping back and forth, it slows down and moves more carefully.
- 🪶 Weight decay (the "W"): each step also nudges every weight a little toward zero. Small weights favor simple, general
  patterns over memorized details.

Version 3 uses weight decay only on the large weight tables (matrices), not on the small helper values (biases and
LayerNorm):

```python
decay = [p for p in raw.parameters() if p.dim() >= 2]        # weight decay on matrices only, not on biases and norms
no_decay = [p for p in raw.parameters() if p.dim() < 2]
```

### 5.2 Learning rate: warm-up, then cosine decay

```python
def lr_at(step):
    if step < S["WARMUP"]:
        return S["LEARNING_RATE"] * (step + 1) / S["WARMUP"]
    progress = min(1.0, (step - S["WARMUP"]) / max(1, S["MAX_ITERS"] - S["WARMUP"]))
```

The learning rate sets the general size of the steps. It changes during training:

1. 🌅 Warm-up: it starts very small and grows, while AdamW collects its first information about each weight.
2. 🏃 Early training: it is at its highest, so the model learns fast.
3. 🎯 Late training: it falls slowly along a smooth curve to a tenth of its highest value, so the model can fine-tune what
   it learned.

### 5.3 Keeping training stable and fast

- ✂️ Gradient clipping: if all gradients together are larger than 1.0, they are scaled down, so one unusual batch
  cannot throw the weights far off.
- ⚡ Mixed precision: most calculations run in 16-bit numbers, which is faster on a T4 GPU and uses less memory. A loss scaler
  multiplies the loss before backpropagation so small gradients do not round to zero, then divides it out again.
- 🤝 Two GPUs (version 3): each GPU trains on different windows, and their gradients are averaged before every update,
  so both keep identical weights.
- 🧺 Gradient accumulation (version 3): each GPU adds up the gradients of 4 small batches before one update, which
  gives the effect of a large batch within the 16 GB memory of a T4.
- 💾 Checkpoints: `best.pt` (lowest validation loss) and `latest.pt` (to resume after a stop). A resumed run continues
  exactly where it stopped, with the optimizer's averages.

### 5.4 Training in stages

Versions 2 and 3 train in stages. Each new stage starts from the weights of the one before, adds new examples and uses a
lower learning rate, so the model learns new topics while it keeps practicing the earlier ones. Version 3 has eight stages,
described below the chart.

| Setting | Version 1 | Version 2 | Version 3 | What it does |
|---|---|---|---|---|
| 👣 Steps (`MAX_ITERS`) | 8,000 | 24,000 (stage 2 from step 18,000) | 59,500 in eight stages (the first 12,000 from scratch in about 6.5 hours, the last 7,500 in about 4 hours) | how many times the weights are updated |
| 🧺 Text per step (`BATCH_SIZE` × `BLOCK_SIZE`) | 16 windows × 1,024 characters | 8 windows × 2,048 characters | 32 windows × 2,048 sub-words (2 GPUs × 4 × 4) | how much text each update learns from. More text gives a steadier direction |
| 🏃 Peak learning rate (`LEARNING_RATE`) | 0.001 | 0.001, then 0.0003 in stage 2 | 0.0006 in the first stage, 0.00006 in the last | the largest size of a step, smaller in later stages, to protect what was learned |
| 🪶 Weight decay | 0.1 | 0.1 | 0.1 (matrices only) | keeps the weights small, which favors simple patterns |
| 💧 Dropout (`DROPOUT`) | 0.2 | 0.1 | 0 | switches off a random share of signals, so the model does not lean on a few of them |

| Result | Version 1 | Version 2 | Version 3 |
|---|---|---|---|
| 📉 Final validation loss | 0.054 | 0.042 | 0.105 per sub-word |

Validation losses of versions 1 and 2 are per character and version 3's is per sub-word. A sub-word carries more
text, so it is harder to predict, and the numbers cannot be compared across that change.

![Training and validation loss of version 3 over 59,500 steps in eight stages, with the learning rate of each stage below](images/training_v3.png)

| | In the chart | What it means |
|---|---|---|
| 📉 | Loss | How surprised the model is by the next piece of text. Lower means better guesses. |
| 🟠 | Training loss | Measured on examples the model practices with. |
| 🔵 | Validation loss | Measured on examples held back from that stage. It stays close to the orange line, so the model learns general patterns and does not only memorize. |
| ⤴️ | A jump at the start of a stage | New topics have arrived. The model learns them within a few thousand steps. |
| ✅ | The end of each stage | Stages 1 to 6 each end lower than the one before, from 0.112 to 0.102. Stage 7 brings 14 new areas, so its validation examples are new too, and it ends at 0.105. Stage 8 also ends at 0.105 while it learns the new build-error examples. |
| 🏃 | Learning rate, the lower curve | How big each learning step is: big steps first to learn quickly, then smaller ones to refine. |

The first steps, where the loss falls from above 0.7, are outside the picture. Each stage has its own validation examples.

⚖️ Stages 5 and 6 were averaged, which kept the strengths of both and gave the best overall result of those stages in the
tests that build and run the programs. Stage 7 starts from that average and adds the 14 newest areas, from statistics to
robotics. Stage 8 starts from the end of stage 7. It adds 10,497 new build-error examples, among them 9 newer kinds of mistakes,
writes the number of each line in front of the 6,000 earlier ones, and adds 4,000 more programs that combine topics. The
released weights are from step 7,500 of stage 8, where the validation loss was lowest. On the same tests as stage 7, they
fix 113 of 135 build errors of the newer kinds, write 132 instead of 124 of 154 programs right in the newest areas, and
answer 559 instead of 549 of 613 questions.

## 🛡️ 6. How overfitting was kept down

Overfitting means memorizing the training text instead of learning patterns that carry over to new requests. Six
things work against it:

1. 🎲 Varied data: the generator varies values, names, types, wording and program layout, so there is no single text
   to memorize.
2. 🔎 A validation split: 10% of the programs in versions 1 and 2, 2% of the examples in version 3 (about 6,500 in the last stage) are
   never trained on. Their loss is measured every few hundred steps next to the training loss. If the two drift
   apart, the model is memorizing. In all three versions they stayed close together.
3. 🏅 The best checkpoint: `best.pt` is the weights with the lowest validation loss, not the last ones.
4. ⚖️ Weight decay: keeps weights small, which favors simpler patterns.
5. 💧 Dropout: switches off a random share of signals during training, so no single path can carry a memorized answer.
   Versions 1 and 2 used 0.2 and 0.1. Version 3 uses none, because its data is large and varied enough that
   training and validation loss stay together without it.
6. 🧪 The held-out test: the strongest check. Requests kept out of training are given to the model, its programs are
   compiled and run, and their output is compared with the correct one.

## ✍️ 7. Generating

Writing repeats one step: give the model the text so far, get the probabilities for the next unit, pick one, add
it, and repeat until the model writes `// END`.

![Generating: the model gives a probability for every next unit, one is picked from the 20 likeliest with temperature 0.7 and seed 1337, it is added to the text, and the step repeats until the model writes // END](images/flow_generating.svg)

```python
def write_program(self, caption, **settings):
    # caption -> plan, C program and English explanation
    return self.generate(f"/* Caption: {caption} */\n", **settings)
```

- 🌡️ Temperature (`temperature`, 0.7): sets how varied the choices are. Lower is more predictable, higher is more varied.
- 🔝 Top-k (`top_k`, 20): the model picks only from the 20 most likely next units, which rules out unlikely ones.
- 🌱 Seed (`seed`, 1337): each next unit is picked at random from the likely ones, and the seed is the number that
  fixes those picks. The same request, settings and seed give the same answer again, so changing one setting at a time
  shows exactly what that setting does. A new seed gives a new set of picks, and so a fresh answer to the same request.
- 🗃️ KV cache: to pick each next unit, attention needs a key and a value for every earlier position. Without a cache,
  the model would compute them again for the whole text at every step, so the 500th unit would repeat the work of the
  499 before it. The cache keeps them from step to step, so only the newest unit goes through the model. This keeps
  each step small, which matters most on a laptop CPU, where version 3 writes a whole program in 5 to 7 seconds. A test
  confirmed that with the same seed this writes exactly the same text as recomputing everything.

  ```python
  # first step: the whole prompt goes through, and each layer keeps its keys and values
  logits, cache = self._forward_cached(prompt_ids, None, 0)
  # every next step: only the newest unit goes through
  logits, cache = self._forward_cached(next_id, cache, position)

  # inside each layer: the new key and value join the kept ones
  k = torch.cat([cache[layer][0], k], dim=2)
  v = torch.cat([cache[layer][1], v], dim=2)
  ```

- 🗳️ Several programs at once: `generate_many()` writes several continuations of the same caption side by side as one
  batch, which costs well under that many separate runs.

## 🧭 8. Planning and step-by-step reasoning

The model plans because its examples do. In every example with a caption, the plan comes before the code, so the model
learned to write the steps first. While it writes the code, attention lets it look back at the plan and follow it step by
step. This is a small, built-in form of thinking before answering.

![Planning: the model writes the caption's plan, then C code that looks back at the plan, then worked steps in version 3, then the explanation. A combined request runs steps from different topics, each passing its result to the next](images/flow_planning.svg)

Version 3 adds two kinds of reasoning practice:

- 👣 Worked steps: more than 1 in 4 programs show a trace between the code and the explanation. It lists the values after
  each step, and in about 62,000 programs also the calculations behind them. The example below doubles each number,
  then finds the largest total that fits within 33:

  ```c
  /* Trace: start -19 18 4 11; scale: (-19)*2=-38, 18*2=36, 4*2=8, 11*2=22 -> -38 36 8 22;
     best_fill: 8+22 fits in 33 -> 30 */
  ```

  The model sees how each result comes about, not only the final output. Python works out every calculation and checks it
  against the program's correct output.

  In simplified form, the dataset script writes the doubling step of the trace above like this:

  ```python
  values = [-19, 18, 4, 11]
  expected = [-38, 36, 8, 22]          # what the C program must print, worked out separately

  steps, results = [], []
  for v in values:                     # one written calculation per number
      r = v * 2
      steps.append(f"({v})*2={r}" if v < 0 else f"{v}*2={r}")
      results.append(r)
  assert results == expected           # the worked steps must agree with the correct output

  trace = "scale: " + ", ".join(steps) + " -> " + " ".join(map(str, results))
  # scale: (-19)*2=-38, 18*2=36, 4*2=8, 11*2=22 -> -38 36 8 22
  ```

  Each calculation is written out the way a person would check it by hand. If a worked step ever disagrees with the
  correct output, the script stops, so no example teaches a wrong step.
- 🧩 Hybrid programs: requests that combine steps from different topics, such as "take a text, measure each word, turn the
  lengths into points on a grid, mark them". The plan lists the steps, and each step passes its result to the next.
  Some whole topic pairs never appear together in training, so the test shows whether the model combines steps it
  learned separately: for 59 of 80 new combinations (74%), the first program printed exactly the right output.

| | Version 1 | Version 2 | Version 3 |
|---|---|---|---|
| Plan before the code | yes | yes | yes |
| Worked steps | no | no | yes |
| Steps combined across topics | no | within a family | across topics, tested on unseen topic pairs |

## ✅ 9. Checking the output

Everything the model writes can be checked with real tools: the C compiler and the program's own output.

![Checking: three programs for "Print the sum of 1 to 5" are built and run by gcc and print 15, 15 and 14. Two of three agree, so a program that prints 15 is shown. Without a majority the app says it is not sure](images/flow_checking.svg)

- 🔨 Syntax: `compiles()` asks gcc to build the code. When gcc is available, a program that does not build is not
  shown as the answer.
- ▶️ Running: `run_program()` builds and runs the code, with optional typed input, and returns what it printed and its
  exit code.
- 🗳️ Agreeing: the app writes several programs (3 by default) and compares what they print, as described below.
- 🔍 Explanations: `output_matches()` takes the lines an explanation quotes as output ("It prints "Sum: 15".") and checks
  that they appear in what the code really printed.

**🗳️ Agreeing and disagreeing programs**

The app writes several programs for the same caption and runs each one. If most of them print the same output, they
agree, and the app shows one of them. If they print different things, they disagree, and the app says it is not sure
instead (see [10. Declining](#-10-declining)). When a request has no values to compare, most programs must at least build
and run.

| | Version 1 | Version 2 | Version 3 |
|---|---|---|---|
| Notebook | keeps the first program gcc accepts | writes 5, runs them, answers if 3 agree | writes 5, runs them, answers if 3 agree |
| App, when released | keeps the first program gcc accepts | writes several, runs them, compares | the same, plus typed input and the explain-mode output check |

## 🤷 10. Declining

Knowing when not to answer makes the other answers more trustworthy. Three independent checks take care of it.

![Declining: the model's own reply leads to "Not trained on this topic", an unfamiliar request leads to an answer with a warning, and programs that disagree lead to "Not sure". When none applies, the app shows the answer](images/flow_declining.svg)

1. 💬 The model's own reply: the training data has examples that answer topics outside the data with one fixed
   line, so the model learned to write it. `is_refusal()` recognizes that line.
2. 📏 Familiarity: the model scores how familiar a caption, question or piece of code looks: the average
   log-probability it gives the text's own units. Text like the training data gets a high score, and new kinds
   of text a lower one. Each version's thresholds were measured on its own test and are stored with its model files.
3. 🗳️ Disagreement: if most of the programs it wrote do not agree, the app says that it is not sure instead of showing one.

*From `c_caption_model.py`*

```python
logp = F.log_softmax(logits[0, :-1].float(), dim=-1)
picked = logp.gather(1, torch.tensor(ids[1:], device=self.device)[:, None])
return picked[len(prefix) - 1:].mean().item()
```

| | Version 1 | Version 2 | Version 3 |
|---|---|---|---|
| Model's own decline | no | yes (4,500 examples) | yes (7,309 examples) |
| Familiarity notes | no | caption, question and code | caption, question and code |
| Unknown topics declined | always answers | 12 of 24 | 63 of 80 |

## 💻 11. The app (`app.py`)

The app runs inference: it uses the trained model on new requests, and no training happens in it. The Streamlit app runs the trained model on a laptop CPU, with no internet connection needed after the download.

- 📦 Finding the model: it looks for a newly trained `weights/best.pt`, then the published version 3, 2 or 1 files. A
  checkpoint carries its settings and vocabulary inside. Published files come as safetensors weights, a
  `config.json` and, for version 3, a `tokenizer.json`.
- 🔐 Checking the files: `files_match()` compares the downloaded files with their published SHA-256 checksums and shows a
  note if they differ.
- ⚡ Loading once: `@st.cache_resource` keeps the loaded model in memory across clicks and browser tabs.
- 🚦 One answer at a time: a lock lets one request use the model at a time. Building and running the programs happens
  outside the lock, so other tabs are not kept waiting.
- 🔗 Matching results: each result is stored with the request it answers (caption, input, settings), and shown only
  while that request is unchanged.
- 🔧 Fixing code: the app finds the changed lines itself, by comparing the pasted code with the fixed program
  (`changed_lines()`), and shows them as, for example, "Changed: line 12". The model's explanation is shown without
  the line numbers it names, because those are not always the right ones.
- 🛡️ Running programs: only when the app is served on this computer alone (127.0.0.1). Each program runs in a new
  temporary folder that is deleted afterwards, with a time limit, a 64 KB output limit, and every process it started
  stopped at the end. CPU time, memory and the number of processes are limited too: with `ulimit` on Linux and macOS
  (which also limits the file size), and with a job object on Windows.

*From `app.py`: writing several programs, then building and running them outside the lock*

```python
outs = run(lambda on_text: model.generate_many(f"/* Caption: {caption} */\n", tries, on_text=on_text, **settings))
with st.spinner("Building and running the programs..."):      # outside the lock, so other tabs can write
    runs = [run_program(o, RUNNER, program_input) if RUNNER and not is_refusal(o) else None for o in outs]
```

These screenshots show the app with version 3 on a laptop CPU, with the default settings and seed 1337, unless a caption names another seed. The app uses Streamlit's dark theme here. Light or dark can be chosen in the app's menu
(⋮ → Settings).

Write a program, for a request kept out of training, with seed 1: the model writes a plan, the code and an explanation. Three programs were written, built and
run, and all three printed the same output. The explanation names the key idea of a stack, gives the right number of lines and quotes the first and last
lines exactly.

![Writing a program for an array stack of size 3 with five pushes, and three of three programs printed the same output](images/app_write.png)

Give the programs some input: the request here is for a program that reads an HTTP request, the text a browser sends to a web
server. The text typed in the box "Input for the programs" goes to all three programs, and all three find the right method,
path, query, host and number of headers. The task is familiar from training, and the input is new.

![Writing a program that reads an HTTP request from the input box and prints its parts, and three of three programs printed the same output](images/app_input.png)

Combine topics: run-length coding and XOR never appear together in training. The program prints every step, so the app gives
those real values to the model when it writes the explanation.

![Writing a program that takes the run-length code of six numbers and then the XOR of all its values](images/app_combine.png)

A hybrid of two of the newest areas: a cosine transform turns eight pixels into eight coefficients, rounding keeps only 2 of them,
and the program rebuilds the pixels with an error of at most 3. These exact pixels never appear in training. All three
programs printed the same correct output, and every number in the explanation matches it.

![Writing a program that compresses eight pixels with a cosine transform and rebuilds them, and three of three programs printed the same output](images/app_compress.png)

Explain code, with the program run first: the explanation follows the real values of each step, from the start to the
last line. This program is also kept out of training.

![Explaining a program that applies ReLU and then a 1 2 1 convolution, next to its actual output](images/app_explain.png)

Fix a build error: gcc's message, the changed line found by comparing the two programs, the model's explanation and
the fixed program, checked to build. This program is a test item, kept out of training.

![Fixing a program where printf is misspelled on line 12: the app shows Changed: line 12, and the fixed program builds](images/app_fix.png)

Ask a question about one of the topics in the dataset:

![Answering "What is a race condition?"](images/app_ask.png)

A request on a topic outside the training data: the model says it was not trained on it, and the familiarity check adds a
note.

![Declining "Write a program that records sound from the microphone."](images/app_unknown.png)

## 🎓 12. Learning from feedback

There are two ways to give feedback.

![Learning from feedback. Version 3: ratings saved on this computer, learning with DPO until each better answer is clearly preferred, and a rated model saved apart. Versions 1 and 2: a corrected program checked by gcc, about 300 steps with the usual data, and answers compared before and after](images/flow_feedback.svg)

**In the version 1 and 2 notebooks: correct the model**

1. 📝 Mark the model's last program as right or wrong, and enter the correct code. gcc checks the code, and it is saved to
   `feedback.jsonl` in Google Drive.
2. 🎓 Tick `LEARN_NOW` to train a copy of the model for about 300 more steps. The corrections are mixed with normal training
   data, so the model keeps what it already knows.
3. 🔍 Compare the answers before and after, which the notebook shows together.

A few corrections are enough to teach one caption and similar wordings of it. Both cells are off by default, so running the
whole notebook never changes the model by accident.

**In version 3: rate the answers in the app**

A form under each answer records which answer was right and which was wrong. Ratings are saved only on the local computer, in
`feedback/ratings.jsonl`, one line per rating:

```json
{"kind": "ask", "prompt": "/* Question: ... */\n/* Answer:", "chosen": [" ..."], "rejected": [" ..."], "time": "..."}
```

Each line pairs a better answer with a worse one. Rating an answer does not change the model by itself. A separate step learns
from the saved ratings. The script is made for version 3:

```
python v3/learn_from_ratings.py
```

- 🎯 The method is direct preference optimization (DPO). Small updates make the better answer more likely and the worse one
  less likely, compared with the model before the ratings. Unlike RLHF (reinforcement learning from human feedback), it needs
  no separate reward model, so it runs on a laptop.
- 🏁 Training stops once every better answer is clearly preferred, so the model changes as little as possible.
- 💾 The result goes to `weights/rated/`. The model it started from stays unchanged. To use the new one, set `CHECKPOINT` to
  `weights/rated/c_caption_transformer.safetensors` before starting the app.

**How DPO learns from one rating, with an example**

The question is *"What does tolower('Q') return?"*. The model said `'Q'`. The rating says `'q'` is the right answer.

1. First, the script checks how much the model likes each of the two answers.
2. Then it nudges the model a little at a time: a bit toward `'q'` and a bit away from `'Q'`. The nudges stay small, so
   the rest of what the model knows changes very little.
3. The model also practices writing `'q'`, so it gives that answer on its own.
4. Training stops as soon as the model clearly prefers `'q'`.

So one rating, "this answer, not that one", is all the model needs to learn from.

**The same idea with a program**

The caption is *"Print the numbers from 1 to 5."* The app shows the programs the model wrote. One of them stops at 4
because its loop uses `<` instead of `<=`:

```c
/* not preferred: prints 1 2 3 4 */
for (int i = 1; i < 5; i++) printf("%d\n", i);

/* preferred: prints 1 2 3 4 5 */
for (int i = 1; i <= 5; i++) printf("%d\n", i);
```

Choosing one over the other makes the same kind of pair, and the same four steps teach the model to
write `i <= 5` for this caption.

🧪 A small test with 6 rated questions, after about 70 seconds of learning on a laptop CPU:

| | Before | After |
|---|---|---|
| 👍 The 6 rated questions, asked 3 times each | 3 of 18 right | 18 of 18 right |
| 🗣️ The same questions in other words, asked 3 times each | 11 of 18 right | 12 of 18 right |
| 💬 30 other questions | 30 right | 28 right |
| ✍️ Loss on 40 kept-out programs (lower is better) | 0.1060 | 0.1063 |

The two answers that changed for the worse were close neighbors of rated questions. For example, `toupper()` was affected by the
rated answer about `tolower()`. Rating close neighbors together, each with its own right answer, helps the model keep them
apart.

## 📊 13. Model evaluation

Evaluation answers one question: does the model solve requests it has not seen before? Each version was tested more
strictly than the one before it.

![Evaluation: for each request kept out of training, the model writes 5 programs, gcc builds and runs them, and each output is compared exactly with the right one, giving first program right, answered and right when answered](images/flow_evaluation.svg)

| | Version 1 | Version 2 | Version 3 |
|---|---|---|---|
| Test requests | a few chosen captions | 104 | 951 |
| Requests kept out of training | 6 | 52 | 636 |
| How a program is judged | read by hand, and compiled | compiled, run, output compared | compiled, run, output compared |
| Programs written per request | up to 5, until one compiles | 5 | 5 |
| Also tested | new wordings | explanations, questions, untrained topics | the same, plus new topics, combined topics and build errors |

### 13.1 How one request is tested

1. ✍️ The model writes 5 programs for the request.
2. 🔨 Each program is compiled and run.
3. 🎯 Each output is compared with the correct one, character for character.
4. 🗳️ If at least 3 programs print the same output, that counts as the model's answer. Otherwise it counts as "not sure".

### 13.2 How to read the results

| Number | Meaning |
|---|---|
| First program right | how often the first try is correct, without any checking |
| Answered | how often at least 3 of the 5 programs agree |
| Right when answered | how often an agreed answer is correct. This is closest to using the app |

Validation loss (section 5) is a different measure. It shows how well the model predicts the next piece of text, and is
used during training. The tests above show whether the programs work.

### 13.3 The version 3 test file

The generator writes the tests to `c_caption_heldout_v3.jsonl`, one per line:

| Kind | Task | Counts as right when |
|---|---|---|
| `familiar` | a request like the training data, with other values | the program prints exactly the right output |
| `program` | a request kept out of training | the program prints exactly the right output |
| `explain` | code kept out of training | the explanation states the first and last line of the real output |
| `qa` | a question wording kept out of training | the model answers, and its words are compared with a reference answer |
| `fix` | a program that does not build | the corrected program builds and prints the right output |
| `unknown`, `unknown_question` | an untrained topic | the model declines |

The `explain` score covers the output an explanation states. The rest of the explanation is not scored.

Some test requests are closer to the training data than others. For example, the right program may have the same structure as
one in training, with only other names and values. The test file marks each request, so both groups can be measured separately:

| Mark | Meaning | Share of the held-out programs |
|---|---|---|
| `"seen"` | a program with the same structure is in the training data | about 62% |
| `"new"` | no program in the training data has this structure | about 38% |

The results of all versions are in [VERSIONS.md](VERSIONS.md).

## 🧪 14. Things to try

1. 🌡️ Try temperature 0, 0.7 and 1.2 in the ✍️ cell, and compare the code.
2. ✏️ Reword a caption a little, and see if the plan and code follow.
3. 📋 Paste a short program into *Explain code*, and check the explanation against what it prints.
4. 🛠️ Remove one `;` from a program, paste it into *Fix a build error*, and see which line the app changes.
5. 🚀 Tick `QUICK_TEST` and run all cells: a test-size model trains in minutes.
6. 🌱 Change the *Seed* in the sidebar, and get a different program for the same caption.
7. 🗳️ Set *Programs to compare* to 5: the app writes 5 programs, runs each one, and answers only if most of them agree.
8. 💬 Ask a C question in *Ask a question*, such as "What does a pointer hold?"
9. 🤷 Ask for something outside C, such as a weather forecast, and see the model decline.
10. 👍 Rate a few answers, run `python v3/learn_from_ratings.py`, then ask again.

## 📘 15. Glossary

| Word | Meaning |
|---|---|
| Token | One unit the model reads: a character in versions 1 and 2, a sub-word in version 3. |
| Sub-word | A piece of text that appears often, learned from the data (8,192 of them in version 3). |
| Embedding | A learned list of numbers that represents a token or a position. |
| Attention head | One of several attention units in a block, each following different patterns. |
| Logit | The raw score for one possible next token, before softmax. |
| Parameter (weight) | A number the model learns during training. |
| Hyperparameter | A number chosen by a person before training or writing, such as the window size or the temperature. |
| Gradient | How the loss changes when one weight changes a little. Backpropagation computes it for every weight. |
| Validation set | Examples never trained on, used to see whether the model learns or memorizes. |
| Held-out test | Requests kept out of training, checked by running the programs the model writes. |
| Checkpoint | A saved copy of the weights (best.pt, latest.pt). |
| Fine-tuning | Training an already trained model a little more on new examples. |

## 📜 16. References

The datasets, libraries and papers this repo builds on are listed in [REFERENCES.md](REFERENCES.md).
