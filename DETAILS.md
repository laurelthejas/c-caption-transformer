# 📖🖋️ C-Caption Transformer: the notebook and code explained

*How version 1, an 11M-parameter transformer, learns from scratch to write and explain short C programs, how each part of the notebook works, and what version 2 (20M parameters, much broader data) changes.*

## 🎯 1. What does it do?

The C-Caption Transformer is a language model of about 11 million parameters trained from scratch in Google Colab. It learned three things from one text format:

- **Write a program:** give it a caption, it writes a step-by-step plan, the C code and an English explanation.
- **Explain code:** give it a C program, it writes an explanation.
- **Answer questions:** ask about a C topic (such as malloc or pointers), it writes a short answer.

*One training example: caption, plan, code, explanation, then // END*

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

> **The key idea:** the model never sees rules about C. It only reads thousands of examples like the one above and learns to continue text in the same style, one character at a time.

> This project explores the workings of a transformer by building and training a small one end to end. For real-world applications, the usual approach is to start from a large pretrained model and adapt it through fine-tuning, prompting or RAG.

## 💡 2. Five ideas to understand first

| Idea | In plain words |
|---|---|
| **Characters become numbers** | A computer can only calculate with numbers, so every character (`a`, `b`, `{`, `;`, a space…) gets an ID. This model knows 92 different characters. |
| **Guess the next character** | Training is a guessing game: read some text, guess the next character, check the real one, adjust a little. Repeat millions of times. |
| **Loss = how wrong the guesses are** | A number that goes down as the model gets better. 0 would mean perfect guesses. |
| **Attention = looking back** | To guess well, each position looks back at the earlier characters and decides which ones matter (for example, the matching opening brace). |
| **Learning vs memorizing** | Some programs are kept aside (validation). If the model does well on those too, it learned patterns instead of memorizing the training text. |

## 📚 3. The dataset (make_c_dataset.py)

Nobody typed 10,000 programs by hand. The script `make_c_dataset.py` generates them from templates and randomly varies the names, types, values, loop styles and comment wording, so the model sees thousands of different programs rather than one program repeated.

- 10,000 programs from 36 task families (sums, leap years, GCD, binary search, linked lists, files…).
- Each program has a caption, a numbered plan written before the code, the code, and an explanation.
- 876 question-and-answer documents about 73 C topics are added at the end.
- Running `python make_c_dataset.py` recreates exactly the same file, because the random generator always starts from the same seed.

> **A fair test:** six captions are deliberately never in the dataset, for example “Find the second largest number in an array.” They show whether the model can handle something new.

## 🗺️ 4. A tour of the notebook

The notebook has 19 cells in four parts. Settings are form fields (the `#@param` markers), so you can change values in Colab without editing code.

| Cell | What it does |
|---|---|
| **⚙️ Settings** | Every setting in one place: run name, data file, steps, model size. QUICK_TEST runs a tiny version in about a minute to catch mistakes. |
| **🔧 Setup** | Finds the GPU, connects Google Drive and creates the checkpoint folder. |
| **📚 Load the dataset** | Reads the dataset file, splits it into documents at // END, and keeps some aside for validation. |
| **✅ Check with gcc** | Asks the C compiler whether the training programs are valid C. |
| **🔤 Tokenizer + batches** | Turns characters into IDs and cuts random training windows out of the text. |
| **🏗️ Model** | Defines the transformer: embeddings, attention, blocks. |
| **🚀 Train** | The training loop. Saves checkpoints and resumes automatically after a disconnect. |
| **📉 Loss curve** | Draws training and validation loss so you can see learning (and spot memorizing). |
| **✍️ Use the model** | Loads best.pt and offers write_program, explain_code and ask. |
| **🔍 Valid and new?** | For each generated program: does gcc accept it, and is it new or a copy? |
| **💬 Try the model** | Type a caption or question; it writes up to TRIES programs and keeps the first that compiles. |
| **📝 + 🎓 Feedback** | Mark an answer right or wrong, paste the correct code, and optionally fine-tune a copy of the model on your corrections. |

## 🔤 5. Turning text into numbers (the tokenizer)

The notebook makes a list of every character in the data and gives each one an ID. `stoi` means “string to integer” and `itos` is the reverse:

*From the 🔤 cell*

```python
chars = sorted(set(train_text + val_text))
stoi = {ch: i for i, ch in enumerate(chars)}     # e.g. {'a': 52, ...}
itos = {i: ch for ch, i in stoi.items()}

def encode(s):            # text -> list of ids
    return [stoi[c] for c in s if c in stoi]

def decode(ids):          # list of ids -> text
    return "".join(itos[i] for i in ids)
```

To train, `get_batch()` cuts 16 random windows of 1,024 characters out of the text. The target is the same window shifted one character to the right, so at every position the answer is just the next character:

| Input (x) | i | n | t | ␣ | m | a | i | n |
|---|---|---|---|---|---|---|---|---|
| **Target (y)** | n | t | ␣ | m | a | i | n | ( |

> **In plain words:** every window gives the model 1,024 small quizzes at once: “after these characters, what comes next?”

## 🏗️ 6. The model: a decoder-only transformer

Each character goes through these stages. The numbers are the real settings of the trained model:

**Character IDs** → **Embeddings** (384 numbers each) → **6 transformer blocks** (attention + thinking) → **Scores for all** (92 characters)

### 6.1 Embeddings: meaning plus position

*From the 🏗️ cell*

```python
self.tok_emb = nn.Embedding(vocab_size, N_EMBD)   # learned vector for each character ("what")
self.pos_emb = nn.Embedding(BLOCK_SIZE, N_EMBD)   # learned vector for each position ("where")
...
x = self.tok_emb(idx) + self.pos_emb(torch.arange(T))
```

Each character becomes a list of 384 numbers (its “ID card”), and each position 0 to 1,023 gets its own list too. Adding them tells the model both **what** the character is and **where** it is.

Why 384? It is a design choice, `N_EMBD = 384` in the ⚙️ Settings cell, not something calculated: large enough to hold useful patterns, small enough to train on a single free Colab GPU, and it splits evenly across the 6 attention heads (6 × 64 = 384).

### 6.2 Self-attention: looking back

*From the 🏗️ cell (the heart of attention)*

```python
q, k, v = self.qkv(x).split(C, dim=2)
y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
```

- **Query, key, value:** each position asks a question (query), offers a label (key) and carries information (value). Matching queries to keys decides who listens to whom.
- **is_causal=True:** a position may only look at earlier characters, never ahead. That is what “decoder-only” means: like writing a story one word at a time.
- **6 heads:** attention runs 6 times in parallel (64 numbers each), so different heads can focus on different things, such as brackets, variable names or the plan.

### 6.3 A block, and the stack

*One transformer block*

```python
def forward(self, x):
    x = x + self.attn(self.ln1(x))     # look at earlier characters
    return x + self.mlp(self.ln2(x))   # think about what was found
```

LayerNorm keeps the numbers in a stable range, and the “x +” parts (residual connections) let information flow straight through. Six blocks are stacked. At the end, a final layer turns the 384 numbers into one score for each of the 92 characters.

| Setting | Value | Meaning |
|---|---|---|
| **BLOCK_SIZE** | 1,024 | Characters the model can see at once (a whole typical program) |
| **N_EMBD** | 384 | Numbers describing each position |
| **N_HEAD** | 6 | Attention heads per block (64 numbers each) |
| **N_LAYER** | 6 | Transformer blocks stacked |
| **DROPOUT** | 0.2 | Switches off 20% of signals during training, to reduce overfitting (memorizing) |
| **Parameters** | ≈ 11.1 million | All the learned numbers together |

### 6.4 Softmax: from scores to probabilities

The final layer outputs a raw score (a logit) for each of the 92 characters, and these scores can be any number. Softmax converts them into probabilities that are positive and add up to 1: raise e to the power of each score, then divide each result by their total.

| | Character A | Character B | Character C |
|---|---|---|---|
| **Raw score** | 2.0 | 1.0 | 0.1 |
| **After softmax** | 0.66 | 0.24 | 0.10 |
| **After softmax, temperature 0.7** | 0.77 | 0.18 | 0.05 |

For example, after `int mai`, suppose the next characters `n`, `l` and `d` get the scores above. Softmax gives `n` a 66% chance of being picked, or 77% at the notebook's temperature of 0.7, so the model will most likely write `main`.

Softmax is used in three places:

- **Attention:** `scaled_dot_product_attention` applies it to the query-key match scores, so each position's attention weights add up to 1.
- **Training:** `F.cross_entropy` applies it internally as log-softmax, which is why the model outputs raw scores and has no softmax layer of its own.
- **Generation:** temperature divides the scores before softmax, and top-k sets the excluded scores to minus infinity, which gives them a probability of 0.

*From the ✍️ cell: choosing the next character*

```python
nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
```

### 6.5 LayerNorm and batch normalization

This model uses LayerNorm, not batch normalization (BatchNorm). BatchNorm rescales each feature using its mean and variance across the examples in a batch, and stores running averages to use at inference. It is common in image models, but its behavior depends on the batch size and differs between training and inference.

LayerNorm computes the mean and variance from the 384 numbers at each position, independently of the rest of the batch. It therefore behaves the same way during training (16 windows) and generation (one sequence).

## 🚀 7. Training: the guessing game

Every training step does four things:

**1. Take a batch** (16 random windows) → **2. Guess** (forward pass + loss) → **3. Find the blame** (backward pass) → **4. Adjust** (optimizer step)

- **AdamW** decides how much to change each of the 11 million numbers, using the gradient (the direction that lowers the loss).
- **Learning rate schedule:** a short warm-up, then big steps early and smaller steps later (cosine decay), like sanding with coarse then fine sandpaper.
- **Evaluation every 250 steps:** the loss is measured on training text and on validation text the model never trains on.
- **Checkpoints:** best.pt (lowest validation loss so far), latest.pt (to resume after Colab disconnects) and a numbered copy every 500 steps, all saved to Google Drive.

*From the 🚀 cell: the learning rate schedule*

```python
def lr_at(step):
    if step < WARMUP:
        return LEARNING_RATE * (step + 1) / WARMUP          # warm-up
    progress = min(1.0, (step - WARMUP) / max(1, MAX_ITERS - WARMUP))
    return MIN_LR + 0.5 * (LEARNING_RATE - MIN_LR) * (1 + math.cos(math.pi * progress))
```

The real run trained for 8,000 steps on a T4 GPU. The best checkpoint's validation loss was 0.053, with training and validation loss close together, so the model did not memorize the training programs. The validation programs come from the same templates, though, so this shows the model handles new variations of familiar tasks, not new tasks (see section 11). The 📉 cell draws both curves; if they drift apart, the model is memorizing.

## ✍️ 8. Using the model: writing one character at a time

Generation repeats one small step: show the model the text so far, get scores for the next character, pick one, add it, repeat, until the model writes `// END`.

*From the ✍️ cell: the three prompt formats*

```python
def write_program(caption):
    return generate(f"/* Caption: {caption} */\n")

def explain_code(code):
    return generate(code + "\n/* Explanation:")

def ask(question):
    return generate(f"/* Question: {question} */\n/* Answer:")
```

- **Temperature (0.7):** lower means safer, more predictable choices; higher means more variety and more mistakes.
- **Top-k (20):** only the 20 most likely next characters are allowed, which avoids silly picks.
- **Plan first:** because every training example has a plan before the code, the model writes its steps first and then codes from them, a simple form of “chain of thought”.
- **Check and retry:** the 💬 cell writes up to 5 programs and keeps the first one that gcc accepts.

> **Honest checks:** the 🔍 cell asks two questions for every program: does gcc accept it, and is it an exact copy of a training program? A good model compiles AND writes new combinations of what it learned. And “compiles” does not mean “correct”: always read the code.

## 🎓 9. Teaching it with feedback

After trying the model, you can mark its last program 👍 Correct or 👎 Wrong and paste the correct code (the 📝 cell). The code is checked with gcc and saved to Google Drive. Ticking LEARN_NOW in the 🎓 cell fine-tunes a **copy** of the model for about 300 steps on your corrections mixed with normal training data, and shows the answer before and after. A few corrections teach that caption and close rewordings, not brand-new skills.

## 💻 10. Running it on a CPU: the app

Training needs a GPU, but the trained checkpoint (`best.pt`, saved by your training run) is small enough to run on a normal laptop CPU. The Streamlit app, `app.py`, does this: the README shows how to start it. One trick makes it fast:

> **The KV cache:** the notebook's generate() re-reads the whole text for every new character, which is fine on a GPU but takes minutes per program on a CPU. Remembering the attention keys and values that were already computed turns each new character into one small step. `c_caption_model.py` does this, and a test confirmed that with the same seed it writes exactly the same text as the notebook's method, including after the text grows past the model's 1,024-character view.

The app's three modes use the notebook's three prompt formats, and its settings are the notebook's: temperature, top-k and **Programs to compare**, which writes that many programs, runs them and shows one only if most of them agree (section 12.4). The model classes in `c_caption_model.py` are exact copies of the notebook's, so a checkpoint from any training run loads in the app.

These screenshots show the app with the version 2 model on a laptop CPU (default settings, seed 1337).

Write a program: the model writes a plan, the code and an explanation. Three programs were written, built and run, and all three printed the same triangle, so the app shows one of them with its output.

![Writing a program for "Print a right triangle of stars with 6 rows."](images/app_write.png)

Explain code: the sample program is not in the training data, and the explanation is correct.

![Explaining a program that counts the numbers from 3 to 62 except 26](images/app_explain.png)

Ask a question about one of the C topics in the dataset:

![Answering "What does malloc do?"](images/app_ask.png)

A request on a topic outside the training data: the model says it was not trained on it, and the familiarity check adds a warning.

![Declining "Play a sound file."](images/app_unknown.png)

## 📊 11. Results and limits

| Test | Result |
|---|---|
| **Familiar task (“Write a program to add 2 numbers.”)** | ✅ Correct plan, code and explanation |
| **New wording of a familiar task (“…uppercase a string”)** | ✅ Correct |
| **Familiar task with a twist (“Reverse an array but skip the first element.”)** | ⚠️ Only the familiar half: it reverses the whole array |
| **New task (“Find the second largest number”, “Armstrong number”)** | ❌ Writes the nearest familiar program instead (find the largest, prime check) |

- The model imitates patterns. For familiar tasks it writes valid, sensible C; for new tasks it reuses the nearest pattern.
- Why it answers this way: the model learned from 10,000 programs built from 36 task templates, so for a request outside those patterns, such as adding *and* multiplying in one program, it writes the closest program it has seen. Models such as GPT-2 use the same kind of transformer, but learn from millions of varied documents written by people, with over ten times as many parameters, which is what lets them handle new wordings far better.
- Explanations can be confidently wrong, and numbers can disagree between the plan, the code and the explanation (for example a binary search on an array that is not sorted).
- The key takeaway: a model of this size learns patterns, not understanding. Bigger models and more varied data push the limits further, but reading what a model writes always matters.

## 🆕 12. Version 2: broader data, a fair test and knowing its limits

Version 1 handles familiar tasks well, but for anything new it writes the nearest program it has seen. Version 2 (`v2/c_caption_transformer_v2.ipynb`) keeps the same kind of model and asks: with much broader data and a bigger model, does it learn to combine what it knows?

The answer is yes, within the task families it learned:

- ✅ For requests it never saw, 90% of its programs printed exactly the right output when compiled and run.
- 🔤 81% of requests were still correct when asked with words it never saw in training.
- 📖 It explains programs in its training style correctly, including ones it never saw.
- 🤷 It says it was not trained on some topics outside its data, and the app warns about requests that look unfamiliar.

### 12.1 The data (v2/make_c_dataset.py)

- **Version 1's data comes first, unchanged:** the file starts with version 1's 10,000 programs and 876 Q&A documents, character for character.
- **100,974 new programs from 26 task families:** multi-step arithmetic, functions with up to 6 parameters, loops, star and number patterns, linked lists, stacks and queues, binary search trees, graphs, dynamic programming, sorting and searching, intervals, two pointers, sliding window, tries, graph coloring, grid paths, heaps, hash tables, union-find, topological sort, Dijkstra's shortest paths, backtracking, bit operations, matrices, and familiar requests with a twist ("skip the first number", "only the even ones").
- **Values in the caption:** a caption such as "Insert 50, 30, 70, 20 and 40 into a binary search tree and print its inorder traversal." has exactly one correct output, so a program can be checked by running it.
- **Correct by construction:** for every new program, a Python version of the same task computes the output the C program must print (with C's rules, for example that `7 / 2` is 3). A random sample of 3,000 programs was compiled and run: all 3,000 printed exactly that output.
- **Counting left to the program:** the programs work out the length of an array with `sizeof(values) / sizeof(values[0])` instead of a number typed into the code, so the model never has to count the values.
- **More ways of asking:** about 30,000 more programs ask for the same tasks in other words, for example "determine" for "find", "display" for "print" and "greatest" for "largest". A few words, such as "work out" and "lowest", are kept out of training so the test can check new wording fairly.
- **"Not trained on this topic":** 4,500 documents answer requests and C questions on topics outside the data (such as sockets, threads or graphical windows) with one fixed line: `/* Answer: I was not trained on this topic, so I can't write a reliable program for it. */`.
- **Size:** 146,650 documents, 166 MB. That is too large for GitHub, so the notebook builds the file in a few minutes. The script makes the same random choices every time, so everyone gets exactly the same file.

### 12.2 A fair test

The generator describes each program by its combination of choices, such as "binary search tree, insert, then print in order". About 1 in 20 combinations (1 in 8 for the twists) never appear in the training data. They go into the test file `c_caption_heldout_v2.jsonl` with their expected output, together with familiar requests and topics the model never saw. A model that only memorized does well on the familiar requests and poorly on the left-out ones.

### 12.3 The model and training

| Setting | Version 1 | Version 2 |
|---|---|---|
| **BLOCK_SIZE** | 1,024 | 2,048 (every program fits completely) |
| **N_EMBD** | 384 | 448 |
| **N_HEAD** | 6 | 7 (64 numbers each) |
| **N_LAYER** | 6 | 8 |
| **DROPOUT** | 0.2 | 0.1 |
| **Parameters** | ≈ 11.1 million | ≈ 20.3 million |
| **Training** | 8,000 steps | 24,000 steps in two stages, about 2.5 hours on a T4 GPU |

With so many new programs, the 876 hand-written answers would be a tiny share of the training text, so each answered question is repeated 6 times in it (`QA_REPEAT`). The validation programs are not repeated.

Training has two stages. Stage 1 (steps 0 to 18,000) uses the documents before a line marked "Stage 2" in the dataset. Stage 2 (steps 18,000 to 24,000) starts from the best stage 1 weights and uses all documents, which adds the reworded requests and more "not trained on this topic" answers, with a lower learning rate so the new documents are learned without undoing stage 1. Both stages run in one go in the 🚀 cell.

The final model reached a validation loss of 0.042 at step 24,000, with training and validation loss close together.

### 12.4 Write several, compare, and decline

- **Agreement:** for each request the model writes 5 programs, and gcc builds and runs them. If the caption contains values, at least 3 programs must print the same output; otherwise at least 3 must build and run. If they disagree, the model declines instead of guessing.
- **Refusal:** if at least 3 of the 5 programs are the "not trained on this topic" line, the model declines.
- **Familiarity:** the model also scores how familiar a caption looks: the average log-probability it gives the caption's characters. On the test's own captions, 98% score above −0.751; a request below that looks unlike anything in the training data, and the app says so.
- **Familiar questions:** the app scores questions the same way, after writing them like the training questions (capital first letter, "I", a question mark), since a known question typed in lowercase looks unfamiliar. Below −0.66 it warns that the answer is probably a guess. On 44 test questions this warned for all 23 on unknown topics (such as goto, errno and typedef) and all 5 wrong answers on known topics, and for 1 of the 16 correct answers. The threshold was chosen on these same questions, so treat it as a first estimate.
- **Familiar code:** for "Explain code", the app scores how familiar the pasted program looks. 80 programs in the training style (half of them never trained on) all scored above −0.36; 7 programs in other styles, such as Hello world, a switch statement or `strtok`, all scored below −0.56, and the model explained all 7 wrongly. Below −0.45 the app warns that the explanation is probably wrong.

### 12.5 Results and limits

The test used 104 requests (captions asking for a program): 2 familiar and 2 left-out requests from each of the 26 task families. An answer counts as correct only if the output the programs agree on is exactly right.

The first two rows and the unknown topics and questions come from the notebook's 🧪 cell. The other rows come from a second test with the same model, run on a laptop.

| Test | Result |
|---|---|
| **Requests left out of training** | ✅ 90% correct (47 of 52) |
| **Familiar requests** | ✅ 81% correct (42 of 52) |
| **Requests in words kept out of training ("work out" for "find", "lowest" for "smallest")** | ✅ 81% correct (21 of 26) |
| **Explanations of 104 programs, including ones it never saw** | ✅ all name the right functions and values |
| **Known C questions (30 from the training data)** | ✅ all 30 answered, none wrongly declined |
| **Topics it was never trained on (sound, Bluetooth, cryptography, machine learning)** | ⚠️ 6 of 12 declined; the familiarity check flags all 12 |
| **C questions outside its data (goto, signals, unions, errno, command-line arguments, wide characters)** | ⚠️ 6 of 12 declined; the others get a confident, unrelated answer |
| **The six test captions from section 3** | ❌ 1 of 6 correct; the others get the nearest familiar program |

- Version 2 combines what it learned within its task families: it did even better on left-out combinations (90%) than on familiar ones (81%), so it learned the patterns instead of memorizing programs.
- 18 of the 26 families were correct on every test request, among them sorting and searching, binary search trees, graphs, dynamic programming, hash tables, heaps, linked lists, topological sort and union-find.
- It still only knows its task families. "Find the second largest number" is not one of them, so it finds the largest instead, just like version 1.
- New wordings are its main weakness. Four of the six test captions are tasks that version 2 was trained on in other words or with other numbers, for example "Program to find the sum of the even numbers from 4 to 34." Asked "Print the sum of the even numbers from 1 to 100.", it printed the even numbers instead of their sum. Only "only the multiples of 3" came out right.
- Explanations describe the pattern the model recognizes; the model does not follow the code step by step. Programs in the style of its training data get correct explanations, including ones it never saw (like the app's sample in section 10). Change the logic inside a familiar pattern, though, and the explanation stays the same. With two lines added to the sample's loop, `n++;` and `n = n/3;`, n goes back and forth between 1 and 2 and the program never ends, yet with three different seeds the model still answered: "The if inside the loop keeps n only when n != 26 is true. matches counts the numbers that pass." The app's code check does warn for this program, because the two added lines make it look unfamiliar. Following each step of a program needs far larger models trained on far more code.
- The weakest family was stack and queue operations (1 of 4 correct). With 4 requests per family, single family results are rough; the totals are more reliable.
- The model itself declines only some unknown topics. The familiarity check catches more, so the app shows a warning for requests that look unfamiliar.

## 🧪 13. Try it yourself

1. **Turn the temperature up and down** with TEMPERATURE in the ✍️ cell (0, 0.7, 1.2). When does the code break?
2. **Try a twist caption:** change a familiar caption slightly and see whether the plan and the code follow your change.
3. **Explain your own code:** paste a short program in a different style. Is the explanation right?
4. **Train a tiny model:** tick QUICK_TEST in Colab and Run all. It trains in about a minute; compare its output with the real model's.
5. **Change the data:** run make_c_dataset.py with fewer programs, train a new run, and compare the loss curves.

## 📘 14. Glossary

| Word | Meaning |
|---|---|
| **Transformer** | A neural network that uses attention to decide which earlier parts of the text matter. |
| **Decoder-only** | Each position may only look back, never ahead. Used for writing text. |
| **Token** | One unit of text the model reads. Here a token is a single character. |
| **Embedding** | A learned list of numbers that represents a token or a position. |
| **Attention head** | One “reader” inside attention; 6 heads read in parallel with different focus. |
| **Parameters** | The learned numbers inside the model (about 11.1 million here). |
| **Loss** | How wrong the model's guesses are; training pushes it down. |
| **Validation set** | Data kept aside to check whether the model learned or memorized. |
| **Checkpoint** | A saved copy of the model's numbers (best.pt, latest.pt). |
| **Temperature / top-k** | Settings that control how adventurous the model's choices are. |
| **Fine-tuning** | Training an already trained model a little more on new examples. |

## 📜 15. Credits

The model follows published work, with thanks to its authors:

- **Transformer:** Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser and Illia Polosukhin. [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762). NeurIPS 2017. The attention mechanism and the transformer block used here.
- **Decoder-only language models:** Alec Radford, Karthik Narasimhan, Tim Salimans and Ilya Sutskever. [*Improving Language Understanding by Generative Pre-Training*](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf). OpenAI, 2018. The GPT design of training a transformer to predict the next token.
- **Tiny Shakespeare:** the optional extra training text (`USE_SHAKESPEARE`, off by default), compiled by Andrej Karpathy for [char-rnn](https://github.com/karpathy/char-rnn) from the works of William Shakespeare (public domain).
- **Tools:** PyTorch for the model and training, GCC for checking the programs, and Streamlit for the app.
