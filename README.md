# 📖🖋️ C-Caption Transformer: Learns C Programming Language and English Captions

A decoder-only transformer, built and trained from scratch, that writes short C programs from English captions, plans its steps, explains code and answers questions about C.

It is a character-level, decoder-only transformer (multi-head self-attention) trained in Google Colab on a T4 GPU, in
two versions: version 1 with about 11M parameters, and version 2 with about 20M parameters and much broader
data, which can often tell when a request is outside what it learned. Both learn three things from one text format:

```
/* Caption: Write a program to add 2 numbers. */   <- prompt: caption -> plan + code + explanation
#include <stdio.h>

/* Plan:                                           <- the model writes its steps first
   1. Read a and b.
   2. Store a + b in sum.
   3. Print the calculation. */
...
/* Explanation: The program reads a and b ... */   <- prompt with code -> explanation
// END

/* Question: What does malloc do? */               <- prompt: question -> answer
/* Answer: malloc() asks the heap for ... */
// END
```

> 🎯 SCOPE: Every part is implemented and trained here end to end, from the dataset generator and tokenizer to the attention layers, training loop, feedback fine-tuning and app, at a scale that trains on a free T4 GPU. Real-world applications usually start from a large pretrained model and adapt it through fine-tuning, prompting or RAG.

> ☁️ Google Colab provides the GPU for training; Google Drive stores the dataset and checkpoints.

> 📘 [DETAILS.md](DETAILS.md) explains the notebook and code step by step: the dataset, the model, training, generation and a glossary.

> 🤗 Both trained models are on Hugging Face: [laurelthejas/c-caption-transformer](https://huggingface.co/laurelthejas/c-caption-transformer), in safetensors format (version 2 in its `v2/` folder). The datasets and the version 2 test file are at [laurelthejas/c-caption-dataset](https://huggingface.co/datasets/laurelthejas/c-caption-dataset).

## ✨ Highlights of version 2

- ✅ Writes working programs for requests it never saw: 90% of them (47 of 52) printed exactly the right output when
  compiled and run.
- 🔤 Understands new wording: 81% of requests (21 of 26) were still correct when asked with words it never saw in training.
- 📖 Explains code correctly when it is written in the style it learned, including programs it never saw.
- 💬 Answered all 30 known C questions in the test.
- 🤷 Knows some of its limits: it declines some unknown topics itself, and the app warns when a request, a question
  or code to explain looks unfamiliar. The warnings caught all 12 unknown program topics, all 23 unknown questions and
  all 7 programs in other styles in the tests.
- 💻 Small and local: 20M parameters, built from scratch, and runs on a laptop CPU in seconds.

## 🔀 Two versions

| | Version 1 | Version 2 |
|---|---|---|
| Notebook | `c_caption_transformer.ipynb` | `v2/c_caption_transformer_v2.ipynb` |
| Parameters | about 11M | about 20M |
| Characters the model sees at once | 1,024 | 2,048 |
| Training data | 10,000 programs from 36 task families, 876 Q&A | the same, plus 131,274 programs from 26 new families and 4,500 "not trained on this topic" answers (166 MB) |
| Training | 8,000 steps, about 28 minutes on a T4 GPU | 24,000 steps in two stages, about 2.5 hours on a T4 GPU |
| Tested on | a few selected captions | 104 requests, half of them left out of training, checked by running the programs |

## 🆕 What is new in version 2

- 🧩 **Much broader data:** besides the version 1 programs, multi-step arithmetic, functions with up to 6 parameters,
  loops, patterns, linked lists, stacks and queues, trees, graphs, dynamic programming, sorting and searching, and
  more data structures and algorithms (such as heaps, hash tables, tries and shortest paths). Familiar requests also
  come with a twist, such as "skip the first number".
- 🔤 **More ways of asking:** about 30,000 programs ask for the same tasks in other words ("determine" for "find",
  "display" for "print"). The model learns them in a second training stage, the last 6,000 steps.
- ✅ **Checked by running:** the correct output of every new program is computed when the dataset is made, and a
  random sample of 3,000 programs was compiled and run to confirm it: all 3,000 matched.
- 🧪 **A fair test:** some combinations of each task family are left out of training. The test asks for them, runs
  the programs the model writes, and compares their output with the correct one.
- 🤷 **Topics it was not trained on:** for some topics outside its training, the model learned to answer that it was not trained on
  them. The app also measures how familiar a request looks and warns when it looks unlike the training data.
- 🗳️ **Write several, compare:** for each request, the app and the notebook write several programs and run
  them all. If most of them print the same result, one of them is shown. If they print different
  results, the model declines instead of showing a program that is probably wrong.

## 📁 Files

| File | What it is |
|---|---|
| 📓&nbsp;`c_caption_transformer.ipynb` | The version 1 Colab notebook: data loading, model, training, generation, checks |
| 📄&nbsp;`c_caption_dataset.txt` | The version 1 dataset: 10,000 programs from 36 task families, each with a step-by-step plan and an English explanation, plus 876 Q&A documents on 73 C topics |
| 🛠️&nbsp;`make_c_dataset.py` | The version 1 generator. `python make_c_dataset.py` recreates `c_caption_dataset.txt` exactly |
| 📓&nbsp;`v2/c_caption_transformer_v2.ipynb` | The version 2 notebook, with the outputs of its training run and tests |
| 🛠️&nbsp;`v2/make_c_dataset.py` | The version 2 generator. `python make_c_dataset.py` writes `c_caption_dataset_v2.txt` and the test file `c_caption_heldout_v2.jsonl` |
| 📘&nbsp;`DETAILS.md` | A step-by-step explanation of the notebook and code |
| 🖥️&nbsp;`app.py` | A Streamlit app to use a trained model on your own computer |
| 🧩&nbsp;`c_caption_model.py` | The notebook's model, with faster generation, used by the app |
| 📦&nbsp;`requirements.txt` | The libraries the app needs |
| 🔒&nbsp;`.streamlit/config.toml` | Keeps the app reachable only from your own computer |

📌 The version 2 dataset is too large for GitHub (166 MB). The v2 notebook builds it with `v2/make_c_dataset.py`
in a few minutes. The script makes the same random choices every time, so everyone gets exactly the same file.
You can also download it, with the test file, from [Hugging Face](https://huggingface.co/datasets/laurelthejas/c-caption-dataset).

## 💭 Plan-then-code reasoning

- 📝 **Plan first:** each training program has a numbered `/* Plan: ... */` before its code, so the model learns to
  write its steps and then code from them (the idea behind "chain of thought").
- 🔁 **Check and retry:** the version 1 notebook's last cell writes up to `TRIES` programs (a setting in that cell, 5
  by default) and keeps the first one that compiles. Version 2 runs several programs and compares what they print.

⚠️ Neither of these gives the model real understanding at this size. Version 1 shows the limit on twist captions such as
"Reverse an array but skip the first element.": the plan may mention the twist while the code still follows the
familiar pattern. Version 2 handles the twists it was trained on, but not new kinds of task (see Results).

## 🎓 Teach it with your feedback

👍 At the end of the notebook, the 📝 cell lets you mark the last generated program **👍 Correct** or **👎 Wrong** and
paste the correct code. The code is checked with gcc and saved to `MyDrive/c_caption_transformer/feedback.jsonl`.

🔧 Ticking `LEARN_NOW` in the 🎓 cell then fine-tunes a **copy** of the model (about 300 steps, a few minutes) on your
feedback mixed with normal training data, saves it to `<RUN_NAME>_feedback/best.pt`, and shows the answer before and
after. Each correction teaches that caption and close rewordings; a few corrections won't teach the model to solve
other new tasks.

🛡️ With their default settings both cells do nothing, so *Run all* never saves feedback or starts learning by accident.

## 🚀 Run it

**Version 1:**

1. ☁️ Upload `c_caption_dataset.txt` to Google Drive into `MyDrive/c_caption_transformer/`.
2. 📓 Open `c_caption_transformer.ipynb` in Colab (*File → Upload notebook*) and choose *Runtime → Change runtime
   type → T4 GPU*.
3. ▶️ Tick `QUICK_TEST` and *Run all* for a one-minute smoke test, then untick it and *Run all* for real training
   (8,000 steps, about 28 minutes on a free T4 GPU in the run shown in the notebook; the training cell prints the
   time left).

**Version 2:**

1. 📓 Open `v2/c_caption_transformer_v2.ipynb` in Colab and choose the T4 GPU as above.
2. ▶️ *Run all*. The 📚 cell builds the dataset in Google Drive with `v2/make_c_dataset.py` (a few minutes), and
   training takes about 2.5 hours. The 🧪 test cell takes about 15 minutes on a T4 GPU; the 💬 cell after it needs
   it, while ✍️ and 🔍 work without it.
3. ⏭️ To skip training, tick `USE_PUBLISHED_MODEL` in the ⚙️ cell: the notebook then downloads the trained model from
   Hugging Face.

💾 Checkpoints are written to `MyDrive/c_caption_transformer/<RUN_NAME>/` every 500 steps, and training resumes from
`latest.pt` after a disconnect. Version 1 uses `BLOCK_SIZE = 1024`: a typical program with its plan is about
870 characters, and about three quarters of them fit in the model's view completely. Version 2 uses 2,048, and every
program in its dataset fits completely.

## 🖥️ Use the app

The app runs a trained model on your own computer, on a CPU or a GPU. It can write a program from a caption, explain
C code, or answer a question, with sample inputs including the six test captions that are not in the training data.

1. 📥 Get the code and install the libraries:
   ```
   git clone https://github.com/laurelthejas/c-caption-transformer.git
   cd c-caption-transformer
   python -m venv .venv
   .venv\Scripts\activate          (macOS or Linux: source .venv/bin/activate)
   pip install -r requirements.txt
   ```
2. 💾 Download a trained model from [Hugging Face](https://huggingface.co/laurelthejas/c-caption-transformer) into
   the `weights/` folder, which is ignored by git. Version 2:
   ```
   pip install huggingface_hub
   hf download laurelthejas/c-caption-transformer v2/c_caption_transformer.safetensors v2/config.json --local-dir weights
   ```
   Version 1: `hf download laurelthejas/c-caption-transformer c_caption_transformer.safetensors config.json --local-dir weights`.
   The app uses version 2 if it is there. A checkpoint you train yourself also works: save `best.pt` from your run's
   folder in Google Drive as `weights/best.pt`, and the app uses it instead.
3. ▶️ Run `streamlit run app.py` and open http://127.0.0.1:8502.

⏱️ On an 8-thread laptop CPU, version 1 wrote a program in about 5 seconds, and an explanation or an answer
in about 1 second. Version 2 took 5 to 10 seconds for one program, about 11 seconds for three, and about 1.5 seconds
for an answer.

✅ If gcc is installed, the app builds and runs the programs it writes and compares their output. Without gcc, it says
so and skips the check.

## 📊 Results

**Version 1.** 📉 Validation loss fell steadily to about 0.06, with training and validation loss close together.
In tests:

| Test | Result |
|---|---|
| Familiar task ("Write a program to add 2 numbers.") | ✅ Correct plan, code and explanation |
| New wording of a familiar task ("…uppercase a string") | ✅ Correct |
| Familiar task + a twist ("Reverse the digits … and check whether it is the same number.") | ⚠️ Only the familiar half |
| New task ("Armstrong number", "ASCII value of a") | ❌ Writes the nearest familiar program (prime check, GCD) |

**Version 2.** 📉 Validation loss fell to 0.042 at step 24,000, with training and validation loss close together.
The test used 104 requests (captions asking for a program) from all 26 new task families (groups of similar tasks,
such as sorting or linked lists): 52 familiar requests and 52 that were left out of training. For each request the
model wrote 5 programs and answered only if at least 3 of them printed the same output. An answer counted as correct
only if that output was exactly right.

The first two rows and the unknown topics and questions come from the notebook's 🧪 cell. The other rows come from a
second test with the same model, run on a laptop.

| Test | Result |
|---|---|
| Requests left out of training | ✅ 90% correct (47 of 52) |
| Familiar requests | ✅ 81% correct (42 of 52) |
| Requests in words kept out of training ("work out" for "find", "lowest" for "smallest") | ✅ 81% correct (21 of 26) |
| Explanations of 104 programs, including ones it never saw | ✅ all name the right functions and values |
| Known C questions (30 from the training data) | ✅ all 30 answered, none wrongly declined |
| Topics it was never trained on (sound, Bluetooth, cryptography, machine learning) | ⚠️ 6 of 12 declined; the familiarity check flags all 12 |
| C questions outside its data (goto, signals, unions, errno, command-line arguments, wide characters) | ⚠️ 6 of 12 declined; the others get a confident, unrelated answer, but the app warns for all 12 |
| The six test captions that are not in the training data | ❌ 1 of 6 correct ("only the multiples of 3"); the others get the nearest familiar program, including three tasks it was trained on in other words (see Notes) |

- 💪 All correct in 18 of the 26 families: sorting and searching, bit operations, binary search trees, graphs, graph
  coloring, dynamic programming, hash tables, heaps, intervals, linked lists, loops, patterns, functions with many
  parameters, sliding window, two pointers, topological sort, union-find and the twist requests.
- 🩹 Weakest: stack and queue operations (1 of 4 correct). Each family was tested with only 4 requests, so results
  for a single family are rough; the totals are more reliable.

## 📝 Notes

- 💬 Why it answers this way: version 1 learned from 10,000 programs built from 36 task templates, so for a
  request outside those patterns, such as adding *and* multiplying in one program, it writes the closest program it
  has seen. Version 2 learned from many more families and combinations, so it handles new combinations inside those
  families, but a new kind of task still gets the closest program. Models such as GPT-2 use the same kind of
  transformer, but learn from millions of varied documents written by people, with over five times as many
  parameters as version 2, which is what lets them handle new wordings far better.
- 🔍 The model imitates patterns from its training data. It writes valid C for familiar tasks, but for new tasks it
  usually reuses the nearest pattern, so read what it produces. Explanations and answers can be confidently wrong in
  the same way. For questions outside its 73 Q&A topics, version 2 sometimes says it was not trained on the topic,
  and the app warns about the rest; version 1 always gives an answer. "Compiles" does not mean "correct", and numbers
  can disagree between the plan, the code and the explanation.
- 🧩 Explanations describe the pattern the model recognizes, not what the code does step by step. Programs in the style
  of its training data get correct explanations, including ones it never saw. But if you change the logic inside a
  familiar pattern, the explanation stays the same: with `n++;` and `n = n/3;` added inside the app's sample loop, the
  program never ends, and the model still says it counts the numbers from 3 to 62 except 26. The app does warn here,
  because the added lines make the code look unfamiliar.
- 🧪 Six test captions are deliberately absent from both datasets as written, so they measure generalization:
  "Find the second largest number in an array.", "Count the uppercase letters in a string.",
  "Print the sum of the even numbers from 1 to 100." and three twist captions: "Reverse an array but skip the
  first element.", "Count the vowels in a sentence, but not the letter e." and "Print the numbers from 1 to n,
  but only the multiples of 3." For version 1 all six are new tasks. Version 2's data contains four of
  these tasks with other wording or other numbers (the sum of the even numbers in a range, reversing but skipping
  the first, vowels except one letter, only the multiples of a number), so for version 2 they test new wordings;
  second largest and counting uppercase letters are new tasks for both.

## ⚖️ License

MIT: see [LICENSE](LICENSE). The datasets are generated by `make_c_dataset.py` and `v2/make_c_dataset.py` in this
repository; there are no third-party files. At runtime the notebooks use PyTorch, matplotlib and gcc (preinstalled in
Colab) and, only if `USE_SHAKESPEARE` is on, download [Tiny Shakespeare](https://github.com/karpathy/char-rnn) (public
domain text). These are not included here and keep their own licenses.

## 🔗 Related projects

- [🎨 Diffusion Models: Image Generation and Captioning](https://github.com/laurelthejas/diffusion-models-image-generation-and-captioning):
  fine-tunes Stable Diffusion for text-to-image and image-to-image, and trains a text-to-image diffusion model from
  scratch on Fashion-MNIST.
- [🧩 Autoencoders: Feature Extraction, Colorization and Enhancement](https://github.com/laurelthejas/autoencoders-recognize-colorize-enhance):
  three image autoencoders trained from scratch on CIFAR-10, which recognize objects and find similar images, add
  color to grayscale images, and remove noise and blur.
- [🧭 Travel Guide Assistant: RAG vs GraphRAG vs Agentic RAG](https://github.com/laurelthejas/travel-guide-assistant):
  answers questions about 10 city travel guides in three different ways, side by side, running locally on a laptop
  CPU.
- [🎙️ State Space Models for Speech: Keyword Spotting and Speech to Text](https://github.com/laurelthejas/state-space-models-speech-recognition):
  S4D and Mamba-2-style state space models built and trained from scratch: a keyword spotter for 35 spoken commands,
  and an open-vocabulary speech recognizer that transcribes English letter by letter, with a character-level language
  model that corrects its spelling.
