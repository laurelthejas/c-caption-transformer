# 📖🖋️ C-Caption Transformer: Learns C Programming Language and English Captions

A transformer, built and trained from scratch, that learns and writes C programs from English captions, plans its steps,
explains code and answers questions about C. It also repairs C programs that do not build. It runs on a laptop, with no internet connection needed after the download.


Ask for a program in plain English, and the model writes a plan, the code and an explanation. The first line
below is the request, and the model writes everything after it:

```c
/* Caption: Convert the times 12:00, 17:05 and 12:23 to 12-hour time with AM and PM. */
#include <stdio.h>

/* Plan:
   1. Store the hours and minutes.
   2. Use AM before 12 and PM from 12 on.
   3. Show the remainder by 12, with 12 in place of 0.
   4. Print the result. */
int main(void) {
    const int times[][2] = {{12, 0}, {17, 5}, {12, 23}};
    int n = sizeof times / sizeof times[0];
    for (int i = 0; i < n; i++) {
        int hour = times[i][0], minute = times[i][1];
        const char *half = hour < 12 ? "AM" : "PM";
        int shown = hour % 12 == 0 ? 12 : hour % 12;    /* 0 and 12 are both shown as 12 */
        printf("%02d:%02d = %d:%02d %s\n", hour, minute, shown, minute, half);
    }
    return 0;
}
/* Explanation: Hours from 12 on belong to PM. The remainder by 12 gives the hour on a
   clock face, and a remainder of 0 is written as 12. For example, 12:00 becomes 12:00 PM. */
```

This request was never seen in training, and the model wrote this with seed 4 (a setting in the app's sidebar). The
program compiles with gcc and prints exactly the expected output:
`12:00 = 12:00 PM`, `17:05 = 5:05 PM` and `12:23 = 12:23 PM`.

The app then checks the programs before it shows one:

![How the app answers: the model writes several programs, gcc builds and runs them, and the app shows one when most of them agree. If they disagree, no program is shown as the answer, and a topic outside the training data is declined.](images/flow_answer.svg)

> 🎯 SCOPE: Every part is implemented and trained here end to end, from the dataset generator and tokenizer to the attention layers, training loop and app, at a scale that trains on free T4 GPUs, so every step can be studied and reproduced. Many applications start from a large pretrained model, and here the parts inside such a model are built and trained directly.

| Where to go next | |
|---|---|
| 🖥️ Try the model on a local computer | [Run the app](#️-run-the-app) |
| ☁️ Train the model on a free GPU | [Run the notebooks](#️-run-the-notebooks) |
| 🪜 Choose between versions 1, 2 and 3 | [Which version to choose](#-which-version-to-choose) |
| 📘 Learn how it works inside | [DETAILS.md](DETAILS.md) |
| 📈 Compare versions 1, 2 and 3, with all results | [VERSIONS.md](VERSIONS.md) |
| 🤗 Download the models and datasets | [Models](https://huggingface.co/laurelthejas/c-caption-transformer) and [datasets](https://huggingface.co/datasets/laurelthejas/c-caption-dataset) on Hugging Face |

## ✨ Highlights of version 3

- ✍️ Writes programs on more than 470 kinds of tasks, from arrays, data structures and algorithms to operating systems,
  networking, compilers, databases, graphics, dates and game theory.
- 🔬 Also covers statistics, numerical methods, linear algebra, transforms, image processing, computer vision, language
  processing, deep learning, generative and agentic AI, reinforcement learning, fuzzy logic, embedded devices and robotics,
  with programs that combine them.
- 🎯 On requests from these areas kept out of training, 86% of the first programs printed exactly the right output.
- 🧩 Combines steps from different topics in one program, such as "keep the even values, square each one, then print the sum".
- 👣 Trained on step-by-step reasoning traces, such as `3+5=8, 8+2=10`, which show how each result comes about.
- 🔧 Finds and fixes build errors from the code alone, across 15 kinds of mistakes.
- 💬 Answers questions on 764 topics, and says so when a topic is outside its training.
- 🗳️ Writes several programs for each request, runs them, and shows one only if most of them agree.
- 💻 99.2M parameters, trained on two free T4 GPUs in about 32 hours. Using it needs no GPU: it runs on a laptop CPU.

Every different program in its dataset was built, and nearly all were also run with gcc's memory checks, to confirm that they
print exactly what they should. [DETAILS.md](DETAILS.md#-2-the-dataset-generator) describes these checks.

## 📊 Results

Each program is compiled and run, and counts as right only if it prints exactly the right output. Every one of the 951
test requests counts, including those that leave the values open.

| Version 3 test | Result |
|---|---|
| Requests like the training data | 81% right on the first try (254 of 315), and 87% when it answers |
| Requests kept out of training, earlier topics | 68% right on the first try (328 of 482), and 83% when it answers |
| Of these, new combinations of steps from different topics | 74% right on the first try (59 of 80) |
| Requests kept out of training, the 14 newest areas | 86% right on the first try (132 of 154), and 91% when it answers |
| Build errors of 9 newer kinds of mistakes | 84% fixed (113 of 135) |
| Questions kept out of training | 91% answered (559 of 613) |
| Topics it was never trained on | 63 of 80 declined by the model itself |

[VERSIONS.md](VERSIONS.md) has the full results of all three versions, side by side.

On an 8-thread laptop CPU, version 3 took 5 to 7 seconds to write one program, about 7 seconds to write three at
once, and about 1 second to answer a question.

## 📝 Good to know

- 🧩 The model writes code in the style of its training data, and it learned to combine steps from different topics in one
  program. For a task far from anything it learned, it may write the closest program it knows.
- ✅ A program can compile and still not be logically correct. To help with this, the app writes several programs, runs
  them and compares what they print.
- 🔍 Explanations and answers are worth a quick check, especially on less familiar topics. In *Explain code*, the app can
  also run the code and show its real output.
- 🤷 The model learned to say when a topic is outside its training, instead of guessing. It does not catch every case, so
  the app also adds a note when a request looks unlike the training data.

## 🪜 Which version to choose

| Version | Folder | Best for |
|---|---|---|
| ⭐ Version 3 | `v3/` | Learning C with the model: it plans, writes, explains step by step and fixes C programs that do not build. The recommended version |
| Version 2 | `v2/` | A closer look at how a transformer is trained and tested: training in two stages, and a test that runs the programs on requests kept out of training. About 2.5 hours on one free GPU |
| Version 1 | the root folder | A quick first look at how a transformer works, trained in about 28 minutes |

The files in the root folder are version 1, kept as the simplest starting point.

## 🖥️ Run the app

Requirements: Python 3.11 or newer, [git](https://git-scm.com/downloads), and about 2 GB of free disk space.

**1. Get the code and install the libraries**

Windows (PowerShell):

```powershell
git clone https://github.com/laurelthejas/c-caption-transformer.git
cd c-caption-transformer
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS or Linux:

```bash
git clone https://github.com/laurelthejas/c-caption-transformer.git
cd c-caption-transformer
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**2. Download the trained model** (version 3, about 400 MB)

⭐ Version 3 is recommended, for both the model and the dataset. Versions 1 and 2 are compact and quick to train, a good
fit for learning and quick experiments.

```
hf download laurelthejas/c-caption-transformer --include "v3/*" --local-dir weights
```

**3. Install gcc** (recommended)

With gcc, the app builds and runs the programs it writes and compares their output. Without it, the app still
works but cannot check them.

| System | Command |
|---|---|
| Windows | `winget install BrechtSanders.WinLibs.POSIX.UCRT`, then open a new terminal |
| macOS | `xcode-select --install` |
| Ubuntu or Debian | `sudo apt install gcc` |

**4. Start the app**

```
streamlit run app.py
```

Open http://127.0.0.1:8502. Next time, activate `.venv` again and repeat only this step.

The app has four modes:

| Mode | What it does |
|---|---|
| Write a program | Writes several programs for the caption, runs them, and shows one when most of them agree. A box passes typed input to programs that read it. |
| Explain code | Explains pasted C code. An optional box also runs the code, to compare the explanation with what it really prints. |
| Fix a build error | Fixes pasted C code that does not build, and shows which line changed. It checks that the fixed program builds, and an optional box also runs it. |
| Ask a question | Answers a question about C. |

The sidebar sets the temperature, the top-k, the seed and how many programs to compare. Answers can also be rated, and ratings
are saved only on the local computer, in `feedback/ratings.jsonl`.

🛡️ The app checks its own work: it compiles and runs each program in a temporary folder that is deleted afterwards. A
built-in guard ends any run that goes past 5 seconds, 2 GB of memory or 64 KB of output, so the app keeps running
smoothly even if a program gets stuck in an endless loop. Pasted code runs only when its run option is ticked.

## 🔧 Setup tips

| Situation | What to do |
|---|---|
| "Trained model not found" | Check that `weights/v3/` holds `c_caption_transformer.safetensors`, `config.json` and `tokenizer.json`. |
| "gcc check: not available" | Install gcc (step 3), open a new terminal and start the app again. `gcc --version` should print a version. |
| `hf` or `streamlit` is not recognized | Activate the environment again: `.venv\Scripts\activate`, or `source .venv/bin/activate`. |
| PowerShell will not run the activate script | Run `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again. |
| Writing is slow | Lower *Programs to compare* in the sidebar, or use version 2, which is smaller: download `"v2/*"` in step 2 and leave out version 3. |
| Port 8502 is already in use | `streamlit run app.py --server.port 8503` |
| An NVIDIA GPU is not used | On Windows, pip installs the CPU build of PyTorch. Pick the CUDA build at [pytorch.org](https://pytorch.org/get-started/locally/). |

## ⌨️ Use the model from Python

After steps 1 and 2 above, run this from the repository folder:

```python
from c_caption_model import CCaptionModel, find_compiler, run_program

model = CCaptionModel("weights/v3/c_caption_transformer.safetensors", "cpu")     # or "cuda"

program = model.write_program("Convert the times 12:00, 17:05 and 12:23 to 12-hour time with AM and PM.", seed=4)
print(program)
print(run_program(program, find_compiler()))          # (what it printed, exit code); needs gcc

print(model.ask("What does malloc do?"))
print(model.explain_code(open("my_program.c").read()))
```

`write_program`, `ask` and `explain_code` also take `temperature`, `top_k` and `seed`. The same seed gives the same
answer. `explain_code` picks the most likely words by default, which keeps its calculations steadier.

## ☁️ Run the notebooks

Each notebook builds its data, trains the model, and then generates and tests programs. All three run on free GPUs.

| | Notebook | Where | Training time |
|---|---|---|---|
| Version 3 | `v3/c_caption_transformer_v3.ipynb` | Kaggle, two T4 GPUs | about 8 hours for one full run, and 32 hours of training in all for the released weights |
| Version 2 | `v2/c_caption_transformer_v2.ipynb` | Google Colab, one T4 GPU | about 2.5 hours |
| Version 1 | `c_caption_transformer.ipynb` | Google Colab, one T4 GPU | about 28 minutes |

Start with `QUICK_TEST` in the ⚙️ settings cell. It trains a tiny model, which shows every cell working before a long run.

**Version 3 on Kaggle**

1. On [Kaggle](https://www.kaggle.com), choose *Create → Notebook*, then *File → Import Notebook*, and pick the
   notebook file.
2. In the right panel, choose *Accelerator: GPU T4 x2* and turn *Internet* on. Both need a phone-verified account.
3. For a quick trial, set `QUICK_TEST = True` and run all cells. Then set it back to `False`.
4. Choose *Save Version → Save & Run All*. The run continues on Kaggle with the browser closed. The 📚 cell builds the
   dataset by itself.
5. If a run stops at its time limit, attach its output as an input and run again. Training continues from the last
   saved step.

**Version 2 on Google Colab**

1. Open the notebook in [Colab](https://colab.research.google.com) (*File → Upload notebook*) and choose
   *Runtime → Change runtime type → T4 GPU*.
2. Choose *Run all*. The 📚 cell builds the dataset in Google Drive in a few minutes.
3. To skip training, tick `USE_PUBLISHED_MODEL` in the ⚙️ cell. The notebook then downloads the trained model.

**Version 1 on Google Colab**

1. Upload `c_caption_dataset.txt` to Google Drive, into `MyDrive/c_caption_transformer/`.
2. Open the notebook in Colab, choose the T4 GPU as above, and choose *Run all*.

Versions 1 and 2 save a checkpoint to Google Drive every 500 steps and continue from it after a disconnect.

**Use a newly trained model in the app**

- Version 3: copy the files of the notebook's `export_v3/` folder into `weights/v3/`.
- Any version: save the run's `best.pt` as `weights/best.pt`. The app uses this file first.

## 🗂️ Build the datasets

The generators need only Python, and make exactly the same file every time:

| Command | What it writes |
|---|---|
| `python v3/make_c_dataset.py` | `c_caption_dataset_v3.txt` (977 MB) and the test file `c_caption_heldout_v3.jsonl` |
| `python v2/make_c_dataset.py` | `c_caption_dataset_v2.txt` (166 MB) and the test file `c_caption_heldout_v2.jsonl` |
| `python make_c_dataset.py` | `c_caption_dataset.txt` (9 MB, already in this repository) |

Two more scripts work on the version 3 dataset, and one option checks its programs:

```bash
# also compile and run 2,000 of the programs (needs gcc)
python v3/make_c_dataset.py --verify 2000

# report where the data is one-sided
python v3/check_dataset.py c_caption_dataset_v3.txt

# learn the sub-word vocabulary
python v3/train_tokenizer.py c_caption_dataset_v3.txt
```

The datasets and test files can also be downloaded from
[Hugging Face](https://huggingface.co/datasets/laurelthejas/c-caption-dataset).

## 📁 Files

```text
c-caption-transformer/
├── README.md                            start here
├── DETAILS.md                           how everything works
├── VERSIONS.md                          versions compared, with results
├── REFERENCES.md                        datasets, libraries and papers
├── LICENSE                              MIT
│
├── app.py                               the Streamlit app
├── c_caption_model.py                   the model, used by the app
├── requirements.txt                     libraries the app needs
├── .streamlit/config.toml               app settings (this computer only)
├── images/                              screenshots, diagrams and the loss chart
├── weights/                             not in git: downloaded models
│
├── v3/                                  version 3 (newest)
│   ├── c_caption_transformer_v3.ipynb   training notebook (Kaggle)
│   ├── make_c_dataset.py                dataset generator
│   ├── train_tokenizer.py               learns the sub-words
│   ├── check_dataset.py                 finds one-sided data
│   └── learn_from_ratings.py            learns from ratings saved in the app
│
├── v2/                                  version 2
│   ├── c_caption_transformer_v2.ipynb   training notebook (Colab)
│   └── make_c_dataset.py                dataset generator
│
├── c_caption_transformer.ipynb          version 1 notebook (Colab)
├── make_c_dataset.py                    version 1 dataset generator
└── c_caption_dataset.txt                version 1 dataset
```

## ⚖️ License

Released under the [MIT License](LICENSE). All code and datasets are original work.
Libraries by other authors and the papers behind the methods are acknowledged in [REFERENCES.md](REFERENCES.md).

## 🔗 Related projects

- [🎨 Diffusion Models: Image Generation and Captioning](https://github.com/laurelthejas/diffusion-models-image-generation-and-captioning):
  fine-tunes Stable Diffusion for text-to-image and image-to-image, and trains a text-to-image diffusion model from
  scratch on Fashion-MNIST.
- [🧩 Autoencoders: Feature Extraction, Colorization, Enhancement and Background Removal](https://github.com/laurelthejas/autoencoders-recognize-colorize-enhance-segment):
  four image autoencoders trained from scratch: three on CIFAR-10, which recognize objects and find similar images, add
  color to grayscale images, and remove noise and blur, and a fourth that removes the background from images.
- [🧭 Travel Guide Assistant: RAG vs GraphRAG vs Agentic RAG](https://github.com/laurelthejas/travel-guide-assistant):
  answers questions about 10 city travel guides with RAG, GraphRAG and Agentic RAG side by side, and offers them
  through an MCP server and a browser agent, all running locally on a laptop CPU.
- [🎙️ State Space Models for Speech Recognition](https://github.com/laurelthejas/state-space-models-speech-recognition):
  S4D and Mamba-2-style state space models built and trained from scratch: a keyword spotter for spoken commands, and
  an open-vocabulary speech recognizer that writes English in pieces of words, with a word list and a language model
  that keep real words and likely sentences.
