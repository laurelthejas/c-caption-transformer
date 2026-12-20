# 📖🖋️ C-Caption Transformer: Learns C Programming Language and English Captions

A transformer, built and trained from scratch, that writes C programs from English captions, plans its steps,
explains code and answers questions about C. It runs on a laptop, with no internet connection needed after the download.


Ask for a program in plain English, and the model writes a plan, the code and an explanation:

```c
/* Caption: Reverse a string in place. */   <- the request
#include <stdio.h>                          <- the model writes the rest
#include <string.h>

/* Plan:
   1. Write reverse_string() for buffer.
   2. Set i to the first index and j to the last.
   3. Swap the two characters and move i and j inwards until they meet.
   4. Reverse lemon and print it. */
...
/* Explanation: reverse_string() swaps characters from both ends of buffer, moving inwards
   until the two indexes meet. main() reverses the word lemon in place and prints it. */
```

The app then checks the programs before it shows one:

![How the app answers: the model writes several programs, gcc builds and runs them, and the app shows one when most of them agree. If they disagree, or the topic is outside the training data, it says so.](images/flow_answer.png)

There are three versions, each trained on more data with a larger model. Version 3 is the newest and the one to use.

> 🎯 SCOPE: Every part is implemented and trained here end to end, from the dataset generator and tokenizer to the attention layers, training loop and app, at a scale that trains on free T4 GPUs. Real-world applications usually start from a large pretrained model and adapt it through fine-tuning, prompting or RAG.

| Where to go next | |
|---|---|
| 🖥️ Try the model on a local computer | [Run the app](#️-run-the-app) |
| ☁️ Train the model on a free GPU | [Run the notebooks](#️-run-the-notebooks) |
| 📘 Learn how it works inside | [DETAILS.md](DETAILS.md) |
| 📈 Compare versions 1, 2 and 3, with all results | [VERSIONS.md](VERSIONS.md) |
| 🤗 Download the models and datasets | [Models](https://huggingface.co/laurelthejas/c-caption-transformer) and [datasets](https://huggingface.co/datasets/laurelthejas/c-caption-dataset) on Hugging Face |

## ✨ Highlights of version 3

- 🧰 Writes programs on more than 270 kinds of tasks, from arrays, data structures and algorithms to operating systems,
  networking, compilers, databases, graphics, dates, game theory and basic machine learning.
- 🎯 When it answered a request kept out of training, the program printed exactly the right output 88% of the time. On
  version 2's test, all 52 kept-out requests were right on the first try.
- 🧩 Combines steps from different topics in one program, such as "keep the even values, square each one, then print the sum".
- 👣 Learned from explanations that follow the values step by step, such as `3+5=8, 8+2=10`.
- 🔧 Learned to turn a compiler message into a corrected program.
- 💬 Answers questions on 580 topics, and says so when a topic is outside its training.
- 🗳️ Writes several programs for each request, runs them, and shows one only if most of them agree.
- 💻 99.2M parameters, trained on two free T4 GPUs in about 23 hours, and small enough for a laptop CPU.

Every different program in its dataset was built, and nearly all were also run with gcc's memory checks, to confirm that they
print exactly what they should. [DETAILS.md](DETAILS.md#-2-the-dataset-generator) describes these checks.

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

The app has three modes:

| Mode | What it does |
|---|---|
| Write a program | Writes several programs for the caption, runs them, and shows one when most of them agree. A box passes typed input to programs that read it. |
| Explain code | Explains pasted C code. An optional box also runs the code, to compare the explanation with what it really prints. |
| Ask a question | Answers a question about C. |

The sidebar sets the temperature, the seed and how many programs to compare. Answers can also be rated; ratings
are saved only on the local computer, in `feedback/ratings.jsonl`.

🛡️ To check its work, the app runs each program in a temporary folder that is deleted afterwards, with limits on time,
memory and output. Programs run on the local computer, so pasted code should come from a trusted source.

## ⌨️ Use the model from Python

After steps 1 and 2 above, run this from the repository folder:

```python
from c_caption_model import CCaptionModel, find_compiler, run_program

model = CCaptionModel("weights/v3/c_caption_transformer.safetensors", "cpu")     # or "cuda"

program = model.write_program("Reverse a string in place.")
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
| Version 3 | `v3/c_caption_transformer_v3.ipynb` | Kaggle, two T4 GPUs | about 8 hours for one full run; 23 hours of training in all for the released weights |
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
| `python v3/make_c_dataset.py` | `c_caption_dataset_v3.txt` (870 MB) and the test file `c_caption_heldout_v3.jsonl`, in about 12 minutes |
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

## 📊 Results

Each program is compiled and run, and counts as right only if it prints exactly the right output.

| Version 3 test | Result |
|---|---|
| Requests like the training data | 93% right on the first try (225 of 242) |
| Requests kept out of training, including the newest topics | 72% right on the first try (278 of 384), and 88% when it answers |
| New combinations of steps from different topics | 78% right on the first try (60 of 77), and 90% when it answers |
| Questions about C | 30 of 30 in the wordings of the data; 35% on the right topic in new wordings |
| Topics it was never trained on | 67 of 80 declined by the model itself |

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

## 📁 Files

```text
c-caption-transformer/
├── README.md                            start here
├── DETAILS.md                           how everything works
├── VERSIONS.md                          versions compared, with results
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

Released under the [MIT License](LICENSE). All code and datasets are original work of this project.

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
