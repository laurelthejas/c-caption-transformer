# 📈 C-Caption Transformer: versions 1, 2 and 3 compared

The C-Caption Transformer turns an English request (a caption) into a plan, a C program and an explanation, and it
answers questions about C. It was trained from scratch and developed over three versions. Each version builds on the
one before it, with broader training data, a larger model and a stricter test.

The training text comes from the dataset scripts in this repository. For versions 2 and 3, the script also works out
what each program must print, so the programs can be checked by running them.

How to run each version is in the [README](README.md), and how everything works is in [DETAILS.md](DETAILS.md).


## 🧭 At a glance

| | Version 1 | Version 2 | Version 3 |
|---|---|---|---|
| 🧠 Model size | 11.1M parameters | 20.3M parameters | 99.2M parameters |
| 🧱 Layers | 6 | 8 | 12 |
| 👀 Attention heads | 6 | 7 | 12 |
| 🔢 Numbers per position | 384 | 448 | 768 |
| 🔤 Reads text as | characters | characters | sub-words (8,192 pieces of C and English) |
| 📏 Sees at once | 1,024 characters | 2,048 characters | 2,048 sub-words, about 2.8 times more text than version 2 |
| 📚 Training data | 10,000 programs, 876 Q&A | about 141,000 programs, 166 MB | about 581,000 programs, 977 MB |
| 🧩 Kinds of tasks | 36 | 62 | more than 470 |
| 🔁 Training steps | 8,000 | 24,000, in two stages | 59,500, in eight stages |
| ⏱️ Training time | about 28 minutes | about 2.5 hours | about 32 hours |
| 💻 Trained on | Google Colab, one T4 GPU | Google Colab, one T4 GPU | Kaggle, two T4 GPUs |
| 🧪 Tested with | a few chosen captions | 104 requests, half of them kept out of training, checked by running the programs | 951 requests, many of them kept out of training, checked by running the programs |

⭐ Recommended: version 3, for both the [model](https://huggingface.co/laurelthejas/c-caption-transformer/tree/main/v3) and the
[dataset](https://huggingface.co/datasets/laurelthejas/c-caption-dataset) (`c_caption_dataset_v3.txt`). It covers the widest
range of topics. Versions 1 and 2 are compact and quick to train, in about 28 minutes and 2.5 hours, which makes them
a good fit for learning and quick experiments.

- 🏗️ Same design: all three are decoder-only transformers, built from scratch.
- 📈 Growing capacity: each version has more layers and more numbers per position, so it can hold more patterns. In
  return, training takes longer.

## 📚 What each version learned from

### Version 1

10,000 short programs from 36 kinds of tasks, each with a plan and an explanation: add two numbers, reverse a string,
find the largest value in an array, store a point in a struct, and more. It also has 876 questions and answers on 73 C
topics.

### Version 2

Everything in version 1, plus about 131,000 programs from 26 new kinds of tasks:

| Area | Added in version 2 |
|---|---|
| Calculations and loops | arithmetic in several steps, functions with up to 6 parameters, counted loops, patterns of characters |
| Data structures | more array tasks, linked lists, stacks and queues, heaps, hash tables, tries, binary search trees, matrix multiplication and transpose |
| Graphs | searching a graph, shortest paths, coloring, topological sort, finding connected groups |
| Algorithms | sorting and searching, dynamic programming, sliding window, two pointers, merging intervals, backtracking, bit operations |
| Tasks with a twist | a familiar task with one change, such as "skip the first number" |

**Help with real requests**

| | Examples | Amount | What they teach |
|---|---|---|---|
| 💬 | New wordings | about 30,000 of the programs | The same tasks in other words, such as "determine" for "find". Learned last, in a second stage of training. |
| 🤷 | Knowing its limits | 4,500 short answers | To say when a topic is outside its training. |

### Version 3

Everything in versions 1 and 2, plus about 440,000 programs from more than 400 new kinds of tasks, and 764 question topics in all:

| Area | Added in version 3 |
|---|---|
| C in depth | number types, pointers, memory, unions and enums, 2D and 3D arrays, objects in plain C, programs split into `.c` and `.h` files |
| Algorithms | spanning trees, network flow, balanced trees, text search, cycle detection, multiplying very long numbers |
| Applied math | root finding with Newton's method, fitting a line to points, softmax probabilities, binomial coefficients, matrix rotation |
| Math optimization | linear programming, transportation, assignment, inventory, finding the minimum of a function |
| Systems | scheduling, paging, processes, threads, files and system calls |
| Compilers and tools | parsing, code generation, assemblers, linkers, small interpreters |
| Networking | TCP sockets, web, file, mail and chat servers and the programs that connect to them |
| Theory of computation | models of computation, automata, grammars, logic |
| Databases | table queries, joins, indexes, transactions, crash recovery |
| Data compression and coding | compression, error correction, classical ciphers |
| Dates and times | calendars, days between dates, ages, clock times |
| Graphics and games | character-grid drawing, windows, 3D shapes, small games, terminal colors and keys |
| Hardware, simulated | device registers, small embedded tasks, an elevator controller |
| AI and signals | neural network math, decision trees, learning from rewards, rule-based reasoning, filters |
| Statistics and probability | averages and spread, confidence intervals, distributions, Bayes' rule, simulations, correlation |
| Numerical methods | Euler's method, Taylor series, divided differences, interpolation, Simpson's rules, Jacobians and Hessians, gradient descent, hill climbing, simulated annealing, Lagrange points, solving equations |
| Linear algebra and calculus | determinants, inverses, eigenvalues, projections, PCA, derivatives, integrals, Lagrange multipliers |
| Transforms | Fourier (DFT, FFT, 2D, short-time), cosine, Haar, Walsh, Laplace, z-transform, filters and their poles |
| Images and vision | filters, edges, thresholds, regions, morphology, corners, lines, boxes and the motion of shapes, with simulated cameras |
| Language processing | tokens, n-grams, TF-IDF, similarity, stemming, translation scores, small classifiers |
| Deep learning | layers, activations, losses, backpropagation, convolution, attention, optimizers such as Adam, weight decay and early stopping |
| Generative and agentic AI | sampling, beam search, small language models, denoising, retrieval. Agents with tools, plans, memory, checks and limits |
| Reinforcement learning and fuzzy logic | returns, Q-learning, SARSA, policy gradient, TD learning. Fuzzy sets, rules and fuzzy control of devices |
| Embedded devices and robotics | simulated washing machines, refrigerators, routers, phones and laptops. Robot arms, odometry, PID, Kalman filters, path planning |
| Hybrid programs | programs that join these areas, such as PCA with a classifier, a Fourier transform with fuzzy control, or a camera with steering |
| Game theory | best strategies, auctions, fair shares, take-away games, game search |
| Skills in combination | programs that bring several topics together, such as sorting, graphs and graphics in one program, with the calculations of many steps written out |
| Program repair | 16,497 worked examples across 15 kinds of mistakes, each from a program that does not build to a corrected, working program |

The full list of topics is on the [dataset card](https://huggingface.co/datasets/laurelthejas/c-caption-dataset).

## 🧠 How it learns

In training, the model predicts each next piece of an example, and every miss adjusts its weights toward the
right piece. An example of a program has four parts, in this order:

1. 💬 Caption: the request in plain English.
2. 📝 Plan: the steps, in numbered lines, before any code.
3. 💻 Code: the C program.
4. 📖 Explanation: what the code does and what it prints.

Writing the plan first helps: the model decides the steps, then follows them in the code. After training, the
same prediction runs forward: the app gives it a caption and it continues with a plan, code and explanation.

What changed across the versions:

- 🪜 Training in stages (versions 2 and 3): the first stage learns the main data, and each later stage continues from those
  weights with new examples, so the model keeps what it knew and adds to it.
- 🧪 A fair test (versions 2 and 3): some combinations are kept out of training on purpose. The test asks for them,
  compiles and runs the programs the model writes, and compares their output with the correct one.
- 🔤 Sub-words (version 3): see the next section.

## 🔤 From characters to sub-words

A model reads text as a list of small units. Versions 1 and 2 used single characters, and version 3 uses sub-words
(pieces of words), as most large language models do. The 8,192 pieces were learned from the training data itself,
so common bits of C and English, such as ` printf` or ` string`, became one piece each.

The same line of code, as each version reads it:

```text
    printf("Sum: %d\n", total);

Versions 1 and 2: 31 units, one per character
Version 3:        12 units  [   ][ printf][("][Sum][:][ %][d][\][n][",][ total][);]
```

**How sub-words help version 3**

Characters were a good, exact starting point for versions 1 and 2. Sub-words build on that:

| | Characters (versions 1 and 2) | Sub-words (version 3) | What it brings |
|---|---|---|---|
| 🧩 One unit is | a single letter, digit or sign | often a whole word, such as ` printf` or ` total` | the model works with meaningful pieces of C and English |
| ✂️ The line above | 31 units | 12 units | fewer steps to read or write the same code |
| 📏 Text in 2,048 units | 2,048 characters | about 5,700 characters (2.8 times more) | longer programs fit, together with their plan and explanation |
| 🔗 Related parts of a program | further apart in units | closer together in units | a variable and its later uses are easier to connect |
| 🔤 Spelling | written letter by letter | common words come as one piece | more of the learning goes into what the program does |
| 🔢 Numbers | digit by digit | digit by digit | values stay just as exact |

The wider range of version 3 comes from three things together: sub-words, more training data and a larger model.

**How the details stay exact**

- 🔢 Numbers: each digit is its own piece (`0`, `1`, ...), so the model still works with values digit by digit.
- 🔣 Rare characters: they are written from smaller pieces, down to single bytes, so any character is possible.
- ✅ Nothing is lost: 2,000 sample texts were turned into pieces and back, and all 2,000 came out identical.

## ✍️ Caption, plan, code, explanation and answers

| | Version 1 | Version 2 | Version 3 |
|---|---|---|---|
| Caption | fixed wordings from its 36 kinds of tasks | many wordings, including words kept out of training | more wordings, from short commands to full questions, also with typed input |
| Plan | numbered steps for familiar tasks | numbered steps, also for combinations it never saw | numbered steps in several layouts, also for new combinations of topics |
| Code | correct for familiar tasks, and a new task gets the closest familiar program | correct for most requests kept out of training (see the results below) | correct for most requests kept out of training, on a much wider range of topics |
| Explanation | correct for programs in its own style | names the right functions and values for all 104 test programs | follows the values step by step, strongest when the app runs the program first |
| Answers | 73 C topics, always gives an answer | all 30 known questions answered, declines some unknown ones | 764 topics, declines most unknown ones, and the app adds a note to unfamiliar questions |

## 📊 Measured results

### 🚀 Version 3's own test

Version 3 has its own test, broader and stricter than version 2's.

✅ A program counts as right only if it prints exactly the right output, character for character.

**What the test contains**

| | | Version 2's test | Version 3's test |
|---|---|---|---|
| ✍️ | Requests for a program | 104 | 951 |
| ⚙️ | Programs written, built and run | 520 | almost 4,800 |
| 🧩 | Combined topics | none | 110, most of them kept out of training |
| 💬 | Questions | 30 | 613, all in new wordings |
| 📖 | Explanations | 104, checked for the right names and values | 596, checked for the program's real output |
| 🛠️ | Programs to fix | none | 100, plus 135 with 9 newer kinds of mistakes |
| 🤷 | Topics outside the data | 24 | 80 |

**Results**

Each program score is the share of requests whose first program printed exactly the right output. Every one of the 951
test requests counts, including those that leave the values open, such as "write a stack".

| | What is tested | Version 3 |
|---|---|---|
| 🏠 | Familiar requests | 81% (254 of 315) |
| 🔒 | Requests kept out of training, earlier topics | 68% (328 of 482) |
| 📚 | – the first topics of version 3 | 80% (160 of 200) |
| 🧩 | – new combinations of topics | 74% (59 of 80) |
| 🌱 | – the later topics | 54% (109 of 202) |
| 🔬 | Requests kept out of training, the 14 newest areas | 86% (132 of 154) |
| 🗳️ | When it answers: familiar requests | 87% right (254 of 293) |
| 🗳️ | When it answers: requests kept out of training, earlier topics | 83% right (335 of 406) |
| 🗳️ | When it answers: the 14 newest areas | 91% right (130 of 143) |
| 📖 | Explanations of combined programs, after running the program | 66% state every result right (158 of 241) |
| 📖 | Explanations from the code alone | 44% state every result right (262 of 596) |
| 💬 | Questions kept out of training | 91% answered (559 of 613) |
| 💬 | Questions in new wordings, earlier topics | 28% on the right topic (110 of 389) |
| 🛠️ | Build errors fixed | 63 of 100 |
| 🔧 | Build errors of 9 newer kinds of mistakes | 84% fixed (113 of 135) |
| 🤷 | Topics outside the data, declined by the model | 63 of 80 |

- 🔒 The wording of every kept-out request was compared with the training data. Eight have the same wording as a training
  request, and they are counted here like the rest.
- 🗳️ The model writes 5 programs for each request and answers when at least 3 of them print the same output.
- 📖 Explaining works best with "Also build and run this code" in the app: the model then gets the real values of each step.
  This is also the way to explain programs that read typed input, because their code alone does not contain the values.
- 💬 Questions work best in the wording of the data, where all 30 tested questions were answered right. For other wordings,
  the app shows a note when a question looks unfamiliar. In the test, the note appeared for 95% of the answers on a
  different topic (242 of 255).

### ⚖️ Versions 2 and 3 on the same test

Both models get the 104 requests from version 2's test: 52 familiar and 52 kept out of training.

| | What is tested | Version 2 | Version 3 |
|---|---|---|---|
| 🏠 | Familiar requests | 79% | 98% |
| 🔒 | Requests kept out of training | 87% | 98% |
| 🤷 | Topics outside the data, declined | 6 of 12 | 11 of 12 |
| 💬 | Known C questions, wrongly declined | 0 of 30 | 0 of 30 |

🎲 A model picks its words partly at random, so version 2's numbers differ by a few points from its own test below.

🕰️ Version 3's numbers here were measured before its last training stage, which added the newer kinds of build errors.

### 📗 Version 2's own test

For each request, the model wrote 5 programs. It answered only if at least 3 of them printed the same output.

| | What was tested | Result |
|---|---|---|
| 🔒 | Requests kept out of training | 90% correct (47 of 52) |
| 🏠 | Familiar requests | 81% correct (42 of 52) |
| 🔁 | Requests in new words, such as "work out" for "find" or "lowest" for "smallest" | 81% correct (21 of 26) |
| 📖 | Explanations of 104 programs, some never seen before | all name the right functions and values |
| 💬 | Known C questions | all 30 answered |
| 🤷 | Program requests outside the data | 6 of 12 declined by the model, all 12 flagged by the familiarity check |
| ❓ | Questions outside the data | 6 of 12 declined by the model, all 12 flagged by the familiarity check |

**Its 26 new kinds of tasks, with 4 requests each**

- 💪 Every request correct in 18 of them, among them sorting and searching, trees, graphs, dynamic programming, hash
  tables and linked lists.
- 🌱 Most room to grow: stack and queue operations (1 of 4).
- 📊 The totals in the table above, over all 104 requests, give the clearest picture.

### 📘 Version 1

Version 1 was checked with a few chosen captions.

| | What was tested | Example | Result |
|---|---|---|---|
| 🏠 | Familiar task | "Write a program to add 2 numbers." | correct plan, code and explanation |
| 🔁 | Familiar task in new words | | correct |
| 🔀 | Familiar task with a twist | "Reverse the digits and check whether it is the same number." | the familiar half |
| 🆕 | New task | "Armstrong number" | the closest familiar program |

## 🧩 Creating new programs across topics

Version 3 can plan and write one program that combines several topics. Each step works on the result of the step before.

**An example, step by step**

| | Step | Topic |
|---|---|---|
| 1️⃣ | Take a text and split it into words | text |
| 2️⃣ | Measure the length of each word | numbers |
| 3️⃣ | Turn the lengths into points and mark them on a grid | grid graphics |

**How it is tested**

- 🔒 Some pairs of topics, such as text with grid graphics, never appear together in training.
- 🎯 The test asks for exactly those pairs.
- ✅ The program is built and run, and its output is compared with the correct one.

💡 Each correct answer shows the model bringing together skills it learned separately, to write a program that is new to it.

📊 **Results:** for 61 of 80 new combinations (76%), the first program printed exactly the right output. When the model
answered, it was right 91% of the time (61 of 67).

## 🤷 Topics it was not trained on

When a request goes beyond the training data, a clear "not trained on this topic" is more helpful than a guess. Three
checks work together:

| | Check | What it does |
|---|---|---|
| 🧠 | The model itself | It learned to reply that it was not trained on a topic. |
| 🔔 | Familiarity | The app measures how close a request, question or piece of code is to the training data, and shows a note when it looks different. |
| 🗳️ | Agreement | The app writes several programs and runs them. If most of them do not agree, it says that it is not sure. |

📊 **Results on topics outside the data**

| | Declined by the model | Flagged by the app's note |
|---|---|---|
| Version 1 | always gave an answer | no note yet |
| Version 2 | 6 of 12 requests, 6 of 12 questions | all 24 |
| Version 3 | 43 of 48 requests, 20 of 32 questions | all 60 requests, 36 of 44 questions |

## 🖼️ Version 3 in the app

A program that combines three steps and reads its numbers from the input box. The full request:

> Write a program that works on a count and that many integers read from standard input: apply a table of operations by
> position (double, negate, halve, repeating), split them into a jagged triangle of rows (1, 2, 3, ... values) and sum each
> row, then compute a CRC-8 checksum (polynomial 0x07) over their low bytes, printing each intermediate result.

- 🧭 A table of functions picks the operation for each value, a technique many interpreters use.
- 🧱 Each row gets its own heap memory with `malloc` and gives it back with `free`.
- 📡 A CRC-8 checksum, a type of error check used in networking and devices, covers the row sums.

The app ran three programs with the typed input, and all three printed the same correct output:

![Writing a program that applies a table of functions, sums rows kept in heap memory and computes a CRC-8 checksum, with typed input](images/app_hybrid.png)

A hybrid request from two of the newest areas: compress eight pixels with a cosine transform, then rebuild them. Only 2
of the 8 coefficients are stored, and the largest error is 3. All three programs printed the same correct output:

![Writing a program that compresses eight pixels with a cosine transform and rebuilds them, and three of three programs printed the same output](images/app_compress.png)

An explanation that follows the real values of each step, next to the program's actual output:

![Explaining a program that applies ReLU and then a 1 2 1 convolution, next to its actual output](images/app_explain.png)

More screenshots are in [DETAILS.md](DETAILS.md#-11-the-app-apppy).

## 🛠️ Key improvements

### In the data

- ✅ Verified by running (versions 2 and 3): the correct output of every program is worked out when the data is made, and
  large samples are compiled and run to confirm it. For version 2, all 3,000 sampled programs matched. For version 3,
  every different program, about 506,000 in all, was built and run, nearly all of them with checks for memory errors, leaks
  and undefined behavior.
- 🎨 Many styles (version 3): plans come in several layouts and code in several styles, so the model learns the task
  itself and not just one way of writing it.
- ⚖️ Balanced data (version 3): a dedicated script (`v3/check_dataset.py`) measures the variety of wording, values and
  data types, and its findings guided the final dataset.
- 🎯 Explanations with the real output (version 3): they state what the program prints, so anyone can confirm them.
- ⌨️ Interactive programs (version 3): many programs read typed input, as everyday C programs do.
- 🧪 A fair test (versions 2 and 3): test requests are kept out of training and compared with the training text, so the
  results show how the model handles new requests.

### In training

- ⚡ Two GPUs together (version 3): each GPU trains on different parts of the data, and they combine what they learn at
  every step, so each step covers twice as much text.
- 💾 Resumable training (versions 1 to 3): checkpoints are saved along the way, so a run can continue at any time, and
  each new stage can build on an earlier one.

### In the app

- 🗳️ Answers backed by several programs (versions 2 and 3): the app writes several programs, runs them all, and shows one
  when most of them agree.
- 🔔 Familiarity notes (versions 2 and 3): a note appears when a request, question or piece of code is unlike the training
  data, so it is clear when an answer deserves a closer look.
- 📖 Explanations next to the real output (version 3): the app can also build and run the code being explained, show what
  it prints, and point out any difference.
- ⌨️ Typed input (version 3): programs that read input can be tried right in the app.
- 👍 Ratings (version 3): answers can be rated, and the ratings stay private on the local computer.
- 🎓 Learning from ratings (version 3): `v3/learn_from_ratings.py` teaches the model from those ratings. In a small test with 6
  rated questions, right answers rose from 3 of 18 tries to 18 of 18, after about 70 seconds on a laptop CPU.
  [DETAILS.md](DETAILS.md#-12-teaching-it-with-feedback) has the method and the full test.
- 🛡️ Safer runs (version 3): each program runs in a temporary folder that is deleted afterwards, with limits on time,
  output, CPU time, memory and the number of processes. On Linux and macOS, file size is limited too.
- 🔐 Verified downloads (version 3): the app compares the model files with their published checksums.

## 🔭 Future scope

Version 3's checked data and trained weights are a strong base to build on:

- 🌍 Real-world code: fine-tune from version 3's checkpoint (the notebook's `INIT_FROM` setting), mixed with the
  synthetic data, so the model adds new styles to the skills it already has.
- 🔧 Guided fixes: version 3 already repairs build errors from the code alone. Adding the compiler's error message and a
  second try could take this further.
- 📏 Longer programs: every program in the dataset fits in version 3's window. For larger ones,
  [rotary position embeddings](https://arxiv.org/abs/2104.09864), which track how far apart tokens are, are a useful
  option for a model trained from scratch.

## 📌 Good to know

- 🧩 Version 3 is strongest on the topics it was trained on, and it also writes programs that go beyond its training
  examples: when it answered a request kept out of training, it was right 85% of the time. As with any generated code, a quick review is
  good practice.
- 🗳️ Adding values to a request, such as "sort 5 2 9", gives the strongest check, because the app can then compare what
  the programs print. For an open request, such as "write a stack", there are many correct answers, so the app checks
  that most of the programs build and run.
- 🔍 Explanations are easy to confirm: in *Explain code*, the app can run the code and show its real output next to the
  explanation.
- 🛡️ The app runs the programs the model writes, to compare them. Pasted code runs only when the box is ticked, and should
  come from a trusted source.
- 🐧 Version 3 also writes programs that use processes or networking. These are written for Linux and were checked there.
  On Windows, they work in [WSL](https://learn.microsoft.com/windows/wsl/install).
