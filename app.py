"""Streamlit app for the C-Caption Transformer: write a program from a caption, explain code, or answer a question."""
import os
import threading
from pathlib import Path

import streamlit as st
import torch

from collections import Counter

from c_caption_model import CCaptionModel, clean, find_compiler, is_refusal, run_program, split_program, tidy_question

ROOT = Path(__file__).parent
WEIGHTS = ROOT / "weights"
# Your own notebook checkpoint (weights/best.pt) if present, otherwise the files published on Hugging Face:
# version 2 (weights/v2/) if downloaded, otherwise the version 1 model (weights/).
CANDIDATES = [WEIGHTS / "best.pt", WEIGHTS / "v2" / "c_caption_transformer.safetensors",
              WEIGHTS / "c_caption_transformer.safetensors"]
DEFAULT_CHECKPOINT = next((c for c in CANDIDATES if c.exists()), CANDIDATES[1])
CHECKPOINT = Path(os.environ.get("CHECKPOINT", DEFAULT_CHECKPOINT))
HAS_GPU = torch.cuda.is_available()
DEVICE = "cuda" if HAS_GPU else "cpu"
COMPILER = find_compiler()

WRITE, EXPLAIN, ASK = "Write a program", "Explain code", "Ask a question"
WRITE_OWN = "Write my own..."
# The notebook's test captions: three like the training data, and six that are deliberately not in it.
SEEN = ["Reverse a string in place.", "Write a program to add 2 numbers.",
        "Find the minimum and maximum of an array with one function."]
UNSEEN = ["Find the second largest number in an array.", "Count the uppercase letters in a string.",
          "Print the sum of the even numbers from 1 to 100.", "Reverse an array but skip the first element.",
          "Count the vowels in a sentence, but not the letter e.",
          "Print the numbers from 1 to n, but only the multiples of 3."]
QUESTIONS = ["What does malloc do?", "How can a function return two values?", "What is a union?"]
NOT_IN_QA = {"What is a union?"}
SAMPLE_CODE = """#include <stdio.h>

int main(void) {
    int matches = 0;
    for (int n = 3; n <= 62; n++) {
        if (n != 26) {
            matches++;
        }
    }
    printf("Count: %d\\n", matches);
    return 0;
}"""


@st.cache_resource(show_spinner="Loading the model...")
def load_model(path):
    return CCaptionModel(path, DEVICE)


@st.cache_resource(show_spinner=False)
def generation_lock():
    # Tabs share one model, so one answer is written at a time.
    return threading.Lock()


def choose(label, options, key, note=None):
    # A sample, or the user's own text. note(choice) can return a caption to show under the choice.
    choice = st.selectbox(label, options + [WRITE_OWN], key=f"{key}_choice")
    if choice == WRITE_OWN:
        return st.text_input("Your text", key=f"{key}_own").strip()
    if note and note(choice):
        st.caption(note(choice))
    return choice


def run(make_text):
    # Runs one generation, showing the text as it grows, because a CPU can take a while.
    live = st.empty()

    def on_text(text):
        live.code(text[-1500:], language="c")

    with st.spinner("Writing..."), generation_lock():
        text = make_text(on_text)
    live.empty()
    return text


st.set_page_config(page_title="C-Caption Transformer", page_icon="📖")
st.title("📖🖋️ C-Caption Transformer")
has_model = CHECKPOINT.exists() and (CHECKPOINT.suffix != ".safetensors" or (CHECKPOINT.parent / "config.json").exists())
model = load_model(str(CHECKPOINT)) if has_model else None
size = f" with {sum(p.numel() for p in model.model.parameters()) / 1e6:.0f}M parameters" if model else ""
st.caption(f"A character-level transformer{size}, trained from scratch to write and explain short C programs. "
           "It imitates patterns from its training data, so read what it writes.")

with st.sidebar:
    st.header("⚙️ Settings")
    temperature = st.slider("Temperature", 0.1, 1.5, 0.7, step=0.05,
                            help="Below 1 is safer and more predictable. Above 1 is more adventurous, with more mistakes.")
    top_k = st.slider("Top-k", 1, 60, 20, help="Picks each next character from only this many of the most likely ones.")
    seed = st.number_input("Seed", min_value=0, value=1337, step=1,
                           help="The same seed and settings repeat an answer. A new seed gives a new one.")
    tries = st.slider("Programs to compare", 1, 10, 5 if HAS_GPU else 3,
                      help="Writes this many programs and runs them with gcc. If the request gives the values, most "
                           "of them must print the same output; otherwise most must build and run. If not, the app "
                           "says it doesn't know. Fewer programs are faster on a CPU.")
    st.divider()
    st.caption(f"Device: {torch.cuda.get_device_name(0) if HAS_GPU else 'CPU'}")
    if model:
        st.caption(f"Model: loaded (training step {model.step}, validation loss {model.best_val:.3f})"
                   if model.best_val is not None else "Model: loaded")
    else:
        st.caption("Model: not found")
    st.caption(f"gcc check: {'available' if COMPILER else 'not available'}")

if not has_model:
    st.warning(f"Trained model not found in `{CHECKPOINT.parent.name}/`. See the README for how to add it.")
if COMPILER is None:
    st.info("gcc was not found, so programs are not compiled or run, and the app cannot tell when the model is guessing.")

settings = dict(temperature=temperature, top_k=top_k, seed=int(seed))
mode = st.radio("What would you like to do?", [WRITE, EXPLAIN, ASK], horizontal=True)
st.divider()

if mode == WRITE:
    caption = choose("Caption: choose a sample or write your own", SEEN + UNSEEN, "write",
                     note=lambda c: "This caption is not in the training data." if c in UNSEEN else None)
    if st.button("Write program", type="primary", disabled=not caption or not has_model):
        def make(on_text):
            outs = model.generate_many(f"/* Caption: {caption} */\n", tries, on_text=on_text, **settings)
            runs = [run_program(o, COMPILER) if COMPILER and not is_refusal(o) else None for o in outs]
            return outs, runs, model.familiarity(caption), caption
        st.session_state["write_result"] = run(make)
    if "write_result" in st.session_state:
        outs, runs, familiarity, asked = st.session_state["write_result"]
        need = len(outs) // 2 + 1                       # a majority of the programs
        ran = [r for r in runs if r is not None]
        # With values in the request, correct programs print the same thing, so their outputs are compared.
        # Without values, each program picks its own, so they only need to build and run.
        compare = any(ch.isdigit() for ch in asked)
        counts = Counter(ran) if compare else Counter({ran[0]: len(ran)} if ran else {})
        agreed, votes = counts.most_common(1)[0] if counts else (None, 0)
        threshold = model.familiarity_threshold
        if threshold is not None and familiarity < threshold:
            st.warning("This request looks unlike the captions the model was trained on, so treat any answer with care.")
        if sum(is_refusal(o) for o in outs) >= need:
            st.info("🤷 Not trained on this topic: the model says it can't write a reliable program for it.")
            shown = None
        elif COMPILER and len(outs) > 1 and votes < need:
            st.info(f"🤷 Not sure. Of the {len(outs)} programs it wrote, "
                    + (f"only {votes} built and ran." if not compare and ran else
                       f"at most {votes} printed the same output, so it is probably guessing." if ran else
                       "none could be built and run."))
            shown = None
        else:
            shown = outs[runs.index(agreed)] if agreed is not None else outs[0]
        attempts = st.expander("The first program it wrote") if shown is None else st.container()
        out = shown or outs[0]
        head, plan, body, explanation = split_program(out)
        with attempts:
            st.subheader("Plan")
            # The model indents every step but the first, so the lines are lined up before showing them.
            st.text("\n".join(line.strip() for line in plan.splitlines()) or "(no plan)")
            st.subheader("Program")
            program = (head + "\n\n" + body).strip()
            st.code(program, language="c")
            st.subheader("Explanation")
            st.write(explanation or "(no explanation)")
            if shown is not None and agreed is not None:
                st.success(f"{votes} of {len(outs)} programs built, ran and printed this:" if compare else
                           f"{votes} of {len(outs)} programs built and ran. The request gives no values, so their "
                           "outputs were not compared. This one printed:")
                st.code(agreed[0] + (f"\n(exit code {agreed[1]})" if agreed[1] else "") or "(no output)", language="text")
            elif shown is not None and not COMPILER:
                st.caption("Not compiled or run: gcc was not found.")
            st.download_button("Download program.c", program + "\n", file_name="program.c", mime="text/x-c")
            with st.expander("Everything the model wrote"):
                st.code(out, language="c")

elif mode == EXPLAIN:
    code = st.text_area("C code to explain", value=SAMPLE_CODE, height=300,
                        help="The sample program is not in the training data.")
    if st.button("Explain code", type="primary", disabled=not code.strip() or not has_model):
        st.session_state["explain_result"] = (run(lambda on_text: model.explain_code(code, on_text=on_text, **settings)),
                                              model.code_familiarity(code))
    if "explain_result" in st.session_state:
        st.subheader("Explanation")
        result, familiarity = st.session_state["explain_result"]
        if model.code_threshold is not None and familiarity < model.code_threshold:
            st.warning("This code looks unlike the programs the model was trained on, so the explanation is probably wrong.")
        explanation = clean(result)
        st.write(explanation.removeprefix("Explanation:").strip() or "(no explanation)")

else:
    question = choose("Question: choose a sample or write your own", QUESTIONS, "ask",
                      note=lambda q: "This topic is not in the training data, so expect a guess." if q in NOT_IN_QA else None)
    if st.button("Answer", type="primary", disabled=not question or not has_model):
        asked = tidy_question(question)
        st.session_state["ask_result"] = (run(lambda on_text: model.ask(asked, on_text=on_text, **settings)),
                                          model.familiarity(asked, kind="Question"))
    if "ask_result" in st.session_state:
        st.subheader("Answer")
        answer, familiarity = st.session_state["ask_result"]
        if model.question_threshold is not None and familiarity < model.question_threshold:
            st.warning("This question looks unlike the ones the model was trained on, so the answer is probably a guess.")
        reply = clean(answer.partition("/* Answer:")[2])
        st.write(("🤷 " + reply) if is_refusal(reply) else (reply or "(no answer)"))
