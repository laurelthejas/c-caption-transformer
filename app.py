"""Streamlit app for the C-Caption Transformer: write a program from a caption, explain code, fix a build error, or answer a question."""
import json
import os
import re
import threading
import time
from pathlib import Path

import streamlit as st
import torch

from collections import Counter

from c_caption_model import (END, CCaptionModel, as_completion, changed_lines, clean, compiles, find_compiler, is_refusal,
                              output_matches, printed_steps, run_program, split_program, split_trace, tidy_question,
                              without_line_numbers)

ROOT = Path(__file__).parent
WEIGHTS = ROOT / "weights"
# Your own notebook checkpoint (weights/best.pt) if present, otherwise the files published on Hugging Face:
# version 3 (weights/v3/) or version 2 (weights/v2/) if downloaded, otherwise the version 1 model (weights/).
CANDIDATES = [WEIGHTS / "best.pt", WEIGHTS / "v3" / "c_caption_transformer.safetensors",
              WEIGHTS / "v2" / "c_caption_transformer.safetensors",
              WEIGHTS / "c_caption_transformer.safetensors"]
DEFAULT_CHECKPOINT = next((c for c in CANDIDATES if c.exists()), CANDIDATES[1])
CHECKPOINT = Path(os.environ.get("CHECKPOINT", DEFAULT_CHECKPOINT))
HAS_GPU = torch.cuda.is_available()
DEVICE = "cuda" if HAS_GPU else "cpu"
COMPILER = find_compiler()
# Your ratings, one per line, kept on this computer. They are only saved here; the model does not change by itself.
FEEDBACK_FILE = Path(os.environ.get("FEEDBACK_FILE", ROOT / "feedback" / "ratings.jsonl"))

WRITE, EXPLAIN, FIX, ASK = "Write a program", "Explain code", "Fix a build error", "Ask a question"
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
# A short program with one mistake: printf is misspelled on line 12. It is a test item, not in the training data.
BROKEN_CODE = """#include <stdio.h>

int main(void) {
    int values[] = {38, -10, 58, 36, 29, 17};
    int count = sizeof(values) / sizeof(values[0]);
    printf("Values:");
    for (int i = 0; i < count; i++) {
        if (values[i] > 0) {
            printf(" %d", values[i]);
        }
    }
    prnitf("\\n");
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
# Programs are built and run only while the app listens on this computer alone (.streamlit/config.toml), never when
# other computers could reach it.
LOCAL_ONLY = str(st.get_option("server.address") or "") in ("127.0.0.1", "localhost", "::1")
RUNNER = COMPILER if LOCAL_ONLY else None
has_model = CHECKPOINT.exists() and (CHECKPOINT.suffix != ".safetensors" or (CHECKPOINT.parent / "config.json").exists())
model = load_model(str(CHECKPOINT)) if has_model else None
size = f" with {sum(p.numel() for p in model.model.parameters()) / 1e6:.0f}M parameters" if model else ""
kind = "sub-word" if model and model.tokenizer else "character-level"
st.caption(f"A {kind} transformer{size}, trained from scratch to write and explain C programs. "
           "It plans, writes and explains each program. Review generated code before using it.")

with st.sidebar:
    st.header("⚙️ Settings")
    temperature = st.slider("Temperature", 0.1, 1.5, 0.7, step=0.05,
                            help="Below 1 is safer and more predictable. Above 1 is more adventurous, with more mistakes.")
    top_k = st.slider("Top-k", 1, 60, 20, help="Picks each next piece of text from only this many of the most likely ones. "
                                                "Explain code chooses its own value.")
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
    st.caption(f"gcc check: {'available' if RUNNER else 'not available'}")

if not has_model:
    st.warning("Trained model not found. The app looks for `weights/best.pt`, then `weights/v3/`, `weights/v2/` and "
               "`weights/`. See the README for how to add it.")
elif model.files_match is False:
    st.warning("The model files do not match their SHA256SUMS.txt, so they may be damaged or not the published ones.")
if COMPILER is None:
    st.info("gcc was not found, so programs are not compiled or run, and the app cannot tell when the model is guessing.")
elif not LOCAL_ONLY:
    st.info("Programs are not run, because this app can be reached from other computers.")


def unreadable(text):
    # Versions 1 and 2 read single characters and skip the ones they never saw in training.
    odd = model.unknown_characters(text) if model else []
    if odd:
        st.caption("The model cannot read these characters, so they are left out: " + " ".join(repr(c) for c in odd))

def save_rating(kind, prompt, chosen, rejected):
    # One line per rating: the exact text the model was given, the answers you preferred and the ones you rejected.
    FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
    with FEEDBACK_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"kind": kind, "prompt": prompt, "chosen": chosen, "rejected": rejected,
                            "time": time.strftime("%Y-%m-%d %H:%M:%S")}, ensure_ascii=False) + "\n")
    st.success(f"Saved to {FEEDBACK_FILE}. Thank you!")


RATE_TITLE = "👍👎 Rate this answer (saved only on this computer)"


def rate_programs(prompt, outs, runs, compare, key):
    # Pick the best program; programs that declined differently, did not run or printed something else are
    # suggested as wrong. The pairs (best, wrong) teach the model which answers to prefer.
    def label(i):
        o, r = outs[i], runs[i]
        if is_refusal(o):
            return f"Program {i + 1}: declined"
        if not RUNNER:
            return f"Program {i + 1}"
        if r is None:
            return f"Program {i + 1}: did not build or run"
        first = r[0].strip().splitlines()[0] if r[0].strip() else "(no output)"
        return f"Program {i + 1}: printed {first[:60]!r}" + (" ..." if len(r[0].strip().splitlines()) > 1 else "")

    with st.expander(RATE_TITLE):
        tabs = st.tabs([f"Program {i + 1}" for i in range(len(outs))])
        for tab, out in zip(tabs, outs):
            tab.code(out, language="c")
        best = st.radio("Which one is best?", range(len(outs)), format_func=label, index=None, key=f"{key}_best")
        if best is None:
            return
        suggested = [i for i in range(len(outs)) if i != best and (
            is_refusal(outs[i]) != is_refusal(outs[best])
            or (RUNNER and not is_refusal(outs[i]) and (runs[i] is None or (compare and runs[i] != runs[best]))))]
        wrong = st.multiselect("Which ones are wrong?", [i for i in range(len(outs)) if i != best], default=suggested,
                               format_func=label, key=f"{key}_wrong_{best}",
                               help="Leave out programs that are as good as the best one.")
        if st.button("Save rating", key=f"{key}_save"):
            save_rating("write", prompt, [outs[best][len(prompt):]], [outs[i][len(prompt):] for i in wrong])


def rate_answer(kind, label, prompt, completion):
    # Right or wrong, with an optional better answer that becomes the preferred one.
    key = f"{kind}_{hash((prompt, completion))}"         # a new answer starts with a fresh form
    with st.expander(RATE_TITLE):
        verdict = st.radio("Is it right?", ["Right", "Wrong"], index=None, horizontal=True, key=f"{key}_verdict")
        better = ""
        if verdict == "Wrong":
            better = st.text_area("A better answer (optional)", key=f"{key}_better",
                                  help="Plain sentences. It is saved as the answer the model should have given.")
        if st.button("Save rating", key=f"{key}_save", disabled=verdict is None):
            if verdict == "Right":
                save_rating(kind, prompt, [completion], [])
            else:
                save_rating(kind, prompt, [as_completion(label, better)] if better.strip() else [], [completion])


settings = dict(temperature=temperature, top_k=top_k, seed=int(seed))
mode = st.radio("What would you like to do?", [WRITE, EXPLAIN, FIX, ASK], horizontal=True)
st.divider()

if mode == WRITE:
    caption = choose("Caption: choose a sample or write your own", SEEN + UNSEEN, "write",
                     note=lambda c: "This caption is not in the training data." if c in UNSEEN else None)
    program_input = st.text_area("Input for the programs (optional)", height=68, key="write_input",
                                 help="Typed in when a program reads input, for example a count and then the values.")
    if caption:
        unreadable(caption)
    request = (caption, program_input, tries, str(settings))
    if st.button("Write program", type="primary", disabled=not caption or not has_model):
        outs = run(lambda on_text: model.generate_many(f"/* Caption: {caption} */\n", tries, on_text=on_text, **settings))
        with st.spinner("Building and running the programs..."):      # outside the lock, so other tabs can write
            runs = [run_program(o, RUNNER, program_input) if RUNNER and not is_refusal(o) else None for o in outs]
        # A program that prints each of its steps is explained again with those real values, if the explanation differs.
        ran_well = [r for r in runs if r and r[1] == 0]
        usual = Counter(ran_well).most_common(1)[0][0] if ran_well else None
        again = None
        if usual and printed_steps(usual[0]):
            _, _, body, explanation = split_program(outs[runs.index(usual)])
            if not output_matches(explanation, usual[0]):
                again = split_trace(run(lambda on_text: model.explain_code(body.split("/* Trace:")[0], usual[0], on_text=on_text,
                                                                           temperature=temperature, seed=int(seed))))[1]
        st.session_state["write_result"] = (request, outs, runs, model.familiarity(caption), usual, again)
        st.rerun()                                      # draw the page again, so the forms below keep their place
    # A result is shown only for the request it answers, not after the request was changed.
    if st.session_state.get("write_result", (None,))[0] == request:
        _, outs, runs, familiarity, usual, again = st.session_state["write_result"]
        need = len(outs) // 2 + 1                       # a majority of the programs
        ran = [r for r in runs if r is not None]
        # With values in the request (typed input, or at least two numbers in it), correct programs print the same
        # thing, so their outputs are compared. Otherwise each program picks its own, so they only need to build and run.
        compare = bool(program_input.strip()) or len(re.findall(r"\d+", caption)) >= 2
        counts = Counter(ran) if compare else Counter({ran[0]: len(ran)} if ran else {})
        agreed, votes = counts.most_common(1)[0] if counts else (None, 0)
        threshold = model.familiarity_threshold
        if threshold is not None and familiarity < threshold:
            st.warning("This request looks unlike the captions the model was trained on, so treat any answer with care.")
        if sum(is_refusal(o) for o in outs) >= need:
            st.info("🤷 Not trained on this topic: the model says it can't write a reliable program for it.")
            shown = None
        elif RUNNER and len(outs) > 1 and votes < need:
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
        if again and agreed == usual:
            explanation = again
        with attempts:
            st.subheader("Plan")
            # The model indents every step but the first, so the lines are lined up before showing them.
            st.text("\n".join(line.strip() for line in plan.splitlines()) or "(no plan)")
            st.subheader("Program")
            program = (head + "\n\n" + body).strip()
            st.code(program, language="c")
            st.subheader("Explanation")
            st.write(explanation or "(no explanation)")
            if agreed is not None and output_matches(explanation, agreed[0]) is False:
                st.info("The explanation quotes output that the program does not print. Trust the real output below.")
            if shown is not None and agreed is not None:
                st.success(f"{votes} of {len(outs)} programs built, ran and printed this:" if compare else
                           f"{votes} of {len(outs)} programs built and ran. The request gives no values, so their "
                           "outputs were not compared. This one printed:")
                st.code(agreed[0] + (f"\n(exit code {agreed[1]})" if agreed[1] else "") or "(no output)", language="text")
            elif shown is not None and not RUNNER:
                st.caption("Not compiled or run." + (" gcc was not found." if not COMPILER else ""))
            st.download_button("Download program.c", program + "\n", file_name="program.c", mime="text/x-c")
            with st.expander("Everything the model wrote"):
                st.code(out, language="c")
        if LOCAL_ONLY:
            rate_programs(f"/* Caption: {caption} */\n", outs, runs, compare, f"write_{hash(tuple(outs))}")

elif mode == EXPLAIN:
    code = st.text_area("C code to explain", value=SAMPLE_CODE, height=300,
                        help="The sample program is not in the training data.")
    unreadable(code)
    run_it = st.checkbox("Also build and run this code", value=False, disabled=not RUNNER,
                         help="Shows what the code really prints. If the code prints its steps, the explanation uses those values too.")
    if run_it:
        st.caption("⚠️ Only for code you trust: it runs on this computer with your account's permissions.")
        program_input = st.text_area("Input for the program (optional)", height=68, key="explain_input",
                                     help="Typed in when the program reads input.")
    else:
        program_input = ""
    request = (code, run_it, program_input, str(settings))
    if st.button("Explain code", type="primary", disabled=not code.strip() or not has_model):
        actual = run_program(code, RUNNER, program_input) if run_it and RUNNER else "not run"
        printed = actual[0] if isinstance(actual, tuple) and actual[1] == 0 else None      # the real values help the model
        st.session_state["explain_result"] = (request, run(lambda on_text: model.explain_code(code, printed, on_text=on_text, temperature=temperature, seed=int(seed))),
                                              model.code_familiarity(code), actual)
        st.rerun()
    if st.session_state.get("explain_result", (None,))[0] == request:
        st.subheader("Explanation")
        _, result, familiarity, actual = st.session_state["explain_result"]
        if model.code_threshold is not None and familiarity is not None and familiarity < model.code_threshold:
            st.warning("This code looks unlike the programs the model was trained on, so the explanation is probably wrong.")
        trace, explanation = split_trace(result)
        st.write(explanation or "(no explanation)")
        if trace:
            with st.expander("The values the model followed"):
                st.text("\n".join(step.strip() for step in trace.split(";")))
        # Self-check: the model often gets the exact output wrong, so the program is also built and run.
        if actual != "not run":
            st.subheader("Actual output")
        if actual == "not run":
            pass
        elif actual is None:
            st.caption("The code did not build, or did not finish within 5 seconds.")
        else:
            st.code(actual[0] + (f"\n(exit code {actual[1]})" if actual[1] else "") or "(no output)", language="text")
            if output_matches(explanation, actual[0]) is False:
                st.info("The explanation quotes output that the program does not print. Trust the actual output above.")
        if LOCAL_ONLY:
            shown_code = code.split("/* Explanation:")[0].split(END)[0].rstrip()   # what explain_code() sends
            before, mark, answer = result.partition("/* Explanation:")             # the trace, if any, is part of the prompt
            rate_answer("explain", "Explanation", shown_code + "\n" + before + mark, answer)

elif mode == FIX:
    code = st.text_area("C code that does not build", value=BROKEN_CODE, height=330,
                        help="The model learned 15 kinds of mistakes: a missing semicolon, brace, parenthesis, #include "
                             "or #, a misspelled function or variable name, a missing ; after a struct, a missing : after "
                             "case or in ? :, . in place of ->, a missing struct keyword or parameter type, a ; at the end "
                             "of a #define, and old calls such as clrscr(). The sample has one misspelled function name.")
    unreadable(code)
    # The fixed program is the pasted code written again, so running it means running the pasted code: off by default.
    run_it = st.checkbox("Also run the fixed program", value=False, disabled=not RUNNER,
                         help="Without this, the fixed program is only checked to build; nothing is run.")
    if run_it:
        st.caption("⚠️ Only for code you trust: it runs on this computer with your account's permissions.")
    request = (code, run_it, str(settings))
    if st.button("Fix code", type="primary", disabled=not code.strip() or not has_model):
        before = compiles(code, RUNNER) if RUNNER else None            # the compiler is only used when the app is local
        result = run(lambda on_text: model.fix_code(code, on_text=on_text, **settings))
        fixed = result.partition("/* Fixed program: */")[2].split(END)[0].strip()
        if not (RUNNER and fixed):
            after = None
        elif run_it:
            after = run_program(fixed, RUNNER, "")
        else:
            after = "builds" if compiles(fixed, RUNNER)[0] else None
        st.session_state["fix_result"] = (request, before, result, fixed, after)
        st.rerun()
    if st.session_state.get("fix_result", (None,))[0] == request:
        _, before, result, fixed, after = st.session_state["fix_result"]
        if before is not None:
            st.subheader("Compiler")
            if before[0]:
                st.info("This code already builds. The model looks for a mistake anyway.")
            else:
                # Only the file name is kept from the compiler's message, not the temporary folder it was in.
                st.code(re.sub(r"^.*?prog\.c:", "prog.c:", before[1]) or "(no message)", language="text")
        st.subheader("What is wrong")
        if fixed:
            # The changed lines come from comparing the two programs, not from the model, whose line numbers can be off.
            def where(what, first, last):
                span = f"line {first}" if first == last else f"lines {first} to {last}"
                return {"changed": f"Changed: {span}", "removed": f"Removed: {span}",
                        "added": "Added: new lines at the top" if not first else f"Added: new lines after line {first}"}[what]
            edits = changed_lines(code, fixed)
            if not edits:
                st.info("The fixed program is the same as the code.")
            elif len(edits) <= 4:
                st.info(" · ".join(where(*e) for e in edits))
            else:
                st.info(f"The fixed program differs from the code in {len(edits)} places.")
        st.write(without_line_numbers(clean(result.partition("/* Error:")[2].partition("*/")[0])) or "(no explanation)")
        st.subheader("Fixed program")
        if fixed:
            st.code(fixed, language="c")
            if after is None and RUNNER:
                st.warning("The fixed program did not build." if not run_it else
                           "The fixed program did not build, or did not finish within 5 seconds.")
            elif after == "builds":
                st.success("The fixed program builds.")
            elif after is not None:
                st.success("The fixed program built and ran, and printed:")
                st.code(after[0] + (f"\n(exit code {after[1]})" if after[1] else "") or "(no output)", language="text")
            st.download_button("Download fixed.c", fixed + "\n", file_name="fixed.c", mime="text/x-c")
        else:
            st.info("The model did not write a fixed program.")
        with st.expander("Everything the model wrote"):
            st.code(result, language="c")

else:
    question = choose("Question: choose a sample or write your own", QUESTIONS, "ask",
                      note=lambda q: "This topic is not in the training data, so expect a guess." if q in NOT_IN_QA else None)
    if question:
        unreadable(question)
    request = (question, str(settings))
    if st.button("Answer", type="primary", disabled=not question or not has_model):
        asked = tidy_question(question)
        st.session_state["ask_result"] = (request, run(lambda on_text: model.ask(asked, on_text=on_text, **settings)),
                                          model.familiarity(asked, kind="Question"), asked)
        st.rerun()
    if st.session_state.get("ask_result", (None,))[0] == request:
        st.subheader("Answer")
        _, answer, familiarity, asked = st.session_state["ask_result"]
        if model.question_threshold is not None and familiarity < model.question_threshold:
            st.warning("This question looks unlike the ones the model was trained on, so the answer is probably a guess.")
        reply = clean(answer.partition("/* Answer:")[2])
        st.write(("🤷 " + reply) if is_refusal(reply) else (reply or "(no answer)"))
        if LOCAL_ONLY:
            prompt = f"/* Question: {asked} */\n/* Answer:"                  # what ask() sends
            rate_answer("ask", "Answer", prompt, answer.removeprefix(prompt))
