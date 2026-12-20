"""
make_c_dataset.py - writes the training data for the C-Caption Transformer (version 2).

WHAT IT MAKES
    One text file of small, complete C programs. Each one is written like this:
        /* Caption: what the program should do */
        /* Plan: the numbered steps, written before the code */
        ...the C code...
        /* Explanation: what the code does, in plain English */
        // END
    The file also has short question-and-answer documents about C, and "not trained on this topic" answers for
    topics that are not in the data.

    All of it is synthetic: this script generates every document from its own templates.

HOW IT WORKS
    Every program comes from a "task family": a function that builds one kind of program (for
    example a linked list or a sorting algorithm). Each time it is called, it picks the values,
    the names and the wording at random, so the same family gives many different programs.
    For the version 2 families, Python also works out what the C program must print, so every
    program can be checked by compiling and running it (see --verify below).
    The random choices always start from the same point (seed 1337), so the script writes exactly
    the same file every time.

THE FILE, IN ORDER
    1. The 10,000 programs and 876 Q&A documents from version 1, unchanged.
    2. About 101,000 programs from 26 new families, and 2,500 "not trained on this topic" answers.
    3. A line marked "Stage 2", then about 30,000 programs that ask for the same tasks in other
       words, and 2,000 more "not trained on this topic" answers. The notebook trains on this part last.
    Some combinations are left out of training on purpose. They go into a separate test file,
    c_caption_heldout_v2.jsonl, together with the output each program should print.

WHERE TO FIND THINGS
    Version 1 families ....... make_program() and the TASKS list
    Version 2 families ....... the functions named t_... after "version 2: execution-checked families"
    "not trained on this topic" answers ... make_refusals()
    Left-out combinations .... held_out()
    Putting it together ...... make_corpus() (version 1 part), make_v2() (part 2 and the test file),
                               make_stage2() (part 3)
    Checking by running ...... verify()

USAGE
    python make_c_dataset.py                 -> c_caption_dataset_v2.txt + c_caption_heldout_v2.jsonl
    python make_c_dataset.py --verify        -> also compile, run and check every new program (needs gcc)
    python make_c_dataset.py --verify 500    -> the same for a random sample of 500
    python make_c_dataset.py --original 10000 c_caption_dataset.txt  -> the version 1 dataset, unchanged
"""
# Every sample is a small, complete C program that starts with a caption:
#   /* Caption: <what the program does> */
#   ...code with step-by-step comments...
#   // END
# Names, types, values, loop styles and comment wording are randomised, so the
# model sees thousands of DIFFERENT programs instead of one block repeated.
import os
import random
import re
import string
import textwrap
from string import Template

END = "// END"
R = random.Random(0)


def pick(*options):
    return R.choice(options)


def fill(template, /, **kw):
    """Dedent a C template, then fill ${name} slots (C never uses '$')."""
    return Template(textwrap.dedent(template).strip("\n")).substitute(**kw)


def numtype():
    return pick(("int", "%d"), ("int", "%d"), ("long", "%ld"), ("double", "%.2f"))


def values(typ, k, lo=1, hi=99):
    if typ == "double":
        return [f"{R.uniform(lo, hi):.1f}" for _ in range(k)]
    suffix = "L" if typ == "long" else ""
    return [f"{R.randint(lo, hi)}{suffix}" for _ in range(k)]


def braces(vals):
    return "{" + ", ".join(vals) + "}"


def arr_name():
    return pick("values", "numbers", "data", "items", "scores", "marks", "nums", "readings", "samples", "prices", "ages")


def len_name():
    return pick("n", "count", "size", "len", "length")


def idx_name():
    return pick("i", "i", "j", "k", "idx")


def acc_name():
    return pick("sum", "total", "acc", "result")


def length_decl(a, n, k):
    return pick(f"int {n} = sizeof({a}) / sizeof({a}[0]);", f"int {n} = {k};", f"const int {n} = {k};")


def loop(i, n, body, style=None):
    """A counting loop over 0..n-1, as a for or a while loop (4-space indented)."""
    style = style or pick("for", "for", "while")
    body = textwrap.indent(body, "        ")
    if style == "for":
        return f"    for (int {i} = 0; {i} < {n}; {i}++) {{\n{body}\n    }}"
    return f"    int {i} = 0;\n    while ({i} < {n}) {{\n{body}\n        {i}++;\n    }}"


def names_list(names):
    """['a', 'b', 'c'] -> 'a, b and c'"""
    names = [str(x) for x in names]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def inputs_desc(code, names):
    """How a program gets its numbers, for the explanation."""
    if "scanf" in code:
        return f"reads {names_list(names)} from the keyboard with scanf and stops with a message if the input is not valid"
    return f"uses fixed values for {names_list(names)}"


def rs(code):
    """First word of a plan step: the program reads its input, or sets fixed values."""
    return "Read" if "scanf" in code else "Set"


def loop_word(code):
    return "while loop" if "while (" in code else "for loop"


def print_array(typ, fmt, a, n, i):
    return fill(r"""
        for (int ${i} = 0; ${i} < ${n}; ${i}++) {
            printf("${fmt} ", ${a}[${i}]);
        }
        printf("\n");""", i=i, n=n, fmt=fmt, a=a)


WORDS = ["hello", "planet", "racecar", "level", "program", "compiler", "pointer", "memory", "stack", "kernel",
         "garden", "window", "silver", "rotor", "madam", "banana", "keyboard", "noon", "refer", "orange", "civic",
         "rocket", "binary", "integer", "library", "stats", "deified", "matrix", "network", "bridge"]
SENTENCES = ["the quick brown fox jumps over the lazy dog", "c gives you direct control over memory",
             "pointers store the address of another variable", "every program starts in main",
             "arrays in c start at index zero", "a function can call itself recursively",
             "strings end with a null character", "learning c teaches how computers work",
             "loops repeat a block of code", "structs group related data together",
             "the compiler turns source code into machine code", "always free the memory you allocate",
             "good comments explain why the code exists", "keep functions short and focused"]


# ----------------------------------------------------------------------------- arrays
def t_sum():
    typ, fmt = numtype(); a, n, i, s = arr_name(), len_name(), idx_name(), acc_name()
    vals = values(typ, R.randint(4, 10)); fn = pick("sum_array", "array_sum", "add_all", "sum_values", "total_of")
    cap = pick(f"Add up all the numbers in an array of {typ} values.", "Compute the sum of the elements of an array.",
               "Find the total of all elements in an array using a loop.", f"Sum a {typ} array with a helper function.")
    body = loop(i, n, f"{s} += {a}[{i}];")
    code = fill(r"""
        /* ${doc} */
        ${typ} ${fn}(const ${typ} ${a}[], int ${n}) {
            ${typ} ${s} = 0;
        ${body}
            return ${s};
        }

        int main(void) {
            ${typ} ${a}[] = ${init};
            ${decl}
            printf("${label}${fmt}\n", ${fn}(${a}, ${n}));
            return 0;
        }""", doc=pick("Return the sum of the first n elements.", "Add every element to a running total.",
                       "Walk through the array and accumulate each value."),
        typ=typ, fn=fn, a=a, n=n, s=s, body=body, init=braces(vals), decl=length_decl(a, n, len(vals)),
        label=pick("Sum: ", "Total = ", "The sum is "), fmt=fmt)
    return cap, ["stdio.h"], code, f"{fn}() receives the array {a} and its length {n}. It starts {s} at 0, adds every element to it in a {loop_word(code)} and returns the total. main() fills {a} with {len(vals)} {typ} values and prints their sum.", [f"Write {fn}() that takes the array {a} and its length {n}.", f"Start {s} at 0 and add every element in a {loop_word(code)}.", f"Return {s}.", f"In main(), fill {a} with {len(vals)} values and print the sum."]


def t_average():
    typ, fmt = numtype(); a, n, i, s = arr_name(), len_name(), idx_name(), acc_name()
    vals = values(typ, R.randint(3, 9)); fn = pick("average", "mean", "array_average", "compute_mean")
    cap = pick("Calculate the average of the values in an array.", "Compute the mean of a list of numbers.",
               f"Find the arithmetic mean of {len(vals)} {typ} values.")
    code = fill(r"""
        /* ${doc} */
        double ${fn}(const ${typ} ${a}[], int ${n}) {
            double ${s} = 0.0;
        ${body}
            return ${s} / ${n};
        }

        int main(void) {
            ${typ} ${a}[] = ${init};
            ${decl}
            printf("${label}%.2f\n", ${fn}(${a}, ${n}));
            return 0;
        }""", doc=pick("Sum the values, then divide by how many there are.", "The mean is the total divided by the count."),
        typ=typ, fn=fn, a=a, n=n, s=s, body=loop(i, n, f"{s} += {a}[{i}];"), init=braces(vals),
        decl=length_decl(a, n, len(vals)), label=pick("Average: ", "Mean = ", "The average is "))
    return cap, ["stdio.h"], code, f"{fn}() adds the {len(vals)} values of {a} into the double {s} and divides by {n}, so the mean keeps its decimal part even when the values are whole numbers. main() prints it with two decimals.", [f"Write {fn}() that takes {a} and {n}.", f"Add the values into the double {s}.", f"Return {s} / {n}.", "Print the average with two decimals."]


def t_extreme():
    typ, fmt = numtype(); a, n, i = arr_name(), len_name(), idx_name()
    vals = values(typ, R.randint(4, 10)); big = R.random() < 0.5
    word, op = ("largest", ">") if big else ("smallest", "<")
    fn = pick(f"find_{'max' if big else 'min'}", f"{'max' if big else 'min'}_of", f"{word}_value")
    best = pick("best", "m", word, "current")
    cap = pick(f"Find the {word} number in an array.", f"Return the {word} element of an array of {typ} values.",
               f"Search an array for its {word} value.")
    code = fill(r"""
        /* Start with the first element and keep the ${word} value seen so far. */
        ${typ} ${fn}(const ${typ} ${a}[], int ${n}) {
            ${typ} ${best} = ${a}[0];
            for (int ${i} = 1; ${i} < ${n}; ${i}++) {
                if (${a}[${i}] ${op} ${best}) {
                    ${best} = ${a}[${i}];
                }
            }
            return ${best};
        }

        int main(void) {
            ${typ} ${a}[] = ${init};
            ${decl}
            printf("${label}${fmt}\n", ${fn}(${a}, ${n}));
            return 0;
        }""", word=word, typ=typ, fn=fn, a=a, n=n, i=i, op=op, best=best, init=braces(vals),
        decl=length_decl(a, n, len(vals)), label=pick(f"The {word} value is ", f"{word.capitalize()}: "), fmt=fmt)
    return cap, ["stdio.h"], code, f"{fn}() takes the first element as the {word} value so far and stores it in {best}. The loop compares every other element with {best} using {op} and keeps the {word} one. main() prints the {word} of the {len(vals)} values.", [f"Write {fn}() that takes {a} and {n}.", f"Store {a}[0] in {best}.", f"Loop over the other elements and keep the {word} value in {best}.", f"Return {best} and print it."]


def t_count_parity():
    a, n, i, c = arr_name(), len_name(), idx_name(), pick("count", "found", "matches", "tally")
    if n == c: c = "found"
    vals = values("int", R.randint(5, 12)); even = R.random() < 0.5
    word, test = ("even", "== 0") if even else ("odd", "!= 0")
    cap = pick(f"Count how many {word} numbers are in an array.", f"Count the {word} values in a list of integers.")
    code = fill(r"""
        /* A number is ${word} when the remainder after dividing by 2 is ${rem}. */
        int count_${word}(const int ${a}[], int ${n}) {
            int ${c} = 0;
        ${body}
            return ${c};
        }

        int main(void) {
            int ${a}[] = ${init};
            ${decl}
            printf("${label}%d\n", count_${word}(${a}, ${n}));
            return 0;
        }""", word=word, rem="zero" if even else "one", a=a, n=n, c=c,
        body=loop(i, n, f"if ({a}[{i}] % 2 {test}) {{\n    {c}++;\n}}"), init=braces(vals),
        decl=length_decl(a, n, len(vals)), label=pick(f"{word.capitalize()} numbers: ", f"Count of {word} values = "))
    return cap, ["stdio.h"], code, f"count_{word}() tests each element of {a} with the % operator: a remainder of {0 if even else 1} after dividing by 2 means the number is {word}, so {c} goes up by one. main() prints how many of the {len(vals)} values are {word}.", [f"Write count_{word}() that takes {a} and {n}.", f"For each element, test {a}[{i}] % 2 {test}.", f"Add one to {c} for every {word} number.", f"Return {c} and print it."]


def t_linear_search():
    a, n, i = arr_name(), len_name(), idx_name()
    vals = values("int", R.randint(5, 10)); target = R.choice(vals) if R.random() < 0.7 else str(R.randint(100, 200))
    key = pick("target", "key", "wanted", "needle")
    cap = pick("Search an array for a value and print its position.", "Find the index of a number using linear search.",
               "Check every element of an array to find a target value.")
    code = fill(r"""
        /* Return the index of ${key}, or -1 when it is not in the array. */
        int linear_search(const int ${a}[], int ${n}, int ${key}) {
            for (int ${i} = 0; ${i} < ${n}; ${i}++) {
                if (${a}[${i}] == ${key}) {
                    return ${i};
                }
            }
            return -1;
        }

        int main(void) {
            int ${a}[] = ${init};
            ${decl}
            int ${key} = ${target};
            int pos = linear_search(${a}, ${n}, ${key});
            if (pos >= 0) {
                printf("Found %d at index %d\n", ${key}, pos);
            } else {
                printf("%d is not in the array\n", ${key});
            }
            return 0;
        }""", key=key, a=a, n=n, i=i, init=braces(vals), decl=length_decl(a, n, len(vals)), target=target)
    return cap, ["stdio.h"], code, f"linear_search() checks the elements of {a} one by one and returns the index of the first one equal to {key}, or -1 when it reaches the end without a match. main() searches for {target} and prints where it is, or that it is missing.", [f"Write linear_search() with the array, its length and {key}.", f"Compare each element with {key}.", "Return the index of the first match, or -1.", f"In main(), search for {target} and print the result."]


def t_binary_search():
    a, n = arr_name(), len_name()
    vals = sorted(R.sample(range(1, 200), R.randint(6, 12))); target = R.choice(vals) if R.random() < 0.7 else 201
    lo, hi, mid = pick(("low", "high", "mid"), ("lo", "hi", "mid"), ("left", "right", "middle"))
    cap = pick("Find a number in a sorted array with binary search.", "Use binary search to locate a value in a sorted list.",
               "Search a sorted array by halving the search range each step.")
    code = fill(r"""
        /* The array must be sorted. Each step halves the range that can still hold the key. */
        int binary_search(const int ${a}[], int ${n}, int key) {
            int ${lo} = 0;
            int ${hi} = ${n} - 1;
            while (${lo} <= ${hi}) {
                int ${mid} = ${lo} + (${hi} - ${lo}) / 2;
                if (${a}[${mid}] == key) {
                    return ${mid};
                } else if (${a}[${mid}] < key) {
                    ${lo} = ${mid} + 1;   /* key is in the right half */
                } else {
                    ${hi} = ${mid} - 1;   /* key is in the left half */
                }
            }
            return -1;
        }

        int main(void) {
            int ${a}[] = ${init};
            ${decl}
            int index = binary_search(${a}, ${n}, ${target});
            printf("Index of ${target}: %d\n", index);
            return 0;
        }""", a=a, n=n, lo=lo, hi=hi, mid=mid, init=braces(map(str, vals)), decl=length_decl(a, n, len(vals)),
        target=target)
    return cap, ["stdio.h"], code, f"binary_search() needs a sorted array. It keeps the range from {lo} to {hi}, compares the middle element {mid} with the key and throws away the half that cannot contain it, so it needs only about log2(n) steps. main() looks for {target} and prints its index, or -1 if it is not there.", ["Make sure the array is sorted.", f"Set {lo} to 0 and {hi} to {n} - 1.", f"While {lo} <= {hi}, compare the middle element {mid} with the key.", "Return the index if it matches; otherwise keep only the half that can hold the key.", f"Return -1 if the range becomes empty, and print the index of {target}."]


def t_sort():
    typ, fmt = numtype(); a, n = arr_name(), len_name(); vals = values(typ, R.randint(5, 10))
    kind = pick("bubble", "selection", "insertion"); desc = R.random() < 0.25
    order = "descending" if desc else "ascending"; cmp = "<" if desc else ">"
    cap = pick(f"Sort an array in {order} order using {kind} sort.", f"Implement {kind} sort for an array of {typ} values.",
               f"Use {kind} sort to put numbers in {order} order.")
    if kind == "bubble":
        algo = fill(r"""
            /* Repeatedly swap neighbours that are in the wrong order. */
            void bubble_sort(${typ} ${a}[], int ${n}) {
                for (int i = 0; i < ${n} - 1; i++) {
                    for (int j = 0; j < ${n} - 1 - i; j++) {
                        if (${a}[j] ${cmp} ${a}[j + 1]) {
                            ${typ} tmp = ${a}[j];
                            ${a}[j] = ${a}[j + 1];
                            ${a}[j + 1] = tmp;
                        }
                    }
                }
            }""", typ=typ, a=a, n=n, cmp=cmp)
    elif kind == "selection":
        algo = fill(r"""
            /* Select the right element for each position and swap it into place. */
            void selection_sort(${typ} ${a}[], int ${n}) {
                for (int i = 0; i < ${n} - 1; i++) {
                    int chosen = i;
                    for (int j = i + 1; j < ${n}; j++) {
                        if (${a}[chosen] ${cmp} ${a}[j]) {
                            chosen = j;
                        }
                    }
                    ${typ} tmp = ${a}[i];
                    ${a}[i] = ${a}[chosen];
                    ${a}[chosen] = tmp;
                }
            }""", typ=typ, a=a, n=n, cmp=cmp)
    else:
        algo = fill(r"""
            /* Insert each element into the already sorted part on its left. */
            void insertion_sort(${typ} ${a}[], int ${n}) {
                for (int i = 1; i < ${n}; i++) {
                    ${typ} current = ${a}[i];
                    int j = i - 1;
                    while (j >= 0 && ${a}[j] ${cmp} current) {
                        ${a}[j + 1] = ${a}[j];   /* shift bigger values right */
                        j--;
                    }
                    ${a}[j + 1] = current;
                }
            }""", typ=typ, a=a, n=n, cmp=cmp)
    code = algo + "\n\n" + fill(r"""
        int main(void) {
            ${typ} ${a}[] = ${init};
            ${decl}
            ${kind}_sort(${a}, ${n});
        ${show}
            return 0;
        }""", typ=typ, a=a, init=braces(vals), decl=length_decl(a, n, len(vals)), kind=kind, n=n,
        show=textwrap.indent(print_array(typ, fmt, a, n, "i"), "    "))
    return cap, ["stdio.h"], code, (f"bubble_sort() walks through {a} again and again and swaps neighbours that are in the wrong order, so the {'smallest' if desc else 'largest'} values move to the end first." if kind == "bubble" else f"selection_sort() finds the {'largest' if desc else 'smallest'} remaining element for each position and swaps it into place." if kind == "selection" else f"insertion_sort() takes each element in turn and shifts the {'smaller' if desc else 'larger'} values of the sorted part one place right until the element fits.") + f" main() then prints the {len(vals)} values in {order} order.", {"bubble": [f"Write bubble_sort() for the {typ} array {a}.", "Compare each pair of neighbours.", f"Swap them when they are in the wrong order for {order} order.", "Repeat the passes until the array is sorted.", "Print the sorted values."], "selection": [f"Write selection_sort() for the {typ} array {a}.", f"For each position, find the {'largest' if desc else 'smallest'} remaining element.", "Swap it into that position.", "Print the sorted values."], "insertion": [f"Write insertion_sort() for the {typ} array {a}.", "Take each element in turn as current.", f"Shift the {'smaller' if desc else 'larger'} values of the sorted part one place right.", "Put current into the gap.", "Print the sorted values."]}[kind]


def t_reverse_array():
    typ, fmt = numtype(); a, n = arr_name(), len_name(); vals = values(typ, R.randint(4, 9))
    l, r = pick(("left", "right"), ("start", "end"), ("i", "j"))
    cap = pick("Reverse the elements of an array in place.", "Reverse an array by swapping from both ends.")
    code = fill(r"""
        /* Swap the outer pair, then move both ends toward the middle. */
        void reverse_array(${typ} ${a}[], int ${n}) {
            int ${l} = 0;
            int ${r} = ${n} - 1;
            while (${l} < ${r}) {
                ${typ} tmp = ${a}[${l}];
                ${a}[${l}] = ${a}[${r}];
                ${a}[${r}] = tmp;
                ${l}++;
                ${r}--;
            }
        }

        int main(void) {
            ${typ} ${a}[] = ${init};
            ${decl}
            reverse_array(${a}, ${n});
        ${show}
            return 0;
        }""", typ=typ, a=a, n=n, l=l, r=r, init=braces(vals), decl=length_decl(a, n, len(vals)),
        show=textwrap.indent(print_array(typ, fmt, a, n, "i"), "    "))
    return cap, ["stdio.h"], code, f"reverse_array() swaps the first and last elements, then moves {l} forward and {r} backward until they meet, so the array is reversed in place without a second array. main() prints the reversed values.", [f"Write reverse_array() for {a}.", f"Set {l} to the first index and {r} to the last.", f"Swap {a}[{l}] and {a}[{r}], then move both inwards.", f"Stop when {l} meets {r} and print the array."]


# ----------------------------------------------------------------------------- math
def t_factorial():
    x = R.randint(3, 15); v = pick("n", "num", "x", "value"); rec = R.random() < 0.5
    cap = pick(f"Compute the factorial of a number {'recursively' if rec else 'with a loop'}.",
               f"Calculate {x}! using {'recursion' if rec else 'iteration'}.", "Print the factorial of an integer.")
    if rec:
        fn = fill(r"""
            /* n! = n * (n - 1)!, and 0! = 1 stops the recursion. */
            unsigned long long factorial(int ${v}) {
                if (${v} <= 1) {
                    return 1;
                }
                return ${v} * factorial(${v} - 1);
            }""", v=v)
    else:
        fn = fill(r"""
            /* Multiply 1 * 2 * ... * n. */
            unsigned long long factorial(int ${v}) {
                unsigned long long result = 1;
                for (int i = 2; i <= ${v}; i++) {
                    result *= i;
                }
                return result;
            }""", v=v)
    code = fn + "\n\n" + fill(r"""
        int main(void) {
            int ${v} = ${x};
            printf("%d! = %llu\n", ${v}, factorial(${v}));
            return 0;
        }""", v=v, x=x)
    return cap, ["stdio.h"], code, (f"factorial() calls itself: n! is n * (n - 1)!, and the recursion stops when {v} is 1 or less." if rec else f"factorial() multiplies result by every number from 2 up to {v}.") + f" main() prints {x}! as an unsigned long long, because factorials grow very fast.", ([f"Write factorial({v}) that calls itself.", f"Return 1 when {v} is 1 or less.", f"Otherwise return {v} * factorial({v} - 1)."] if rec else [f"Write factorial({v}) with result = 1.", f"Multiply result by every number from 2 to {v}.", "Return result."]) + [f"Print {x}! as an unsigned long long."]


def t_fibonacci():
    k = R.randint(8, 25); rec = R.random() < 0.35
    cap = pick(f"Print the first {k} Fibonacci numbers.", "Generate the Fibonacci sequence.",
               f"Show the Fibonacci series {'using recursion' if rec else 'with a loop'}.")
    if rec:
        code = fill(r"""
            /* Each Fibonacci number is the sum of the two before it. */
            long fib(int n) {
                if (n < 2) {
                    return n;
                }
                return fib(n - 1) + fib(n - 2);
            }

            int main(void) {
                for (int i = 0; i < ${k}; i++) {
                    printf("%ld ", fib(i));
                }
                printf("\n");
                return 0;
            }""", k=k)
    else:
        a, b = pick(("a", "b"), ("prev", "curr"), ("first", "second"))
        code = fill(r"""
            int main(void) {
                long ${a} = 0, ${b} = 1;
                /* Print a term, then slide the pair one step along the sequence. */
                for (int i = 0; i < ${k}; i++) {
                    printf("%ld ", ${a});
                    long next = ${a} + ${b};
                    ${a} = ${b};
                    ${b} = next;
                }
                printf("\n");
                return 0;
            }""", a=a, b=b, k=k)
    return cap, ["stdio.h"], code, (f"fib() returns n for 0 and 1 and otherwise adds the two previous Fibonacci numbers by calling itself twice, which is simple but slow for large n. main() prints the first {k} numbers." if rec else f"The loop keeps the last two numbers in {a} and {b}. Each round it prints {a}, then moves the pair forward: {a} becomes {b} and {b} becomes their sum. It prints the first {k} Fibonacci numbers."), (["Write fib(n) that returns n when n < 2.", "Otherwise return fib(n - 1) + fib(n - 2).", f"Print fib(i) for i from 0 to {k - 1}."] if rec else [f"Start with {a} = 0 and {b} = 1.", f"Repeat {k} times and print {a} each time.", f"Compute next = {a} + {b}, then set {a} = {b} and {b} = next."])


def t_gcd_lcm():
    x, y = R.randint(6, 300), R.randint(6, 300); lcm = R.random() < 0.4
    cap = (pick("Find the least common multiple of two numbers.", "Compute the LCM of two integers using the GCD.")
           if lcm else pick("Find the greatest common divisor of two numbers.", "Use Euclid's algorithm to compute the GCD."))
    code = fill(r"""
        /* Euclid: gcd(a, b) = gcd(b, a % b) until b becomes zero. */
        int gcd(int a, int b) {
            while (b != 0) {
                int r = a % b;
                a = b;
                b = r;
            }
            return a;
        }""")
    if lcm:
        code += "\n\n" + fill(r"""
            /* lcm(a, b) = a / gcd(a, b) * b (divide first to avoid overflow). */
            long lcm(int a, int b) {
                return (long)a / gcd(a, b) * b;
            }

            int main(void) {
                printf("lcm(${x}, ${y}) = %ld\n", lcm(${x}, ${y}));
                return 0;
            }""", x=x, y=y)
    else:
        code += "\n\n" + fill(r"""
            int main(void) {
                int x = ${x}, y = ${y};
                printf("gcd(%d, %d) = %d\n", x, y, gcd(x, y));
                return 0;
            }""", x=x, y=y)
    return cap, ["stdio.h"], code, "gcd() uses Euclid's algorithm: it keeps replacing (a, b) with (b, a % b) until b is 0. " + (f"lcm() divides a by the gcd before multiplying by b, which avoids overflow. main() prints the LCM of {x} and {y}." if lcm else f"The last non-zero value is the greatest common divisor, and main() prints the GCD of {x} and {y}."), (["Write gcd() with Euclid's algorithm: replace (a, b) by (b, a % b) until b is 0.", "Write lcm() as a / gcd(a, b) * b.", f"Print the LCM of {x} and {y}."] if lcm else ["Write gcd() with Euclid's algorithm.", "Replace (a, b) by (b, a % b) until b is 0.", f"Return a and print the GCD of {x} and {y}."])


def t_prime():
    many = R.random() < 0.5; limit = R.randint(20, 120); x = R.randint(2, 500)
    cap = (pick(f"Print all prime numbers up to {limit}.", "List the prime numbers below a limit.")
           if many else pick("Check whether a number is prime.", f"Test if {x} is a prime number."))
    head = fill(r"""
        /* A prime has no divisor between 2 and its square root. */
        bool is_prime(int n) {
            if (n < 2) {
                return false;
            }
            for (int d = 2; d * d <= n; d++) {
                if (n % d == 0) {
                    return false;
                }
            }
            return true;
        }""")
    if many:
        main = fill(r"""
            int main(void) {
                for (int n = 2; n <= ${limit}; n++) {
                    if (is_prime(n)) {
                        printf("%d ", n);
                    }
                }
                printf("\n");
                return 0;
            }""", limit=limit)
    else:
        main = fill(r"""
            int main(void) {
                int number = ${x};
                printf("%d %s prime\n", number, is_prime(number) ? "is" : "is not");
                return 0;
            }""", x=x)
    return cap, ["stdio.h", "stdbool.h"], head + "\n\n" + main, "is_prime() tries every divisor d from 2 while d * d <= n; if one divides n evenly, n is not prime. " + (f"main() tests every number from 2 to {limit} and prints the primes." if many else f"main() checks {x} and prints whether it is prime."), ["Write is_prime(n); numbers below 2 are not prime.", "Try every divisor d while d * d <= n.", "Return false if one divides n, otherwise true."] + ([f"Print every prime from 2 to {limit}."] if many else [f"Check {x} and print the result."])


def t_power():
    b, e = R.randint(2, 9), R.randint(2, 12)
    cap = pick("Raise a number to an integer power with a loop.", f"Compute {b} to the power of {e} without pow().")
    code = fill(r"""
        /* Multiply the base by itself exp times. */
        long long power(int base, int exp) {
            long long result = 1;
            for (int i = 0; i < exp; i++) {
                result *= base;
            }
            return result;
        }

        int main(void) {
            printf("${b}^${e} = %lld\n", power(${b}, ${e}));
            return 0;
        }""", b=b, e=e)
    return cap, ["stdio.h"], code, f"power() starts result at 1 and multiplies it by base exp times. It uses long long because powers grow quickly. main() prints {b} to the power {e}.", ["Write power(base, exp) with result = 1.", "Multiply result by base exp times.", f"Print {b} to the power {e}."]


def t_digits():
    x = R.randint(100, 999999); kind = pick("sum", "reverse", "count")
    cap = {"sum": pick("Add up the digits of a number.", "Compute the sum of the digits of an integer."),
           "reverse": pick("Reverse the digits of a number.", "Print an integer with its digits reversed."),
           "count": pick("Count how many digits a number has.", "Find the number of digits in an integer.")}[kind]
    step = {"sum": "result += n % 10;", "reverse": "result = result * 10 + n % 10;", "count": "result++;"}[kind]
    code = fill(r"""
        /* Take the last digit with % 10, then drop it with / 10. */
        int ${kind}_digits(int n) {
            int result = 0;
            while (n > 0) {
                ${step}
                n /= 10;
            }
            return result;
        }

        int main(void) {
            int number = ${x};
            printf("${kind} of digits of %d: %d\n", number, ${kind}_digits(number));
            return 0;
        }""", kind=kind, step=step, x=x)
    return cap, ["stdio.h"], code, {"sum": "sum_digits() adds the last digit (n % 10) to result and then removes it (n / 10) until no digits are left.", "reverse": "reverse_digits() shifts result one place left (result * 10) and adds the last digit of n, which reverses the order.", "count": "count_digits() removes the last digit (n / 10) and adds one to result each time, until n reaches 0."}[kind] + f" main() applies it to {x}.", {"sum": ["Start result at 0.", "Add n % 10 to result, then divide n by 10."], "reverse": ["Start result at 0.", "Multiply result by 10, add n % 10, then divide n by 10."], "count": ["Start result at 0.", "Divide n by 10 and add one to result."]}[kind] + ["Repeat until n is 0.", f"Apply it to {x} and print the result."]


def t_leap_year():
    y = R.randint(1890, 2100)
    cap = pick("Check whether a year is a leap year.", f"Decide if {y} is a leap year.")
    code = fill(r"""
        /* Leap years divide by 4, except centuries, which must divide by 400. */
        int is_leap(int year) {
            return (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
        }

        int main(void) {
            int year = ${y};
            if (is_leap(year)) {
                printf("%d is a leap year\n", year);
            } else {
                printf("%d is not a leap year\n", year);
            }
            return 0;
        }""", y=y)
    return cap, ["stdio.h"], code, f"is_leap() returns true for years divisible by 4, except century years, which must also be divisible by 400. main() checks {y} and prints whether it is a leap year.", ["Write is_leap(year).", "A year divisible by 4 is a leap year, unless it is divisible by 100.", "Years divisible by 400 are leap years again.", f"Check {y} and print the result."]


def t_table():
    kind = pick("mult", "temp", "squares")
    if kind == "mult":
        x, k = R.randint(2, 15), R.randint(5, 12)
        cap = pick(f"Print the multiplication table of {x}.", "Display a multiplication table with a loop.")
        code = fill(r"""
            int main(void) {
                int number = ${x};
                /* One line per multiplier: number x i = product. */
                for (int i = 1; i <= ${k}; i++) {
                    printf("%d x %d = %d\n", number, i, number * i);
                }
                return 0;
            }""", x=x, k=k)
    elif kind == "temp":
        lo, hi, step = R.choice([0, -20, -10]), R.choice([40, 60, 100]), R.choice([5, 10, 20])
        cap = pick("Print a Celsius to Fahrenheit conversion table.", "Convert temperatures from Celsius to Fahrenheit.")
        code = fill(r"""
            /* F = C * 9 / 5 + 32 */
            double to_fahrenheit(double celsius) {
                return celsius * 9.0 / 5.0 + 32.0;
            }

            int main(void) {
                printf("Celsius  Fahrenheit\n");
                for (int c = ${lo}; c <= ${hi}; c += ${step}) {
                    printf("%7d  %10.1f\n", c, to_fahrenheit(c));
                }
                return 0;
            }""", lo=lo, hi=hi, step=step)
    else:
        k = R.randint(5, 15)
        cap = pick(f"Print the squares and cubes of 1 to {k}.", "Print a table of numbers with their squares and cubes.")
        code = fill(r"""
            int main(void) {
                printf("n  square  cube\n");
                for (int n = 1; n <= ${k}; n++) {
                    printf("%d  %d  %d\n", n, n * n, n * n * n);
                }
                return 0;
            }""", k=k)
    return cap, ["stdio.h"], code, (f"The for loop runs i from 1 to {k} and prints {x} times i on each line." if kind == "mult" else f"to_fahrenheit() applies F = C * 9 / 5 + 32. main() prints a table from {lo} to {hi} degrees Celsius in steps of {step}." if kind == "temp" else f"The loop goes from 1 to {k} and prints each number with its square (n * n) and its cube (n * n * n)."), ([f"Loop i from 1 to {k}.", f"Print {x} x i = {x} * i on each line."] if kind == "mult" else ["Write to_fahrenheit() with F = C * 9 / 5 + 32.", f"Loop c from {lo} to {hi} in steps of {step}.", "Print each Celsius value with its Fahrenheit value."] if kind == "temp" else [f"Loop n from 1 to {k}.", "Print n, n * n and n * n * n on each line."])


def t_binary():
    x = R.randint(1, 1023)
    cap = pick("Print the binary representation of an integer.", f"Convert {x} to binary.")
    code = fill(r"""
        /* Check each bit from the highest to the lowest. */
        void print_binary(unsigned int n, int bits) {
            for (int b = bits - 1; b >= 0; b--) {
                putchar((n >> b) & 1 ? '1' : '0');
            }
            putchar('\n');
        }

        int main(void) {
            unsigned int number = ${x};
            printf("%u in binary: ", number);
            print_binary(number, ${bits});
            return 0;
        }""", x=x, bits=pick(8, 10, 12, 16))
    return cap, ["stdio.h"], code, f"print_binary() checks one bit at a time, from the highest to the lowest: (n >> b) & 1 is 1 when bit b is set, so it prints the character 1 or 0. main() prints {x} in binary.", ["Write print_binary(n, bits).", "Go through the bits from the highest to the lowest.", "Print 1 when (n >> b) & 1 is set, otherwise 0.", f"Print {x} in binary."]


# ----------------------------------------------------------------------------- strings
def t_string():
    w = R.choice(WORDS); s = pick("text", "word", "str", "buffer", "line")
    kind = pick("length", "reverse", "palindrome", "upper", "copy")
    if kind == "length":
        cap = pick("Compute the length of a string without strlen.", "Count the characters in a string.")
        code = fill(r"""
            /* Count characters until the terminating '\0'. */
            int string_length(const char *${s}) {
                int len = 0;
                while (${s}[len] != '\0') {
                    len++;
                }
                return len;
            }

            int main(void) {
                const char *${s} = "${w}";
                printf("Length of \"%s\" is %d\n", ${s}, string_length(${s}));
                return 0;
            }""", s=s, w=w)
        return cap, ["stdio.h"], code, f"string_length() counts characters until it reaches the null character that ends every C string. main() prints the length of the word {w}.", ["Write string_length() with a counter len = 0.", "Move through the string until the null character.", f"Return len and print the length of {w}."]
    if kind == "reverse":
        cap = pick("Reverse a string in place.", "Reverse the characters of a word.")
        code = fill(r"""
            /* Swap characters from both ends until they meet in the middle. */
            void reverse_string(char *${s}) {
                int i = 0;
                int j = strlen(${s}) - 1;
                while (i < j) {
                    char tmp = ${s}[i];
                    ${s}[i] = ${s}[j];
                    ${s}[j] = tmp;
                    i++;
                    j--;
                }
            }

            int main(void) {
                char ${s}[] = "${w}";
                reverse_string(${s});
                printf("%s\n", ${s});
                return 0;
            }""", s=s, w=w)
        return cap, ["stdio.h", "string.h"], code, f"reverse_string() swaps characters from both ends of {s}, moving inwards until the two indexes meet. main() reverses the word {w} in place and prints it.", [f"Write reverse_string() for {s}.", "Set i to the first index and j to the last.", "Swap the two characters and move i and j inwards until they meet.", f"Reverse {w} and print it."]
    if kind == "palindrome":
        cap = pick("Check whether a word is a palindrome.", f"Test if \"{w}\" reads the same backwards.")
        code = fill(r"""
            /* Compare characters from the front and back, moving inwards. */
            bool is_palindrome(const char *${s}) {
                int i = 0;
                int j = strlen(${s}) - 1;
                while (i < j) {
                    if (${s}[i] != ${s}[j]) {
                        return false;
                    }
                    i++;
                    j--;
                }
                return true;
            }

            int main(void) {
                const char *${s} = "${w}";
                printf("%s %s a palindrome\n", ${s}, is_palindrome(${s}) ? "is" : "is not");
                return 0;
            }""", s=s, w=w)
        return cap, ["stdio.h", "string.h", "stdbool.h"], code, f"is_palindrome() compares the first and last characters and moves inwards; any mismatch means the word is not a palindrome. main() checks the word {w} and prints the result.", [f"Write is_palindrome() for {s}.", "Compare the first and last characters, moving inwards.", "Return false at the first mismatch, otherwise true.", f"Check {w} and print the result."]
    if kind == "upper":
        line = R.choice(SENTENCES)
        cap = pick("Convert a string to uppercase.", "Change every letter in a sentence to a capital letter.")
        code = fill(r"""
            /* toupper changes lowercase letters and leaves other characters alone. */
            void to_upper(char *${s}) {
                for (int i = 0; ${s}[i] != '\0'; i++) {
                    ${s}[i] = toupper((unsigned char)${s}[i]);
                }
            }

            int main(void) {
                char ${s}[] = "${line}";
                to_upper(${s});
                printf("%s\n", ${s});
                return 0;
            }""", s=s, line=line)
        return cap, ["stdio.h", "ctype.h"], code, f"to_upper() walks through {s} until the null character and replaces each character with toupper(), which only changes lowercase letters. main() prints the sentence in capitals.", [f"Write to_upper() for {s}.", "Replace every character with toupper() until the null character.", "Print the sentence."]
    cap = pick("Copy one string into another by hand.", "Write your own version of strcpy.")
    code = fill(r"""
        /* Copy each character, including the final '\0'. */
        void copy_string(char *dest, const char *src) {
            int i = 0;
            while ((dest[i] = src[i]) != '\0') {
                i++;
            }
        }

        int main(void) {
            char source[] = "${w}";
            char ${s}[${size}];
            copy_string(${s}, source);
            printf("Copied: %s\n", ${s});
            return 0;
        }""", w=w, s=s, size=pick(32, 64, 100))
    return cap, ["stdio.h"], code, f"copy_string() copies src into dest one character at a time, including the final null character, which is what strcpy does. The array {s} must be big enough to hold the copy. main() copies the word {w} and prints it.", ["Write copy_string(dest, src).", "Copy src into dest one character at a time.", "Stop after copying the null character.", f"Copy {w} into {s} and print it."]


def t_text_count():
    line = R.choice(SENTENCES); kind = pick("vowels", "words", "char")
    if kind == "vowels":
        cap = pick("Count the vowels in a sentence.", "Count how many vowels a string contains.")
        code = fill(r"""
            /* strchr finds the letter in the list of vowels, or returns NULL. */
            int count_vowels(const char *text) {
                int count = 0;
                for (int i = 0; text[i] != '\0'; i++) {
                    if (strchr("aeiouAEIOU", text[i]) != NULL) {
                        count++;
                    }
                }
                return count;
            }

            int main(void) {
                const char *sentence = "${line}";
                printf("Vowels: %d\n", count_vowels(sentence));
                return 0;
            }""", line=line)
        return cap, ["stdio.h", "string.h"], code, "count_vowels() uses strchr to test whether each character is one of aeiouAEIOU and counts the matches. main() prints the number of vowels in the sentence.", ["Write count_vowels() with count = 0.", "For each character, check whether strchr finds it in aeiouAEIOU.", "Return count and print it."]
    if kind == "words":
        cap = pick("Count the words in a sentence.", "Count how many words are separated by spaces in a string.")
        code = fill(r"""
            /* A new word starts when a non-space follows a space (or the start). */
            int count_words(const char *text) {
                int words = 0;
                int in_word = 0;
                for (int i = 0; text[i] != '\0'; i++) {
                    if (isspace((unsigned char)text[i])) {
                        in_word = 0;
                    } else if (!in_word) {
                        in_word = 1;
                        words++;
                    }
                }
                return words;
            }

            int main(void) {
                const char *sentence = "${line}";
                printf("Words: %d\n", count_words(sentence));
                return 0;
            }""", line=line)
        return cap, ["stdio.h", "ctype.h"], code, "count_words() uses the flag in_word: a new word starts when a non-space character follows a space or the start of the text. main() prints the number of words in the sentence.", ["Write count_words() with words = 0 and an in_word flag.", "A space ends a word; a non-space after a space starts a new word and adds one to words.", "Return words and print it."]
    ch = R.choice(sorted(set(line.replace(" ", ""))))
    cap = pick(f"Count how many times '{ch}' appears in a string.", "Count the occurrences of a character in a sentence.")
    code = fill(r"""
        int count_char(const char *text, char target) {
            int count = 0;
            /* Compare every character with the target. */
            for (int i = 0; text[i] != '\0'; i++) {
                if (text[i] == target) {
                    count++;
                }
            }
            return count;
        }

        int main(void) {
            const char *sentence = "${line}";
            printf("'${ch}' appears %d times\n", count_char(sentence, '${ch}'));
            return 0;
        }""", line=line, ch=ch)
    return cap, ["stdio.h"], code, f"count_char() compares every character of the text with the target character and counts the matches. main() prints how many times {ch} appears in the sentence.", ["Write count_char() with count = 0.", f"Compare each character with the target {ch}.", "Return count and print it."]


# ----------------------------------------------------------------------------- pointers, structs, memory
def t_swap():
    typ, fmt = numtype(); x, y = values(typ, 2); p, q = pick(("a", "b"), ("x", "y"), ("first", "second"))
    cap = pick("Swap two variables using pointers.", f"Write a function that swaps two {typ} values through pointers.")
    code = fill(r"""
        /* Pass addresses so the function can change the caller's variables. */
        void swap(${typ} *${p}, ${typ} *${q}) {
            ${typ} tmp = *${p};
            *${p} = *${q};
            *${q} = tmp;
        }

        int main(void) {
            ${typ} ${p} = ${x}, ${q} = ${y};
            printf("Before: ${fmt} ${fmt}\n", ${p}, ${q});
            swap(&${p}, &${q});
            printf("After:  ${fmt} ${fmt}\n", ${p}, ${q});
            return 0;
        }""", typ=typ, fmt=fmt, p=p, q=q, x=x, y=y)
    return cap, ["stdio.h"], code, f"swap() receives the addresses of {p} and {q}, so writing through the pointers *{p} and *{q} changes the caller's variables. tmp holds one value during the exchange. main() declares both variables on one line and prints them before and after the swap.", [f"Write swap() that takes pointers to two {typ} values.", f"Save *{p} in tmp, copy *{q} into *{p}, then tmp into *{q}.", f"In main(), print {p} and {q}, call swap(&{p}, &{q}) and print them again."]


NAMES = ["Asha", "Ben", "Chen", "Dara", "Eli", "Fatima", "Gabe", "Hana", "Ivan", "Jia", "Kofi", "Lena", "Maya", "Noor"]


def t_struct():
    kind = pick("student", "point", "rect")
    if kind == "student":
        k = R.randint(2, 5); people = R.sample(NAMES, k)
        rows = ",\n".join(f'        {{"{nm}", {R.randint(40, 100)}}}' for nm in people)
        cap = pick("Store students in an array of structs and find the class average.",
                   "Use a struct to hold names and marks, then print the average mark.")
        code = fill(r"""
            /* A struct groups a student's name and mark together. */
            struct Student {
                char name[20];
                int mark;
            };

            int main(void) {
                struct Student students[] = {
            ${rows}
                };
                int count = sizeof(students) / sizeof(students[0]);
                double total = 0;
                for (int i = 0; i < count; i++) {
                    printf("%s: %d\n", students[i].name, students[i].mark);
                    total += students[i].mark;
                }
                printf("Average mark: %.1f\n", total / count);
                return 0;
            }""", rows=rows)
        return cap, ["stdio.h"], code, f"struct Student groups a name and a mark. main() stores {k} students in an array of structs, prints each one, adds the marks to total and prints the average.", ["Define struct Student with a name and a mark.", f"Store {k} students in an array.", "Print each student and add the marks to total.", "Print total divided by the number of students."]
    if kind == "point":
        x1, y1, x2, y2 = (R.randint(-10, 10) for _ in range(4))
        cap = pick("Compute the distance between two points using a struct.", "Define a Point struct and measure the distance between two points.")
        code = fill(r"""
            typedef struct {
                double x;
                double y;
            } Point;

            /* Pythagoras: sqrt(dx * dx + dy * dy). */
            double distance(Point a, Point b) {
                double dx = b.x - a.x;
                double dy = b.y - a.y;
                return sqrt(dx * dx + dy * dy);
            }

            int main(void) {
                Point p = {${x1}, ${y1}};
                Point q = {${x2}, ${y2}};
                printf("Distance: %.3f\n", distance(p, q));
                return 0;
            }""", x1=x1, y1=y1, x2=x2, y2=y2)
        return cap, ["stdio.h", "math.h"], code, "Point is a typedef struct with x and y. distance() uses Pythagoras, sqrt(dx * dx + dy * dy), to measure the gap between the two points, and main() prints it.", ["Define a Point struct with x and y.", "Write distance() using sqrt(dx * dx + dy * dy).", "Print the distance between p and q."]
    w, h = R.randint(1, 30), R.randint(1, 30)
    cap = pick("Use a struct to store a rectangle and print its area and perimeter.", "Calculate the area and perimeter of a rectangle struct.")
    code = fill(r"""
        typedef struct {
            int width;
            int height;
        } Rectangle;

        int area(Rectangle r) {
            return r.width * r.height;
        }

        int perimeter(Rectangle r) {
            return 2 * (r.width + r.height);
        }

        int main(void) {
            Rectangle box = {${w}, ${h}};
            printf("Area: %d, Perimeter: %d\n", area(box), perimeter(box));
            return 0;
        }""", w=w, h=h)
    return cap, ["stdio.h"], code, f"Rectangle stores a width and a height. area() returns width * height and perimeter() returns 2 * (width + height). main() makes a {w} by {h} rectangle and prints both results.", ["Define a Rectangle struct with width and height.", "Write area() and perimeter().", f"Make a {w} by {h} rectangle and print both results."]


def t_linked_list():
    vals = values("int", R.randint(3, 6)); node = pick("Node", "ListNode", "Item")
    cap = pick("Build a linked list, print it, and free it.", "Create a singly linked list by inserting at the head.",
               "Implement a simple linked list with malloc and free.")
    pushes = "\n".join(f"    head = push_front(head, {v});" for v in vals)
    code = fill(r"""
        typedef struct ${node} {
            int value;
            struct ${node} *next;
        } ${node};

        /* Allocate a new node and put it in front of the current head. */
        ${node} *push_front(${node} *head, int value) {
            ${node} *node = malloc(sizeof(${node}));
            if (node == NULL) {
                fprintf(stderr, "Out of memory\n");
                exit(EXIT_FAILURE);
            }
            node->value = value;
            node->next = head;
            return node;
        }

        void print_list(const ${node} *head) {
            for (const ${node} *cur = head; cur != NULL; cur = cur->next) {
                printf("%d -> ", cur->value);
            }
            printf("NULL\n");
        }

        /* Free every node; save next before freeing the current one. */
        void free_list(${node} *head) {
            while (head != NULL) {
                ${node} *next = head->next;
                free(head);
                head = next;
            }
        }

        int main(void) {
            ${node} *head = NULL;
        ${pushes}
            print_list(head);
            free_list(head);
            return 0;
        }""", node=node, pushes=pushes)
    return cap, ["stdio.h", "stdlib.h"], code, f"Each {node} holds a value and a pointer to the next node. push_front() allocates a node with malloc, puts it in front of head and returns it; print_list() follows the next pointers until NULL; free_list() frees every node. main() pushes {len(vals)} values, so they print in reverse order.", [f"Define {node} with a value and a next pointer.", "Write push_front() that mallocs a node and links it in front of head.", "Write print_list() that follows next until NULL.", "Write free_list() that frees every node.", f"Push {len(vals)} values, print the list and free it."]


def t_stack_queue():
    vals = values("int", R.randint(3, 6)); cap_n = R.choice([8, 10, 16, 32])
    if R.random() < 0.5:
        cap = pick("Implement a stack with an array (push and pop).", "Build a fixed-size integer stack in C.")
        pushes = "\n".join(f"    push(&s, {v});" for v in vals)
        code = fill(r"""
            #define CAPACITY ${cap_n}

            typedef struct {
                int items[CAPACITY];
                int top;   /* number of items on the stack */
            } Stack;

            bool push(Stack *s, int value) {
                if (s->top == CAPACITY) {
                    return false;   /* stack is full */
                }
                s->items[s->top++] = value;
                return true;
            }

            bool pop(Stack *s, int *value) {
                if (s->top == 0) {
                    return false;   /* stack is empty */
                }
                *value = s->items[--s->top];
                return true;
            }

            int main(void) {
                Stack s = {.top = 0};
            ${pushes}
                int value;
                /* Items come back out in reverse order (last in, first out). */
                while (pop(&s, &value)) {
                    printf("%d ", value);
                }
                printf("\n");
                return 0;
            }""", cap_n=cap_n, pushes=pushes)
        return cap, ["stdio.h", "stdbool.h"], code, f"The Stack keeps up to {cap_n} items in an array, and top counts how many are stored. push() adds at the top and pop() removes from the top; both return false when they cannot. main() pushes {len(vals)} values and pops them all, so they come out in reverse order (last in, first out).", [f"Define a Stack with room for {cap_n} items and a top counter.", "Write push() and pop(), returning false when the stack is full or empty.", f"Push {len(vals)} values.", "Pop and print until the stack is empty."]
    cap = pick("Implement a circular queue with an array.", "Build a FIFO queue using a ring buffer.")
    adds = "\n".join(f"    enqueue(&q, {v});" for v in vals)
    code = fill(r"""
        #define CAPACITY ${cap_n}

        typedef struct {
            int items[CAPACITY];
            int head;
            int count;
        } Queue;

        bool enqueue(Queue *q, int value) {
            if (q->count == CAPACITY) {
                return false;
            }
            /* The tail wraps around to the start of the array. */
            q->items[(q->head + q->count) % CAPACITY] = value;
            q->count++;
            return true;
        }

        bool dequeue(Queue *q, int *value) {
            if (q->count == 0) {
                return false;
            }
            *value = q->items[q->head];
            q->head = (q->head + 1) % CAPACITY;
            q->count--;
            return true;
        }

        int main(void) {
            Queue q = {.head = 0, .count = 0};
        ${adds}
            int value;
            /* Items come out in the order they went in (first in, first out). */
            while (dequeue(&q, &value)) {
                printf("%d ", value);
            }
            printf("\n");
            return 0;
        }""", cap_n=cap_n, adds=adds)
    return cap, ["stdio.h", "stdbool.h"], code, f"The Queue stores up to {cap_n} items in a ring buffer: head is the oldest item and % CAPACITY wraps positions back to the start of the array. enqueue() adds at the back and dequeue() removes from the front, so main() gets its {len(vals)} values back in the same order (first in, first out).", [f"Define a Queue with room for {cap_n} items, a head and a count.", "Write enqueue() that stores at (head + count) % CAPACITY.", "Write dequeue() that takes the item at head and moves head on.", f"Add {len(vals)} values, then remove and print them in order."]


def t_matrix():
    rows, cols = R.randint(2, 4), R.randint(2, 4)
    def mat(r, c):
        return "{" + ", ".join("{" + ", ".join(str(R.randint(0, 9)) for _ in range(c)) + "}" for _ in range(r)) + "}"
    kind = pick("add", "transpose", "multiply")
    if kind == "add":
        cap = pick(f"Add two {rows}x{cols} matrices.", "Add two matrices element by element.")
        code = fill(r"""
            #define ROWS ${rows}
            #define COLS ${cols}

            int main(void) {
                int a[ROWS][COLS] = ${ma};
                int b[ROWS][COLS] = ${mb};
                int sum[ROWS][COLS];
                /* Each entry of the result is the sum of the matching entries. */
                for (int r = 0; r < ROWS; r++) {
                    for (int c = 0; c < COLS; c++) {
                        sum[r][c] = a[r][c] + b[r][c];
                        printf("%3d", sum[r][c]);
                    }
                    printf("\n");
                }
                return 0;
            }""", rows=rows, cols=cols, ma=mat(rows, cols), mb=mat(rows, cols))
    elif kind == "transpose":
        cap = pick("Transpose a matrix.", f"Turn the rows of a {rows}x{cols} matrix into columns.")
        code = fill(r"""
            #define ROWS ${rows}
            #define COLS ${cols}

            int main(void) {
                int m[ROWS][COLS] = ${ma};
                int t[COLS][ROWS];
                /* Element (r, c) moves to (c, r). */
                for (int r = 0; r < ROWS; r++) {
                    for (int c = 0; c < COLS; c++) {
                        t[c][r] = m[r][c];
                    }
                }
                for (int r = 0; r < COLS; r++) {
                    for (int c = 0; c < ROWS; c++) {
                        printf("%3d", t[r][c]);
                    }
                    printf("\n");
                }
                return 0;
            }""", rows=rows, cols=cols, ma=mat(rows, cols))
    else:
        n = R.randint(2, 3)
        cap = pick(f"Multiply two {n}x{n} matrices.", "Compute the product of two square matrices.")
        code = fill(r"""
            #define N ${n}

            int main(void) {
                int a[N][N] = ${ma};
                int b[N][N] = ${mb};
                int product[N][N] = {0};
                /* product[i][j] is row i of a times column j of b. */
                for (int i = 0; i < N; i++) {
                    for (int j = 0; j < N; j++) {
                        for (int k = 0; k < N; k++) {
                            product[i][j] += a[i][k] * b[k][j];
                        }
                    }
                }
                for (int i = 0; i < N; i++) {
                    for (int j = 0; j < N; j++) {
                        printf("%4d", product[i][j]);
                    }
                    printf("\n");
                }
                return 0;
            }""", n=n, ma=mat(n, n), mb=mat(n, n))
    return cap, ["stdio.h"], code, (f"Both matrices are {rows}x{cols} two-dimensional arrays. Two nested loops visit every row r and column c, store a[r][c] + b[r][c] in sum and print each row." if kind == "add" else f"The nested loops copy m[r][c] into t[c][r], so the {rows}x{cols} matrix becomes {cols}x{rows}. A second pair of loops prints the result." if kind == "transpose" else f"For each entry product[i][j] the innermost loop adds a[i][k] * b[k][j] over k, which is row i of a times column j of b. main() multiplies two {n}x{n} matrices and prints the product."), ([f"Define ROWS as {rows} and COLS as {cols}.", "Loop over every row r and column c.", "Store a[r][c] + b[r][c] in sum and print it."] if kind == "add" else [f"Define ROWS as {rows} and COLS as {cols}.", "Copy m[r][c] into t[c][r] for every element.", "Print t row by row."] if kind == "transpose" else [f"Define N as {n}.", "For every i and j, add a[i][k] * b[k][j] over k into product[i][j].", "Print product row by row."])


def t_dynamic_array():
    k = R.randint(5, 15); kind = pick("squares", "cubes", "evens", "multiples")
    expr = {"squares": "i * i", "cubes": "i * i * i", "evens": "2 * i", "multiples": f"{R.randint(3, 9)} * i"}[kind]
    cap = pick(f"Allocate an array with malloc and fill it with {kind}.", f"Use dynamic memory to store the first {k} {kind}.")
    p = pick("arr", "buffer", "table", "list")
    code = fill(r"""
        int main(void) {
            int n = ${k};
            /* Ask the heap for room for n ints; malloc returns NULL on failure. */
            int *${p} = malloc(n * sizeof(int));
            if (${p} == NULL) {
                fprintf(stderr, "malloc failed\n");
                return 1;
            }
            for (int i = 0; i < n; i++) {
                ${p}[i] = ${expr};
            }
            for (int i = 0; i < n; i++) {
                printf("%d ", ${p}[i]);
            }
            printf("\n");
            free(${p});   /* give the memory back */
            return 0;
        }""", k=k, p=p, expr=expr)
    return cap, ["stdio.h", "stdlib.h"], code, f"malloc() reserves room for {k} ints on the heap and returns NULL if it fails, which the program checks. The first loop fills {p} with {kind}, the second prints them, and free() gives the memory back at the end.", [f"Use malloc to get room for {k} ints and check for NULL.", f"Fill {p} with {kind}.", "Print the values.", f"Call free({p}) at the end."]


def t_file_io():
    fname = pick("notes.txt", "output.txt", "log.txt", "data.txt")
    lines = R.sample(SENTENCES, R.randint(2, 4))
    writes = "\n".join(f'    fprintf(file, "{l}\\n");' for l in lines)
    cap = pick("Write lines to a text file and read them back.", "Save text to a file with fprintf and print it with fgets.")
    code = fill(r"""
        int main(void) {
            FILE *file = fopen("${fname}", "w");
            if (file == NULL) {
                perror("fopen");
                return 1;
            }
        ${writes}
            fclose(file);

            /* Reopen the file for reading and print it line by line. */
            file = fopen("${fname}", "r");
            if (file == NULL) {
                perror("fopen");
                return 1;
            }
            char line[128];
            while (fgets(line, sizeof(line), file) != NULL) {
                printf("%s", line);
            }
            fclose(file);
            return 0;
        }""", fname=fname, writes=writes)
    return cap, ["stdio.h"], code, f"fopen() in write mode creates {fname}, fprintf() writes {len(lines)} lines into it and fclose() saves it. The file is then opened again in read mode, and fgets() reads it back line by line into the buffer line, which is printed. Every fopen() result is checked for NULL.", [f"Open {fname} in write mode and check for NULL.", f"Write {len(lines)} lines with fprintf and close the file.", "Open it again in read mode.", "Read and print each line with fgets, then close the file."]


# ----------------------------------------------------------------------------- beginner programs
SCAN = {"int": "%d", "long": "%ld", "double": "%lf"}


def block(template, /, **kw):
    """fill(), then indent 4 spaces: a snippet that goes inside main()."""
    return textwrap.indent(fill(template, **kw), "    ")


def read_or_set(typ, names, label):
    """Declare variables and either read them with scanf or give them fixed values (4-space indented)."""
    if R.random() < 0.5:
        fmts = " ".join(SCAN[typ] for _ in names)
        addrs = ", ".join(f"&{n}" for n in names)
        return block(r"""
                ${typ} ${decl};
                printf("${label}");
                if (scanf("${fmts}", ${addrs}) != ${count}) {
                    printf("Invalid input\n");
                    return 1;
                }""", typ=typ, decl=", ".join(names), label=label, fmts=fmts, addrs=addrs, count=len(names))
    vals = values(typ, len(names), 1, 99)
    return f"    {typ} " + ", ".join(f"{n} = {v}" for n, v in zip(names, vals)) + ";"


def t_two_numbers():
    typ, fmt = numtype(); two = pick("two", "2")
    kind = "decimal numbers" if typ == "double" else pick("numbers", "integers")
    op = pick("add", "add", "subtract", "multiply", "divide")
    sym, res = {"add": ("+", "sum"), "subtract": ("-", "difference"), "multiply": ("*", "product"),
                "divide": ("/", "quotient")}[op]
    a, b = pick(("a", "b"), ("x", "y"), ("num1", "num2"), ("first", "second"))
    out = pick(res, "result")
    cap = {"add": pick(f"Add {two} {kind}.", f"Find the sum of {two} {kind}.", f"Add {two} {kind} and print the sum."),
           "subtract": pick(f"Subtract {two} {kind}.", f"Find the difference of {two} {kind}."),
           "multiply": pick(f"Multiply {two} {kind}.", f"Find the product of {two} {kind}."),
           "divide": pick(f"Divide {two} {kind}.", f"Find the quotient of {two} {kind}.")}[op]
    head = fill(r"""
        int main(void) {
        ${inputs}""", inputs=read_or_set(typ, [a, b], f"Enter {two} numbers: "))
    if op == "divide":
        body = block(r"""
                /* Dividing by zero is not allowed, so check first. */
                if (${b} == 0) {
                    printf("Cannot divide by zero\n");
                    return 1;
                }""", b=b) + "\n"
        if typ == "double":
            body += f"    double {out} = {a} / {b};\n    printf(\"{res.capitalize()}: %.2f\\n\", {out});"
        else:
            body += (f"    /* Integer division drops the fraction; % gives the remainder. */\n"
                     f"    printf(\"{res.capitalize()}: {fmt}, remainder: {fmt}\\n\", {a} / {b}, {a} % {b});")
    elif R.random() < 0.3:
        helper = fill(r"""
            /* Return the ${res} of two numbers. */
            ${typ} ${op}_numbers(${typ} p, ${typ} q) {
                return p ${sym} q;
            }""", res=res, typ=typ, op=op, sym=sym)
        head = helper + "\n\n" + head
        body = f"    printf(\"{res.capitalize()}: {fmt}\\n\", {op}_numbers({a}, {b}));"
    else:
        body = (f"    {typ} {out} = {a} {sym} {b};   /* the {res} */\n"
                f"    printf(\"{fmt} {sym} {fmt} = {fmt}\\n\", {a}, {b}, {out});")
    return cap, ["stdio.h"], head + "\n" + body + "\n    return 0;\n}", f"The program {inputs_desc(head, [a, b])}. " + ((f"It checks that {b} is not zero, divides {a} by {b} and prints the quotient with two decimals." if typ == "double" else f"It checks that {b} is not zero, then prints {a} / {b}, where integer division drops the fraction, and the remainder {a} % {b}.") if op == "divide" else f"The helper {op}_numbers() takes two {typ} parameters and returns p {sym} q, and main() prints the {res}." if f"{op}_numbers(" in head else f"It stores {a} {sym} {b} in {out} and prints the whole calculation."), [f"{rs(head)} {a} and {b}."] + ([f"If {b} is 0, print an error and stop.", (f"Print {a} / {b} with two decimals." if typ == "double" else f"Print {a} / {b} and the remainder {a} % {b}.")] if op == "divide" else [f"Write {op}_numbers() that returns p {sym} q.", f"Print the {res} it returns."] if f"{op}_numbers(" in head else [f"Store {a} {sym} {b} in {out}.", "Print the calculation."])


def t_even_odd():
    v = pick("n", "num", "number", "x", "value")
    cap = pick("Check whether a number is even or odd.", "Tell if an integer is even or odd.",
               "Decide if a number is odd or even.")
    code = fill(r"""
        int main(void) {
        ${inputs}
            /* Even numbers leave no remainder when divided by 2. */
            if (${v} % 2 == 0) {
                printf("%d is even\n", ${v});
            } else {
                printf("%d is odd\n", ${v});
            }
            return 0;
        }""", inputs=read_or_set("int", [v], "Enter a number: "), v=v)
    return cap, ["stdio.h"], code, f"The program {inputs_desc(code, [v])}. {v} % 2 is the remainder after dividing by 2: 0 means even, anything else means odd, and the if-else prints which one it is.", [f"{rs(code)} the number {v}.", f"Check whether {v} % 2 is 0.", "Print even or odd."]


def t_biggest():
    typ, fmt = numtype(); three = R.random() < 0.5
    names = list(pick(("a", "b", "c"), ("x", "y", "z"), ("num1", "num2", "num3")))[: 3 if three else 2]
    word = pick("largest", "biggest", "maximum") if three else pick("larger", "bigger", "maximum")
    cnt = pick("three", "3") if three else pick("two", "2")
    cap = pick(f"Find the {word} of {cnt} numbers.", f"Print the {word} of {cnt} {typ} values.",
               f"Compare {cnt} numbers and print the {word}.")
    a, b = names[0], names[1]
    if three:
        c = names[2]
        logic = block(r"""
                ${typ} best = ${a};
                /* Compare with each of the others and keep the bigger one. */
                if (${b} > best) {
                    best = ${b};
                }
                if (${c} > best) {
                    best = ${c};
                }""", typ=typ, a=a, b=b, c=c)
    else:
        logic = pick(f"    {typ} best = ({a} > {b}) ? {a} : {b};   /* the ?: operator picks one of two values */",
                     f"    {typ} best = {b};\n    if ({a} > {b}) {{\n        best = {a};\n    }}")
    code = fill(r"""
        int main(void) {
        ${inputs}
        ${logic}
            printf("The ${word} is ${fmt}\n", best);
            return 0;
        }""", inputs=read_or_set(typ, names, f"Enter {cnt} numbers: "), logic=logic, word=word, fmt=fmt)
    return cap, ["stdio.h"], code, f"The program {inputs_desc(code, names)}. " + (f"It assumes {a} is the {word}, compares it with the other two and keeps the bigger value in best, which it prints." if three else f"The conditional operator ({a} > {b}) ? {a} : {b} picks the bigger value, which is printed." if "?" in code else f"It starts with best = {b} and replaces it with {a} when {a} is bigger, then prints best."), ([f"{rs(code)} {names_list(names)}.", f"Assume {a} is the {word}.", "Compare it with the other two and keep the bigger value.", "Print the result."] if three else [f"{rs(code)} {a} and {b}.", f"Pick the bigger of {a} and {b}.", "Print it."])


def t_formula():
    kind = pick("circle", "triangle", "interest", "temperature", "distance", "average3")
    if kind == "circle":
        cap = pick("Calculate the area of a circle.", "Find the area and circumference of a circle from its radius.")
        code = fill(r"""
            #define PI 3.14159265

            int main(void) {
            ${inputs}
                /* area = PI * r * r, circumference = 2 * PI * r */
                printf("Area: %.2f\n", PI * radius * radius);
                printf("Circumference: %.2f\n", 2 * PI * radius);
                return 0;
            }""", inputs=read_or_set("double", ["radius"], "Enter the radius: "))
    elif kind == "triangle":
        cap = pick("Calculate the area of a triangle.", "Find the area of a triangle from its base and height.")
        code = fill(r"""
            int main(void) {
            ${inputs}
                /* area = base * height / 2 */
                printf("Area: %.2f\n", base * height / 2.0);
                return 0;
            }""", inputs=read_or_set("double", ["base", "height"], "Enter base and height: "))
    elif kind == "interest":
        cap = pick("Calculate simple interest.", "Compute the simple interest on a loan.")
        code = fill(r"""
            int main(void) {
            ${inputs}
                /* simple interest = principal * rate * years / 100 */
                double interest = principal * rate * years / 100.0;
                printf("Interest: %.2f\n", interest);
                printf("Total: %.2f\n", principal + interest);
                return 0;
            }""", inputs=read_or_set("double", ["principal", "rate", "years"], "Enter principal, rate and years: "))
    elif kind == "temperature":
        to_f = R.random() < 0.5
        cap = (pick("Convert a temperature from Celsius to Fahrenheit.", "Change degrees Celsius into Fahrenheit.") if to_f
               else pick("Convert a temperature from Fahrenheit to Celsius.", "Change degrees Fahrenheit into Celsius."))
        src, dst = ("celsius", "fahrenheit") if to_f else ("fahrenheit", "celsius")
        formula = "celsius * 9.0 / 5.0 + 32.0" if to_f else "(fahrenheit - 32.0) * 5.0 / 9.0"
        code = fill(r"""
            int main(void) {
            ${inputs}
                double ${dst} = ${formula};
                printf("%.1f ${src} = %.1f ${dst}\n", ${src}, ${dst});
                return 0;
            }""", inputs=read_or_set("double", [src], "Enter the temperature: "), src=src, dst=dst, formula=formula)
    elif kind == "distance":
        cap = pick("Convert kilometres to miles.", "Change a distance in kilometres into miles.")
        code = fill(r"""
            int main(void) {
            ${inputs}
                /* 1 kilometre is about 0.621371 miles */
                double miles = km * 0.621371;
                printf("%.2f km = %.2f miles\n", km, miles);
                return 0;
            }""", inputs=read_or_set("double", ["km"], "Enter a distance in km: "))
    else:
        cnt = pick("three", "3")
        cap = pick(f"Find the average of {cnt} numbers.", f"Calculate the mean of {cnt} numbers.")
        code = fill(r"""
            int main(void) {
            ${inputs}
                /* divide by 3.0 (not 3) so the result keeps its decimals */
                double average = (a + b + c) / 3.0;
                printf("Average: %.2f\n", average);
                return 0;
            }""", inputs=read_or_set(pick("int", "double"), ["a", "b", "c"], f"Enter {cnt} numbers: "))
    return cap, ["stdio.h"], code, {"circle": lambda: f"The program {inputs_desc(code, ['radius'])}. It uses PI, defined with #define, to print the area (PI * r * r) and the circumference (2 * PI * r).", "triangle": lambda: f"The program {inputs_desc(code, ['base', 'height'])} and prints the area of the triangle, base * height / 2.", "interest": lambda: f"The program {inputs_desc(code, ['principal', 'rate', 'years'])}. Simple interest is principal * rate * years / 100; it prints the interest and the total.", "temperature": lambda: f"The program {inputs_desc(code, [src])} and converts it with {formula}, printing both temperatures with one decimal.", "distance": lambda: f"The program {inputs_desc(code, ['km'])}, multiplies by 0.621371 (miles per kilometre) and prints both distances.", "average3": lambda: f"The program {inputs_desc(code, ['a', 'b', 'c'])}. It divides the sum by 3.0 rather than 3, so the average keeps its decimals, and prints it."}[kind](), {"circle": lambda: [f"{rs(code)} the radius.", "Compute the area PI * r * r.", "Compute the circumference 2 * PI * r.", "Print both."], "triangle": lambda: [f"{rs(code)} the base and the height.", "Compute base * height / 2.", "Print the area."], "interest": lambda: [f"{rs(code)} the principal, the rate and the years.", "Compute principal * rate * years / 100.", "Print the interest and the total."], "temperature": lambda: [f"{rs(code)} the temperature in {src}.", f"Convert it with {formula}.", "Print both temperatures."], "distance": lambda: [f"{rs(code)} the distance in km.", "Multiply by 0.621371 to get miles.", "Print both distances."], "average3": lambda: [f"{rs(code)} a, b and c.", "Divide their sum by 3.0.", "Print the average."]}[kind]()


def t_count_loop():
    n = R.randint(5, 100); kind = pick("print", "sum", "sum_formula", "countdown")
    if kind == "print":
        cap = pick(f"Print the numbers from 1 to {n}.", "Print the numbers from 1 to n with a loop.")
        body = loop("i", "n", 'printf("%d\\n", i + 1);')
        code = fill(r"""
            int main(void) {
                int n = ${n};
            ${body}
                return 0;
            }""", n=n, body=body)
    elif kind == "countdown":
        cap = pick(f"Print a countdown from {n} to 1.", "Count down from n to 1.")
        code = fill(r"""
            int main(void) {
                /* Start high and subtract one each time round the loop. */
                for (int i = ${n}; i >= 1; i--) {
                    printf("%d ", i);
                }
                printf("\n");
                return 0;
            }""", n=n)
    else:
        cap = pick(f"Find the sum of the numbers from 1 to {n}.", "Add up all the numbers from 1 to n.",
                   "Calculate the sum of the first n natural numbers.")
        if kind == "sum":
            calc = block(r"""
                    int sum = 0;
                    for (int i = 1; i <= n; i++) {
                        sum += i;
                    }""")
        else:
            calc = "    /* Gauss's formula: 1 + 2 + ... + n = n * (n + 1) / 2 */\n    int sum = n * (n + 1) / 2;"
        code = fill(r"""
            int main(void) {
                int n = ${n};
            ${calc}
                printf("Sum of 1 to %d = %d\n", n, sum);
                return 0;
            }""", n=n, calc=calc)
    return cap, ["stdio.h"], code, {"print": lambda: f"The loop runs {n} times and prints i + 1, so the output is the numbers 1 to {n}, one per line.", "countdown": lambda: f"The for loop starts at {n} and subtracts one each round (i--) until it reaches 1.", "sum": lambda: f"The for loop adds every number from 1 to {n} to sum and prints the result.", "sum_formula": lambda: f"Instead of a loop it uses Gauss's formula n * (n + 1) / 2, which gives the sum of 1 to {n} in one step."}[kind](), {"print": lambda: [f"Set n = {n}.", "Loop i from 0 to n - 1 and print i + 1."], "countdown": lambda: [f"Start i at {n}.", "Print i and subtract one until i reaches 1."], "sum": lambda: [f"Set n = {n} and sum = 0.", "Add every number from 1 to n to sum.", "Print sum."], "sum_formula": lambda: [f"Set n = {n}.", "Compute n * (n + 1) / 2.", "Print the result."]}[kind]()


def t_hello():
    kind = pick("hello", "hello", "vars")
    if kind == "hello":
        msg = pick("Hello, World!", "Hello, C!", "Hello from C", "Welcome to C programming")
        cap = pick("Write a hello world program.", "Print Hello, World! to the screen.", "Print a greeting message.")
        code = fill(r"""
            int main(void) {
                /* printf prints text; \n moves to a new line */
                printf("${msg}\n");
                return 0;
            }""", msg=msg)
    else:
        name, age, height = R.choice(NAMES), R.randint(8, 80), f"{R.uniform(1.2, 2.0):.2f}"
        cap = pick("Store a name, age and height in variables and print them.", "Print variables of different types with printf.")
        code = fill(r"""
            int main(void) {
                char name[] = "${name}";
                int age = ${age};
                double height = ${height};
                /* %s = string, %d = int, %.2f = double with 2 decimals */
                printf("Name: %s\n", name);
                printf("Age: %d\n", age);
                printf("Height: %.2f m\n", height);
                return 0;
            }""", name=name, age=age, height=height)
    return cap, ["stdio.h"], code, (f"printf() prints the text {msg} and the \\n escape moves the cursor to a new line. Returning 0 from main() tells the system the program succeeded." if kind == "hello" else f"The program stores a name ({name}), an age ({age}) and a height ({height}) in variables of different types and prints them with matching placeholders: %s for the string, %d for the int and %.2f for the double."), (["Include stdio.h for printf.", f"Print {msg} followed by a newline.", "Return 0."] if kind == "hello" else ["Store a name, an age and a height in variables.", "Print each one with the matching placeholder: %s, %d and %.2f."])


# ----------------------------------------------------------------------------- functions with several parameters
def num(lo=0.5, hi=20.0):
    return f"{R.uniform(lo, hi):.1f}"


def t_multi_param():
    kind = pick("clamp", "volume", "in_range", "average3", "max4", "distance", "line")
    if kind == "clamp":
        lo, hi = sorted(R.sample(range(0, 100), 2)); tests = [R.randint(-20, 120) for _ in range(3)]
        cap = pick("Write a function that clamps a value between a minimum and a maximum.",
                   "Limit a number to a range with a three-parameter function.",
                   "Keep a value inside the limits low and high.")
        calls = "\n".join(f'    printf("clamp(%d) = %d\\n", {t}, clamp({t}, low, high));' for t in tests)
        code = fill(r"""
            /* Return value, but never less than low or more than high. */
            int clamp(int value, int low, int high) {
                if (value < low) {
                    return low;
                }
                if (value > high) {
                    return high;
                }
                return value;
            }

            int main(void) {
                int low = ${lo}, high = ${hi};
            ${calls}
                return 0;
            }""", lo=lo, hi=hi, calls=calls)
        expl = (f"clamp() takes three parameters: the value and the two limits. It returns low when the value is too "
                f"small, high when it is too big and the value itself otherwise. main() declares low = {lo} and "
                f"high = {hi} on one line and clamps {names_list(tests)}.")
        return cap, ["stdio.h"], code, expl, ["Write clamp(value, low, high).", "Return low if the value is too small and high if it is too big.", "Otherwise return the value.", f"Set low = {lo} and high = {hi} and print clamp() for {names_list(tests)}."]
    if kind == "volume":
        l, w, h = num(), num(), num()
        cap = pick("Write a function with three parameters that returns the volume of a box.",
                   "Compute the volume of a box from its length, width and height.")
        code = fill(r"""
            /* volume = length * width * height */
            double box_volume(double length, double width, double height) {
                return length * width * height;
            }

            int main(void) {
                double length = ${l}, width = ${w}, height = ${h};
                printf("Volume: %.2f\n", box_volume(length, width, height));
                return 0;
            }""", l=l, w=w, h=h)
        expl = (f"box_volume() has three double parameters and returns their product. main() declares length, width "
                f"and height on one line ({l}, {w} and {h}) and prints the volume with two decimals.")
        return cap, ["stdio.h"], code, expl, ["Write box_volume() with three double parameters.", "Return length * width * height.", "Declare the three sizes on one line and print the volume."]
    if kind == "in_range":
        lo, hi = sorted(R.sample(range(0, 100), 2)); x = R.randint(-10, 110)
        cap = pick("Check whether a number lies between two limits.",
                   "Write a function that tests if a value is inside a range.")
        code = fill(r"""
            /* true when low <= x <= high */
            bool in_range(int x, int low, int high) {
                return x >= low && x <= high;
            }

            int main(void) {
                int value = ${x}, low = ${lo}, high = ${hi};
                printf("%d is %s the range %d to %d\n", value,
                       in_range(value, low, high) ? "inside" : "outside", low, high);
                return 0;
            }""", x=x, lo=lo, hi=hi)
        expl = (f"in_range() takes the value and both limits and returns true only when the value is at least low and "
                f"at most high. main() declares value, low and high on one line and prints whether {x} is inside "
                f"{lo} to {hi}.")
        return cap, ["stdio.h", "stdbool.h"], code, expl, ["Write in_range(x, low, high).", "Return true when x >= low and x <= high.", f"Print whether {x} is inside {lo} to {hi}."]
    if kind == "average3":
        a, b, c = num(1, 100), num(1, 100), num(1, 100)
        cap = pick("Write a function that returns the average of three numbers.",
                   "Pass three numbers to a function and return their mean.")
        code = fill(r"""
            double average_of_three(double a, double b, double c) {
                return (a + b + c) / 3.0;
            }

            int main(void) {
                double a = ${a}, b = ${b}, c = ${c};
                printf("Average: %.2f\n", average_of_three(a, b, c));
                return 0;
            }""", a=a, b=b, c=c)
        expl = (f"average_of_three() receives three doubles, adds them and divides by 3.0. main() declares a, b and c "
                f"on one line ({a}, {b} and {c}) and prints the result.")
        return cap, ["stdio.h"], code, expl, ["Write average_of_three(a, b, c).", "Return (a + b + c) / 3.0.", "Declare a, b and c on one line and print the average."]
    if kind == "max4":
        vals = values("int", 4)
        cap = pick("Find the largest of four numbers with a function.",
                   "Write a function with four parameters that returns the maximum.")
        code = fill(r"""
            /* Return the larger of two values. */
            int max2(int a, int b) {
                return a > b ? a : b;
            }

            /* Reuse max2 to compare four values. */
            int max_of_four(int a, int b, int c, int d) {
                return max2(max2(a, b), max2(c, d));
            }

            int main(void) {
                int a = ${v0}, b = ${v1}, c = ${v2}, d = ${v3};
                printf("Largest: %d\n", max_of_four(a, b, c, d));
                return 0;
            }""", v0=vals[0], v1=vals[1], v2=vals[2], v3=vals[3])
        expl = (f"max_of_four() takes four parameters and reuses the helper max2(), which returns the larger of two "
                f"values: it compares a with b, c with d, and then the two winners. main() prints the largest of "
                f"{names_list(vals)}.")
        return cap, ["stdio.h"], code, expl, ["Write max2() that returns the larger of two values.", "Write max_of_four() as max2(max2(a, b), max2(c, d)).", "Print the largest of the four values."]
    if kind == "distance":
        x1, y1, x2, y2 = (R.randint(-10, 10) for _ in range(4))
        cap = pick("Write a function that returns the distance between two points given x1, y1, x2 and y2.",
                   "Compute the distance between two points with a four-parameter function.")
        code = fill(r"""
            /* Pythagoras: the distance is sqrt(dx * dx + dy * dy). */
            double distance(double x1, double y1, double x2, double y2) {
                double dx = x2 - x1, dy = y2 - y1;
                return sqrt(dx * dx + dy * dy);
            }

            int main(void) {
                printf("Distance: %.3f\n", distance(${x1}, ${y1}, ${x2}, ${y2}));
                return 0;
            }""", x1=x1, y1=y1, x2=x2, y2=y2)
        expl = (f"distance() takes the coordinates of both points as four parameters. It declares dx and dy on one "
                f"line and uses Pythagoras with sqrt() from math.h. main() prints the distance between ({x1}, {y1}) "
                f"and ({x2}, {y2}).")
        return cap, ["stdio.h", "math.h"], code, expl, ["Write distance(x1, y1, x2, y2).", "Compute dx and dy, then return sqrt(dx * dx + dy * dy).", f"Print the distance between ({x1}, {y1}) and ({x2}, {y2})."]
    m, c, k = num(-5, 5), num(-10, 10), R.randint(3, 8)
    cap = pick("Evaluate the straight line y = m * x + c with a function.",
               "Write a function with three parameters that computes y = m * x + c.")
    code = fill(r"""
        /* A straight line: slope m, starting height c. */
        double line_y(double m, double x, double c) {
            return m * x + c;
        }

        int main(void) {
            double m = ${m}, c = ${c};
            for (int x = 0; x <= ${k}; x++) {
                printf("x = %d, y = %.1f\n", x, line_y(m, x, c));
            }
            return 0;
        }""", m=m, c=c, k=k)
    expl = (f"line_y() takes the slope m, the position x and the offset c and returns m * x + c. main() declares "
            f"m = {m} and c = {c} on one line and prints y for every x from 0 to {k}.")
    return cap, ["stdio.h"], code, expl, ["Write line_y(m, x, c) that returns m * x + c.", "Declare m and c on one line.", f"Print y for every x from 0 to {k}."]


# ----------------------------------------------------------------------------- returning results through pointers
def t_out_params():
    kind = pick("min_max", "divide", "sum_avg", "split_time", "circle")
    two_values = "Return two values from a function using pointer parameters."
    if kind == "min_max":
        a, n = arr_name(), len_name(); vals = values("int", R.randint(4, 9))
        lo, hi = pick(("smallest", "largest"), ("min", "max"), ("low", "high"), ("lowest", "highest"))
        cap = pick("Find the minimum and maximum of an array with one function.",
                   "Return both the smallest and the largest value of an array through pointers.", two_values)
        code = fill(r"""
            /* One pass finds both results; they are stored through the pointers. */
            void min_max(const int ${a}[], int ${n}, int *min, int *max) {
                *min = ${a}[0];
                *max = ${a}[0];
                for (int i = 1; i < ${n}; i++) {
                    if (${a}[i] < *min) {
                        *min = ${a}[i];
                    }
                    if (${a}[i] > *max) {
                        *max = ${a}[i];
                    }
                }
            }

            int main(void) {
                int ${a}[] = ${init};
                ${decl}
                int ${lo}, ${hi};
                min_max(${a}, ${n}, &${lo}, &${hi});
                printf("Min: %d, Max: %d\n", ${lo}, ${hi});
                return 0;
            }""", a=a, n=n, lo=lo, hi=hi, init=braces(vals), decl=length_decl(a, n, len(vals)))
        expl = (f"A C function can return only one value, so min_max() returns void and writes its two results "
                f"through the pointer parameters min and max. main() declares {lo} and {hi} on one line and passes "
                f"their addresses with &, then prints both results for the {len(vals)} values.")
        return cap, ["stdio.h"], code, expl, ["Write min_max() with the array, its length and the pointers min and max.", "Start both at the first element.", "Update *min and *max while looping over the rest.", f"Declare {lo} and {hi}, pass their addresses and print them."]
    if kind == "divide":
        x = R.randint(10, 500); y = 0 if R.random() < 0.15 else R.randint(2, 30)
        cap = pick("Divide two integers and get both the quotient and the remainder.",
                   "Write a function that returns the quotient and remainder through pointers.", two_values)
        code = fill(r"""
            /* Returns false for division by zero; otherwise stores both results. */
            bool divide(int a, int b, int *quotient, int *remainder) {
                if (b == 0) {
                    return false;
                }
                *quotient = a / b;
                *remainder = a % b;
                return true;
            }

            int main(void) {
                int a = ${x}, b = ${y};
                int q, r;
                if (divide(a, b, &q, &r)) {
                    printf("%d / %d = %d remainder %d\n", a, b, q, r);
                } else {
                    printf("Cannot divide by zero\n");
                }
                return 0;
            }""", x=x, y=y)
        expl = (f"divide() has four parameters: two inputs and two pointers for the results. Its bool return value "
                f"reports success, while the quotient and remainder are written through the pointers. main() divides "
                f"{x} by {y}" + (", which fails because the divisor is zero." if y == 0 else
                                 " and prints both results."))
        return cap, ["stdio.h", "stdbool.h"], code, expl, ["Write divide(a, b, &quotient, &remainder) that returns a bool.", "Return false if b is 0.", "Store a / b and a % b through the pointers and return true.", f"Divide {x} by {y} and print the results or the error."]
    if kind == "sum_avg":
        a = arr_name(); vals = values("double", R.randint(3, 8))
        cap = pick("Compute the sum and the average of an array in one function.",
                   "Return a sum and an average together using pointer parameters.", two_values)
        code = fill(r"""
            void sum_and_average(const double v[], int n, double *sum, double *average) {
                *sum = 0.0;
                for (int i = 0; i < n; i++) {
                    *sum += v[i];
                }
                *average = *sum / n;
            }

            int main(void) {
                double ${a}[] = ${init};
                int n = sizeof(${a}) / sizeof(${a}[0]);
                double total, mean;
                sum_and_average(${a}, n, &total, &mean);
                printf("Sum: %.2f, Average: %.2f\n", total, mean);
                return 0;
            }""", a=a, init=braces(vals))
        expl = (f"sum_and_average() takes the array, its length and two pointers. It adds up the {len(vals)} values "
                f"through *sum and then stores *sum / n in *average. main() declares total and mean on one line and "
                f"passes their addresses.")
        return cap, ["stdio.h"], code, expl, ["Write sum_and_average() with the pointers sum and average.", "Add the values into *sum.", "Store *sum / n in *average.", "Declare total and mean, pass their addresses and print them."]
    if kind == "split_time":
        t = R.randint(100, 90000)
        cap = pick("Convert seconds into hours, minutes and seconds.",
                   "Split a number of seconds into hours, minutes and seconds with pointer parameters.")
        code = fill(r"""
            void split_seconds(int total, int *hours, int *minutes, int *seconds) {
                *hours = total / 3600;
                *minutes = (total % 3600) / 60;
                *seconds = total % 60;
            }

            int main(void) {
                int total = ${t};
                int h, m, s;
                split_seconds(total, &h, &m, &s);
                printf("%d seconds = %d h %d min %d s\n", total, h, m, s);
                return 0;
            }""", t=t)
        expl = (f"split_seconds() fills three results through pointers: hours is total / 3600, minutes is what is "
                f"left divided by 60, and seconds is total % 60. main() declares h, m and s on one line and converts "
                f"{t} seconds.")
        return cap, ["stdio.h"], code, expl, ["Write split_seconds() with the pointers hours, minutes and seconds.", "Store total / 3600, (total % 3600) / 60 and total % 60 through them.", f"Convert {t} seconds and print the parts."]
    r = num(0.5, 30)
    cap = pick("Compute the area and circumference of a circle with one function.",
               "Return a circle's area and circumference through pointers.", two_values)
    code = fill(r"""
        #define PI 3.14159265

        void circle_measures(double radius, double *area, double *circumference) {
            *area = PI * radius * radius;
            *circumference = 2 * PI * radius;
        }

        int main(void) {
            double radius = ${r};
            double area, circumference;
            circle_measures(radius, &area, &circumference);
            printf("Area: %.2f, Circumference: %.2f\n", area, circumference);
            return 0;
        }""", r=r)
    expl = (f"circle_measures() computes two results from one radius and stores them through the pointers area and "
            f"circumference. main() declares both variables on one line, passes their addresses and prints the "
            f"results for a radius of {r}.")
    return cap, ["stdio.h"], code, expl, ["Write circle_measures() with the pointers area and circumference.", "Store PI * r * r and 2 * PI * r through them.", f"Print both for a radius of {r}."]


# ----------------------------------------------------------------------------- functions that return a struct
def t_struct_return():
    kind = pick("midpoint", "stats", "duration", "fraction")
    if kind == "midpoint":
        x1, y1, x2, y2 = (R.randint(-20, 20) for _ in range(4))
        cap = pick("Write a function that returns the midpoint of two points as a struct.",
                   "Return a Point struct from a function.")
        code = fill(r"""
            typedef struct {
                double x;
                double y;
            } Point;

            /* A function can return a whole struct. */
            Point midpoint(Point a, Point b) {
                Point m = {(a.x + b.x) / 2, (a.y + b.y) / 2};
                return m;
            }

            int main(void) {
                Point p = {${x1}, ${y1}}, q = {${x2}, ${y2}};
                Point mid = midpoint(p, q);
                printf("Midpoint: (%.1f, %.1f)\n", mid.x, mid.y);
                return 0;
            }""", x1=x1, y1=y1, x2=x2, y2=y2)
        expl = (f"midpoint() takes two Point structs and returns a new Point whose x and y are the averages of theirs. "
                f"main() declares p and q on one line, ({x1}, {y1}) and ({x2}, {y2}), and prints the midpoint "
                f"using mid.x and mid.y.")
        return cap, ["stdio.h"], code, expl, ["Define a Point struct with x and y.", "Write midpoint() that returns a Point with the averages of x and y.", "Print mid.x and mid.y."]
    if kind == "stats":
        a = arr_name(); vals = values("int", R.randint(4, 9))
        cap = pick("Return the minimum, maximum and average of an array in a struct.",
                   "Use a struct to return several results from one function.")
        code = fill(r"""
            typedef struct {
                int min;
                int max;
                double average;
            } Stats;

            /* Pack several results into one struct and return it. */
            Stats array_stats(const int v[], int n) {
                Stats s = {v[0], v[0], 0.0};
                double total = 0;
                for (int i = 0; i < n; i++) {
                    if (v[i] < s.min) {
                        s.min = v[i];
                    }
                    if (v[i] > s.max) {
                        s.max = v[i];
                    }
                    total += v[i];
                }
                s.average = total / n;
                return s;
            }

            int main(void) {
                int ${a}[] = ${init};
                int n = sizeof(${a}) / sizeof(${a}[0]);
                Stats st = array_stats(${a}, n);
                printf("Min %d, Max %d, Average %.2f\n", st.min, st.max, st.average);
                return 0;
            }""", a=a, init=braces(vals))
        expl = (f"Stats groups three results. array_stats() fills one Stats while it loops over the {len(vals)} "
                f"values and returns the whole struct, which is a clean way to return several results at once. main() "
                f"reads them as st.min, st.max and st.average.")
        return cap, ["stdio.h"], code, expl, ["Define a Stats struct with min, max and average.", "Write array_stats() that fills one Stats in a loop.", "Return the struct.", "Print st.min, st.max and st.average."]
    if kind == "duration":
        t = R.randint(100, 90000)
        cap = pick("Convert seconds into a struct with hours, minutes and seconds.",
                   "Return a Duration struct built from a number of seconds.")
        code = fill(r"""
            typedef struct {
                int hours;
                int minutes;
                int seconds;
            } Duration;

            Duration from_seconds(int total) {
                Duration d;
                d.hours = total / 3600;
                d.minutes = (total % 3600) / 60;
                d.seconds = total % 60;
                return d;
            }

            int main(void) {
                Duration d = from_seconds(${t});
                printf("%d h %d min %d s\n", d.hours, d.minutes, d.seconds);
                return 0;
            }""", t=t)
        expl = (f"from_seconds() fills the three members of a Duration struct using / and %, then returns the struct. "
                f"main() converts {t} seconds and prints the members.")
        return cap, ["stdio.h"], code, expl, ["Define a Duration struct with hours, minutes and seconds.", "Write from_seconds() that fills it using / and %.", f"Convert {t} seconds and print the members."]
    n1, d1, n2, d2 = R.randint(1, 9), R.randint(2, 9), R.randint(1, 9), R.randint(2, 9)
    cap = pick("Multiply two fractions using a struct.", "Write a function that returns a Fraction struct.")
    code = fill(r"""
        typedef struct {
            int num;
            int den;
        } Fraction;

        /* Multiply the numerators and the denominators. */
        Fraction multiply(Fraction a, Fraction b) {
            Fraction r = {a.num * b.num, a.den * b.den};
            return r;
        }

        int main(void) {
            Fraction x = {${n1}, ${d1}}, y = {${n2}, ${d2}};
            Fraction p = multiply(x, y);
            printf("%d/%d * %d/%d = %d/%d\n", x.num, x.den, y.num, y.den, p.num, p.den);
            return 0;
        }""", n1=n1, d1=d1, n2=n2, d2=d2)
    expl = (f"Fraction stores a numerator and a denominator. multiply() takes two Fractions and returns a new one "
            f"with num = a.num * b.num and den = a.den * b.den. main() multiplies {n1}/{d1} by {n2}/{d2} "
            f"(without reducing the result).")
    return cap, ["stdio.h"], code, expl, ["Define a Fraction struct with num and den.", "Write multiply() that returns num = a.num * b.num and den = a.den * b.den.", f"Print {n1}/{d1} times {n2}/{d2}."]


# ----------------------------------------------------------------------------- declaration styles
def t_declarations():
    kind = pick("same_line", "pointers", "declare_then_assign")
    if kind == "same_line":
        a, b, c = values("int", 3); x, y = values("double", 2); f, l = sorted(R.sample("ABCDEFGHIKLMNOPRSTUVWXYZ", 2))
        cap = pick("Declare several variables on one line and print them.",
                   "Show how to declare variables of different types on one line each.")
        code = fill(r"""
            int main(void) {
                /* Variables of the same type can share one declaration, separated by commas. */
                int a = ${a}, b = ${b}, c = ${c};
                double x = ${x}, y = ${y};
                char first = '${f}', last = '${l}';
                printf("a = %d, b = %d, c = %d\n", a, b, c);
                printf("x = %.2f, y = %.2f\n", x, y);
                printf("first = %c, last = %c\n", first, last);
                printf("a + b + c = %d\n", a + b + c);
                return 0;
            }""", a=a, b=b, c=c, x=x, y=y, f=f, l=l)
        expl = ("Each line declares several variables of one type, separated by commas, and gives each its own "
                "starting value: three ints, two doubles and two chars. printf() prints them with %d, %.2f and %c, "
                "and the last line prints the sum of a, b and c.")
        return cap, ["stdio.h"], code, expl, ["Declare three ints on one line.", "Declare two doubles and two chars the same way.", "Print each group and the sum of the ints."]
    if kind == "pointers":
        x, y, k = R.randint(1, 50), R.randint(1, 50), R.randint(2, 20)
        cap = pick("Declare two pointers in one statement and use them.",
                   "Show the right way to declare several pointers on one line.")
        code = fill(r"""
            int main(void) {
                int x = ${x}, y = ${y};
                /* Each pointer needs its own '*': in "int *p, q;" only p is a pointer. */
                int *px = &x, *py = &y;
                *px += ${k};
                printf("x = %d, y = %d\n", x, y);
                printf("*px = %d, *py = %d\n", *px, *py);
                return 0;
            }""", x=x, y=y, k=k)
        expl = (f"int *px = &x, *py = &y; declares two pointers in one statement; each name needs its own *. "
                f"*px += {k} changes x through the pointer, so x becomes {x + k} while y stays {y}.")
        return cap, ["stdio.h"], code, expl, ["Declare x and y on one line.", "Declare the pointers px and py on one line, each with its own *.", f"Add {k} to x through px and print the values."]
    n = R.randint(3, 15)
    cap = pick("Declare variables first and give them values later.",
               "Declare several variables on one line without initial values.")
    code = fill(r"""
        int main(void) {
            int count, total, i;   /* declared now, given values below */
            count = ${n};
            total = 0;
            for (i = 1; i <= count; i++) {
                total += i * i;
            }
            printf("Sum of the first %d squares: %d\n", count, total);
            return 0;
        }""", n=n)
    expl = (f"count, total and i are declared together on one line without values, then assigned before they are "
            f"used, because an uninitialised local variable holds garbage. The loop adds the squares of 1 to {n} "
            f"to total.")
    return cap, ["stdio.h"], code, expl, ["Declare count, total and i on one line without values.", f"Set count = {n} and total = 0.", "Add the squares of 1 to count to total and print it."]


TASKS = [t_sum, t_average, t_extreme, t_count_parity, t_linear_search, t_binary_search, t_sort, t_sort,
         t_reverse_array, t_factorial, t_fibonacci, t_gcd_lcm, t_prime, t_power, t_digits, t_leap_year, t_table,
         t_binary, t_string, t_string, t_text_count, t_swap, t_struct, t_linked_list, t_stack_queue, t_matrix,
         t_dynamic_array, t_file_io,
         t_two_numbers, t_two_numbers, t_even_odd, t_biggest, t_formula, t_count_loop, t_hello,
         t_multi_param, t_multi_param, t_out_params, t_out_params, t_struct_return, t_declarations]
HEADER_ORDER = ["stdio.h", "stdlib.h", "string.h", "ctype.h", "math.h", "stdbool.h", "limits.h"]


def rephrase(cap):
    """Ask for the same program in different ways, like people do."""
    if R.random() < 0.5:
        return cap
    body = cap[0].lower() + cap[1:].rstrip(".")
    if R.random() < 0.2:
        return f"How do I {body} in C?"
    return pick("Write a program to ", "Write a C program to ", "C program to ", "Program to ") + body + "."


def comment_block(label, text):
    """'/* Label: text */', wrapped at about 90 characters."""
    lines = textwrap.wrap(f"{label}: {text}", 88)
    return "/* " + "\n   ".join(lines) + " */"


def plan_block(steps):
    """'/* Plan:' + numbered steps (wrapped) + '*/': the model learns to write these steps before the code."""
    lines = ["   " + "\n      ".join(textwrap.wrap(f"{i}. {step}", 84)) for i, step in enumerate(steps, 1)]
    return "/* Plan:\n" + "\n".join(lines) + " */"


def make_program(task=None):
    """One document from a version 1 family (a random one unless task is given): caption, plan, code, explanation."""
    cap, headers, code, expl, plan = (task or R.choice(TASKS))()
    cap = rephrase(cap)
    includes = "\n".join(f"#include <{h}>" for h in sorted(set(headers), key=HEADER_ORDER.index))
    return (f"/* Caption: {cap} */\n{includes}\n\n{plan_block(plan)}\n{code}\n"
            f"{comment_block('Explanation', expl)}\n{END}\n")


# ----------------------------------------------------------------------------- questions and answers about C
QA = [
    (["What does printf do?", "How do I print text in C?", "What is printf used for?"],
     "printf() writes formatted text to the screen. Placeholders such as %d, %f and %s in the format string are "
     "replaced by the values that follow it."),
    (["What does scanf do?", "How do I read a number from the keyboard?", "How can I get user input?"],
     "scanf() reads formatted input from the keyboard into variables, so you pass their addresses, for example "
     "scanf(\"%d\", &n). It returns how many values it read, which you should check."),
    (["What does %d mean in printf?", "Which printf placeholder should I use for each type?"],
     "%d is the placeholder for an int. Use %ld for long, %lld for long long, %f for double, %c for char, "
     "%s for a string and %u for unsigned int."),
    (["What is the main function?", "Where does a C program start?"],
     "main() is where every C program starts running. Returning 0 from main tells the operating system that the "
     "program finished successfully."),
    (["What does #include do?", "Why do I need #include <stdio.h>?"],
     "#include copies a header file into your program before it is compiled, so you can use the functions it "
     "declares, such as printf from stdio.h."),
    (["What is a variable?", "How do I create a variable?"],
     "A variable is a named piece of memory that holds a value of a fixed type, such as int or double. You must "
     "declare it before you use it, for example int count = 0;."),
    (["Can I declare several variables on one line?", "How do I declare multiple variables at once?"],
     "Yes. Separate them with commas, for example int a = 1, b = 2, c;. They all get the same type, and each one "
     "can have its own starting value."),
    (["Why is only the first variable a pointer in int *p, q;?", "How do I declare two pointers on one line?"],
     "The * belongs to each variable, not to the type. In int *p, q; only p is a pointer and q is a plain int. "
     "Write int *p, *q; to get two pointers."),
    (["What is the difference between int and double?", "When should I use double instead of int?"],
     "int stores whole numbers. double stores numbers with a fractional part, such as 3.75, with about 15 "
     "significant digits."),
    (["What is a char?", "How do I store a single character?"],
     "A char holds one character, such as 'A', stored as a small integer code. Character constants use single "
     "quotes, while strings use double quotes."),
    (["What is a string in C?", "How are strings stored in C?"],
     "A string is an array of char that ends with the null character '\\0'. Functions such as strlen and printf "
     "use that final '\\0' to know where the string stops."),
    (["What is an array?", "How do arrays work in C?"],
     "An array stores several values of the same type next to each other in memory. Elements are numbered from "
     "0, so an array of 5 ints uses the indexes 0 to 4."),
    (["Why do arrays start at index 0?", "Why is the first element arr[0]?"],
     "The index is the distance from the start of the array. The first element is 0 steps from the start, so its "
     "index is 0."),
    (["How do I find the length of an array?", "How many elements does my array have?"],
     "Divide the size of the whole array by the size of one element: sizeof(arr) / sizeof(arr[0]). This only "
     "works where the array is declared, not on a pointer passed to a function."),
    (["What is a function?", "Why should I use functions?"],
     "A function is a named block of code that can take parameters and return a value. Splitting a program into "
     "small functions makes it easier to read, test and reuse."),
    (["How do I pass several parameters to a function?", "Can a function have more than one parameter?"],
     "Yes. List each parameter with its type, separated by commas, for example "
     "double box_volume(double length, double width, double height). The caller passes the values in the same order."),
    (["What does return do?", "How does a function give back a result?"],
     "return ends the function and hands a value back to the caller. A void function returns nothing and can use "
     "return; on its own to stop early."),
    (["What does void mean?", "What is a void function?"],
     "void means nothing. A void function returns no value, and int main(void) means that main takes no parameters."),
    (["How can a function return two values?", "How do I return several results from a function?"],
     "A C function returns only one value. To get more results, pass pointers and write the results through them, "
     "for example min_max(arr, n, &min, &max), or return a struct that holds all of them."),
    (["Why does changing a parameter not change my variable?", "What does pass by value mean?"],
     "C passes arguments by value, so the function gets a copy. To let a function change the caller's variable, "
     "pass its address with & and use a pointer parameter."),
    (["What is a pointer?", "How do pointers work?"],
     "A pointer is a variable that holds a memory address. &x gives the address of x, and *p reads or writes the "
     "value stored at the address in p."),
    (["What does the & operator do?", "Why do I write & in scanf?"],
     "Before a variable, & gives its memory address. That is how scanf, or any function that must change a "
     "variable, knows where to store the result."),
    (["What does * mean in front of a pointer?", "What is dereferencing?"],
     "In an expression, *p dereferences the pointer: it means the value stored at the address in p. In a "
     "declaration, int *p; says that p is a pointer to an int."),
    (["What is NULL?", "Why should I check for NULL?"],
     "NULL is a pointer value that points to nothing. Functions such as malloc and fopen return NULL when they "
     "fail, so check for it before you use the pointer."),
    (["What does malloc do?", "How do I allocate memory at run time?"],
     "malloc() asks the heap for a block of the given number of bytes and returns a pointer to it, or NULL if "
     "there is not enough memory. The new memory is not initialised."),
    (["What does free do?", "When should I call free?"],
     "free() gives memory from malloc back to the system. Call it once for each block when you are done, and do "
     "not use the pointer afterwards."),
    (["What is a memory leak?", "What happens if I forget to call free?"],
     "A memory leak happens when a program allocates memory with malloc but never frees it. The memory stays in "
     "use until the program ends."),
    (["What is the difference between the stack and the heap?", "Where are local variables stored?"],
     "Local variables live on the stack and disappear when their function returns. Memory from malloc lives on "
     "the heap and stays until you free it."),
    (["What is a struct?", "How do I group related data together?"],
     "A struct groups related variables, possibly of different types, under one name, for example a Point with x "
     "and y. You reach a member with a dot, as in p.x."),
    (["What does typedef do?", "Why do people write typedef struct?"],
     "typedef gives a type a new name. typedef struct { double x; double y; } Point; lets you write Point instead "
     "of the whole struct definition."),
    (["What is the difference between . and ->?", "When do I use the arrow operator?"],
     "Use a dot with a struct variable (p.x) and an arrow with a pointer to a struct (ptr->x). ptr->x is short for "
     "(*ptr).x."),
    (["Can a function return a struct?", "How do I return a struct from a function?"],
     "Yes. A function can return a struct by value, for example Point midpoint(Point a, Point b). It is a clean "
     "way to return several related results at once."),
    (["How does a for loop work?", "What are the three parts of a for loop?"],
     "for (start; condition; step) runs start once, then repeats the body while the condition is true, running "
     "step after each round. for (int i = 0; i < n; i++) visits 0 to n - 1."),
    (["What is a while loop?", "When should I use a while loop?"],
     "A while loop repeats its body as long as its condition is true. The condition is checked before each "
     "round, so the body may not run at all."),
    (["What is the difference between while and do-while?", "What is a do-while loop?"],
     "A while loop checks its condition before each round. A do-while loop checks it afterwards, so its body "
     "always runs at least once."),
    (["What do break and continue do?", "How do I leave a loop early?"],
     "break leaves the loop immediately. continue skips the rest of the current round and goes on with the next one."),
    (["How does if-else work?", "How do I make a decision in C?"],
     "if runs a block when its condition is true, and the optional else block runs when it is false. Chain more "
     "conditions with else if."),
    (["When should I use a switch statement?", "How does switch work?"],
     "switch chooses between fixed values of one integer or char, such as menu options. End each case with "
     "break, or execution falls through into the next case."),
    (["What is the difference between = and ==?", "Why does my if statement always run?"],
     "= assigns a value, while == compares two values and gives 1 when they are equal. Writing = inside an if "
     "by mistake is a classic bug."),
    (["What does the % operator do?", "How do I get the remainder of a division?"],
     "% gives the remainder of an integer division: 17 % 5 is 2. It is often used to test for even numbers "
     "(n % 2 == 0) or to wrap around in a ring buffer."),
    (["Why does 7 / 2 give 3 in C?", "What is integer division?"],
     "When both numbers are integers, / drops the fractional part. Write 7 / 2.0, or cast one side to double, to "
     "get 3.5."),
    (["What is type casting?", "How do I convert an int to a double?"],
     "A cast converts a value to another type by writing the type in brackets, for example (double)total / count. "
     "It is often used to avoid integer division."),
    (["What is the ?: operator?", "What is the ternary operator?"],
     "condition ? a : b is a short if-else that produces a value: a when the condition is true and b otherwise, "
     "for example int max = (x > y) ? x : y;."),
    (["What does i++ mean?", "How do I add one to a variable?"],
     "i++ adds one to i. In the same way i-- subtracts one, and i += 5 adds five."),
    (["What does const mean?", "Why write const in a parameter list?"],
     "const marks a variable or parameter as read-only, so the compiler stops code from changing it. A const int "
     "array parameter promises that the function will not modify the array."),
    (["What does #define do?", "How do I make a constant?"],
     "#define creates a constant or macro that the preprocessor replaces before compiling, for example "
     "#define PI 3.14159265. By convention these names are written in capitals."),
    (["What is recursion?", "Can a function call itself?"],
     "Recursion is when a function calls itself on a smaller version of the problem. It needs a base case that "
     "stops the calls, like factorial(1) returning 1."),
    (["What is the difference between local and global variables?", "What is variable scope?"],
     "A local variable exists only inside the block or function where it is declared. A global variable is "
     "declared outside all functions and can be used anywhere in the file."),
    (["How do I use true and false in C?", "Does C have a bool type?"],
     "Include stdbool.h to get the bool type and the values true and false. Without it, C treats 0 as false and "
     "any other number as true."),
    (["What does strlen do?", "How do I get the length of a string?"],
     "strlen() from string.h returns the number of characters in a string, not counting the final '\\0'."),
    (["How do I copy a string?", "What does strcpy do?"],
     "strcpy(dest, src) from string.h copies src into dest, including the final '\\0'. The destination array must "
     "be big enough for the whole string."),
    (["How do I compare two strings?", "Why does == not work for strings?"],
     "Use strcmp(a, b) from string.h: it returns 0 when the strings are equal. == only compares the addresses of "
     "the two arrays, not their characters."),
    (["How do I open a file in C?", "What does fopen do?"],
     "fopen(name, mode) opens a file with mode \"r\" to read, \"w\" to write or \"a\" to append. It returns a FILE "
     "pointer, or NULL on failure, and fclose() closes the file."),
    (["How do I read a line of text?", "What does fgets do?"],
     "fgets(buffer, size, stream) reads one line, at most size - 1 characters, and ends it with '\\0', so it "
     "cannot overflow the buffer."),
    (["How do I compile a C program?", "How do I run my C program?"],
     "With gcc, run gcc program.c -o program to build it and ./program to run it. Add -Wall to get helpful warnings."),
    (["What does a compiler do?", "Why does C need a compiler?"],
     "A compiler translates C source code into machine code that the processor can run. It also reports syntax "
     "errors and type mistakes before the program runs."),
    (["What is a segmentation fault?", "Why does my program crash with a segfault?"],
     "A segmentation fault means the program touched memory it may not use, often through a NULL pointer, an "
     "uninitialised pointer or an array index out of range."),
    (["What happens if I go past the end of an array?", "Does C check array bounds?"],
     "C does not check array bounds. Writing past the end overwrites other memory, which can crash the program or "
     "cause hard-to-find bugs."),
    (["What value does an uninitialised variable have?", "Why do I get random numbers from my variable?"],
     "A local variable that is not initialised holds whatever was in that memory before, so its value is "
     "unpredictable. Always give variables a starting value."),
    (["What is a header file?", "What goes in a .h file?"],
     "A header file declares functions, types and constants so that other files can use them. You include it "
     "with #include."),
    (["How do I write comments in C?", "What kinds of comments does C have?"],
     "A block comment starts with slash-star and ends with star-slash and may span several lines; // starts a "
     "comment that runs to the end of the line. The compiler ignores both."),
    (["What is a 2D array?", "How do I make a table of numbers?"],
     "A 2D array is an array of arrays, like a table. int m[3][4] has 3 rows and 4 columns, and m[r][c] is the "
     "element in row r and column c."),
    (["What is a linked list?", "How is a linked list different from an array?"],
     "A linked list is a chain of nodes; each node holds a value and a pointer to the next node, and the last one "
     "points to NULL. Adding at the front is fast, but finding an element means walking the chain."),
    (["What is a stack data structure?", "What does last in, first out mean?"],
     "A stack is a last in, first out collection: push adds an item on top and pop removes the top item."),
    (["What is a queue?", "What does first in, first out mean?"],
     "A queue is a first in, first out collection: items are added at the back and removed from the front, like "
     "people waiting in line."),
    (["When can I use binary search?", "Why is binary search fast?"],
     "Only on sorted data. Binary search compares with the middle element and throws away half of the range each "
     "step, so it needs about log2(n) comparisons instead of n."),
    (["Which simple sorting algorithms exist?", "How does bubble sort compare to insertion sort?"],
     "Bubble sort swaps neighbours that are out of order, selection sort picks the smallest remaining element for "
     "each position, and insertion sort inserts each element into the sorted part. All three take about n * n steps."),
    (["Why does main return 0?", "What is an exit status?"],
     "The value returned from main is the program's exit status. 0 means success, and any other value tells the "
     "system that something went wrong."),
    (["What does unsigned mean?", "How do I store only positive numbers?"],
     "An unsigned integer cannot be negative, so it can hold larger positive values in the same space. Print an "
     "unsigned int with %u."),
    (["When should I use long long?", "How do I store very big integers?"],
     "Use long long when values can go beyond the range of int, roughly 2 billion, for example factorials or large "
     "powers. Print it with %lld."),
    (["What does putchar do?", "How do I print a single character?"],
     "putchar() prints one character, for example putchar('A') or putchar('\\n')."),
    (["What does toupper do?", "How do I turn a letter into a capital?"],
     "toupper() from ctype.h turns a lowercase letter into its capital and returns every other character unchanged."),
    (["How do I calculate a square root?", "How do I use sqrt in C?"],
     "Include math.h and call sqrt(x), which returns a double. With gcc you may need to add -lm when linking."),
]


def make_qa(per_topic):
    """Each topic per_topic times, with varied wording of the question and the same answer."""
    docs = []
    for questions, answer in QA:
        for _ in range(per_topic):
            q = R.choice(questions)
            if R.random() < 0.3:
                q = "In C, " + q[0].lower() + q[1:]
            docs.append(f"/* Question: {q} */\n{comment_block('Answer', answer)}\n{END}\n")
    return docs


def make_corpus(n_programs, seed=0, qa_per_topic=0):
    """n_programs distinct captioned C programs (duplicates are skipped), then the Q&A documents."""
    R.seed(seed)
    programs, seen, tries = [], set(), 0
    while len(programs) < n_programs and tries < n_programs * 20:
        tries += 1
        p = make_program()
        if p not in seen:
            seen.add(p)
            programs.append(p)
    return programs + make_qa(qa_per_topic)


# ----------------------------------------------------------------------------- version 2: execution-checked families
# Each version 2 family returns (caption, headers, code, explanation, plan, stdin, expected_stdout, signature).
# expected_stdout is computed here in Python with C's rules, so every program can be compiled, run and checked
# (make_c_dataset.py --verify). The signature names the combination (for example the operations and how many
# numbers each uses); a fixed set of signatures is held out of training to test unseen combinations.

OP_SYM = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/", "remainder": "%"}
OP_DONE = {"add": "adding", "subtract": "subtracting", "multiply": "multiplying", "divide": "dividing",
           "remainder": "the remainder"}
FIRST_CAPTION = {"add": ["add {nums}", "find the sum of {nums}"],
                 "subtract": ["start with {first} and subtract {rest}", "subtract {rest} from {first}"],
                 "multiply": ["multiply {nums}", "find the product of {nums}"]}
NEXT_CAPTION = {"add": ["add {nums}", "add {nums} to the result"],
                "subtract": ["subtract {nums}", "take away {nums}"],
                "multiply": ["multiply by {nums}", "multiply the result by {nums}"],
                "divide": ["divide by {nums}", "divide the result by {nums}"],
                "remainder": ["take the remainder after dividing by {nums}"]}


def c_div(a, b):
    """C integer division: truncates toward zero."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


def c_apply(op, acc, x, typ):
    if op == "add":
        return acc + x
    if op == "subtract":
        return acc - x
    if op == "multiply":
        return acc * x
    if op == "divide":
        return acc / x if typ == "double" else c_div(acc, x)
    return acc - x * c_div(acc, x)                        # remainder (ints only), as C's %


def c_fmt(typ, v):
    return f"{v:.2f}" if typ == "double" else str(v)


def num_literal(typ, v):
    return f"{v:.1f}" if typ == "double" else (f"{v}L" if typ == "long" else str(v))


def num_text(typ, v):
    return f"{v:.1f}" if typ == "double" else str(v)


def step_phrase(op, i, res, names):
    """Plan wording for one step."""
    ns = names_list(names)
    if i == 0:
        return {"add": f"store the sum of {ns} in {res}", "subtract": f"store {' - '.join(names)} in {res}",
                "multiply": f"store the product of {ns} in {res}"}[op]
    return {"add": f"add {ns} to {res}", "subtract": f"subtract {ns} from {res}",
            "multiply": f"multiply {res} by {ns}", "divide": f"divide {res} by {ns}",
            "remainder": f"replace {res} with its remainder after dividing by {ns}"}[op]


def chain_values(op, k, typ, first):
    """Operands that keep results small and divisions defined (never zero)."""
    if typ == "double":
        lo, hi = (1.0, 5.0) if op in ("multiply", "divide") else (1.0, 50.0)
        return [max(1.0, round(R.uniform(lo, hi), 1)) for _ in range(k)]
    lo, hi = {"multiply": (2, 6), "divide": (2, 7), "remainder": (3, 9)}.get(op, (1, 60 if first else 30))
    return [R.randint(lo, hi) for _ in range(k)]


def t_chain():
    """1-4 chained operations on 1-6 numbers each: 'Add 12 and 7, then subtract 3, 5 and 2, then multiply by 4.'"""
    typ, fmt = pick(("int", "%d"), ("int", "%d"), ("long", "%ld"), ("double", "%.2f"))
    later = ["add", "subtract", "multiply", "divide"] + (["remainder"] if typ != "double" else [])
    ops = [pick("add", "add", "add", "subtract", "multiply")]
    for _ in range(pick(0, 1, 1, 2, 2, 3)):
        ops.append(pick(*[o for o in later if o != ops[-1]]))
    counts = [pick(2, 2, 3, 4, 5, 6)] + [pick(1, 1, 2) if op in ("divide", "remainder") else pick(1, 1, 2, 3, 4)
                                         for op in ops[1:]]
    for _ in range(50):                                   # keep every intermediate result in range
        groups = [chain_values(op, k, typ, i == 0) for i, (op, k) in enumerate(zip(ops, counts))]
        acc, steps = None, []
        for op, vals in zip(ops, groups):
            for v in vals:
                acc = v if acc is None else c_apply(op, acc, v, typ)
            steps.append(acc)
        if all(abs(s) < (1e7 if typ == "double" else 2_000_000) for s in steps):
            break
    else:
        return None
    read = typ != "double" and R.random() < 0.25         # read the first numbers with scanf instead
    # caption
    parts = []
    for i, (op, vals) in enumerate(zip(ops, groups)):
        nums = [num_text(typ, v) for v in vals]
        if i == 0 and read:
            parts.append(f"read {len(vals)} numbers and {'add them' if op == 'add' else 'multiply them' if op == 'multiply' else 'subtract the others from the first'}")
        elif i == 0:
            parts.append(pick(*FIRST_CAPTION[op]).format(nums=names_list(nums), first=nums[0], rest=names_list(nums[1:])))
        else:
            parts.append("then " + pick(*NEXT_CAPTION[op]).format(nums=names_list(nums)))
    cap = ", ".join(parts)
    kind_txt = {"int": "", "long": ", using long integers", "double": ", using decimal numbers"}[typ]
    if not read and R.random() < 0.3:                     # the same request as one expression, worked left to right
        expr = f" {OP_SYM[ops[0]]} ".join(num_text(typ, v) for v in groups[0])
        for op, vals in zip(ops[1:], groups[1:]):
            expr = f"({expr}) " + " ".join(f"{OP_SYM[op]} {num_text(typ, v)}" for v in vals)
        cap = pick(f"compute {expr} step by step", f"calculate {expr} and print every step",
                   f"evaluate {expr}, printing the result after each operation")
    cap = cap[0].upper() + cap[1:] + kind_txt + "."
    # code, in one of three styles
    style = pick("steps", "steps", "helpers", "arrays")
    res = pick("result", "value", "total", "answer")
    letters = iter("abcdefghjkmnpqrstuvwxyz")
    lines, helpers, plan, stdin = [], [], [], ""
    for i, (op, vals) in enumerate(zip(ops, groups)):
        lits = [num_literal(typ, v) for v in vals]
        if style == "arrays" and not (i == 0 and read) and len(vals) > 1:
            arr, cnt = f"step{i + 1}_values", f"step{i + 1}_count"
            lines.append(f"    {typ} {arr}[] = {braces(lits)};\n    int {cnt} = sizeof({arr}) / sizeof({arr}[0]);")
            start = 1 if i == 0 else 0
            if i == 0:
                lines.append(f"    {typ} {res} = {arr}[0];")
            lines.append(f"    for (int i = {start}; i < {cnt}; i++) {{\n        {res} = {res} {OP_SYM[op]} {arr}[i];\n    }}")
            plan.append(f"Put {names_list([num_text(typ, v) for v in vals])} in the array {arr} and "
                        + (f"start {res} with the first one, then use a loop to {op} the rest." if i == 0 else
                           f"use a loop to apply {OP_SYM[op]} to {res} with each one."))
        else:
            names = [next(letters) for _ in vals]
            if i == 0 and read:
                fmts = " ".join(SCAN[typ] for _ in names)
                lines.append(f"    {typ} {', '.join(names)};\n    printf(\"Enter {len(names)} numbers: \");\n"
                             f"    if (scanf(\"{fmts}\", {', '.join('&' + n for n in names)}) != {len(names)}) {{\n"
                             f"        printf(\"Invalid input\\n\");\n        return 1;\n    }}")
                stdin = " ".join(str(v) for v in vals) + "\n"
            else:
                lines.append(f"    {typ} " + ", ".join(f"{n} = {l}" for n, l in zip(names, lits)) + ";")
            if style == "helpers":
                call = "remainder_of" if op == "remainder" else f"{op}_numbers"
                if call not in "".join(helpers):
                    helpers.append(f"{typ} remainder_of({typ} x, {typ} m) {{\n    return x % m;\n}}" if op == "remainder"
                                   else f"{typ} {op}_numbers({typ} x, {typ} y) {{\n    return x {OP_SYM[op]} y;\n}}")
                rest = names[1:] if i == 0 else names
                if i == 0:
                    lines.append(f"    {typ} {res} = {names[0]};")
                lines += [f"    {res} = {call}({res}, {n});" for n in rest]
                plan.append(f"{'Read' if i == 0 and read else 'Set'} {names_list(names)}, then "
                            + (f"start {res} with {names[0]} and " if i == 0 else "")
                            + f"apply {call}() to {res} with {names_list(rest) if rest else names[0]}.")
            else:
                expr = f" {OP_SYM[op]} ".join(names)
                lines.append(f"    {typ} {res} = {expr};" if i == 0 else f"    {res} = {res} {OP_SYM[op]} {expr};")
                plan.append(f"{'Read' if i == 0 and read else 'Set'} {names_list(names)} and {step_phrase(op, i, res, names)}.")
        lines.append(f"    printf(\"After {OP_DONE[op]}: {fmt}\\n\", {res});")
    lines.append(f"    printf(\"Final result: {fmt}\\n\", {res});")
    plan.append("Print the result after each step and the final result.")
    code = "".join(h + "\n\n" for h in helpers) + "int main(void) {\n" + "\n".join(lines) + "\n    return 0;\n}"
    expected = ((f"Enter {counts[0]} numbers: " if read else "")
                + "".join(f"After {OP_DONE[op]}: {c_fmt(typ, s)}\n" for op, s in zip(ops, steps))
                + f"Final result: {c_fmt(typ, steps[-1])}\n")
    how = {"steps": pick(f"each step updates {res} with that step's numbers",
                         f"every step changes {res} using only that step's numbers"),
           "helpers": pick(f"each step calls a small helper function that applies its operation to {res}",
                           f"a short helper function does each operation, so main() only passes {res} and the next number"),
           "arrays": pick(f"each step keeps its numbers in an array and a for loop applies the operation to {res}",
                          f"each step's numbers sit in their own array, and a for loop applies them to {res} one by one")}[style]
    notes = []
    if read:
        notes.append(f"The first {counts[0]} numbers are read with scanf, which is checked")
    if typ != "double" and ("divide" in ops or "remainder" in ops):
        notes.append("integer division drops the fraction and % keeps what is left over")
    expl = (f"The program applies the steps in the order they are asked for: {', then '.join(OP_DONE[o] for o in ops)}. "
            + pick(f"With {typ} values, {how}, and it prints {res} after every step and at the end.",
                   f"It uses {typ} values: {how}. {res} is printed after every step and once more at the end.")
            + (" " + "; ".join(notes).capitalize() + "." if notes else ""))
    return cap, ["stdio.h"], code, expl, plan, stdin, expected, ("chain", tuple(ops), tuple(counts))


# ----------------------------------------------------------------------------- functions with N parameters
PARAM_NAMES = ["a", "b", "c", "d", "e", "f"]


def t_params():
    """Functions with 2-6 parameters and 1-5 local variables, or several pointer outputs."""
    typ, fmt = pick(("int", "%d"), ("int", "%d"), ("long", "%ld"), ("double", "%.2f"))
    n = pick(2, 3, 3, 4, 4, 5, 5, 6)
    params = PARAM_NAMES[:n]
    vals = [R.randint(1, 20) if typ != "double" else round(R.uniform(1, 20), 1) for _ in params]
    if R.random() < 0.3 and n >= 3:                       # several results through pointer parameters
        outs = pick(["sum", "product"], ["sum", "largest"], ["smallest", "largest"], ["sum", "average"])[:2]
        fname = pick("summarize", "analyze", "stats_of", "describe")
        decl = ", ".join(f"{typ} {p}" for p in params) + ", " + ", ".join(
            f"{'double' if o == 'average' else typ} *{o}" for o in outs)
        body = []
        for o in outs:
            if o == "sum":
                body.append(f"    *sum = {' + '.join(params)};")
            elif o == "product":
                body.append(f"    *product = {' * '.join(params)};")
            elif o == "average":
                body.append(f"    *average = ({' + '.join(params)}) / {n}.0;")
            else:
                cmp = ">" if o == "largest" else "<"
                body.append(f"    *{o} = {params[0]};\n" + "\n".join(f"    if ({p} {cmp} *{o}) *{o} = {p};" for p in params[1:]))
        py = {"sum": sum(vals), "product": __import__("math").prod(vals), "average": sum(vals) / n,
              "largest": max(vals), "smallest": min(vals)}
        if typ != "double" and abs(py["product"]) > 2_000_000_000:
            return None
        code = (f"void {fname}({decl}) {{\n" + "\n".join(body) + "\n}\n\nint main(void) {\n"
                + "\n".join(f"    {'double' if o == 'average' else typ} {o};" for o in outs)
                + f"\n    {fname}({', '.join(num_literal(typ, v) for v in vals)}, {', '.join('&' + o for o in outs)});\n"
                + "\n".join(f"    printf(\"{o.capitalize()}: {'%.2f' if o == 'average' else fmt}\\n\", {o});" for o in outs)
                + "\n    return 0;\n}")
        expected = "".join(f"{o.capitalize()}: {py[o]:.2f}\n" if (o == "average" or typ == "double") else f"{o.capitalize()}: {py[o]}\n" for o in outs)
        nums = names_list([num_text(typ, v) for v in vals])
        cap = pick(f"Write a function with {n} input parameters that returns their {' and '.join(outs)} through pointers. Call it with {nums}.",
                   f"Get the {outs[0]} and the {outs[1]} of {nums} from one function, using pointer parameters.",
                   f"I need one C function that gives back both the {outs[0]} and the {outs[1]} of {n} numbers. Test it on {nums}.",
                   f"Write a function that takes {n} numbers and two pointers, and stores the {outs[0]} and the {outs[1]}. Use {nums}.")
        plan = [f"Write {fname}() with {n} {typ} inputs and pointer parameters for the {' and '.join(outs)}.",
                f"Store each result through its pointer.", f"Call {fname}() with {nums} and the addresses of the results.",
                "Print the results."]
        expl = (f"{fname}() takes {n} values and {len(outs)} pointers. It cannot return two values, so it writes the "
                f"{' and the '.join(outs)} into the variables the pointers point to, and main() prints them.")
        return cap, ["stdio.h"], code, expl, plan, "", expected, ("params-out", n, tuple(outs))
    # one return value, built from 1-5 local variables
    m = min(pick(1, 2, 2, 3, 3, 4, 5), n)                # each local uses its own slice of the parameters
    cuts = sorted(R.sample(range(1, n), m - 1))
    chunks = [params[s:e] for s, e in zip([0] + cuts, cuts + [n])]
    local_ops = [pick("+", "*", "-") if len(ch) > 1 else "+" for ch in chunks]
    local_names = pick(["x", "y", "z", "w", "v"], ["first", "second", "third", "fourth", "fifth"],
                       ["p1", "p2", "p3", "p4", "p5"])[:m]
    combine = pick("+", "+", "*", "-") if m > 1 else ""
    pyvals = dict(zip(params, vals))
    local_vals = []
    for ch, op in zip(chunks, local_ops):
        acc = pyvals[ch[0]]
        for p in ch[1:]:
            acc = acc + pyvals[p] if op == "+" else acc * pyvals[p] if op == "*" else acc - pyvals[p]
        local_vals.append(acc)
    result = local_vals[0]
    for v in local_vals[1:]:
        result = result + v if combine == "+" else result * v if combine == "*" else result - v
    if typ != "double" and abs(result) > 2_000_000_000:
        return None
    fname = pick("combine", "compute", "calculate", "mix")
    body = "\n".join(f"    {typ} {ln} = {f' {op} '.join(ch)};" for ln, ch, op in zip(local_names, chunks, local_ops))
    ret = f" {combine} ".join(local_names) if m > 1 else local_names[0]
    code = (f"{typ} {fname}({', '.join(f'{typ} {p}' for p in params)}) {{\n{body}\n    return {ret};\n}}\n\n"
            f"int main(void) {{\n    {typ} result = {fname}({', '.join(num_literal(typ, v) for v in vals)});\n"
            f"    printf(\"Result: {fmt}\\n\", result);\n    return 0;\n}}")
    nums = names_list([num_text(typ, v) for v in vals])
    desc = "; ".join(f"{ln} = {f' {op} '.join(ch)}" for ln, ch, op in zip(local_names, chunks, local_ops))
    parts = [f" {op} ".join(ch) for ch, op in zip(chunks, local_ops)]
    formula = f" {combine} ".join(f"({x})" if len(ch) > 1 else x for x, ch in zip(parts, chunks)) if m > 1 else parts[0]
    kind = "decimal numbers" if typ == "double" else "integers"
    locals_note = ("storing each part in a local variable" if m > 1 else "using a local variable")
    cap = pick(f"Write a function that takes {n} {kind} {names_list(params)} and returns {formula}, {locals_note}. Call it with {nums}.",
               f"Create a function with {n} parameters that computes {formula}, {locals_note}. Use {nums}.",
               f"Write a function {fname}({', '.join(params)}) that returns {formula}. Call it with {nums}.",
               f"Function with parameters {', '.join(params)} returning {formula}; test it with {nums}.",
               f"Make a C function that computes {formula} from its {n} parameters, and call it with {nums}.")
    plan = [f"Write {fname}() with {n} {typ} parameters: {names_list(params)}.",
            f"Inside it, compute {m} local variable{'s' if m > 1 else ''}: {desc}.", f"Return {ret}.",
            f"Call {fname}() with {nums} and print the result."]
    expl = (f"{fname}() receives {n} values as its parameters {names_list(params)}. It stores the intermediate results in "
            f"{m} local variable{'s' if m > 1 else ''}, {names_list(local_names)}, which exist only while the function runs, "
            f"and returns {ret}. main() calls it with fixed values and prints what it returns.")
    expected = f"Result: {c_fmt(typ, result)}\n"
    return cap, ["stdio.h"], code, expl, plan, "", expected, ("params", n, m)


# ----------------------------------------------------------------------------- "not trained on this topic" answers
REFUSAL = "I was not trained on this topic, so I can't write a reliable program for it."
REFUSAL_QA = "I was not trained on this topic, so I can't give a reliable answer about it."
UNKNOWN_TOPICS = {   # program requests on topics that are not in the dataset
    "sockets": ["Open a TCP socket and send a message to a server.", "Write a TCP client that connects to port 8080.",
                "Create a UDP server that echoes messages back.", "Listen on a socket and accept connections."],
    "threads": ["Start four threads that each print their number.", "Use a mutex to protect a shared counter between threads.",
                "Create a thread pool that runs tasks in parallel.", "Use pthreads to sum an array in two halves."],
    "gui": ["Draw a window with a button using a GUI library.", "Make a graphical calculator with buttons.",
            "Open a window and draw a red circle.", "Show a message box with an OK button."],
    "databases": ["Connect to a SQLite database and insert a row.", "Query a MySQL table and print the results.",
                  "Store user records in a database.", "Run an SQL query from C."],
    "web": ["Download a web page over HTTP.", "Write a small web server that serves an HTML page.",
            "Call a REST API and print the response.", "Send an HTTP POST request with libcurl."],
    "email": ["Send an email from a C program.", "Read messages from an IMAP mailbox.", "Send an email with an attachment."],
    "regex": ["Check if a string matches a regular expression.", "Use a regex to find all email addresses in text.",
              "Validate a phone number with a regular expression.", "Replace every match of a regex in a string."],
    "json_xml": ["Parse a JSON string and print the keys.", "Write a C struct out as JSON.", "Read a JSON config file.",
                 "Parse an XML document and print its tags."],
    "processes": ["Fork a child process and wait for it to finish.", "Run a shell command and capture its output.",
                  "Send a signal to another process.", "Create a pipe between two processes."],
    "shared_memory": ["Share memory between two processes.", "Use a semaphore to synchronize two programs.",
                      "Create a message queue between processes."],
    "time_zones": ["Print the current time in Tokyo.", "Convert a date between time zones.",
                   "Show how many days are left until a given date."],
    "graphics": ["Render a rotating 3D cube with OpenGL.", "Draw a line on the screen with SDL.",
                 "Write a game loop that moves a sprite with the arrow keys."],
    "images": ["Resize a JPEG image.", "Convert a PNG image to grayscale.", "Read the width and height of a BMP file."],
    "compression": ["Compress a file with zlib.", "Unzip an archive.", "Write a gzip file."],
    "hardware": ["Blink an LED on a GPIO pin.", "Read data from a serial port.", "Write a Linux kernel module.",
                 "Read the temperature from an I2C sensor."],
    "office_files": ["Read an Excel spreadsheet.", "Create a PDF report.", "Write a Word document from C."],
    "unicode": ["Count the characters in a UTF-8 string with emoji.", "Convert a string to UTF-16.",
                "Sort words in a locale-aware way."],
    "assembly": ["Write inline assembly to add two numbers.", "Use SIMD instructions to add two arrays.",
                 "Call an assembly function from C."],
    # held out (never in training): used to measure refusals on topics the model has never seen
    "crypto": ["Encrypt a file with AES.", "Compute the SHA-256 hash of a string.", "Generate an RSA key pair.",
               "Verify a digital signature."],
    "audio": ["Play a sound file.", "Record audio from the microphone.", "Generate a WAV file with a sine wave."],
    "bluetooth": ["Scan for nearby Bluetooth devices.", "Send data to a Bluetooth speaker."],
    "machine_learning": ["Train a neural network to recognize digits.", "Load a TensorFlow model and run it.",
                         "Classify images with a pretrained model."],
}
UNKNOWN_QUESTIONS = {   # C concepts the Q&A does not cover
    "volatile": ["What does volatile mean?", "When should a variable be volatile?"],
    "function_pointers": ["What is a function pointer?", "How do I pass a function to another function?"],
    "bit_fields": ["What is a bit field?", "How do I pack flags into a struct with bit fields?"],
    "variadic": ["How do I write a function with a variable number of arguments?", "What does va_list do?"],
    "setjmp": ["What do setjmp and longjmp do?", "How do I jump out of nested functions?"],
    "extern": ["What does extern mean?", "How do I share a variable between two files?"],
    "inline": ["What does inline do?", "What is the restrict keyword?"],
    "padding": ["What is struct padding?", "Why is sizeof a struct bigger than its fields?"],
    "generic": ["What does _Generic do?", "How do I write a type-generic macro?"],
    # held out
    "union": ["What is a union?", "How is a union different from a struct?"],
    "signals": ["How do I handle Ctrl+C in a C program?", "What does signal() do?"],
    "goto": ["When should I use goto?", "How does goto work in C?"],
}
HELD_OUT_TOPICS = {"crypto", "audio", "bluetooth", "machine_learning", "union", "signals", "goto"}


def make_refusals(n, held_out=HELD_OUT_TOPICS):
    """n "not trained on this topic" documents: about three quarters program requests, the rest questions."""
    programs = sorted(set(UNKNOWN_TOPICS) - held_out)
    questions = sorted(set(UNKNOWN_QUESTIONS) - held_out)
    docs = []
    for _ in range(n):
        if R.random() < 0.75:
            req = rephrase(R.choice(UNKNOWN_TOPICS[R.choice(programs)]))
            docs.append(f"/* Caption: {req} */\n{comment_block('Answer', REFUSAL)}\n{END}\n")
        else:
            q = R.choice(UNKNOWN_QUESTIONS[R.choice(questions)])
            if R.random() < 0.3:
                q = "In C, " + q[0].lower() + q[1:]
            docs.append(f"/* Question: {q} */\n{comment_block('Answer', REFUSAL_QA)}\n{END}\n")
    return docs


# ----------------------------------------------------------------------------- assembling and checking version 2 documents
def casual(cap):
    """rephrase(), plus the informal ways people type requests: 'Can you ...?', 'please ...', no capital or period."""
    imperative = cap.split()[0] in ("Add", "Build", "Calculate", "Check", "Compute", "Count", "Create", "Draw", "Evaluate",
                                    "Find", "Get", "Insert", "Make", "Multiply", "Print", "Read", "Repeat", "Simulate",
                                    "Solve", "Sort", "Start", "Subtract", "Sum", "Use", "Write", "Display", "Implement", "Ask")
    writes = cap.split()[0] in ("Write", "Create", "Implement", "Make")   # already says what to write
    one_sentence = ". " not in cap and "? " not in cap
    r = R.random()
    if imperative and r < 0.15:
        body = cap[0].lower() + cap[1:].rstrip(".")
        if one_sentence and R.random() < 0.5:
            return pick("Can you ", "Could you ") + body + "?"
        return pick("Please ", "Help me ", *(() if writes else ("I need a C program to ", "C code to ", "Show me how to "))) + body + "."
    if r < 0.25:
        return cap[0].lower() + cap[1:].rstrip(".")
    return rephrase(cap) if imperative and not writes else cap[0].upper() + cap[1:]


MAX_DOC = 2000                                            # fits BLOCK_SIZE 2048 with room to spare


# Names that vary from program to program, so the model learns the structure rather than one spelling of it.
# The first option is the name the family writes. In the code every whole-word use is renamed; in the plan and the
# explanation only uses followed by ( or [ are, so ordinary English words such as "sum" or "height" are left alone.
RENAMES = {
    "t_list_ops": {"Node": ["Node", "ListNode", "Item"], "data": ["data", "value", "val"],
                   "push_front": ["push_front", "insert_front", "prepend"], "push_back": ["push_back", "insert_back", "append"],
                   "insert_at": ["insert_at", "insert_at_index"], "delete_value": ["delete_value", "remove_value"],
                   "search": ["search", "find_index", "index_of"], "length": ["length", "count_nodes", "list_length"],
                   "sum": ["sum", "sum_list", "total_of"], "print_list": ["print_list", "show_list", "display_list"],
                   "free_list": ["free_list", "destroy_list", "release_list"], "reverse": ["reverse", "reverse_list"]},
    "t_bst": {"Tree": ["Tree", "TreeNode", "BSTNode"], "insert": ["insert", "insert_key", "add_node"],
              "contains": ["contains", "search", "find"], "height": ["height", "tree_height", "depth"],
              "count_leaves": ["count_leaves", "leaf_count"], "smallest": ["smallest", "min_key", "find_min"],
              "largest": ["largest", "max_key", "find_max"], "free_tree": ["free_tree", "destroy_tree", "release_tree"],
              "inorder": ["inorder", "in_order", "print_inorder"], "preorder": ["preorder", "pre_order", "print_preorder"],
              "postorder": ["postorder", "post_order", "print_postorder"]},
    "t_graph": {"adj": ["adj", "graph", "matrix"], "bfs": ["bfs", "breadth_first"], "dfs": ["dfs", "depth_first", "explore"],
                "dist": ["dist", "distance", "level"], "visited": ["visited", "seen", "marked"], "N": ["N", "NODES", "V"],
                "edges": ["edges", "edge_list"]},
    "t_stack_queue_ops": {"items": ["items", "buffer", "slots"], "CAPACITY": ["CAPACITY", "MAX_SIZE", "SIZE"]},
    "t_bracket_check": {"is_balanced": ["is_balanced", "balanced", "check_brackets"], "stack": ["stack", "open_brackets"],
                        "tests": ["tests", "inputs", "samples"]},
    "t_algorithms": {"print_array": ["print_array", "show_array", "print_values"], "a": ["a", "arr", "values"],
                     "search": ["search", "binary_search", "find"], "hanoi": ["hanoi", "move_disks", "solve_hanoi"],
                     "quick_sort": ["quick_sort", "quicksort"], "merge_sort": ["merge_sort", "mergesort"]},
    "t_dp": {"best": ["best", "dp", "table"], "ways": ["ways", "count", "dp"], "fib": ["fib", "f", "dp"],
             "len": ["len", "lis", "dp"], "d": ["d", "dp", "dist"], "coins": ["coins", "coin", "denominations"],
             "weight": ["weight", "w", "weights"], "value": ["value", "v", "values"]},
}
WORD_CHARS = set(string.ascii_letters + string.digits + "_")
C_LITERAL = re.compile(r'"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'')   # "..." and '.' in C code


def replace_word(text, old, new, prose):
    """Whole-word replacement. In prose (plan, explanation) a lowercase name without '_' is replaced only when
    followed by '(' or '[', as it may also be an English word."""
    english = prose and old.islower() and "_" not in old
    pattern = r"(?<![\w%])" + re.escape(old) + (r"(?=[\(\[])" if english else r"(?!\w)")
    return re.sub(pattern, new, text)


def rename_code(code, old, new):
    """Whole-word replacement outside string and character literals, so printed text never changes."""
    parts = C_LITERAL.split(code)
    literals = C_LITERAL.findall(code)
    out = [replace_word(parts[0], old, new, False)]
    for lit, part in zip(literals, parts[1:]):
        out += [lit, replace_word(part, old, new, False)]
    return "".join(out)


def rename(family, code, expl, plan):
    """Give the family's identifiers names picked from RENAMES, in the code, the plan and the explanation."""
    chosen = {}
    for old, options in RENAMES.get(family, {}).items():
        new = R.choice(options)
        if new != old and rename_code(code, old, "\0") != code and new not in chosen.values() \
                and rename_code(code, new, "\0") == code:          # the name is used, and the new one is free
            chosen[old] = new
    # Through placeholders, so a -> b and b -> c in the same program cannot collide.
    for k, old in enumerate(chosen):
        code = rename_code(code, old, f"@{k}@")
        expl = replace_word(expl, old, f"@{k}@", True)
        plan = [replace_word(step, old, f"@{k}@", True) for step in plan]
    for k, new in enumerate(chosen.values()):
        code, expl = code.replace(f"@{k}@", new), expl.replace(f"@{k}@", new)
        plan = [step.replace(f"@{k}@", new) for step in plan]
    return code, expl, plan


PLAN_STARTS = {"Print ": ["Display ", "Output "], "Write ": ["Define "], "Set ": ["Initialize "], "Store ": ["Keep "],
               "Read ": ["Input "], "Make ": ["Create "], "Build ": ["Create "], "Free ": ["Release "],
               "Search for ": ["Look for "], "Start ": ["Begin "], "Return ": ["Give back "]}


def vary_verb(step):
    """Sometimes start a plan step with another verb of the same meaning."""
    for start, others in PLAN_STARTS.items():
        if step.startswith(start) and R.random() < 0.3:
            return R.choice(others) + step[len(start):]
    return step


def make_program_v2(task):
    """One document from a version 2 family, or None if the family gave up. Returns (doc, source, stdin, expected, sig)."""
    out = task()                                   # ask the family for one random program
    if out is None:
        return None
    cap, headers, code, expl, plan, stdin, expected, sig = out
    code, expl, plan = rename(task.__name__, code, expl, plan)   # vary the variable and function names
    plan = [vary_verb(step) for step in plan]                    # vary the first word of some plan steps
    includes = "\n".join(f"#include <{h}>" for h in sorted(set(headers), key=HEADER_ORDER.index))
    # Put the pieces together in the dataset's format: caption, includes, plan, code, explanation, // END.
    # casual() sometimes rewords the caption ("Can you ...", "C program to ...").
    doc = (f"/* Caption: {casual(cap)} */\n{includes}\n\n{plan_block(plan)}\n{code}\n"
           f"{comment_block('Explanation', expl)}\n{END}\n")
    if len(doc) > MAX_DOC:
        return None
    return doc, f"{includes}\n\n{code}\n", stdin, expected, sig


def find_compiler():
    """$CC, else gcc or cc on PATH, else None."""
    import shutil
    cc = os.environ.get("CC")
    return cc if cc and shutil.which(cc) else shutil.which("gcc") or shutil.which("cc")


def run_c(cc, source, stdin, workdir, name):
    """Compile with -std=c11 -Wall and run; returns (ok, message)."""
    import subprocess
    src, exe = os.path.join(workdir, name + ".c"), os.path.join(workdir, name + ".exe")
    with open(src, "w", encoding="utf-8", newline="\n") as f:
        f.write(source)
    p = subprocess.run([cc, "-std=c11", "-Wall", "-Werror", "-O1", "-o", exe, src, "-lm"], capture_output=True, text=True)
    if p.returncode:
        return False, "compile: " + p.stderr.strip()[:600]
    try:
        r = subprocess.run([exe], input=stdin, capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired:
        return False, "timeout"
    if r.returncode:
        return False, f"exit code {r.returncode}"
    return True, r.stdout.replace("\r\n", "\n")


# ----------------------------------------------------------------------------- counted loops
MESSAGES = ["Hello", "Hi", "Welcome", "C is fun", "Keep going", "Done", "Good morning"]


def loop_code(kind, var, start, cond, step, body):
    """The same loop written as for, while or do-while (body lines are already indented by 8 spaces)."""
    if kind == "for":
        return f"    for (int {var} = {start}; {cond}; {step}) {{\n{body}\n    }}"
    head = f"    int {var} = {start};\n"
    if kind == "while":
        return head + f"    while ({cond}) {{\n{body}\n        {step};\n    }}"
    return head + f"    do {{\n{body}\n        {step};\n    }} while ({cond});"


def t_loop_count():
    """'Write a for loop that iterates 74 times', counting down, steps of k, a message n times, a running sum."""
    kind = pick("for", "for", "while", "do-while")
    kname = {"for": "for loop", "while": "while loop", "do-while": "do-while loop"}[kind]
    var = pick("i", "i", "k", "count", "n")
    action = pick("iterate", "iterate", "message", "countdown", "step", "sum", "one_line")
    read = action in ("iterate", "message", "countdown", "sum") and R.random() < 0.2
    n = R.randint(2, 100)
    stdin = f"{n}\n" if read else ""
    prompt = "Enter how many times: " if read else ""
    pre, post, extra_headers = "", "", []
    if read:
        pre = (f"    int times;\n    printf(\"{prompt}\");\n    if (scanf(\"%d\", &times) != 1 || times < 1) {{\n"
               f"        printf(\"Invalid input\\n\");\n        return 1;\n    }}\n")
    limit = "times" if read else str(n)
    count_txt = "n" if read else str(n)
    if action == "iterate":
        base = pick(0, 1)                                 # captions that name no start count from 1
        cond = f"{var} < {limit}" if base == 0 else f"{var} <= {limit}"
        body = f"        printf(\"Iteration %d\\n\", {var});"
        loop = loop_code(kind, var, base, cond, f"{var}++", body)
        out = "".join(f"Iteration {v}\n" for v in range(base, base + n))
        if base == 1:
            cap = pick(f"Write a {kname} that iterates {count_txt} times and prints the iteration number.",
                       f"Use a {kname} to run {count_txt} times, printing each iteration.",
                       f"Loop {count_txt} times with a {kname} and print which iteration it is.",
                       f"Write a {kname} that runs {count_txt} times, counting from 1.",
                       f"{kname} that repeats {count_txt} times and prints the count each time")
        else:
            cap = pick(f"Write a {kname} that runs {count_txt} times, counting from 0.",
                       f"Use a {kname} that iterates {count_txt} times with the counter starting at 0, printing it each time.",
                       f"Print the iteration number {count_txt} times with a {kname}, starting from 0.")
        if read:
            cap = "Read n from the user, then " + cap[0].lower() + cap[1:]
        plan = [f"{'Read n' if read else f'Repeat {n} times'} and start {var} at {base}.",
                f"In a {kname}, print the iteration number and add 1 to {var}.",
                f"Stop when {var} reaches {'n' if read else n}{' + 1' if base == 1 else ''}."]
        what = f"prints the iteration number {n if not read else 'n'} times, from {base}"
    elif action == "message":
        msg = pick(*MESSAGES)
        cond = f"{var} < {limit}"
        body = f"        printf(\"{msg}\\n\");"
        loop = loop_code(kind, var, 0, cond, f"{var}++", body)
        out = f"{msg}\n" * n
        cap = pick(f"Print \"{msg}\" {count_txt} times using a {kname}.", f"Use a {kname} to print {msg} {count_txt} times.",
                   f"Repeat the message \"{msg}\" {count_txt} times with a {kname}.", f"{kname} printing {msg} {count_txt} times")
        if read:
            cap = cap.rstrip(".") + ", where n is read from the user."
        plan = [f"{'Read n and s' if read else 'S'}tart {var} at 0.", f"In a {kname}, print \"{msg}\" while {var} is less than {'n' if read else n}.",
                f"Add 1 to {var} after each line."]
        what = f"prints \"{msg}\" once per pass, {count_txt} times in all"
    elif action == "countdown":
        cond = f"{var} >= 1"
        body = f"        printf(\"%d\\n\", {var});"
        loop = loop_code(kind, var, limit, cond, f"{var}--", body)
        out = "".join(f"{v}\n" for v in range(n, 0, -1))
        cap = pick(f"Count down from {count_txt} to 1 with a {kname}.", f"Use a {kname} to print the numbers from {count_txt} down to 1.",
                   f"Print {count_txt}, {count_txt} - 1, ... down to 1 using a {kname}.", f"countdown from {count_txt} with a {kname}")
        if read:
            cap = cap.rstrip(".") + ", where n is read from the user."
        plan = [f"Start {var} at {count_txt}.", f"In a {kname}, print {var} and subtract 1.", f"Stop after printing 1."]
        what = f"counts down from {count_txt} to 1, one number per line"
    elif action == "step":
        k = R.randint(2, 10)
        a = R.randint(0, 20)
        b = a + k * R.randint(2, 25) + R.randint(0, k - 1)
        cond = f"{var} <= {b}"
        body = f"        printf(\"%d\\n\", {var});"
        loop = loop_code(kind, var, a, cond, f"{var} += {k}", body)
        out = "".join(f"{v}\n" for v in range(a, b + 1, k))
        cap = pick(f"Print the numbers from {a} to {b} in steps of {k} using a {kname}.",
                   f"Print every {k}th number starting at {a}, up to {b}, with a {kname}.",
                   f"{kname} from {a} to {b}, step {k}",
                   f"Use a {kname} that starts at {a}, adds {k} each time and stops after {b}.")
        plan = [f"Start {var} at {a}.", f"In a {kname}, print {var} and add {k}.", f"Stop when {var} is greater than {b}."]
        what = f"starts at {a} and adds {k} on every pass, printing each value up to {b}"
        n = (a, b, k)
    elif action == "sum":
        acc = pick("sum", "total")
        cond = f"{var} <= {limit}"
        body = f"        {acc} += {var};"
        loop = loop_code(kind, var, 1, cond, f"{var}++", body)
        pre += f"    int {acc} = 0;\n"
        post = f"\n    printf(\"Sum: %d\\n\", {acc});"
        out = f"Sum: {n * (n + 1) // 2}\n"
        cap = pick(f"Write a {kname} that runs {count_txt} times and adds up the loop counter.",
                   f"Sum 1 + 2 + ... + {count_txt} with a {kname}.", f"Find the total of 1 to {count_txt} using a {kname}.",
                   f"Use a {kname} to add the numbers from 1 to {count_txt}.")
        if read:
            cap = cap.rstrip(".") + ", where n is read from the user."
        plan = [f"Set {acc} to 0 and start {var} at 1.", f"In a {kname}, add {var} to {acc} and then add 1 to {var}.",
                f"Stop after {var} reaches {count_txt}, then print {acc}."]
        what = f"adds each value of {var} from 1 to {count_txt} into {acc} and prints it after the loop"
    else:   # one_line
        cond = f"{var} <= {n}"
        body = f"        printf(\"%d \", {var});"
        loop = loop_code(kind, var, 1, cond, f"{var}++", body)
        post = "\n    printf(\"\\n\");"
        out = "".join(f"{v} " for v in range(1, n + 1)) + "\n"
        cap = pick(f"Print the numbers from 1 to {n} on one line with a {kname}.",
                   f"{kname} that prints 1 2 3 ... {n} on a single line",
                   f"Use a {kname} to print 1 to {n} on a single line, separated by spaces.")
        plan = [f"Start {var} at 1.", f"In a {kname}, print {var} followed by a space and add 1.",
                f"Stop after {n}, then end the line."]
        what = f"prints 1 to {n} on one line, then a newline"
    code = "int main(void) {\n" + pre + loop + post + "\n    return 0;\n}"
    expected = prompt + out
    note = {"for": pick("A for loop keeps the start, the condition and the update on one line.",
                        "The for statement holds the start value, the condition and the update together."),
            "while": pick("A while loop checks the condition before each pass, so the update is the last line of the body.",
                          "The while condition is tested before every pass, and the counter changes at the end of the body."),
            "do-while": pick("A do-while loop runs the body first and checks the condition after each pass.",
                             "A do-while loop always runs its body once, then tests the condition at the bottom.")}[kind]
    expl = f"The {kname} {what}. {note}" + (" The count is read with scanf and checked first." if read else "")
    return cap, ["stdio.h"], code, expl, plan, stdin, expected, ("loop", kind, action, "n" if read else n)


# ----------------------------------------------------------------------------- star and number patterns
def pattern_rows(shape, rows, cols, ch, spaced):
    """The pattern as text, exactly as the C program prints it."""
    cell = (ch + " ") if spaced else ch
    if shape == "triangle":
        return [cell * (r + 1) for r in range(rows)]
    if shape == "inverted":
        return [cell * (rows - r) for r in range(rows)]
    if shape == "pyramid":
        return [" " * (rows - r - 1) + ch * (2 * r + 1) for r in range(rows)]
    if shape == "inverted_pyramid":
        return [" " * r + ch * (2 * (rows - r) - 1) for r in range(rows)]
    if shape == "right_aligned":
        return [" " * (rows - r - 1) + ch * (r + 1) for r in range(rows)]
    if shape in ("rectangle", "square"):
        return [cell * cols for _ in range(rows)]
    if shape in ("hollow_rectangle", "hollow_square"):
        return [ch * cols if r in (0, rows - 1) else ch + " " * (cols - 2) + ch for r in range(rows)]
    if shape == "numbers":
        return ["".join(f"{c + 1} " if spaced else f"{c + 1}" for c in range(r + 1)) for r in range(rows)]
    if shape == "repeated":
        return [(f"{r + 1} " if spaced else f"{r + 1}") * (r + 1) for r in range(rows)]
    raise ValueError(shape)


SHAPE_NAME = {"triangle": "right triangle", "inverted": "inverted right triangle", "pyramid": "pyramid",
              "inverted_pyramid": "upside-down pyramid", "right_aligned": "right-aligned triangle",
              "rectangle": "rectangle", "square": "square", "hollow_rectangle": "hollow rectangle",
              "hollow_square": "hollow square", "numbers": "triangle (1, 12, 123, ...)",
              "repeated": "triangle (1, 22, 333, ...)"}


def t_pattern():
    """Triangles, pyramids, rectangles and squares of a character, with the size from the caption or from input."""
    shape = pick("triangle", "triangle", "inverted", "pyramid", "pyramid", "inverted_pyramid", "right_aligned",
                 "rectangle", "rectangle", "square", "hollow_rectangle", "hollow_square", "numbers", "repeated")
    ch = "*" if shape in ("numbers", "repeated") else pick("*", "*", "*", "#", "+")
    sym = "stars" if ch == "*" else f"{ch} characters"
    spaced = shape in ("triangle", "inverted", "rectangle", "square", "numbers", "repeated") and R.random() < 0.3
    rows = R.randint(2, 10) if shape not in ("hollow_rectangle", "hollow_square") else R.randint(3, 10)
    cols = rows if "square" in shape else (R.randint(2, 15) if shape == "rectangle" else R.randint(3, 15))
    read = shape in ("triangle", "inverted", "pyramid", "square", "numbers") and R.random() < 0.25
    r, c = pick(("i", "j"), ("row", "col"), ("r", "c"))
    N = "n" if read else str(rows)
    C = N if "square" in shape else str(cols)
    cell = f"{ch} " if spaced else ch
    put = lambda what: f'printf("{what}");'
    num = lambda e: f'printf("%d{" " if spaced else ""}", {e});'
    if shape in ("triangle", "inverted", "numbers", "repeated", "rectangle", "square"):
        inner_n = {"triangle": f"{r} + 1", "numbers": f"{r} + 1", "repeated": f"{r} + 1", "inverted": f"{N} - {r}",
                   "rectangle": C, "square": C}[shape]
        stmt = num(f"{c} + 1") if shape == "numbers" else num(f"{r} + 1") if shape == "repeated" else put(cell)
        body = f"        for (int {c} = 0; {c} < {inner_n}; {c}++) {{\n            {stmt}\n        }}\n"
    elif shape in ("pyramid", "inverted_pyramid", "right_aligned"):
        spaces = {"pyramid": f"{N} - {r} - 1", "right_aligned": f"{N} - {r} - 1", "inverted_pyramid": r}[shape]
        marks = {"pyramid": f"2 * {r} + 1", "right_aligned": f"{r} + 1", "inverted_pyramid": f"2 * ({N} - {r}) - 1"}[shape]
        body = (f"        for (int {c} = 0; {c} < {spaces}; {c}++) {{\n            printf(\" \");\n        }}\n"
                f"        for (int {c} = 0; {c} < {marks}; {c}++) {{\n            {put(ch)}\n        }}\n")
    else:   # hollow: border on the first and last row and column
        body = (f"        for (int {c} = 0; {c} < {C}; {c}++) {{\n"
                f"            if ({r} == 0 || {r} == {N} - 1 || {c} == 0 || {c} == {C} - 1) {{\n"
                f"                {put(ch)}\n            }} else {{\n                printf(\" \");\n            }}\n        }}\n")
    pre = ""
    if read:
        pre = ("    int n;\n    printf(\"Enter the number of rows: \");\n    if (scanf(\"%d\", &n) != 1 || n < 1) {\n"
               "        printf(\"Invalid input\\n\");\n        return 1;\n    }\n")
    code = (f"int main(void) {{\n{pre}    for (int {r} = 0; {r} < {N}; {r}++) {{\n{body}        printf(\"\\n\");\n    }}\n"
            f"    return 0;\n}}")
    lines = pattern_rows(shape, rows, cols, ch, spaced)
    expected = ("Enter the number of rows: " if read else "") + "".join(l + "\n" for l in lines)
    name = SHAPE_NAME[shape]
    filler = "numbers" if shape in ("numbers", "repeated") else sym
    gap = " separated by spaces" if spaced else ""
    if read:
        cap = pick(f"Read the number of rows and print a {name} of {filler}{gap}.",
                   f"{name} pattern of {filler} where the user enters the height{gap}",
                   f"Ask the user for n and print a {name} of {filler} with n rows{gap}.")
    elif shape in ("rectangle", "hollow_rectangle"):
        cap = pick(f"Print a {name} of {sym} with {rows} rows and {cols} columns{gap}.",
                   f"{name} of {sym}, {rows} rows by {cols} columns{gap}", f"Draw a {rows}x{cols} {name} with {sym}{gap}.",
                   f"Print a {rows} by {cols} {name} using {sym}{gap}.")
    elif "square" in shape:
        cap = pick(f"Print a {name} of {sym} with side {rows}{gap}.", f"Print a {rows} by {rows} {name} of {sym}{gap}.",
                   f"{name} of {sym}, side length {rows}{gap}", f"Draw a {rows}x{rows} {name} using {sym}{gap}.")
    else:
        cap = pick(f"Print a {name} of {filler} with {rows} rows{gap}.", f"Print a {name} pattern of {filler}, {rows} rows high{gap}.",
                   f"{name} pattern with {filler}, height {rows}{gap}", f"Make a {name} of {filler} that is {rows} rows tall{gap}.",
                   f"Display a {name} of {filler} with {rows} lines{gap}.")
    cap = cap.replace("a inverted", "an inverted").replace("a upside", "an upside")
    row_rule = {"triangle": f"row {r} prints {r} + 1 marks", "inverted": f"row {r} prints {N} - {r} marks",
                "numbers": f"row {r} prints the numbers 1 to {r} + 1", "repeated": f"row {r} prints the number {r} + 1, {r} + 1 times",
                "rectangle": f"every row prints {C} marks", "square": f"every row prints {C} marks",
                "pyramid": f"row {r} prints {N} - {r} - 1 spaces, then 2 * {r} + 1 marks",
                "inverted_pyramid": f"row {r} prints {r} spaces, then 2 * ({N} - {r}) - 1 marks",
                "right_aligned": f"row {r} prints {N} - {r} - 1 spaces, then {r} + 1 marks",
                "hollow_rectangle": "marks go only on the first and last row and column, spaces inside",
                "hollow_square": "marks go only on the first and last row and column, spaces inside"}[shape]
    plan = ([f"Read the number of rows n and check it."] if read else []) + [
        f"Use an outer loop for the rows, with {r} from 0 to {N} - 1.",
        f"Use an inner loop for the columns: {row_rule}.", "End each row with a newline."]
    expl = (pick(f"The outer loop runs once per row and the inner loop prints that row, so {row_rule}. ",
                 f"Two nested loops draw the shape: the outer one picks the row and the inner one fills it, so {row_rule}. ")
            + f"printf(\"\\n\") after the inner loop starts the next row."
            + (" The number of rows is read with scanf and checked first." if read else ""))
    return cap, ["stdio.h"], code, expl, plan, ("" if not read else f"{rows}\n"), expected, ("pattern", shape, ch, spaced, "n" if read else rows)

# ----------------------------------------------------------------------------- linked lists
LL_STRUCT = "struct Node {\n    int data;\n    struct Node *next;\n};"
LL_FUNCS = {
    "push_front": ("void push_front(struct Node **head, int value) {\n"
                   "    struct Node *node = malloc(sizeof *node);\n    node->data = value;\n    node->next = *head;\n"
                   "    *head = node;\n}"),
    "push_back": ("void push_back(struct Node **head, int value) {\n"
                  "    struct Node *node = malloc(sizeof *node);\n    node->data = value;\n    node->next = NULL;\n"
                  "    if (*head == NULL) {\n        *head = node;\n        return;\n    }\n"
                  "    struct Node *p = *head;\n    while (p->next != NULL) {\n        p = p->next;\n    }\n"
                  "    p->next = node;\n}"),
    "insert_at": ("void insert_at(struct Node **head, int index, int value) {\n"
                  "    struct Node *node = malloc(sizeof *node);\n    node->data = value;\n"
                  "    if (index == 0 || *head == NULL) {\n        node->next = *head;\n        *head = node;\n        return;\n    }\n"
                  "    struct Node *p = *head;\n    for (int i = 1; i < index && p->next != NULL; i++) {\n"
                  "        p = p->next;\n    }\n    node->next = p->next;\n    p->next = node;\n}"),
    "delete_value": ("int delete_value(struct Node **head, int value) {\n"
                     "    struct Node *prev = NULL, *cur = *head;\n    while (cur != NULL && cur->data != value) {\n"
                     "        prev = cur;\n        cur = cur->next;\n    }\n    if (cur == NULL) {\n        return 0;\n    }\n"
                     "    if (prev == NULL) {\n        *head = cur->next;\n    } else {\n        prev->next = cur->next;\n    }\n"
                     "    free(cur);\n    return 1;\n}"),
    "reverse": ("void reverse(struct Node **head) {\n    struct Node *prev = NULL, *cur = *head;\n"
                "    while (cur != NULL) {\n        struct Node *next = cur->next;\n        cur->next = prev;\n"
                "        prev = cur;\n        cur = next;\n    }\n    *head = prev;\n}"),
    "search": ("int search(const struct Node *head, int value) {\n    int index = 0;\n"
               "    for (const struct Node *p = head; p != NULL; p = p->next) {\n        if (p->data == value) {\n"
               "            return index;\n        }\n        index++;\n    }\n    return -1;\n}"),
    "length": ("int length(const struct Node *head) {\n    int count = 0;\n"
               "    for (const struct Node *p = head; p != NULL; p = p->next) {\n        count++;\n    }\n    return count;\n}"),
    "sum": ("int sum(const struct Node *head) {\n    int total = 0;\n"
            "    for (const struct Node *p = head; p != NULL; p = p->next) {\n        total += p->data;\n    }\n"
            "    return total;\n}"),
    "print_list": ("void print_list(const struct Node *head) {\n    printf(\"List:\");\n"
                   "    for (const struct Node *p = head; p != NULL; p = p->next) {\n        printf(\" %d\", p->data);\n"
                   "    }\n    printf(\"\\n\");\n}"),
    "free_list": ("void free_list(struct Node *head) {\n    while (head != NULL) {\n        struct Node *next = head->next;\n"
                  "        free(head);\n        head = next;\n    }\n}"),
}


def t_list_ops():
    """Build a linked list from the caption's values, then 1-2 operations, printing the result of each."""
    vals = R.sample(range(1, 100), R.randint(3, 6))
    lst = list(vals)
    kinds = R.sample(["front", "back", "insert", "delete", "delete", "reverse", "search", "length", "sum"], pick(1, 1, 1, 2))
    used, main, caps, plan, out = ["push_back"], [], [], [], []
    main.append(f"    int values[] = {braces([str(v) for v in vals])};\n"
                "    int count = sizeof(values) / sizeof(values[0]);\n    struct Node *head = NULL;\n"
                "    for (int i = 0; i < count; i++) {\n        push_back(&head, values[i]);\n    }\n    print_list(head);")
    out.append("List: " + " ".join(map(str, lst)))
    for k in kinds:
        if k == "front":
            v = R.randint(1, 99); lst.insert(0, v); used.append("push_front")
            main.append(f"    push_front(&head, {v});\n    print_list(head);")
            caps.append(f"insert {v} at the front"); plan.append(f"Insert {v} at the front with push_front() and print the list.")
        elif k == "back":
            v = R.randint(1, 99); lst.append(v)
            main.append(f"    push_back(&head, {v});\n    print_list(head);")
            caps.append(f"add {v} at the end"); plan.append(f"Add {v} at the end with push_back() and print the list.")
        elif k == "insert":
            v, idx = R.randint(1, 99), R.randint(1, len(lst) - 1); lst.insert(idx, v); used.append("insert_at")
            main.append(f"    insert_at(&head, {idx}, {v});\n    print_list(head);")
            caps.append(f"insert {v} at index {idx}"); plan.append(f"Insert {v} at index {idx} with insert_at() and print the list.")
        elif k == "delete":
            v = R.choice(lst) if R.random() < 0.8 else R.choice([x for x in range(1, 100) if x not in lst])
            used.append("delete_value")
            main.append(f"    if (delete_value(&head, {v})) {{\n        print_list(head);\n    }} else {{\n"
                        f"        printf(\"{v} is not in the list\\n\");\n    }}")
            if v in lst:
                lst.remove(v); out.append("List: " + " ".join(map(str, lst)))
            else:
                out.append(f"{v} is not in the list")
            caps.append(f"delete {v}"); plan.append(f"Delete {v} with delete_value() and print the list, or say it is missing.")
            continue
        elif k == "reverse":
            lst.reverse(); used.append("reverse")
            main.append("    reverse(&head);\n    print_list(head);")
            caps.append("reverse it"); plan.append("Reverse the links with reverse() and print the list.")
        elif k == "search":
            v = R.choice(lst) if R.random() < 0.7 else R.choice([x for x in range(1, 100) if x not in lst])
            used.append("search")
            main.append(f"    int index = search(head, {v});\n    if (index >= 0) {{\n        printf(\"Found {v} at index %d\\n\", index);\n"
                        f"    }} else {{\n        printf(\"{v} is not in the list\\n\");\n    }}")
            out.append(f"Found {v} at index {lst.index(v)}" if v in lst else f"{v} is not in the list")
            caps.append(f"search for {v}"); plan.append(f"Search for {v} with search() and print its index, or say it is missing.")
            continue
        else:   # length or sum
            used.append(k)
            main.append(f"    printf(\"{k.capitalize()}: %d\\n\", {k}(head));")
            out.append(f"{k.capitalize()}: {len(lst) if k == 'length' else sum(lst)}")
            caps.append("count its nodes" if k == "length" else "find the sum of its values")
            plan.append(f"Print the {'number of nodes' if k == 'length' else 'sum of the values'} with {k}().")
            continue
        out.append("List: " + " ".join(map(str, lst)))
    main.append("    free_list(head);\n    return 0;")
    funcs = [f for f in LL_FUNCS if f in used or f in ("print_list", "free_list")]
    code = LL_STRUCT + "\n\n" + "\n\n".join(LL_FUNCS[f] for f in funcs) + "\n\nint main(void) {\n" + "\n".join(main) + "\n}"
    nums = names_list([str(v) for v in vals])
    cap = pick(f"Build a linked list from {nums}, then {' and then '.join(caps)}.",
               f"Linked list of {nums}: {', then '.join(caps)}.", f"Using a singly linked list holding {nums}, {' and '.join(caps)}.",
               f"Create a singly linked list with {nums}. {' Then '.join(c[0].upper() + c[1:] for c in caps)}.",
               f"Make a linked list of {nums} and {', then '.join(caps)}, printing the list after each step.")
    plan = [f"Define struct Node with an int and a pointer to the next node.",
            f"Build the list with push_back() from {nums} and print it."] + plan + ["Free every node at the end."]
    expl = pick("Each node holds a value and a pointer to the next node, and head points to the first node. Functions "
                "that change the list take struct Node **head so they can update head. The nodes are freed at the end.",
                "A node stores one value and a pointer to the node after it; head points to the first one. Because some "
                "functions may change which node comes first, they receive the address of head. Every node is freed before the program ends.")
    return cap, ["stdio.h", "stdlib.h"], code, expl, plan, "", "".join(l + "\n" for l in out), ("list", tuple(kinds), tuple(vals))


# ----------------------------------------------------------------------------- stacks and queues
def t_bracket_check():
    """Check whether brackets in a string are balanced, using an array stack."""
    pairs = {")": "(", "]": "[", "}": "{"}
    def balanced(s):
        st = []
        for ch in s:
            if ch in "([{":
                st.append(ch)
            elif ch in ")]}":
                if not st or st.pop() != pairs[ch]:
                    return False
        return not st
    def rand_bal(d):
        if d == 0 or R.random() < 0.3:
            return ""
        o = R.choice("([{")
        return o + rand_bal(d - 1) + {"(": ")", "[": "]", "{": "}"}[o] + rand_bal(d - 1)
    strings = []
    for _ in range(R.randint(2, 4)):
        s = rand_bal(3) or "()"
        if R.random() < 0.5:                              # break it: drop, swap or add a bracket
            i = R.randrange(len(s))
            s = pick(s[:i] + s[i + 1:], s[:i] + R.choice(")]}") + s[i + 1:], s + R.choice("([{"))
        if R.random() < 0.4:
            s = "".join(c + (R.choice("ab1+") if R.random() < 0.3 else "") for c in s)
        strings.append(s[:20] or "(")
    code = ("int is_balanced(const char *s) {\n    char stack[100];\n    int top = 0;\n"
            "    for (int i = 0; s[i] != '\\0'; i++) {\n        char c = s[i];\n"
            "        if (c == '(' || c == '[' || c == '{') {\n            stack[top++] = c;\n"
            "        } else if (c == ')' || c == ']' || c == '}') {\n            if (top == 0) {\n                return 0;\n            }\n"
            "            char open = stack[--top];\n"
            "            if ((c == ')' && open != '(') || (c == ']' && open != '[') || (c == '}' && open != '{')) {\n"
            "                return 0;\n            }\n        }\n    }\n    return top == 0;\n}\n\n"
            "int main(void) {\n    const char *tests[] = {" + ", ".join(f'"{s}"' for s in strings) + "};\n"
            "    int count = sizeof(tests) / sizeof(tests[0]);\n"
            "    for (int i = 0; i < count; i++) {\n"
            "        printf(\"%s: %s\\n\", tests[i], is_balanced(tests[i]) ? \"balanced\" : \"not balanced\");\n"
            "    }\n    return 0;\n}")
    expected = "".join(f"{s}: {'balanced' if balanced(s) else 'not balanced'}\n" for s in strings)
    quoted = names_list([f'"{s}"' for s in strings])
    cap = pick(f"Check whether the brackets are balanced in {quoted} using a stack.",
               f"Are the brackets in {quoted} balanced? Use a stack.", f"Bracket matching with a stack for {quoted}.",
               f"Use a stack to test if the parentheses, square brackets and braces match in {quoted}.")
    plan = ["Write is_balanced() with a char array as the stack and top as its size.",
            "Push every opening bracket.", "For a closing bracket, pop and check that it matches; fail if the stack is empty.",
            "The string is balanced if the stack is empty at the end.", f"Test {quoted} and print the results."]
    expl = ("Opening brackets are pushed on the stack. A closing bracket must match the most recent opening one, which "
            "is on top, so it is popped and compared. Other characters are ignored. Any mismatch, a closing bracket "
            "with an empty stack, or brackets left over at the end means the string is not balanced.")
    return cap, ["stdio.h"], code, expl, plan, "", expected, ("brackets", tuple(strings))


def t_stack_queue_ops():
    """A sequence of push/pop (stack) or enqueue/dequeue (queue) operations on a fixed-size array."""
    kind = pick("stack", "queue")
    cap_n = R.randint(3, 6)
    ops, model, out = [], [], []
    for _ in range(R.randint(4, 8)):
        if model and R.random() < 0.4 or len(model) == cap_n and R.random() < 0.7:
            ops.append(("pop",))
        else:
            ops.append(("push", R.randint(1, 99)))
    if R.random() < 0.3:
        ops += [("pop",)] * (len([o for o in ops if o[0] == "push"]) + 1)   # pop past empty
    for o in ops:
        if o[0] == "push":
            if len(model) == cap_n:
                out.append(f"Full, cannot add {o[1]}")
            else:
                model.append(o[1]); out.append(f"Added {o[1]}")
        else:
            if not model:
                out.append("Empty, nothing to remove")
            else:
                out.append(f"Removed {model.pop() if kind == 'stack' else model.pop(0)}")
    if len(ops) > 12:
        return None
    if kind == "stack":
        code = (f"#define CAPACITY {cap_n}\n\nint items[CAPACITY];\nint top = 0;\n\n"
                "void push(int value) {\n    if (top == CAPACITY) {\n        printf(\"Full, cannot add %d\\n\", value);\n        return;\n    }\n"
                "    items[top++] = value;\n    printf(\"Added %d\\n\", value);\n}\n\n"
                "void pop(void) {\n    if (top == 0) {\n        printf(\"Empty, nothing to remove\\n\");\n        return;\n    }\n"
                "    printf(\"Removed %d\\n\", items[--top]);\n}\n\n")
        calls = [f"    push({o[1]});" if o[0] == "push" else "    pop();" for o in ops]
        add_w, rem_w = "push", "pop"
    else:
        code = (f"#define CAPACITY {cap_n}\n\nint items[CAPACITY];\nint front = 0, count = 0;\n\n"
                "void enqueue(int value) {\n    if (count == CAPACITY) {\n        printf(\"Full, cannot add %d\\n\", value);\n        return;\n    }\n"
                "    items[(front + count) % CAPACITY] = value;\n    count++;\n    printf(\"Added %d\\n\", value);\n}\n\n"
                "void dequeue(void) {\n    if (count == 0) {\n        printf(\"Empty, nothing to remove\\n\");\n        return;\n    }\n"
                "    printf(\"Removed %d\\n\", items[front]);\n    front = (front + 1) % CAPACITY;\n    count--;\n}\n\n")
        calls = [f"    enqueue({o[1]});" if o[0] == "push" else "    dequeue();" for o in ops]
        add_w, rem_w = "enqueue", "dequeue"
    code += "int main(void) {\n" + "\n".join(calls) + "\n    return 0;\n}"
    steps = ", ".join(f"{add_w} {o[1]}" if o[0] == "push" else rem_w for o in ops)
    cap = pick(f"Use an array {kind} of size {cap_n} and do these steps: {steps}.",
               f"{kind.capitalize()} with capacity {cap_n}: {steps}.",
               f"Simulate a {kind} with room for {cap_n} numbers: {steps}. Print what happens at each step.")
    order = "the last value added comes out first" if kind == "stack" else "values come out in the order they were added"
    plan = [f"Make an array of size {cap_n}" + (" and a top index." if kind == "stack" else ", a front index and a count."),
            f"Write {add_w}() that refuses when the {kind} is full, and {rem_w}() that refuses when it is empty.",
            "Call them in the requested order and print each result."]
    expl = (f"In a {kind} {order}. "
            + ("top counts the stored values, so push writes at items[top] and pop reads items[top - 1]. "
               if kind == "stack" else
               "The queue is circular: the next free slot is (front + count) % CAPACITY, so the array is reused. ")
            + "Each step prints what it did, including when the " + kind + " is full or empty.")
    return cap, ["stdio.h"], code, expl, plan, "", "".join(l + "\n" for l in out), (kind, len(ops))


# ----------------------------------------------------------------------------- binary search trees
BST_STRUCT = "struct Tree {\n    int key;\n    struct Tree *left, *right;\n};"
BST_INSERT = ("struct Tree *insert(struct Tree *root, int key) {\n    if (root == NULL) {\n"
              "        struct Tree *node = malloc(sizeof *node);\n        node->key = key;\n"
              "        node->left = node->right = NULL;\n        return node;\n    }\n"
              "    if (key < root->key) {\n        root->left = insert(root->left, key);\n"
              "    } else if (key > root->key) {\n        root->right = insert(root->right, key);\n    }\n    return root;\n}")
BST_FREE = ("void free_tree(struct Tree *root) {\n    if (root != NULL) {\n        free_tree(root->left);\n"
            "        free_tree(root->right);\n        free(root);\n    }\n}")


def bst_walk(order):
    visit = '        printf(" %d", root->key);\n'
    left, right = f"        {order}(root->left);\n", f"        {order}(root->right);\n"
    body = {"inorder": left + visit + right, "preorder": visit + left + right, "postorder": left + right + visit}[order]
    return f"void {order}(const struct Tree *root) {{\n    if (root != NULL) {{\n{body}    }}\n}}"


BST_QUERIES = {
    "height": ("int height(const struct Tree *root) {\n    if (root == NULL) {\n        return 0;\n    }\n"
               "    int l = height(root->left), r = height(root->right);\n    return 1 + (l > r ? l : r);\n}"),
    "leaves": ("int count_leaves(const struct Tree *root) {\n    if (root == NULL) {\n        return 0;\n    }\n"
               "    if (root->left == NULL && root->right == NULL) {\n        return 1;\n    }\n"
               "    return count_leaves(root->left) + count_leaves(root->right);\n}"),
    "min": ("int smallest(const struct Tree *root) {\n    while (root->left != NULL) {\n        root = root->left;\n    }\n"
            "    return root->key;\n}"),
    "max": ("int largest(const struct Tree *root) {\n    while (root->right != NULL) {\n        root = root->right;\n    }\n"
            "    return root->key;\n}"),
    "search": ("int contains(const struct Tree *root, int key) {\n    while (root != NULL) {\n"
               "        if (key == root->key) {\n            return 1;\n        }\n"
               "        root = key < root->key ? root->left : root->right;\n    }\n    return 0;\n}"),
}
BST_NOTE = {"inorder": "An inorder walk visits left, node, right, so it prints the keys in sorted order.",
            "preorder": "A preorder walk prints a node before its subtrees.",
            "postorder": "A postorder walk prints a node after both of its subtrees.",
            "height": "height() counts the nodes on the longest path from the root down.",
            "leaves": "A leaf is a node with no children.",
            "min": "The smallest key is found by following left pointers.",
            "max": "The largest key is found by following right pointers.",
            "search": "contains() compares the key at each node and goes left or right."}


def t_bst():
    """Insert the caption's keys into a binary search tree, then 1-2 traversals or queries."""
    keys = R.sample(range(1, 100), R.randint(4, 8))
    tree, root = {}, None                                 # key -> [left, right]
    for k in keys:
        tree[k] = [None, None]
        if root is None:
            root = k
            continue
        n = root
        while True:
            side = 0 if k < n else 1
            if tree[n][side] is None:
                tree[n][side] = k
                break
            n = tree[n][side]

    def walk(n, order):
        if n is None:
            return []
        l, r = walk(tree[n][0], order), walk(tree[n][1], order)
        return {"inorder": l + [n] + r, "preorder": [n] + l + r, "postorder": l + r + [n]}[order]

    def height(n):
        return 0 if n is None else 1 + max(height(tree[n][0]), height(tree[n][1]))

    qs = R.sample(["inorder", "preorder", "postorder", "height", "leaves", "min", "max", "search"], pick(1, 1, 2))
    funcs, main, out, caps, plan = [], [], [], [], []
    for q in qs:
        funcs.append(bst_walk(q) if q in ("inorder", "preorder", "postorder") else BST_QUERIES[q])
        if q in ("inorder", "preorder", "postorder"):
            main.append(f"    printf(\"{q.capitalize()}:\");\n    {q}(root);\n    printf(\"\\n\");")
            out.append(f"{q.capitalize()}: " + " ".join(map(str, walk(root, q))))
            caps.append(f"print its {q} traversal")
            plan.append(f"Print the keys in {q} order with a recursive {q}().")
        elif q == "search":
            v = R.choice(keys) if R.random() < 0.6 else R.choice([x for x in range(1, 100) if x not in keys])
            main.append(f"    printf(\"{v} %s\\n\", contains(root, {v}) ? \"is in the tree\" : \"is not in the tree\");")
            out.append(f"{v} {'is in the tree' if v in keys else 'is not in the tree'}")
            caps.append(f"search for {v}")
            plan.append(f"Search for {v} with contains(), going left or right at each node.")
        else:
            fn, label, val, what = {
                "height": ("height", "Height", height(root), "find its height"),
                "leaves": ("count_leaves", "Leaves", sum(1 for k in tree if tree[k] == [None, None]), "count its leaves"),
                "min": ("smallest", "Smallest", min(keys), "find the smallest key"),
                "max": ("largest", "Largest", max(keys), "find the largest key")}[q]
            main.append(f"    printf(\"{label}: %d\\n\", {fn}(root));")
            out.append(f"{label}: {val}")
            caps.append(what)
            plan.append(f"Print the result of {fn}().")
    nums = names_list([str(k) for k in keys])
    code = (BST_STRUCT + "\n\n" + BST_INSERT + "\n\n" + "\n\n".join(funcs) + "\n\n" + BST_FREE + "\n\nint main(void) {\n"
            f"    int keys[] = {braces([str(k) for k in keys])};\n"
            "    int count = sizeof(keys) / sizeof(keys[0]);\n    struct Tree *root = NULL;\n"
            "    for (int i = 0; i < count; i++) {\n        root = insert(root, keys[i]);\n    }\n"
            + "\n".join(main) + "\n    free_tree(root);\n    return 0;\n}")
    cap = pick(f"Insert {nums} into a binary search tree and {' and '.join(caps)}.",
               f"BST with keys {nums}: {' and '.join(caps)}.", f"Make a binary search tree of {nums}, then {' and '.join(caps)}.",
               f"Build a BST from {nums}, then {' and '.join(caps)}.")
    plan = ["Define struct Tree with a key and left and right pointers.",
            f"Insert {nums} with a recursive insert(): smaller keys go left, larger keys go right."] + plan + ["Free the tree."]
    expl = (pick("In a binary search tree every key in the left subtree is smaller than the node and every key in the right "
                 "subtree is larger, and insert() follows that rule down to an empty spot. ",
                 "insert() walks down from the root, going left for smaller keys and right for larger ones, and attaches "
                 "the new node where it finds an empty spot. ")
            + " ".join(BST_NOTE[q] for q in qs) + " free_tree() frees both subtrees before the node.")
    return cap, ["stdio.h", "stdlib.h"], code, expl, plan, "", "".join(l + "\n" for l in out), ("bst", tuple(qs), tuple(keys))


# ----------------------------------------------------------------------------- graphs
GRAPH_BFS = ("void bfs(int start, int dist[N]) {\n    int queue[N], head = 0, tail = 0;\n"
             "    for (int i = 0; i < N; i++) {\n        dist[i] = -1;\n    }\n    dist[start] = 0;\n    queue[tail++] = start;\n"
             "    while (head < tail) {\n        int u = queue[head++];\nVISIT"
             "        for (int v = 0; v < N; v++) {\n            if (adj[u][v] && dist[v] == -1) {\n"
             "                dist[v] = dist[u] + 1;\n                queue[tail++] = v;\n            }\n        }\n    }\n}")
GRAPH_DFS = ("void dfs(int u, int visited[N]) {\n    visited[u] = 1;\nVISIT"
             "    for (int v = 0; v < N; v++) {\n        if (adj[u][v] && !visited[v]) {\n            dfs(v, visited);\n        }\n    }\n}")


def t_graph():
    """Undirected graph from an edge list in the caption: BFS, DFS, shortest path, components or connectivity."""
    n = R.randint(4, 7)
    all_e = [(a, b) for a in range(n) for b in range(a + 1, n)]
    edges = sorted(R.sample(all_e, R.randint(n - 2, min(len(all_e), n + 3))))
    adj = {v: sorted([b for a, b in edges if a == v] + [a for a, b in edges if b == v]) for v in range(n)}

    def bfs(s):
        dist, order, q = {s: 0}, [s], [s]
        while q:
            u = q.pop(0)
            for w in adj[u]:
                if w not in dist:
                    dist[w] = dist[u] + 1
                    order.append(w)
                    q.append(w)
        return order, dist

    def dfs(s, seen):
        seen.append(s)
        for w in adj[s]:
            if w not in seen:
                dfs(w, seen)
        return seen

    task = pick("bfs", "dfs", "path", "path", "components", "connected")
    s = R.randrange(n)
    head = f"#define N {n}\n\nint adj[N][N];\n\n"
    build = (f"    int edges[][2] = {{{', '.join(f'{{{a}, {b}}}' for a, b in edges)}}};\n"
             "    int num_edges = sizeof(edges) / sizeof(edges[0]);\n"
             "    for (int i = 0; i < num_edges; i++) {\n        adj[edges[i][0]][edges[i][1]] = 1;\n"
             f"        adj[edges[i][1]][edges[i][0]] = 1;\n    }}\n")
    show = '        printf(" %d", u);\n'
    if task == "bfs":
        order, _ = bfs(s)
        code = (head + GRAPH_BFS.replace("VISIT", show) + "\n\nint main(void) {\n" + build
                + f"    int dist[N];\n    printf(\"BFS from {s}:\");\n    bfs({s}, dist);\n    printf(\"\\n\");\n    return 0;\n}}")
        out = f"BFS from {s}: " + " ".join(map(str, order)) + "\n"
        what, how = f"print the breadth-first search order from node {s}", "BFS visits nodes level by level with a queue"
    elif task == "dfs":
        order = dfs(s, [])
        code = (head + GRAPH_DFS.replace("VISIT", show[4:]) + "\n\nint main(void) {\n" + build
                + f"    int visited[N] = {{0}};\n    printf(\"DFS from {s}:\");\n    dfs({s}, visited);\n    printf(\"\\n\");\n"
                  "    return 0;\n}")
        out = f"DFS from {s}: " + " ".join(map(str, order)) + "\n"
        what, how = f"print the depth-first search order from node {s}", "DFS goes as deep as it can with recursion before backing up"
    elif task == "path":
        t = R.choice([v for v in range(n) if v != s])
        _, dist = bfs(s)
        code = (head + GRAPH_BFS.replace("VISIT", "") + "\n\nint main(void) {\n" + build
                + f"    int dist[N];\n    bfs({s}, dist);\n    if (dist[{t}] >= 0) {{\n"
                  f"        printf(\"Shortest path from {s} to {t}: %d edges\\n\", dist[{t}]);\n    }} else {{\n"
                  f"        printf(\"No path from {s} to {t}\\n\");\n    }}\n    return 0;\n}}")
        out = f"Shortest path from {s} to {t}: {dist[t]} edges\n" if t in dist else f"No path from {s} to {t}\n"
        what = f"find the length of the shortest path from node {s} to node {t}"
        how = "BFS finds shortest paths in an unweighted graph, because it reaches nodes in order of distance"
    else:
        seen, comps = [], 0
        for v in range(n):
            if v not in seen:
                dfs(v, seen)
                comps += 1
        code = (head + GRAPH_DFS.replace("VISIT", "") + "\n\nint main(void) {\n" + build
                + "    int visited[N] = {0}, components = 0;\n    for (int v = 0; v < N; v++) {\n        if (!visited[v]) {\n"
                  "            dfs(v, visited);\n            components++;\n        }\n    }\n")
        if task == "components":
            code += "    printf(\"Components: %d\\n\", components);\n    return 0;\n}"
            out, what = f"Components: {comps}\n", "count its connected components"
        else:
            code += "    printf(\"%s\\n\", components == 1 ? \"Connected\" : \"Not connected\");\n    return 0;\n}"
            out, what = ("Connected" if comps == 1 else "Not connected") + "\n", "check whether it is connected"
        how = "DFS marks everything reachable from a node, and each new unvisited node starts another component"
    edge_txt = names_list([f"{a}-{b}" for a, b in edges])
    cap = pick(f"An undirected graph has {n} nodes (0 to {n - 1}) and edges {edge_txt}. {what[0].upper() + what[1:]}.",
               f"Graph with nodes 0 to {n - 1} and edges {edge_txt}: {what}.",
               f"Use an adjacency matrix for the undirected edges {edge_txt} (nodes 0 to {n - 1}) and {what}.",
               f"Given a graph with nodes 0 to {n - 1} and edges {edge_txt}, {what}.")
    plan = [f"Store the graph as an adjacency matrix adj[{n}][{n}].", "For each edge a-b, set adj[a][b] and adj[b][a] to 1.",
            {"bfs": f"Run BFS from {s} with a queue and print each node as it is taken out.",
             "dfs": f"Run a recursive DFS from {s} and print each node when it is first visited.",
             "path": f"Run BFS from {s}, recording each node's distance, and print the distance to {t if task == 'path' else s}.",
             "components": "Run DFS from every unvisited node and count how many times that happens.",
             "connected": "Run DFS from every unvisited node; the graph is connected if that happens only once."}[task]]
    expl = pick(f"adj[u][v] is 1 when u and v share an edge, and lower-numbered neighbors are visited first. {how}.",
                f"The adjacency matrix marks each edge in both directions, and neighbors are tried from the lowest number up. {how}.")
    return cap, ["stdio.h"], code, expl, plan, "", out, ("graph", task, n)


# ----------------------------------------------------------------------------- dynamic programming
def dp_fib_stairs(task):
    n = R.randint(2, 40) if task == "fib" else R.randint(1, 30)
    f = [0, 1]
    while len(f) < 43:
        f.append(f[-1] + f[-2])
    if task == "fib":
        cap = pick(f"Find the {n}th Fibonacci number with dynamic programming.",
                   f"What is Fibonacci number {n}? Use a table.", f"Fibonacci({n}) with a DP array",
                   f"Compute Fibonacci({n}) using a table instead of recursion.")
        body = (f"    int fib[{n + 1}];\n    fib[0] = 0;\n    fib[1] = 1;\n    for (int i = 2; i <= {n}; i++) {{\n"
                f"        fib[i] = fib[i - 1] + fib[i - 2];\n    }}\n    printf(\"Fibonacci({n}) = %d\\n\", fib[{n}]);")
        plan = [f"Make a table fib[0..{n}] with fib[0] = 0 and fib[1] = 1.", "Fill each entry as the sum of the two before it.",
                f"Print fib[{n}]."]
        expl = "Each Fibonacci number is the sum of the previous two, so filling the table from the start computes each one once."
        return cap, body, f"Fibonacci({n}) = {f[n]}\n", plan, expl, n
    cap = pick(f"Count the ways to climb {n} stairs taking 1 or 2 steps at a time.",
               f"Climbing stairs problem for {n} steps (1 or 2 at a time).",
               f"How many ways can you climb a staircase of {n} steps with steps of 1 or 2? Use dynamic programming.")
    body = (f"    int ways[{n + 2}];\n    ways[0] = 1;\n    ways[1] = 1;\n    for (int i = 2; i <= {n}; i++) {{\n"
            f"        ways[i] = ways[i - 1] + ways[i - 2];\n    }}\n    printf(\"Ways to climb {n} stairs: %d\\n\", ways[{n}]);")
    plan = ["Set ways[0] = 1 and ways[1] = 1.", "Step i is reached from one or two steps below, so ways[i] = ways[i - 1] + ways[i - 2].",
            f"Print ways[{n}]."]
    expl = "The last move is either 1 or 2 steps, so the ways to reach step i are the ways to reach i - 1 plus the ways to reach i - 2."
    return cap, body, f"Ways to climb {n} stairs: {f[n + 1]}\n", plan, expl, n


def dp_coins(task):
    coins = sorted(R.sample([1, 2, 3, 5, 7, 10, 20, 25], R.randint(2, 4)))
    amt, k = R.randint(5, 60), len(coins)
    cl, cn = braces([str(c) for c in coins]), names_list([str(c) for c in coins])
    if task == "coins_min":
        best = [0] + [None] * amt
        for a in range(1, amt + 1):
            opts = [best[a - c] + 1 for c in coins if c <= a and best[a - c] is not None]
            best[a] = min(opts) if opts else None
        body = (f"    int coins[] = {cl};\n    int num_coins = sizeof(coins) / sizeof(coins[0]);\n"
                f"    int best[{amt + 1}];\n    best[0] = 0;\n"
                f"    for (int a = 1; a <= {amt}; a++) {{\n        best[a] = INT_MAX;\n        for (int i = 0; i < num_coins; i++) {{\n"
                f"            if (coins[i] <= a && best[a - coins[i]] != INT_MAX && best[a - coins[i]] + 1 < best[a]) {{\n"
                f"                best[a] = best[a - coins[i]] + 1;\n            }}\n        }}\n    }}\n"
                f"    if (best[{amt}] == INT_MAX) {{\n        printf(\"{amt} cannot be made\\n\");\n    }} else {{\n"
                f"        printf(\"Fewest coins for {amt}: %d\\n\", best[{amt}]);\n    }}")
        out = f"Fewest coins for {amt}: {best[amt]}\n" if best[amt] is not None else f"{amt} cannot be made\n"
        cap = pick(f"Find the fewest coins needed to make {amt} with coins {cn}.",
                   f"Minimum number of coins for {amt} using {cn}.",
                   f"Coin change: what is the minimum number of coins from {cn} that add up to {amt}?")
        plan = ["best[a] is the fewest coins that make the amount a; best[0] = 0.",
                "For each amount, try every coin and keep the smallest best[a - coin] + 1.",
                "INT_MAX marks amounts that cannot be made.", f"Print best[{amt}]."]
        expl = ("The fewest coins for an amount is one coin plus the fewest coins for what is left, so the table is "
                "filled from small amounts up.")
        return cap, body, out, plan, expl, (tuple(coins), amt)
    ways = [1] + [0] * amt
    for c in coins:
        for a in range(c, amt + 1):
            ways[a] += ways[a - c]
    body = (f"    int coins[] = {cl};\n    int num_coins = sizeof(coins) / sizeof(coins[0]);\n"
            f"    int ways[{amt + 1}] = {{1}};\n    for (int i = 0; i < num_coins; i++) {{\n"
            f"        for (int a = coins[i]; a <= {amt}; a++) {{\n            ways[a] += ways[a - coins[i]];\n        }}\n    }}\n"
            f"    printf(\"Ways to make {amt}: %d\\n\", ways[{amt}]);")
    cap = pick(f"Count the ways to make {amt} from coins {cn}.", f"Number of ways to pay {amt} with coins {cn}.",
               f"In how many ways can {amt} be made with coins of {cn}? Order does not matter.")
    plan = ["ways[0] = 1 and every other entry starts at 0.",
            "For each coin in turn, add ways[a - coin] to ways[a] for every amount a it fits.", f"Print ways[{amt}]."]
    expl = "Going through the coins one at a time in the outer loop counts each combination once, whatever the order of its coins."
    return cap, body, f"Ways to make {amt}: {ways[amt]}\n", plan, expl, (tuple(coins), amt)


def dp_lis():
    a = [R.randint(1, 50) for _ in range(R.randint(5, 10))]
    n, best = len(a), [1] * len(a)
    for i in range(n):
        for j in range(i):
            if a[j] < a[i]:
                best[i] = max(best[i], best[j] + 1)
    body = (f"    int a[] = {braces([str(x) for x in a])};\n    int n = sizeof(a) / sizeof(a[0]);\n"
            "    int len[n], best = 0;\n    for (int i = 0; i < n; i++) {\n"
            f"        len[i] = 1;\n        for (int j = 0; j < i; j++) {{\n            if (a[j] < a[i] && len[j] + 1 > len[i]) {{\n"
            f"                len[i] = len[j] + 1;\n            }}\n        }}\n        if (len[i] > best) {{\n            best = len[i];\n"
            f"        }}\n    }}\n    printf(\"Longest increasing subsequence: %d\\n\", best);")
    nums = names_list([str(x) for x in a])
    cap = pick(f"Find the length of the longest increasing subsequence of {nums}.", f"LIS length of {nums}.",
               f"Use dynamic programming to find the longest strictly increasing subsequence length in {nums}.")
    plan = ["len[i] is the longest increasing subsequence that ends at a[i]; it starts at 1.",
            "For each earlier a[j] smaller than a[i], try len[j] + 1.", "Print the largest len[i]."]
    expl = ("Any increasing subsequence ending at a[i] extends one ending at a smaller earlier value, so each len[i] is "
            "built from the ones before it.")
    return cap, body, f"Longest increasing subsequence: {max(best)}\n", plan, expl, n


def dp_strings(task):
    letters = "abcdefgh"[:R.randint(3, 8)]
    s1 = "".join(R.choice(letters) for _ in range(R.randint(3, 8)))
    s2 = "".join(R.choice(letters) for _ in range(R.randint(3, 8)))
    m, n = len(s1), len(s2)
    d = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        for j in range(n + 1):
            if task == "lcs":
                d[i][j] = (0 if i == 0 or j == 0 else d[i - 1][j - 1] + 1 if s1[i - 1] == s2[j - 1]
                           else max(d[i - 1][j], d[i][j - 1]))
            else:
                d[i][j] = (i + j if i == 0 or j == 0 else d[i - 1][j - 1] if s1[i - 1] == s2[j - 1]
                           else 1 + min(d[i - 1][j], d[i][j - 1], d[i - 1][j - 1]))
    head = (f"    const char *s = \"{s1}\", *t = \"{s2}\";\n    int d[{m + 1}][{n + 1}];\n"
            f"    for (int i = 0; i <= {m}; i++) {{\n        for (int j = 0; j <= {n}; j++) {{\n")
    if task == "lcs":
        body = head + ("            if (i == 0 || j == 0) {\n                d[i][j] = 0;\n"
                       "            } else if (s[i - 1] == t[j - 1]) {\n                d[i][j] = d[i - 1][j - 1] + 1;\n"
                       "            } else {\n                d[i][j] = d[i - 1][j] > d[i][j - 1] ? d[i - 1][j] : d[i][j - 1];\n            }\n"
                       f"        }}\n    }}\n    printf(\"Longest common subsequence: %d\\n\", d[{m}][{n}]);")
        cap = pick(f"Find the length of the longest common subsequence of \"{s1}\" and \"{s2}\".",
                   f"LCS length of {s1} and {s2}.",
                   f"Use dynamic programming to compute the LCS length of the strings {s1} and {s2}.")
        plan = ["d[i][j] is the LCS length of the first i characters of s and the first j of t.",
                "If the characters match, extend d[i - 1][j - 1]; otherwise take the larger of d[i - 1][j] and d[i][j - 1].",
                f"Print d[{m}][{n}]."]
        expl = ("A matching last character adds one to the answer for both shorter prefixes; otherwise one of the two "
                "last characters is dropped.")
        return cap, body, f"Longest common subsequence: {d[m][n]}\n", plan, expl, (m, n)
    body = head + ("            if (i == 0 || j == 0) {\n                d[i][j] = i + j;\n"
                   "            } else if (s[i - 1] == t[j - 1]) {\n                d[i][j] = d[i - 1][j - 1];\n"
                   "            } else {\n                int best = d[i - 1][j - 1];\n"
                   "                if (d[i - 1][j] < best) {\n                    best = d[i - 1][j];\n                }\n"
                   "                if (d[i][j - 1] < best) {\n                    best = d[i][j - 1];\n                }\n"
                   "                d[i][j] = best + 1;\n            }\n"
                   f"        }}\n    }}\n    printf(\"Edit distance: %d\\n\", d[{m}][{n}]);")
    cap = pick(f"Find the edit distance between \"{s1}\" and \"{s2}\".", f"Levenshtein distance between {s1} and {s2}.",
               f"How many insertions, deletions or substitutions turn {s1} into {s2}? Use dynamic programming.")
    plan = ["d[i][j] is the edit distance between the first i characters of s and the first j of t.",
            "An empty prefix needs i + j edits.",
            "Matching characters cost nothing; otherwise take 1 + the cheapest of substitute, delete and insert.",
            f"Print d[{m}][{n}]."]
    expl = ("Each table entry looks at the last characters: if they match, no edit is needed, otherwise the cheapest of "
            "the three edits is used.")
    return cap, body, f"Edit distance: {d[m][n]}\n", plan, expl, (m, n)


def dp_knapsack():
    k = R.randint(3, 5)
    w = [R.randint(1, 10) for _ in range(k)]
    v = [R.randint(1, 30) for _ in range(k)]
    capw = R.randint(5, 20)
    best = [0] * (capw + 1)
    for i in range(k):
        for c in range(capw, w[i] - 1, -1):
            best[c] = max(best[c], best[c - w[i]] + v[i])
    body = (f"    int weight[] = {braces([str(x) for x in w])};\n    int value[] = {braces([str(x) for x in v])};\n"
            "    int num_items = sizeof(weight) / sizeof(weight[0]);\n"
            f"    int best[{capw + 1}] = {{0}};\n    for (int i = 0; i < num_items; i++) {{\n"
            f"        for (int c = {capw}; c >= weight[i]; c--) {{\n            if (best[c - weight[i]] + value[i] > best[c]) {{\n"
            f"                best[c] = best[c - weight[i]] + value[i];\n            }}\n        }}\n    }}\n"
            f"    printf(\"Best value: %d\\n\", best[{capw}]);")
    items = names_list([f"(weight {a}, value {b})" for a, b in zip(w, v)])
    cap = pick(f"Solve the 0/1 knapsack problem with capacity {capw} and items {items}.",
               f"Knapsack: capacity {capw}, items {items}. Find the best total value.",
               f"A bag holds weight {capw}. Choose from items {items}, each at most once, to get the highest total value.")
    plan = ["best[c] is the highest value that fits in capacity c.",
            "For each item, go through the capacities from high to low so the item is used at most once.",
            "Keep the better of skipping the item and taking it.", f"Print best[{capw}]."]
    expl = ("Looping over capacities from high to low reads values from before the current item was considered, so no "
            "item is taken twice.")
    return cap, body, f"Best value: {best[capw]}\n", plan, expl, (k, capw)


def t_dp():
    """Classic dynamic programming problems with the inputs in the caption, each solved with a table."""
    task = pick("fib", "stairs", "coins_min", "coins_ways", "lis", "lcs", "edit", "knapsack")
    if task in ("fib", "stairs"):
        cap, body, out, plan, expl, sig_in = dp_fib_stairs(task)
    elif task in ("coins_min", "coins_ways"):
        cap, body, out, plan, expl, sig_in = dp_coins(task)
    elif task == "lis":
        cap, body, out, plan, expl, sig_in = dp_lis()
    elif task in ("lcs", "edit"):
        cap, body, out, plan, expl, sig_in = dp_strings(task)
    else:
        cap, body, out, plan, expl, sig_in = dp_knapsack()
    headers = ["stdio.h"] + (["limits.h"] if "INT_MAX" in body else [])
    return cap, headers, "int main(void) {\n" + body + "\n    return 0;\n}", expl, plan, "", out, ("dp", task, sig_in)


# ----------------------------------------------------------------------------- sorting, searching, recursion
SORTS = {
    "bubble": ("void sort(int a[], int n) {\n    for (int i = 0; i < n - 1; i++) {\n        for (int j = 0; j < n - 1 - i; j++) {\n"
               "            if (a[j] > a[j + 1]) {\n                int t = a[j];\n                a[j] = a[j + 1];\n"
               "                a[j + 1] = t;\n            }\n        }\n    }\n}",
               "Bubble sort compares neighbors and swaps them when they are out of order; after each pass the largest "
               "remaining value is at the end."),
    "insertion": ("void sort(int a[], int n) {\n    for (int i = 1; i < n; i++) {\n        int key = a[i], j = i - 1;\n"
                  "        while (j >= 0 && a[j] > key) {\n            a[j + 1] = a[j];\n            j--;\n        }\n"
                  "        a[j + 1] = key;\n    }\n}",
                  "Insertion sort takes each value in turn and shifts larger values right until it finds the value's place."),
    "selection": ("void sort(int a[], int n) {\n    for (int i = 0; i < n - 1; i++) {\n        int min = i;\n"
                  "        for (int j = i + 1; j < n; j++) {\n            if (a[j] < a[min]) {\n                min = j;\n"
                  "            }\n        }\n        int t = a[i];\n        a[i] = a[min];\n        a[min] = t;\n    }\n}",
                  "Selection sort finds the smallest remaining value and swaps it into the next position."),
    "merge": ("void merge_sort(int a[], int tmp[], int lo, int hi) {\n    if (hi - lo < 2) {\n        return;\n    }\n"
              "    int mid = (lo + hi) / 2;\n    merge_sort(a, tmp, lo, mid);\n    merge_sort(a, tmp, mid, hi);\n"
              "    int i = lo, j = mid, k = lo;\n    while (i < mid && j < hi) {\n        tmp[k++] = a[i] <= a[j] ? a[i++] : a[j++];\n"
              "    }\n    while (i < mid) {\n        tmp[k++] = a[i++];\n    }\n    while (j < hi) {\n        tmp[k++] = a[j++];\n"
              "    }\n    for (k = lo; k < hi; k++) {\n        a[k] = tmp[k];\n    }\n}",
              "Merge sort splits the array in half, sorts each half recursively and merges the two sorted halves."),
    "quick": ("void quick_sort(int a[], int lo, int hi) {\n    if (lo >= hi) {\n        return;\n    }\n    int pivot = a[hi], i = lo;\n"
              "    for (int j = lo; j < hi; j++) {\n        if (a[j] < pivot) {\n            int t = a[i];\n            a[i] = a[j];\n"
              "            a[j] = t;\n            i++;\n        }\n    }\n    int t = a[i];\n    a[i] = a[hi];\n    a[hi] = t;\n"
              "    quick_sort(a, lo, i - 1);\n    quick_sort(a, i + 1, hi);\n}",
              "Quick sort puts every value smaller than the pivot (the last element) before it, then sorts both sides recursively."),
}
PRINT_ARRAY = ("void print_array(const char *label, const int a[], int n) {\n    printf(\"%s:\", label);\n"
               "    for (int i = 0; i < n; i++) {\n        printf(\" %d\", a[i]);\n    }\n    printf(\"\\n\");\n}")


def algo_sort():
    algo = pick(*SORTS)
    a = [R.randint(-20, 99) for _ in range(R.randint(5, 10))]
    n = len(a)
    fn, how = SORTS[algo]
    call = {"merge": "int tmp[n];\n    merge_sort(a, tmp, 0, n);", "quick": "quick_sort(a, 0, n - 1);"}.get(algo, "sort(a, n);")
    code = (fn + "\n\n" + PRINT_ARRAY + f"\n\nint main(void) {{\n    int a[] = {braces([str(x) for x in a])};\n"
            f"    int n = sizeof(a) / sizeof(a[0]);\n"
            f"    print_array(\"Before\", a, n);\n    {call}\n    print_array(\"After\", a, n);\n    return 0;\n}}")
    out = "Before: " + " ".join(map(str, a)) + "\nAfter: " + " ".join(map(str, sorted(a))) + "\n"
    nums = names_list([str(x) for x in a])
    cap = pick(f"Sort {nums} with {algo} sort.", f"Use {algo} sort to put {nums} in ascending order.",
               f"{algo.capitalize()} sort the array {nums} and print it before and after.",
               f"Implement {algo} sort and test it on {nums}.",
               f"Write {algo} sort and use it on the array {nums}.")
    plan = [f"Write the {algo} sort function.", "Print the array before sorting.", "Sort it and print it again."]
    return cap, code, out, plan, how + " The array is printed before and after.", ("sort", algo, n)


def algo_binary():
    a = sorted(R.sample(range(1, 100), R.randint(5, 12)))
    v = R.choice(a) if R.random() < 0.7 else R.choice([x for x in range(1, 100) if x not in a])
    rec, n = R.random() < 0.4, len(a)
    if rec:
        fn = ("int search(const int a[], int lo, int hi, int key) {\n    if (lo > hi) {\n        return -1;\n    }\n"
              "    int mid = lo + (hi - lo) / 2;\n    if (a[mid] == key) {\n        return mid;\n    }\n"
              "    return a[mid] < key ? search(a, mid + 1, hi, key) : search(a, lo, mid - 1, key);\n}")
        call = f"search(a, 0, n - 1, {v})"
    else:
        fn = ("int search(const int a[], int n, int key) {\n    int lo = 0, hi = n - 1;\n    while (lo <= hi) {\n"
              "        int mid = lo + (hi - lo) / 2;\n        if (a[mid] == key) {\n            return mid;\n        }\n"
              "        if (a[mid] < key) {\n            lo = mid + 1;\n        } else {\n            hi = mid - 1;\n        }\n"
              "    }\n    return -1;\n}")
        call = f"search(a, n, {v})"
    code = (fn + f"\n\nint main(void) {{\n    int a[] = {braces([str(x) for x in a])};\n"
            f"    int n = sizeof(a) / sizeof(a[0]);\n    int index = {call};\n"
            f"    if (index >= 0) {{\n        printf(\"Found {v} at index %d\\n\", index);\n    }} else {{\n"
            f"        printf(\"{v} is not in the array\\n\");\n    }}\n    return 0;\n}}")
    out = f"Found {v} at index {a.index(v)}\n" if v in a else f"{v} is not in the array\n"
    nums, kind = names_list([str(x) for x in a]), "recursive" if rec else "iterative"
    cap = pick(f"Use {kind} binary search to find {v} in the sorted array {nums}.",
               f"Binary search ({kind}) for {v} in {nums}.",
               f"Write a {kind} binary search and look for {v} in {nums}.")
    plan = ["Keep a range lo..hi that could hold the key.",
            "Compare the key with the middle element and keep the half that could still hold it.",
            "Return the index when found, or -1 when the range is empty.", f"Search for {v} and print the result."]
    expl = (f"Binary search needs a sorted array. Each step halves the range, "
            f"{'by calling itself on one half' if rec else 'inside a while loop'}, and mid is computed as "
            "lo + (hi - lo) / 2 to avoid overflow.")
    return cap, code, out, plan, expl, ("binary", kind, n)


def algo_hanoi():
    n = R.randint(1, 4)
    src, aux, dst = pick(("A", "B", "C"), ("L", "M", "R"))
    moves = []

    def hanoi(k, s, d, x):
        if k:
            hanoi(k - 1, s, x, d)
            moves.append(f"Move disk {k} from {s} to {d}")
            hanoi(k - 1, x, d, s)

    hanoi(n, src, dst, aux)
    code = ("void hanoi(int n, char from, char to, char via) {\n    if (n == 0) {\n        return;\n    }\n"
            "    hanoi(n - 1, from, via, to);\n    printf(\"Move disk %d from %c to %c\\n\", n, from, to);\n"
            f"    hanoi(n - 1, via, to, from);\n}}\n\nint main(void) {{\n    hanoi({n}, '{src}', '{dst}', '{aux}');\n"
            f"    printf(\"Moves: %d\\n\", (1 << {n}) - 1);\n    return 0;\n}}")
    out = "".join(m + "\n" for m in moves) + f"Moves: {2 ** n - 1}\n"
    disks = f"{n} disk{'s' if n > 1 else ''}"
    cap = pick(f"Solve the Towers of Hanoi for {disks} from peg {src} to peg {dst}.",
               f"Tower of Hanoi, {disks}, {src} to {dst} via {aux}.",
               f"Print the moves to transfer {disks} from {src} to {dst} using {aux} (Tower of Hanoi).")
    plan = ["Move n - 1 disks out of the way onto the spare peg.", "Move the largest disk to the target.",
            "Move the n - 1 disks from the spare peg onto it.", "Print the total number of moves, 2^n - 1."]
    expl = "The recursion moves the smaller disks aside, moves the largest disk, and moves the smaller disks back on top."
    return cap, code, out, plan, expl, ("hanoi", n, src)


def t_algorithms():
    """Named sorting algorithms, binary search (iterative or recursive) and the Towers of Hanoi."""
    cap, code, out, plan, expl, sig = pick(algo_sort, algo_sort, algo_sort, algo_binary, algo_hanoi)()
    return cap, ["stdio.h"], code, expl, plan, "", out, sig

# ----------------------------------------------------------------------------- tasks with a modifier ("but skip the first")
# A familiar task changed by one condition. The plan says how the condition changes the loop, and whole task-and-modifier
# combinations are held out, so the test shows whether the model combines a task and a modifier it learned separately.
MOD_SENTENCES = ["learning c is fun", "practice makes code better", "every loop needs an end", "pointers point to memory",
             "arrays start at index zero", "the compiler reads every line", "small steps make big programs",
             "a function does one job", "strings end with a null character", "test your code with many inputs",
             "keep each function short", "read the error message first"]


def mod_array():
    """Values in the caption; print, reverse, sum, count, largest or smallest, changed by one modifier."""
    op = pick("print", "reverse", "sum", "sum", "count", "largest", "smallest")
    mods = ["skip_first", "skip_last", "even", "odd", "positive", "greater", "multiple", "except", "even_index"]
    if op == "count":
        mods = [m for m in mods if m not in ("skip_first", "skip_last")]   # "count all but the first" is just n - 1
    mod = R.choice(mods)
    vals = [R.randint(-20, 99) for _ in range(R.randint(5, 9))]
    k = R.randint(3, 5) if mod == "multiple" else R.randint(10, 60)
    x = R.choice(vals)
    if mod == "except":
        vals[R.randrange(len(vals))] = x                  # the excluded value often appears more than once
    idx = list(range(len(vals)))
    if mod == "skip_first":
        idx = idx[1:]
    elif mod == "skip_last":
        idx = idx[:-1]
    test = {"even": (lambda i, v: v % 2 == 0, "values[i] % 2 == 0", "only the even values", "the even values"),
            "odd": (lambda i, v: v % 2 != 0, "values[i] % 2 != 0", "only the odd values", "the odd values"),
            "positive": (lambda i, v: v > 0, "values[i] > 0", "only the positive values", "the positive values"),
            "greater": (lambda i, v: v > k, f"values[i] > {k}", f"only the values greater than {k}",
                        f"the values greater than {k}"),
            "multiple": (lambda i, v: v % k == 0, f"values[i] % {k} == 0", f"only the multiples of {k}",
                         f"the multiples of {k}"),
            "except": (lambda i, v: v != x, f"values[i] != {x}", f"ignoring every {x}", None),
            "even_index": (lambda i, v: i % 2 == 0, "i % 2 == 0", "only the values at even positions (0, 2, 4, ...)",
                           None)}.get(mod)
    chosen = [vals[i] for i in idx if test is None or test[0](i, vals[i])]
    if op in ("largest", "smallest", "sum", "print", "reverse") and not chosen:
        return None                                       # keep every request meaningful
    nums = names_list([str(v) for v in vals])
    lo = "1" if mod == "skip_first" else "0"
    hi = "count - 1" if mod == "skip_last" else "count"
    if op == "reverse":
        top = "count - 2" if mod == "skip_last" else "count - 1"
        bottom = "1" if mod == "skip_first" else "0"
        loop_head = f"for (int i = {top}; i >= {bottom}; i--)"
        order = chosen[::-1]
    else:
        loop_head = f"for (int i = {lo}; i < {hi}; i++)"
        order = chosen
    cond = test[1] if test else None
    pre, inner, post = "", [], ""
    if op in ("print", "reverse"):
        label = "Values" if op == "print" else "Reversed"
        pre = f"    printf(\"{label}:\");\n"
        inner = ["printf(\" %d\", values[i]);"]
        post = "    printf(\"\\n\");\n"
        out = f"{label}:" + "".join(f" {v}" for v in order) + "\n"
    elif op == "sum":
        pre, inner = "    int sum = 0;\n", ["sum += values[i];"]
        post, out = "    printf(\"Sum: %d\\n\", sum);\n", f"Sum: {sum(chosen)}\n"
    elif op == "count":
        pre, inner = "    int matches = 0;\n", ["matches++;"]
        post, out = "    printf(\"Count: %d\\n\", matches);\n", f"Count: {len(chosen)}\n"
    else:
        word, cmp, best = ("Largest", ">", max) if op == "largest" else ("Smallest", "<", min)
        var = op
        pre = f"    int {var} = 0, found = 0;\n"
        inner = [f"if (!found || values[i] {cmp} {var}) {{", f"    {var} = values[i];", "    found = 1;", "}"]
        post = f"    printf(\"{word}: %d\\n\", {var});\n"
        out = f"{word}: {best(chosen)}\n"
    if cond:
        body = f"        if ({cond}) {{\n" + "".join(f"            {l}\n" for l in inner) + "        }\n"
    else:
        body = "".join(f"        {l}\n" for l in inner)
    code = (f"int main(void) {{\n    int values[] = {braces([str(v) for v in vals])};\n"
            f"    int count = sizeof(values) / sizeof(values[0]);\n{pre}    {loop_head} {{\n{body}    }}\n{post}"
            "    return 0;\n}")
    # the caption: the task, then the modifier (as a clause, or as an adjective when it reads naturally)
    task_txt = {"print": "Print the values", "reverse": "Print the values in reverse order", "sum": "Find the sum of the values",
                "count": "Count the values", "largest": "Find the largest value", "smallest": "Find the smallest value"}[op]
    clause = {"skip_first": pick("but skip the first element", "skipping the first element", "leaving out the first one"),
              "skip_last": pick("but skip the last element", "skipping the last element", "leaving out the last one"),
              "except": pick(f"but ignore every {x}", f"leaving out every {x}"),
              "even_index": pick("but only at even positions (0, 2, 4, ...)", "using only the elements at even indexes")}.get(mod)
    if clause is None:
        clause = pick(f"but use {test[2]}", test[2], f"counting {test[3]} only")
        adj = test[3]
        if R.random() < 0.4:
            cap = {"print": f"Print {adj} in {nums}.", "reverse": f"Print {adj} in {nums} in reverse order.",
                   "sum": f"Find the sum of {adj} in {nums}.", "count": f"Count {adj} in {nums}.",
                   "largest": f"Find the largest of {adj} in {nums}.",
                   "smallest": f"Find the smallest of {adj} in {nums}."}[op]
        else:
            cap = f"{task_txt} in {nums}, {clause}."
    else:
        cap = pick(f"{task_txt} in {nums}, {clause}.", f"{task_txt} of the array {nums}, {clause}.")
    mod_step = {"skip_first": ("The first element is skipped, so the loop starts at index 1." if op != "reverse" else
                               "The first element is skipped, so the loop stops at index 1."),
                "skip_last": ("The last element is skipped, so the loop stops before count - 1." if op != "reverse" else
                              "The last element is skipped, so the loop starts at count - 2."),
                "even_index": "Only even positions count, so check i % 2 == 0."}.get(mod, f"Use a value only when {cond}.")
    op_step = {"print": "Print each value that is used, on one line.", "reverse": "Print each value that is used, from the end.",
               "sum": "Add each value that is used to sum.", "count": "Add 1 to matches for each value that is used.",
               "largest": "Keep the largest value that is used, with found marking the first one.",
               "smallest": "Keep the smallest value that is used, with found marking the first one."}[op]
    plan = ["Put the numbers in an array and get its length with sizeof.", mod_step, op_step,
            "Print the result." if op not in ("print", "reverse") else "End the line."]
    expl = (f"sizeof(values) / sizeof(values[0]) gives the number of elements, so the loop needs no typed-in count. "
            + {"skip_first": "Starting the loop at index 1 leaves out the first element." if op != "reverse" else
               "Stopping the backward loop at index 1 leaves out the first element.",
               "skip_last": "Stopping the loop before count - 1 leaves out the last element." if op != "reverse" else
               "Starting the backward loop at count - 2 leaves out the last element.",
               "even_index": "i % 2 == 0 is true at positions 0, 2, 4 and so on."}.get(
                mod, f"The if inside the loop uses a value only when {cond} is true.")
            + {"print": "", "reverse": " The loop runs from the end of the array to the start.",
               "sum": " Each used value is added to sum.", "count": " matches counts the values that pass.",
               "largest": " found makes the first used value the starting point.",
               "smallest": " found makes the first used value the starting point."}[op])
    return cap, ["stdio.h"], code, expl, plan, "", out, ("array", op, mod)


def mod_range():
    """'Print the numbers from 1 to 50, but only the multiples of 3': print, sum or count with one modifier."""
    # GUIDED EXAMPLE: every family works like this one. Read it once, and the other families are easy to follow.
    # Step 1: pick the task and its twist at random.
    op = pick("print", "sum", "count")                  # what to do with the numbers
    mod = pick("even", "odd", "multiple", "skip_multiple", "except", "reverse")   # the twist
    # Step 2: pick the values at random: the range a..b, the k in "multiples of k", the x in "except x".
    a = R.randint(1, 10)
    b = a + R.randint(10, 60)
    k = R.randint(3, 7)
    x = R.randint(a, b)
    nums = list(range(b, a - 1, -1)) if mod == "reverse" else list(range(a, b + 1))
    # Step 3: for each twist, (a Python test, the same test written in C, caption words, shorter caption words).
    test = {"even": (lambda v: v % 2 == 0, "n % 2 == 0", "only the even numbers", "the even numbers"),
            "odd": (lambda v: v % 2 != 0, "n % 2 != 0", "only the odd numbers", "the odd numbers"),
            "multiple": (lambda v: v % k == 0, f"n % {k} == 0", f"only the multiples of {k}", f"the multiples of {k}"),
            "skip_multiple": (lambda v: v % k != 0, f"n % {k} != 0", f"skipping the multiples of {k}", None),
            "except": (lambda v: v != x, f"n != {x}", f"except {x}", None)}.get(mod)
    # Step 4: Python works out which numbers the program must use, so the correct output is known in advance.
    chosen = [v for v in nums if test is None or test[0](v)]
    # Step 5: build the C code from small pieces: the loop line, what happens before, inside and after the loop.
    head = f"for (int n = {b}; n >= {a}; n--)" if mod == "reverse" else f"for (int n = {a}; n <= {b}; n++)"
    pre, inner, post = {"print": ("", "printf(\"%d \", n);", "    printf(\"\\n\");\n"),
                        "sum": ("    int sum = 0;\n", "sum += n;", "    printf(\"Sum: %d\\n\", sum);\n"),
                        "count": ("    int matches = 0;\n", "matches++;", "    printf(\"Count: %d\\n\", matches);\n")}[op]
    # The exact text the C program must print. --verify compiles the program and compares its output with this.
    out = {"print": "".join(f"{v} " for v in chosen) + "\n", "sum": f"Sum: {sum(chosen)}\n",
           "count": f"Count: {len(chosen)}\n"}[op]
    body = f"        if ({test[1]}) {{\n            {inner}\n        }}\n" if test else f"        {inner}\n"
    code = f"int main(void) {{\n{pre}    {head} {{\n{body}    }}\n{post}    return 0;\n}}"
    # Step 6: write the caption, in one of several wordings, so the model learns many ways of asking.
    span = f"from {a} to {b}"
    task_txt = {"print": f"Print the numbers {span}", "sum": f"Find the sum of the numbers {span}",
                "count": f"Count the numbers {span}"}[op]
    if mod == "reverse":
        cap = pick(f"{task_txt}, going backwards from {b}.", f"{task_txt} in reverse order.") if op == "print" else \
            pick(f"{task_txt}, counting down from {b} to {a}.", f"{task_txt} with a loop that runs from {b} down to {a}.")
    elif test[3] and R.random() < 0.4:
        cap = {"print": f"Print {test[3]} {span}.", "sum": f"Find the sum of {test[3]} {span}.",
               "count": f"Count {test[3]} {span}."}[op]
    else:
        clause = {"even": ["but only the even ones", "keeping only the even numbers"],
                  "odd": ["but only the odd ones", "keeping only the odd numbers"],
                  "multiple": [f"but only the multiples of {k}", f"keeping only the multiples of {k}"],
                  "skip_multiple": [f"but skip the multiples of {k}", f"skipping the multiples of {k}"],
                  "except": [f"but skip {x}", f"leaving out {x}"]}[mod]
        cap = f"{task_txt}, {R.choice(clause)}."
    # Step 7: the plan (numbered steps before the code) and the English explanation, using the same values.
    mod_step = (f"Run the loop from {b} down to {a}." if mod == "reverse"
                else f"Use n only when {test[1]}.")
    op_step = {"print": "Print each number that is used, then end the line.", "sum": "Add each number that is used to sum.",
               "count": "Add 1 to matches for each number that is used."}[op]
    plan = [f"Loop n from {a} to {b}." if mod != "reverse" else f"Start n at {b}.", mod_step, op_step]
    if op != "print":
        plan.append("Print the result.")
    expl = ((f"The loop starts at {b} and subtracts 1 each time, so the numbers come in reverse order."
             if mod == "reverse" else f"The if inside the loop keeps n only when {test[1]} is true.")
            + {"print": " Each kept number is printed with a space after it.", "sum": " Each kept number is added to sum.",
               "count": " matches counts the numbers that pass."}[op])
    # Step 8: return everything. The last item, the "signature", names the combination (here: a range, the task and
    # the twist). held_out() uses it to keep some combinations out of training, so the test can ask for them.
    return cap, ["stdio.h"], code, expl, plan, "", out, ("range", op, mod)


def mod_string():
    """'Count the vowels in "...", but not the letter e': count vowels or letters, or print, with one modifier."""
    op = pick("vowels", "letters", "print")
    mods = ["except", "first_n"] + (["no_spaces", "reverse"] if op == "print" else [])
    mod = R.choice(mods)
    text = R.choice(MOD_SENTENCES)
    letter = R.choice(sorted(set(text.replace(" ", "")) & set("aeiou" if op == "vowels" else string.ascii_lowercase)))
    n = R.randint(5, len(text) - 2)
    part = text[:n] if mod == "first_n" else text
    keep = lambda c: not (mod == "except" and c == letter) and not (mod == "no_spaces" and c == " ")
    if op == "vowels":
        chosen = [c for c in part if c in "aeiou" and keep(c)]
        out = f"Vowels: {len(chosen)}\n"
    elif op == "letters":
        chosen = [c for c in part if c.isalpha() and keep(c)]
        out = f"Letters: {len(chosen)}\n"
    else:
        chosen = [c for c in (part[::-1] if mod == "reverse" else part) if keep(c)]
        out = "".join(chosen) + "\n"
    headers = ["stdio.h"]
    if mod == "reverse":
        head = "for (int i = (int)strlen(text) - 1; i >= 0; i--)"
        headers.append("string.h")
    elif mod == "first_n":
        head = f"for (int i = 0; i < {n} && text[i] != '\\0'; i++)"
    else:
        head = "for (int i = 0; text[i] != '\\0'; i++)"
    checks = []
    if op == "vowels":
        checks.append("strchr(\"aeiou\", text[i]) != NULL")
        headers.append("string.h")
    elif op == "letters":
        checks.append("isalpha((unsigned char)text[i])")
        headers.append("ctype.h")
    if mod == "except":
        checks.append(f"text[i] != '{letter}'")
    if mod == "no_spaces":
        checks.append("text[i] != ' '")
    inner = {"vowels": "vowels++;", "letters": "letters++;", "print": "putchar(text[i]);"}[op]
    body = (f"        if ({' && '.join(checks)}) {{\n            {inner}\n        }}\n" if checks else f"        {inner}\n")
    pre = {"vowels": "    int vowels = 0;\n", "letters": "    int letters = 0;\n", "print": ""}[op]
    post = {"vowels": "    printf(\"Vowels: %d\\n\", vowels);\n", "letters": "    printf(\"Letters: %d\\n\", letters);\n",
            "print": "    putchar('\\n');\n"}[op]
    code = (f"int main(void) {{\n    const char *text = \"{text}\";\n{pre}    {head} {{\n{body}    }}\n{post}"
            "    return 0;\n}")
    task_txt = {"vowels": f"Count the vowels in \"{text}\"", "letters": f"Count the letters in \"{text}\"",
                "print": f"Print \"{text}\""}[op]
    clause = {"except": pick(f"but not the letter {letter}", f"ignoring the letter {letter}", f"except {letter}"),
              "first_n": pick(f"but only in the first {n} characters", f"looking only at the first {n} characters"),
              "no_spaces": pick("without the spaces", "but leave out the spaces"),
              "reverse": pick("backwards", "in reverse order", "from the last character to the first")}[mod]
    cap = f"{task_txt} {clause}." if mod == "reverse" or (mod == "no_spaces" and "without" in clause) else f"{task_txt}, {clause}."
    mod_step = {"except": f"Leave out the letter {letter}: check text[i] != '{letter}'.",
                "first_n": f"Look only at the first {n} characters: stop the loop at i == {n}.",
                "no_spaces": "Leave out spaces: check text[i] != ' '.",
                "reverse": "Go backwards: start at strlen(text) - 1 and stop after index 0."}[mod]
    op_step = {"vowels": "Add 1 to vowels when strchr finds the character in \"aeiou\".",
               "letters": "Add 1 to letters when isalpha() says the character is a letter.",
               "print": "Print each character that is kept with putchar(), then a newline."}[op]
    plan = ["Store the sentence in text.", mod_step, op_step] + ([] if op == "print" else ["Print the count."])
    expl = ({"except": f"The extra check text[i] != '{letter}' leaves every {letter} out.",
             "first_n": f"The condition i < {n} stops the loop after the first {n} characters.",
             "no_spaces": "The check text[i] != ' ' leaves the spaces out.",
             "reverse": "The loop starts at the last character, strlen(text) - 1, and moves down to index 0."}[mod]
            + {"vowels": " strchr returns NULL when the character is not one of aeiou.",
               "letters": " isalpha() is true for letters, so spaces are not counted.",
               "print": " putchar() prints one character at a time."}[op])
    return cap, headers, code, expl, plan, "", out, ("string", op, mod)


def t_modified():
    """A familiar task with one modifier, on an array, a range of numbers or a sentence."""
    out = pick(mod_array, mod_array, mod_range, mod_string)()
    return None if out is None else out[:7] + (("mod",) + out[7],)


# ----------------------------------------------------------------------------- more data structures and algorithms
def int_list(vals):
    return names_list([str(v) for v in vals])


def ordinal(k):
    return f"{k}{'st' if k == 1 else 'nd' if k == 2 else 'rd' if k == 3 else 'th'}"


def rand_edges(n, m):
    """m distinct undirected edges (a < b) on nodes 0..n-1."""
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    return sorted(R.sample(pairs, min(m, len(pairs))))


INTERVAL_CODE = ("struct Interval {\n    int start, end;\n};\n\n"
                 "int by_start(const void *a, const void *b) {\n    const struct Interval *x = a, *y = b;\n"
                 "    return x->start - y->start;\n}")
MERGE_LOOP = ("    int last = 0;\n    for (int i = 1; i < count; i++) {\n        if (list[i].start <= list[last].end) {\n"
              "            if (list[i].end > list[last].end) {\n                list[last].end = list[i].end;\n            }\n"
              "        } else {\n            last++;\n            list[last] = list[i];\n        }\n    }\n")


def t_intervals():
    """Merge overlapping intervals, check for any overlap, or find the total length covered."""
    task = pick("merge", "merge", "overlap", "covered")
    k = R.randint(3, 6)
    ends = R.sample(range(0, 60), 2 * k)                  # all endpoints differ, so touching never happens
    ivs = [tuple(sorted(ends[2 * i:2 * i + 2])) for i in range(k)]
    if task == "overlap" and R.random() < 0.5:            # about half the checks have no overlap at all
        pts = sorted(ends)
        ivs = [(pts[2 * i], pts[2 * i + 1]) for i in range(k)]
        R.shuffle(ivs)
    srt = sorted(ivs)
    merged = []
    for s, e in srt:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    txt = names_list([f"[{s}, {e}]" for s, e in ivs])
    head = ("    struct Interval list[] = {" + ", ".join(f"{{{s}, {e}}}" for s, e in ivs) + "};\n"
            "    int count = sizeof(list) / sizeof(list[0]);\n    qsort(list, count, sizeof(list[0]), by_start);\n")
    if task == "merge":
        body = (MERGE_LOOP + "    printf(\"Merged:\");\n    for (int i = 0; i <= last; i++) {\n"
                "        printf(\" [%d, %d]\", list[i].start, list[i].end);\n    }\n    printf(\"\\n\");\n")
        out = "Merged:" + "".join(f" [{s}, {e}]" for s, e in merged) + "\n"
        cap = pick(f"Merge the overlapping intervals {txt}.", f"Given the intervals {txt}, merge the ones that overlap.",
                   f"Combine overlapping ranges in {txt} and print the merged intervals.")
        steps = ["Walk through them, extending the last merged interval while the next one starts before it ends.",
                 "Otherwise start a new merged interval.", "Print the merged intervals."]
        expl = ("After sorting by start, an interval overlaps the last merged one exactly when it starts before that "
                "one ends, so a single pass merges everything. The merged intervals are kept at the front of list.")
    elif task == "covered":
        body = (MERGE_LOOP + "    int total = 0;\n    for (int i = 0; i <= last; i++) {\n"
                "        total += list[i].end - list[i].start;\n    }\n    printf(\"Covered length: %d\\n\", total);\n")
        out = f"Covered length: {sum(e - s for s, e in merged)}\n"
        cap = pick(f"Find the total length covered by the intervals {txt}.",
                   f"How much of the number line do {txt} cover together? Count overlaps once.")
        steps = ["Merge overlapping intervals in one pass.", "Add up end - start of the merged intervals.", "Print the total."]
        expl = ("Merging first means an overlapping stretch is counted once; the covered length is then the sum of "
                "the merged intervals' lengths.")
    else:
        body = ("    int overlap = 0;\n    for (int i = 1; i < count; i++) {\n        if (list[i].start < list[i - 1].end) {\n"
                "            overlap = 1;\n        }\n    }\n    printf(\"Overlap: %s\\n\", overlap ? \"yes\" : \"no\");\n")
        out = f"Overlap: {'yes' if any(srt[i][0] < srt[i - 1][1] for i in range(1, k)) else 'no'}\n"
        cap = pick(f"Do any of the intervals {txt} overlap?", f"Check whether the meetings {txt} (start, end) overlap.",
                   f"Can one person attend all the meetings {txt}? Check for overlaps.")
        steps = ["Compare each interval with the one before it.", "If it starts before the previous one ends, they overlap.",
                 "Print yes or no."]
        expl = "Once the intervals are sorted by start, only neighbors need comparing: any overlap shows up between two neighbors."
    code = INTERVAL_CODE + "\n\nint main(void) {\n" + head + body + "    return 0;\n}"
    plan = ["Store the intervals in an array of struct Interval.", "Sort them by start with qsort."] + steps
    return cap, ["stdio.h", "stdlib.h"], code, expl, plan, "", out, ("intervals", task, tuple(ivs))


PALINDROMES = ["racecar", "level", "radar", "noon", "refer", "madam", "civic", "rotor", "stats", "kayak", "deified",
               "repaper", "tenet", "minim"]
NOT_PALINDROMES = ["rocket", "pointer", "stack", "queue", "window", "binary", "circle", "banana", "letter", "matrix",
                   "compile", "rotate", "summer", "radix"]


def t_two_pointers():
    """Pair with a given sum in a sorted array, palindrome check, or removing duplicates from a sorted array."""
    task = pick("pair", "pair", "palindrome", "dedupe")
    if task == "pair":
        a = sorted(R.sample(range(1, 60), R.randint(6, 10)))
        t = sum(R.sample(a, 2)) if R.random() < 0.7 else R.randint(10, 110)
        lo, hi, found = 0, len(a) - 1, None
        while lo < hi:
            s = a[lo] + a[hi]
            if s == t:
                found = (a[lo], a[hi])
                break
            lo, hi = (lo + 1, hi) if s < t else (lo, hi - 1)
        code = (f"int main(void) {{\n    int a[] = {braces([str(x) for x in a])};\n    int count = sizeof(a) / sizeof(a[0]);\n"
                f"    int target = {t}, lo = 0, hi = count - 1;\n    while (lo < hi) {{\n        int sum = a[lo] + a[hi];\n"
                "        if (sum == target) {\n            printf(\"Pair: %d + %d = %d\\n\", a[lo], a[hi], target);\n"
                "            return 0;\n        }\n        if (sum < target) {\n            lo++;\n        } else {\n"
                "            hi--;\n        }\n    }\n    printf(\"No pair adds up to %d\\n\", target);\n    return 0;\n}")
        out = f"Pair: {found[0]} + {found[1]} = {t}\n" if found else f"No pair adds up to {t}\n"
        cap = pick(f"Find two numbers in the sorted array {int_list(a)} that add up to {t}.",
                   f"Use two pointers to find a pair with sum {t} in {int_list(a)}.",
                   f"In {int_list(a)} (sorted), is there a pair that sums to {t}? Use two pointers.")
        plan = ["Start lo at the first element and hi at the last.", "If a[lo] + a[hi] is the target, print the pair.",
                "If the sum is too small, move lo right; if too big, move hi left.", "Stop when lo meets hi: no pair."]
        expl = ("Because the array is sorted, moving lo right makes the sum bigger and moving hi left makes it smaller, "
                "so each step rules out one element and the search takes a single pass.")
        sig = ("pair", tuple(a), t)
    elif task == "palindrome":
        w = R.choice(PALINDROMES if R.random() < 0.5 else NOT_PALINDROMES)
        code = ("int main(void) {\n    const char *word = \"" + w + "\";\n    int i = 0, j = (int)strlen(word) - 1, same = 1;\n"
                "    while (i < j) {\n        if (word[i] != word[j]) {\n            same = 0;\n            break;\n        }\n"
                "        i++;\n        j--;\n    }\n    printf(\"%s is %sa palindrome\\n\", word, same ? \"\" : \"not \");\n"
                "    return 0;\n}")
        out = f"{w} is {'' if w == w[::-1] else 'not '}a palindrome\n"
        cap = pick(f"Check whether \"{w}\" is a palindrome using two pointers.",
                   f"Is {w} a palindrome? Compare characters from both ends.",
                   f"Use two indexes moving toward each other to test if \"{w}\" reads the same backwards.")
        plan = ["Set i to the first character and j to the last.", "While i < j, compare word[i] and word[j].",
                "Stop at the first mismatch.", "Print whether it is a palindrome."]
        expl = "Each step compares one pair from the outside in; one mismatch is enough to say it is not a palindrome."
        return cap, ["stdio.h", "string.h"], code, expl, plan, "", out, ("palindrome", w)
    else:
        a = sorted(R.choice(range(1, 20)) for _ in range(R.randint(6, 11)))
        uniq = sorted(set(a))
        code = (f"int main(void) {{\n    int a[] = {braces([str(x) for x in a])};\n    int count = sizeof(a) / sizeof(a[0]);\n"
                "    int write = 1;\n    for (int read = 1; read < count; read++) {\n        if (a[read] != a[write - 1]) {\n"
                "            a[write] = a[read];\n            write++;\n        }\n    }\n    printf(\"Unique:\");\n"
                "    for (int i = 0; i < write; i++) {\n        printf(\" %d\", a[i]);\n    }\n"
                "    printf(\"\\nCount: %d\\n\", write);\n    return 0;\n}")
        out = "Unique:" + "".join(f" {x}" for x in uniq) + f"\nCount: {len(uniq)}\n"
        cap = pick(f"Remove the duplicates from the sorted array {int_list(a)} in place.",
                   f"Keep one copy of each value in {int_list(a)} (already sorted) and print them.",
                   f"Use a read pointer and a write pointer to remove repeated values from {int_list(a)}.")
        plan = ["Keep write = 1: a[0] always stays.", "Move read through the array.",
                "Copy a[read] to a[write] when it differs from the last kept value.", "Print the first write values."]
        expl = ("In a sorted array equal values are next to each other, so comparing with the last kept value is "
                "enough. read visits every element and write marks where the next unique value goes.")
        sig = ("dedupe", tuple(a))
    return cap, ["stdio.h"], code, expl, plan, "", out, sig


def t_sliding_window():
    """Best sum of k values in a row, every window sum, or the longest stretch with a sum at most a limit."""
    task = pick("best", "best", "sums", "longest")
    if task == "longest":
        a = [R.randint(1, 9) for _ in range(R.randint(6, 12))]
        limit = R.randint(8, 25)
        left = total = best = 0
        for right, x in enumerate(a):
            total += x
            while total > limit:
                total -= a[left]
                left += 1
            best = max(best, right - left + 1)
        code = (f"int main(void) {{\n    int a[] = {braces([str(x) for x in a])};\n    int count = sizeof(a) / sizeof(a[0]);\n"
                f"    int limit = {limit}, left = 0, sum = 0, best = 0;\n    for (int right = 0; right < count; right++) {{\n"
                "        sum += a[right];\n        while (sum > limit) {\n            sum -= a[left];\n            left++;\n"
                "        }\n        if (right - left + 1 > best) {\n            best = right - left + 1;\n        }\n    }\n"
                "    printf(\"Longest stretch with sum at most %d: %d\\n\", limit, best);\n    return 0;\n}")
        out = f"Longest stretch with sum at most {limit}: {best}\n"
        cap = pick(f"Find the longest run of consecutive values in {int_list(a)} whose sum is at most {limit}.",
                   f"Sliding window: longest part of {int_list(a)} with a total of {limit} or less.")
        plan = ["Grow the window by adding a[right].", f"While the sum is over {limit}, shrink it from the left.",
                "Keep the longest window seen.", "Print its length."]
        expl = ("All values are positive, so adding on the right only raises the sum and removing on the left only lowers "
                "it. Each element enters and leaves the window once.")
        return cap, ["stdio.h"], code, expl, plan, "", out, ("longest", tuple(a), limit)
    a = [R.randint(-10, 50) for _ in range(R.randint(6, 12))]
    k = R.randint(2, 4)
    sums = [sum(a[i:i + k]) for i in range(len(a) - k + 1)]
    start = (f"int main(void) {{\n    int a[] = {braces([str(x) for x in a])};\n    int count = sizeof(a) / sizeof(a[0]);\n"
             f"    int k = {k}, window = 0;\n    for (int i = 0; i < k; i++) {{\n        window += a[i];\n    }}\n")
    if task == "best":
        best = max(sums)
        code = (start + "    int best = window, best_start = 0;\n    for (int i = k; i < count; i++) {\n"
                "        window += a[i] - a[i - k];\n        if (window > best) {\n            best = window;\n"
                "            best_start = i - k + 1;\n        }\n    }\n"
                "    printf(\"Best sum of %d in a row: %d (from index %d)\\n\", k, best, best_start);\n    return 0;\n}")
        out = f"Best sum of {k} in a row: {best} (from index {sums.index(best)})\n"
        cap = pick(f"Find the largest sum of {k} consecutive values in {int_list(a)}.",
                   f"Use a sliding window of size {k} to find the best sum in {int_list(a)}.",
                   f"Which {k} neighboring elements of {int_list(a)} have the biggest total?")
        plan = [f"Add up the first {k} values.", "Slide the window: add the new value and subtract the one that leaves.",
                "Keep the best sum and where it starts.", "Print them."]
        expl = "Each slide changes the window by one value in and one out, so every window sum costs one step instead of k."
    else:
        code = (start + "    printf(\"Window sums: %d\", window);\n    for (int i = k; i < count; i++) {\n"
                "        window += a[i] - a[i - k];\n        printf(\" %d\", window);\n    }\n    printf(\"\\n\");\n"
                "    return 0;\n}")
        out = "Window sums: " + " ".join(map(str, sums)) + "\n"
        cap = pick(f"Print the sum of every {k} consecutive values in {int_list(a)}.",
                   f"Sliding window of size {k} over {int_list(a)}: print each window's sum.")
        plan = [f"Add up the first {k} values and print the sum.", "Slide the window one step at a time.",
                "Add the new value, subtract the one that leaves, and print the sum."]
        expl = "Keeping a running window sum avoids adding up k values again for every position."
    return cap, ["stdio.h"], code, expl, plan, "", out, (task, tuple(a), k)


TRIE_WORDS = ["car", "card", "care", "cart", "cat", "dog", "dot", "door", "do", "app", "apple", "apply", "ape", "tree",
              "trie", "trip", "try", "tea", "ten", "tent", "sun", "sung", "sure", "map", "mat", "math"]
TRIE_CODE = ("struct TrieNode {\n    struct TrieNode *child[26];\n    int words;\n"
             "    int end;\n};\n\nstruct TrieNode *new_node(void) {\n"
             "    return calloc(1, sizeof(struct TrieNode));\n}\n\nvoid insert(struct TrieNode *root, const char *word) {\n"
             "    struct TrieNode *node = root;\n    for (int i = 0; word[i] != '\\0'; i++) {\n        int c = word[i] - 'a';\n"
             "        if (node->child[c] == NULL) {\n            node->child[c] = new_node();\n        }\n"
             "        node = node->child[c];\n        node->words++;\n    }\n    node->end = 1;\n}\n\n"
             "struct TrieNode *walk(struct TrieNode *root, const char *text) {\n    struct TrieNode *node = root;\n"
             "    for (int i = 0; text[i] != '\\0' && node != NULL; i++) {\n        node = node->child[text[i] - 'a'];\n"
             "    }\n    return node;\n}")


def t_trie():
    """Insert words into a trie, then search for words or count the words with a prefix."""
    task = pick("search", "prefix")
    words = R.sample(TRIE_WORDS, R.randint(3, 6))
    quoted = lambda ws: ", ".join(f'"{w}"' for w in ws)
    if task == "search":
        pool = sorted({w for w in TRIE_WORDS if w not in words} | {w[:-1] for w in words if len(w) > 2} - set(words))
        queries = R.sample(words, R.randint(1, min(2, len(words)))) + R.sample(pool, R.randint(1, 2))
        R.shuffle(queries)
        use = ("    const char *queries[] = {" + quoted(queries) + "};\n"
               "    int num_queries = sizeof(queries) / sizeof(queries[0]);\n    for (int i = 0; i < num_queries; i++) {\n"
               "        struct TrieNode *node = walk(root, queries[i]);\n"
               "        printf(\"%s: %s\\n\", queries[i], node != NULL && node->end ? \"found\" : \"not found\");\n    }\n")
        out = "".join(f"{q}: {'found' if q in words else 'not found'}\n" for q in queries)
        cap = pick(f"Insert {names_list(words)} into a trie, then search for {names_list(queries)}.",
                   f"Build a trie from the words {names_list(words)} and check whether {names_list(queries)} are in it.")
        steps = ["For each query, follow its letters down the trie.", "It is found only if the path exists and ends at a word."]
        expl = ("A prefix of a stored word also has a path in the trie, so the end flag is what tells a whole word "
                "from a prefix.")
    else:
        options = sorted({w[:R.randint(1, 2)] for w in words} | {R.choice("bxz")})
        prefixes = R.sample(options, R.randint(1, min(3, len(options))))
        use = ("    const char *prefixes[] = {" + quoted(prefixes) + "};\n"
               "    int num_prefixes = sizeof(prefixes) / sizeof(prefixes[0]);\n    for (int i = 0; i < num_prefixes; i++) {\n"
               "        struct TrieNode *node = walk(root, prefixes[i]);\n"
               "        printf(\"Words starting with \\\"%s\\\": %d\\n\", prefixes[i], node != NULL ? node->words : 0);\n    }\n")
        out = "".join(f"Words starting with \"{p}\": {sum(w.startswith(p) for w in words)}\n" for p in prefixes)
        cap = pick(f"Store {names_list(words)} in a trie and count the words that start with {names_list(prefixes)}.",
                   f"Use a trie of {names_list(words)} to count how many words begin with each prefix: {names_list(prefixes)}.")
        steps = ["Each node counts the words that pass through it.", "Walk down each prefix and print that count (0 if the path stops)."]
        expl = ("insert() adds 1 to words on every node it passes, so the node at the end of a prefix knows how many "
                "stored words share that prefix.")
    code = (TRIE_CODE + "\n\nint main(void) {\n    const char *words[] = {" + quoted(words) + "};\n"
            "    int count = sizeof(words) / sizeof(words[0]);\n    struct TrieNode *root = new_node();\n"
            "    for (int i = 0; i < count; i++) {\n        insert(root, words[i]);\n    }\n" + use
            + "    return 0;\n}")
    plan = ["Define a trie node with 26 children, a word count and an end flag.",
            "Insert every word letter by letter, creating nodes as needed."] + steps
    return cap, ["stdio.h", "stdlib.h"], code, expl, plan, "", out, ("trie", task, tuple(words))


def t_coloring():
    """Two-coloring (is the graph bipartite?) with BFS, or greedy coloring in node order."""
    task = pick("bipartite", "bipartite", "greedy")
    n = R.randint(4, 7)
    edges = rand_edges(n, R.randint(n - 1, n + 2))
    adj = [[0] * n for _ in range(n)]
    for a, b in edges:
        adj[a][b] = adj[b][a] = 1
    etxt = names_list([f"{a}-{b}" for a, b in edges])
    head = (f"#define N {n}\n\nint adj[N][N];\nint color[N];\n\nint main(void) {{\n"
            f"    int edges[][2] = {{{', '.join(f'{{{a}, {b}}}' for a, b in edges)}}};\n"
            "    int num_edges = sizeof(edges) / sizeof(edges[0]);\n    for (int i = 0; i < num_edges; i++) {\n"
            "        adj[edges[i][0]][edges[i][1]] = 1;\n        adj[edges[i][1]][edges[i][0]] = 1;\n    }\n")
    if task == "bipartite":
        color, ok = [-1] * n, True
        for s in range(n):
            if not ok:
                break
            if color[s] != -1:
                continue
            color[s], queue, h = 0, [s], 0
            while h < len(queue) and ok:
                u = queue[h]
                h += 1
                for v in range(n):
                    if adj[u][v]:
                        if color[v] == -1:
                            color[v] = 1 - color[u]
                            queue.append(v)
                        elif color[v] == color[u]:
                            ok = False
        code = (head + "    for (int i = 0; i < N; i++) {\n        color[i] = -1;\n    }\n    int queue[N], ok = 1;\n"
                "    for (int s = 0; s < N && ok; s++) {\n        if (color[s] != -1) {\n            continue;\n        }\n"
                "        int head = 0, tail = 0;\n        color[s] = 0;\n        queue[tail++] = s;\n"
                "        while (head < tail && ok) {\n            int u = queue[head++];\n            for (int v = 0; v < N; v++) {\n"
                "                if (adj[u][v]) {\n                    if (color[v] == -1) {\n"
                "                        color[v] = 1 - color[u];\n                        queue[tail++] = v;\n"
                "                    } else if (color[v] == color[u]) {\n                        ok = 0;\n                    }\n"
                "                }\n            }\n        }\n    }\n    if (ok) {\n        printf(\"Two-colorable: yes\\nColors:\");\n"
                "        for (int i = 0; i < N; i++) {\n            printf(\" %d\", color[i]);\n        }\n        printf(\"\\n\");\n"
                "    } else {\n        printf(\"Two-colorable: no\\n\");\n    }\n    return 0;\n}")
        out = ("Two-colorable: yes\nColors:" + "".join(f" {c}" for c in color) + "\n") if ok else "Two-colorable: no\n"
        cap = pick(f"Is the graph with nodes 0 to {n - 1} and edges {etxt} bipartite? Color it with two colors using BFS.",
                   f"Check whether the undirected graph with edges {etxt} (nodes 0 to {n - 1}) can be colored with 2 colors.",
                   f"Two-color the graph with nodes 0 to {n - 1} and edges {etxt}, or report that it is not possible.")
        plan = ["Store the graph as an adjacency matrix.", "Start BFS from each uncolored node with color 0.",
                "Give each new neighbor the opposite color.", "If two neighbors get the same color, it is not two-colorable.",
                "Print the result and the colors."]
        expl = ("BFS colors the graph layer by layer with alternating colors. A conflict means an odd cycle, which no "
                "two-coloring can fix.")
        return cap, ["stdio.h"], code, expl, plan, "", out, ("bipartite", n, tuple(edges))
    color = []
    for u in range(n):
        used = {color[v] for v in range(u) if adj[u][v]}
        c = 0
        while c in used:
            c += 1
        color.append(c)
    code = (head + "    for (int u = 0; u < N; u++) {\n        int used[N] = {0};\n        for (int v = 0; v < u; v++) {\n"
            "            if (adj[u][v]) {\n                used[color[v]] = 1;\n            }\n        }\n        int c = 0;\n"
            "        while (used[c]) {\n            c++;\n        }\n        color[u] = c;\n        printf(\"Node %d: color %d\\n\", u, c);\n"
            "    }\n    return 0;\n}")
    out = "".join(f"Node {u}: color {c}\n" for u, c in enumerate(color))
    cap = pick(f"Greedily color the graph with nodes 0 to {n - 1} and edges {etxt}, so neighbors never share a color.",
               f"Give each node of the graph with edges {etxt} (nodes 0 to {n - 1}) the smallest color not used by its neighbors.")
    plan = ["Store the graph as an adjacency matrix.", "Go through the nodes in order.",
            "Mark the colors of the neighbors that already have one.", "Give the node the smallest unmarked color and print it."]
    expl = "Greedy coloring never gives two neighbors the same color, but it does not always use the fewest colors."
    return cap, ["stdio.h"], code, expl, plan, "", out, ("greedy", n, tuple(edges))


def t_grid_dp():
    """Paths through a grid moving right or down: count them, with blocked cells, or find the cheapest path."""
    task = pick("paths", "blocked", "min_sum", "min_sum")
    rows, cols = R.randint(2, 5), R.randint(2, 5)
    defs = f"#define ROWS {rows}\n#define COLS {cols}\n\n"
    if task == "min_sum":
        g = [[R.randint(1, 9) for _ in range(cols)] for _ in range(rows)]
        best = [[0] * cols for _ in range(rows)]
        for i in range(rows):
            for j in range(cols):
                prev = ([best[i - 1][j]] if i else []) + ([best[i][j - 1]] if j else [])
                best[i][j] = g[i][j] + (min(prev) if prev else 0)
        gtxt = ", ".join("(" + ", ".join(map(str, r)) + ")" for r in g)
        code = (defs + "int main(void) {\n    int grid[ROWS][COLS] = {"
                + ", ".join("{" + ", ".join(map(str, r)) + "}" for r in g) + "};\n    int best[ROWS][COLS];\n"
                "    for (int i = 0; i < ROWS; i++) {\n        for (int j = 0; j < COLS; j++) {\n"
                "            if (i == 0 && j == 0) {\n                best[i][j] = grid[i][j];\n            } else if (i == 0) {\n"
                "                best[i][j] = grid[i][j] + best[i][j - 1];\n            } else if (j == 0) {\n"
                "                best[i][j] = grid[i][j] + best[i - 1][j];\n            } else {\n"
                "                int up = best[i - 1][j], left = best[i][j - 1];\n"
                "                best[i][j] = grid[i][j] + (up < left ? up : left);\n            }\n        }\n    }\n"
                "    printf(\"Minimum path sum: %d\\n\", best[ROWS - 1][COLS - 1]);\n    return 0;\n}")
        out = f"Minimum path sum: {best[-1][-1]}\n"
        cap = pick(f"Find the minimum path sum from the top-left to the bottom-right of the grid with rows {gtxt}, moving only right or down.",
                   f"Grid rows {gtxt}: what is the cheapest path from the top-left corner to the bottom-right one (right or down moves)?")
        plan = ["best[i][j] is the cheapest path sum that ends at cell (i, j).", "The first row and column can only be reached one way.",
                "Every other cell adds its value to the cheaper of the cell above and the cell to the left.",
                "Print best[ROWS - 1][COLS - 1]."]
        expl = "A path into a cell comes from above or from the left, so the cheapest one extends the cheaper of those two."
        return cap, ["stdio.h"], code, expl, plan, "", out, ("min_sum", tuple(map(tuple, g)))
    cells = [(i, j) for i in range(rows) for j in range(cols) if (i, j) not in ((0, 0), (rows - 1, cols - 1))]
    blocked = sorted(R.sample(cells, R.randint(1, min(3, len(cells))))) if task == "blocked" else []
    p = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        for j in range(cols):
            if (i, j) in blocked:
                p[i][j] = 0
            elif i == 0 and j == 0:
                p[i][j] = 1
            else:
                p[i][j] = (p[i - 1][j] if i else 0) + (p[i][j - 1] if j else 0)
    if task == "paths":
        code = (defs + "int main(void) {\n    int paths[ROWS][COLS];\n    for (int i = 0; i < ROWS; i++) {\n"
                "        for (int j = 0; j < COLS; j++) {\n            if (i == 0 || j == 0) {\n                paths[i][j] = 1;\n"
                "            } else {\n                paths[i][j] = paths[i - 1][j] + paths[i][j - 1];\n            }\n        }\n"
                "    }\n    printf(\"Paths: %d\\n\", paths[ROWS - 1][COLS - 1]);\n    return 0;\n}")
        cap = pick(f"Count the paths from the top-left to the bottom-right of a {rows} x {cols} grid, moving only right or down.",
                   f"How many ways can you walk across a grid with {rows} rows and {cols} columns, moving right or down? Use 2D DP.")
        plan = ["paths[i][j] counts the ways to reach cell (i, j).", "Cells in the first row or column can be reached one way.",
                "Every other cell adds the ways from above and from the left.", "Print paths[ROWS - 1][COLS - 1]."]
        expl = "The last move into a cell is either down or right, so its count is the sum of the two cells it can come from."
        sig = ("paths", rows, cols)
    else:
        btxt = names_list([f"({i}, {j})" for i, j in blocked])
        code = (defs + "int main(void) {\n    int blocked[ROWS][COLS] = {{0}};\n"
                + "".join(f"    blocked[{i}][{j}] = 1;\n" for i, j in blocked)
                + "    int paths[ROWS][COLS];\n    for (int i = 0; i < ROWS; i++) {\n        for (int j = 0; j < COLS; j++) {\n"
                "            if (blocked[i][j]) {\n                paths[i][j] = 0;\n            } else if (i == 0 && j == 0) {\n"
                "                paths[i][j] = 1;\n            } else {\n                paths[i][j] = (i > 0 ? paths[i - 1][j] : 0) + "
                "(j > 0 ? paths[i][j - 1] : 0);\n            }\n        }\n    }\n"
                "    printf(\"Paths: %d\\n\", paths[ROWS - 1][COLS - 1]);\n    return 0;\n}")
        cap = pick(f"In a {rows} x {cols} grid with blocked cells {btxt} (row, column), count the paths from the top-left to the bottom-right moving right or down.",
                   f"Grid of {rows} rows and {cols} columns, cells {btxt} are walls: how many right/down paths cross it?")
        plan = ["Mark the blocked cells.", "paths[i][j] is 0 for a blocked cell and 1 for the start.",
                "Every other cell adds the ways from above and from the left.", "Print paths[ROWS - 1][COLS - 1]."]
        expl = "A blocked cell gets 0 ways, so no path count passes through it; the rest is the usual right/down sum."
        sig = ("blocked", rows, cols, tuple(blocked))
    return cap, ["stdio.h"], code, expl, plan, "", f"Paths: {p[-1][-1]}\n", sig


HEAP_PUSH_POP = ("#define CAPACITY 16\n\nint heap[CAPACITY];\nint size = 0;\n\nvoid swap(int *a, int *b) {\n    int t = *a;\n"
                 "    *a = *b;\n    *b = t;\n}\n\nvoid push(int value) {\n    int i = size++;\n    heap[i] = value;\n"
                 "    while (i > 0 && heap[(i - 1) / 2] > heap[i]) {\n        swap(&heap[(i - 1) / 2], &heap[i]);\n"
                 "        i = (i - 1) / 2;\n    }\n}\n\nint pop(void) {\n    int top = heap[0];\n    heap[0] = heap[--size];\n"
                 "    int i = 0;\n    while (1) {\n        int left = 2 * i + 1, right = left + 1, smallest = i;\n"
                 "        if (left < size && heap[left] < heap[smallest]) {\n            smallest = left;\n        }\n"
                 "        if (right < size && heap[right] < heap[smallest]) {\n            smallest = right;\n        }\n"
                 "        if (smallest == i) {\n            return top;\n        }\n        swap(&heap[i], &heap[smallest]);\n"
                 "        i = smallest;\n    }\n}")


def t_heap():
    """A min-heap priority queue (remove in order, k smallest, k-th largest) or heap sort."""
    task = pick("order", "smallest", "kth", "heapsort")
    a = [R.randint(-20, 99) for _ in range(R.randint(5, 10))]
    vals = braces([str(x) for x in a])
    fill = (f"int main(void) {{\n    int values[] = {vals};\n    int count = sizeof(values) / sizeof(values[0]);\n"
            "    for (int i = 0; i < count; i++) {\n        push(values[i]);\n    }\n")
    if task == "order":
        code = (HEAP_PUSH_POP + "\n\n" + fill + "    printf(\"Removed in order:\");\n    while (size > 0) {\n"
                "        printf(\" %d\", pop());\n    }\n    printf(\"\\n\");\n    return 0;\n}")
        out = "Removed in order:" + "".join(f" {x}" for x in sorted(a)) + "\n"
        cap = pick(f"Push {int_list(a)} into a min-heap priority queue, then remove them one by one.",
                   f"Use a priority queue (a binary min-heap) to take {int_list(a)} out smallest first.")
        steps = ["Pop until the heap is empty, printing each value."]
        expl = ("push() adds at the end and moves the value up while its parent is bigger; pop() moves the last value to "
                "the root and sinks it. Either way the smallest value stays at heap[0].")
        sig = ("order", tuple(a))
    elif task == "smallest":
        k = R.randint(2, min(4, len(a) - 1))
        code = (HEAP_PUSH_POP + "\n\n" + fill + f"    printf(\"The {k} smallest:\");\n    for (int i = 0; i < {k}; i++) {{\n"
                "        printf(\" %d\", pop());\n    }\n    printf(\"\\n\");\n    return 0;\n}")
        out = f"The {k} smallest:" + "".join(f" {x}" for x in sorted(a)[:k]) + "\n"
        cap = pick(f"Find the {k} smallest values in {int_list(a)} with a min-heap.",
                   f"Use a priority queue to print the {k} smallest of {int_list(a)}.")
        steps = [f"Pop {k} times and print each value."]
        expl = "Every pop() returns the smallest value left, so the first pops come out in increasing order."
        sig = ("smallest", tuple(a), k)
    elif task == "kth":
        k = R.randint(2, min(4, len(a)))
        code = (HEAP_PUSH_POP + f"\n\nint main(void) {{\n    int values[] = {vals};\n"
                f"    int count = sizeof(values) / sizeof(values[0]), k = {k};\n    for (int i = 0; i < count; i++) {{\n"
                "        push(values[i]);\n        if (size > k) {\n            pop();\n        }\n    }\n"
                f"    printf(\"{ordinal(k)} largest: %d\\n\", heap[0]);\n    return 0;\n}}")
        out = f"{ordinal(k)} largest: {sorted(a, reverse=True)[k - 1]}\n"
        cap = pick(f"Find the {ordinal(k)} largest value in {int_list(a)} using a min-heap of size {k}.",
                   f"Use a priority queue to get the {ordinal(k)} largest of {int_list(a)}.")
        steps = [f"After each push, pop when the heap holds more than {k} values.", "The root is now the answer."]
        expl = (f"The heap always keeps the {k} largest values seen so far; the smallest of them, at the root, is the "
                f"{ordinal(k)} largest.")
        sig = ("kth", tuple(a), k)
    else:
        code = ("void sift_down(int a[], int n, int i) {\n    while (1) {\n        int largest = i, left = 2 * i + 1, right = left + 1;\n"
                "        if (left < n && a[left] > a[largest]) {\n            largest = left;\n        }\n"
                "        if (right < n && a[right] > a[largest]) {\n            largest = right;\n        }\n"
                "        if (largest == i) {\n            return;\n        }\n        int t = a[i];\n        a[i] = a[largest];\n"
                "        a[largest] = t;\n        i = largest;\n    }\n}\n\nvoid heap_sort(int a[], int n) {\n"
                "    for (int i = n / 2 - 1; i >= 0; i--) {\n        sift_down(a, n, i);\n    }\n"
                "    for (int end = n - 1; end > 0; end--) {\n        int t = a[0];\n        a[0] = a[end];\n        a[end] = t;\n"
                "        sift_down(a, end, 0);\n    }\n}\n\n"
                f"int main(void) {{\n    int values[] = {vals};\n    int count = sizeof(values) / sizeof(values[0]);\n"
                "    heap_sort(values, count);\n    printf(\"Sorted:\");\n    for (int i = 0; i < count; i++) {\n"
                "        printf(\" %d\", values[i]);\n    }\n    printf(\"\\n\");\n    return 0;\n}")
        out = "Sorted:" + "".join(f" {x}" for x in sorted(a)) + "\n"
        cap = pick(f"Sort {int_list(a)} with heap sort.", f"Implement heap sort and use it on {int_list(a)}.")
        plan = ["Write sift_down() to move a value down a max-heap.", "Turn the array into a max-heap from the middle down.",
                "Swap the root (the largest) to the end, shrink the heap and sift down again.", "Print the sorted array."]
        expl = ("Building the max-heap puts the largest value at index 0; each swap moves it to its final place at the "
                "end, and sift_down() restores the heap for the rest.")
        return cap, ["stdio.h"], code, expl, plan, "", out, ("heapsort", tuple(a))
    plan = ["Write push() and pop() for a min-heap stored in an array.", "Push every value."] + steps
    return cap, ["stdio.h"], code, expl, plan, "", out, sig


HASH_CODE = ("#define SIZE 31\n\nint keys[SIZE], counts[SIZE], used[SIZE];\n\n"
             "/* The slot for key: start at its hash and step forward past other keys (linear probing). */\n"
             "int slot(int key) {\n    int i = ((key % SIZE) + SIZE) % SIZE;\n    while (used[i] && keys[i] != key) {\n"
             "        i = (i + 1) % SIZE;\n    }\n    return i;\n}\n\nvoid add(int key) {\n    int i = slot(key);\n"
             "    used[i] = 1;\n    keys[i] = key;\n    counts[i]++;\n}")


def t_hash():
    """A hash table with linear probing: look values up, count each value, or find the first repeat."""
    task = pick("lookup", "counts", "repeat")
    a = [R.randint(-20, 60) for _ in range(R.randint(6, 12))]
    if task != "lookup" and R.random() < 0.6:
        a[R.randrange(len(a))] = R.choice(a)
    vals = braces([str(x) for x in a])
    start = (HASH_CODE + f"\n\nint main(void) {{\n    int values[] = {vals};\n"
             "    int count = sizeof(values) / sizeof(values[0]);\n")
    if task == "lookup":
        qs = R.sample(a, R.randint(1, 2)) + R.sample([x for x in range(-20, 61) if x not in a], R.randint(1, 2))
        R.shuffle(qs)
        code = (start + "    for (int i = 0; i < count; i++) {\n        add(values[i]);\n    }\n"
                f"    int queries[] = {braces([str(q) for q in qs])};\n"
                "    int num_queries = sizeof(queries) / sizeof(queries[0]);\n    for (int i = 0; i < num_queries; i++) {\n"
                "        int s = slot(queries[i]);\n        if (used[s]) {\n"
                "            printf(\"%d: found %d time(s)\\n\", queries[i], counts[s]);\n        } else {\n"
                "            printf(\"%d: not found\\n\", queries[i]);\n        }\n    }\n    return 0;\n}")
        out = "".join(f"{q}: found {a.count(q)} time(s)\n" if q in a else f"{q}: not found\n" for q in qs)
        cap = pick(f"Put {int_list(a)} in a hash table and look up {int_list(qs)}.",
                   f"Use a hash table with linear probing to check whether {int_list(qs)} are among {int_list(a)}.")
        plan = ["Write slot() to find a key's place with linear probing.", "Add every value, counting repeats.",
                "For each query, check the slot it hashes to.", "Print found (with its count) or not found."]
        expl = ("slot() stops at the key itself or at an empty slot, so an empty slot means the key is not in the table. "
                "((key % SIZE) + SIZE) % SIZE keeps the index positive for negative keys.")
        sig = ("lookup", tuple(a), tuple(qs))
    elif task == "counts":
        code = (start + "    for (int i = 0; i < count; i++) {\n        add(values[i]);\n    }\n"
                "    for (int i = 0; i < count; i++) {\n        int s = slot(values[i]);\n        if (counts[s] > 0) {\n"
                "            printf(\"%d: %d\\n\", values[i], counts[s]);\n            counts[s] = 0;   /* print each value once */\n"
                "        }\n    }\n    return 0;\n}")
        seen, out = set(), ""
        for x in a:
            if x not in seen:
                seen.add(x)
                out += f"{x}: {a.count(x)}\n"
        cap = pick(f"Count how many times each value appears in {int_list(a)} using a hash table.",
                   f"Use a hash table to print each distinct value of {int_list(a)} with its count, in first-seen order.")
        plan = ["Add every value to the hash table, counting repeats.", "Go through the values again in order.",
                "Print a value's count the first time it is met, then set the count to 0."]
        expl = "Setting the count to 0 after printing makes later copies of the same value print nothing."
        sig = ("counts", tuple(a))
    else:
        first = next((x for i, x in enumerate(a) if x in a[:i]), None)
        code = (start + "    for (int i = 0; i < count; i++) {\n        int s = slot(values[i]);\n        if (used[s]) {\n"
                "            printf(\"First repeated value: %d\\n\", values[i]);\n            return 0;\n        }\n"
                "        add(values[i]);\n    }\n    printf(\"No value repeats\\n\");\n    return 0;\n}")
        out = f"First repeated value: {first}\n" if first is not None else "No value repeats\n"
        cap = pick(f"Find the first value that repeats in {int_list(a)} using a hash set.",
                   f"Which value of {int_list(a)} appears a second time first? Use a hash table.")
        plan = ["Go through the values in order.", "If a value is already in the table, print it and stop.",
                "Otherwise add it.", "If the loop ends, no value repeats."]
        expl = "Checking the table before adding means the first value found there is the first one seen twice."
        sig = ("repeat", tuple(a))
    return cap, ["stdio.h"], code, expl, plan, "", out, sig


def t_union_find():
    """Union-find: count the groups, answer 'are a and b connected?', or list the groups."""
    task = pick("groups", "connected", "list")
    n = R.randint(5, 9)
    pairs = [tuple(R.sample(range(n), 2)) for _ in range(R.randint(2, 6))]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    roots = [find(i) for i in range(n)]
    ptxt = names_list([f"{a}-{b}" for a, b in pairs])
    code = (f"#define N {n}\n\nint parent[N];\n\nint find(int x) {{\n    while (parent[x] != x) {{\n"
            "        parent[x] = parent[parent[x]];   /* path halving */\n        x = parent[x];\n    }\n    return x;\n}\n\n"
            "void unite(int a, int b) {\n    int ra = find(a), rb = find(b);\n    if (ra != rb) {\n        parent[rb] = ra;\n"
            "    }\n}\n\nint main(void) {\n    for (int i = 0; i < N; i++) {\n        parent[i] = i;\n    }\n"
            f"    int pairs[][2] = {{{', '.join(f'{{{a}, {b}}}' for a, b in pairs)}}};\n"
            "    int num_pairs = sizeof(pairs) / sizeof(pairs[0]);\n    for (int i = 0; i < num_pairs; i++) {\n"
            "        unite(pairs[i][0], pairs[i][1]);\n    }\n")
    if task == "groups":
        code += ("    int groups = 0;\n    for (int i = 0; i < N; i++) {\n        if (find(i) == i) {\n            groups++;\n"
                 "        }\n    }\n    printf(\"Groups: %d\\n\", groups);\n    return 0;\n}")
        out = f"Groups: {len(set(roots))}\n"
        cap = pick(f"Items 0 to {n - 1} are joined in pairs {ptxt}. Use union-find to count the groups.",
                   f"With union-find, how many connected groups do {n} nodes form after joining {ptxt}?")
        steps = ["Count the nodes that are their own root.", "Print the count."]
        sig = ("groups", n, tuple(pairs))
    elif task == "connected":
        qs = [tuple(R.sample(range(n), 2)) for _ in range(R.randint(1, 3))]
        code += (f"    int queries[][2] = {{{', '.join(f'{{{a}, {b}}}' for a, b in qs)}}};\n"
                 "    int num_queries = sizeof(queries) / sizeof(queries[0]);\n    for (int i = 0; i < num_queries; i++) {\n"
                 "        int a = queries[i][0], b = queries[i][1];\n"
                 "        printf(\"%d and %d: %s\\n\", a, b, find(a) == find(b) ? \"connected\" : \"not connected\");\n"
                 "    }\n    return 0;\n}")
        out = "".join(f"{a} and {b}: {'connected' if roots[a] == roots[b] else 'not connected'}\n" for a, b in qs)
        qtxt = names_list([f"{a} and {b}" for a, b in qs])
        cap = pick(f"Join nodes 0 to {n - 1} with the pairs {ptxt} using union-find, then check whether {qtxt} are connected.",
                   f"Union-find on {n} nodes with unions {ptxt}: are {qtxt} in the same group?")
        steps = ["For each question, compare the roots of the two nodes.", "Print connected or not connected."]
        sig = ("connected", n, tuple(pairs), tuple(qs))
    else:
        code += ("    for (int r = 0; r < N; r++) {\n        if (find(r) == r) {\n            printf(\"Group:\");\n"
                 "            for (int i = 0; i < N; i++) {\n                if (find(i) == r) {\n                    printf(\" %d\", i);\n"
                 "                }\n            }\n            printf(\"\\n\");\n        }\n    }\n    return 0;\n}")
        out = "".join("Group:" + "".join(f" {i}" for i in range(n) if roots[i] == r) + "\n" for r in range(n) if roots[r] == r)
        cap = pick(f"Use union-find to group nodes 0 to {n - 1} joined by {ptxt}, and print each group.",
                   f"After the unions {ptxt} on nodes 0 to {n - 1}, list the members of every group.")
        steps = ["For each root, print every node whose root it is."]
        sig = ("list", n, tuple(pairs))
    plan = ["Start with every node as its own parent.", "find() follows parents to the root; unite() links two roots.",
            "Unite every pair."] + steps
    expl = ("Two nodes are in the same group exactly when find() gives the same root. Path halving makes later "
            "finds shorter.")
    return cap, ["stdio.h"], code, expl, plan, "", out, sig


def t_topo_sort():
    """Order tasks with dependencies (Kahn's algorithm), or report a cycle."""
    n = R.randint(4, 7)
    order = list(range(n))
    R.shuffle(order)
    pos = {v: i for i, v in enumerate(order)}
    pairs = [(a, b) for a in range(n) for b in range(n) if a != b and pos[a] < pos[b]]
    edges = R.sample(pairs, R.randint(n - 1, min(len(pairs), n + 3)))
    if R.random() < 0.25:                                 # a cycle: some dependency also points back
        a, b = R.choice(edges)
        edges.append((b, a))
    edges.sort()
    indeg = [0] * n
    for a, b in edges:
        indeg[b] += 1
    queue = [i for i in range(n) if indeg[i] == 0]
    h = 0
    while h < len(queue):
        u = queue[h]
        h += 1
        for v in range(n):
            if (u, v) in edges:
                indeg[v] -= 1
                if indeg[v] == 0:
                    queue.append(v)
    out = ("Order:" + "".join(f" {v}" for v in queue) + "\n") if len(queue) == n else "Cycle: no order exists\n"
    etxt = names_list([f"{a} before {b}" for a, b in edges])
    code = (f"#define N {n}\n\nint adj[N][N], indegree[N];\n\nint main(void) {{\n"
            f"    int edges[][2] = {{{', '.join(f'{{{a}, {b}}}' for a, b in edges)}}};   /* a must come before b */\n"
            "    int num_edges = sizeof(edges) / sizeof(edges[0]);\n    for (int i = 0; i < num_edges; i++) {\n"
            "        adj[edges[i][0]][edges[i][1]] = 1;\n        indegree[edges[i][1]]++;\n    }\n"
            "    int queue[N], head = 0, tail = 0;\n    for (int i = 0; i < N; i++) {\n        if (indegree[i] == 0) {\n"
            "            queue[tail++] = i;\n        }\n    }\n    while (head < tail) {\n        int u = queue[head++];\n"
            "        for (int v = 0; v < N; v++) {\n            if (adj[u][v]) {\n                indegree[v]--;\n"
            "                if (indegree[v] == 0) {\n                    queue[tail++] = v;\n                }\n            }\n"
            "        }\n    }\n    if (tail < N) {\n        printf(\"Cycle: no order exists\\n\");\n    } else {\n"
            "        printf(\"Order:\");\n        for (int i = 0; i < N; i++) {\n            printf(\" %d\", queue[i]);\n        }\n"
            "        printf(\"\\n\");\n    }\n    return 0;\n}")
    cap = pick(f"Tasks 0 to {n - 1} have the rules {etxt}. Find an order with a topological sort.",
               f"Topologically sort the nodes 0 to {n - 1} of a directed graph with edges {etxt}, or report a cycle.",
               f"Use Kahn's algorithm to order tasks 0 to {n - 1} given that {etxt}.")
    plan = ["Store each rule as a directed edge and count the incoming edges of every node.",
            "Put the nodes with no incoming edges in a queue.",
            "Take nodes from the queue in order; removing a node lowers its neighbors' counts, and a count of 0 joins the queue.",
            "If every node was taken, print the order; otherwise there is a cycle."]
    expl = ("A node can go next once everything that must come before it is done, which is what an incoming count of "
            "0 means. Nodes on a cycle never reach 0, so the queue ends early.")
    return cap, ["stdio.h"], code, expl, plan, "", out, ("topo", n, tuple(edges))


def t_dijkstra():
    """Shortest distances in a small weighted graph (Dijkstra with an adjacency matrix)."""
    n = R.randint(4, 6)
    edges = [(a, b, R.randint(1, 9)) for a, b in rand_edges(n, R.randint(n - 1, n + 3))]
    s = R.randrange(n)
    target = R.choice([v for v in range(n) if v != s]) if R.random() < 0.5 else None
    INF = 10 ** 6
    w = [[0] * n for _ in range(n)]
    for a, b, c in edges:
        w[a][b] = w[b][a] = c
    dist, done = [INF] * n, [False] * n
    dist[s] = 0
    for _ in range(n):
        u = -1
        for i in range(n):
            if not done[i] and (u == -1 or dist[i] < dist[u]):
                u = i
        if dist[u] == INF:
            break
        done[u] = True
        for v in range(n):
            if w[u][v] and dist[u] + w[u][v] < dist[v]:
                dist[v] = dist[u] + w[u][v]
    etxt = names_list([f"{a}-{b} (weight {c})" for a, b, c in edges])
    show = (f"    if (dist[{target}] == INF) {{\n        printf(\"{target} cannot be reached from {s}\\n\");\n    }} else {{\n"
            f"        printf(\"Shortest distance from {s} to {target}: %d\\n\", dist[{target}]);\n    }}\n"
            if target is not None else
            "    for (int i = 0; i < N; i++) {\n        if (dist[i] == INF) {\n            printf(\"%d: unreachable\\n\", i);\n"
            "        } else {\n            printf(\"%d: %d\\n\", i, dist[i]);\n        }\n    }\n")
    code = (f"#define N {n}\n#define INF 1000000\n\nint w[N][N];\n\nint main(void) {{\n"
            f"    int edges[][3] = {{{', '.join(f'{{{a}, {b}, {c}}}' for a, b, c in edges)}}};\n"
            "    int num_edges = sizeof(edges) / sizeof(edges[0]);\n    for (int i = 0; i < num_edges; i++) {\n"
            "        w[edges[i][0]][edges[i][1]] = edges[i][2];\n        w[edges[i][1]][edges[i][0]] = edges[i][2];\n    }\n"
            f"    int dist[N], done[N] = {{0}};\n    for (int i = 0; i < N; i++) {{\n        dist[i] = INF;\n    }}\n    dist[{s}] = 0;\n"
            "    for (int step = 0; step < N; step++) {\n        int u = -1;\n        for (int i = 0; i < N; i++) {\n"
            "            if (!done[i] && (u == -1 || dist[i] < dist[u])) {\n                u = i;\n            }\n        }\n"
            "        if (dist[u] == INF) {\n            break;\n        }\n        done[u] = 1;\n        for (int v = 0; v < N; v++) {\n"
            "            if (w[u][v] && dist[u] + w[u][v] < dist[v]) {\n                dist[v] = dist[u] + w[u][v];\n            }\n"
            "        }\n    }\n" + show + "    return 0;\n}")
    if target is None:
        out = "".join(f"{i}: unreachable\n" if dist[i] == INF else f"{i}: {dist[i]}\n" for i in range(n))
        cap = pick(f"Use Dijkstra's algorithm to find the shortest distance from node {s} to every node of the graph with nodes 0 to {n - 1} and edges {etxt}.",
                   f"Weighted undirected graph, nodes 0 to {n - 1}, edges {etxt}: print the shortest distances from {s}.")
    else:
        out = (f"{target} cannot be reached from {s}\n" if dist[target] == INF
               else f"Shortest distance from {s} to {target}: {dist[target]}\n")
        cap = pick(f"Find the shortest path length from {s} to {target} in the weighted graph with nodes 0 to {n - 1} and edges {etxt}.",
                   f"Dijkstra: how far is node {target} from node {s} if the edges are {etxt} (nodes 0 to {n - 1})?")
    plan = ["Store the weights in an adjacency matrix (0 = no edge).", f"Set every distance to INF, except dist[{s}] = 0.",
            "Repeatedly pick the closest node not yet done and mark it done.",
            "Relax its edges: keep dist[u] + weight when that is shorter.", "Print the result."]
    expl = ("With no negative weights, the closest unfinished node already has its final distance, so it can safely "
            "update its neighbors.")
    return cap, ["stdio.h"], code, expl, plan, "", out, ("dijkstra", n, tuple(edges), s, target)


def t_backtracking():
    """Permutations of a few letters, subsets of a few numbers, or the number of N-queens solutions."""
    task = pick("permutations", "subsets", "queens")
    if task == "permutations":
        import itertools
        k = R.randint(2, 4)
        letters = "".join(sorted(R.sample("abcdefgh", k)))
        out = "".join("".join(p) + "\n" for p in itertools.permutations(letters))
        code = (f"#define K {k}\n\nconst char *items = \"{letters}\";\nchar current[K + 1];\nint used[K];\n\n"
                "void permute(int depth) {\n    if (depth == K) {\n        printf(\"%s\\n\", current);\n        return;\n    }\n"
                "    for (int i = 0; i < K; i++) {\n        if (!used[i]) {\n            used[i] = 1;\n"
                "            current[depth] = items[i];\n            permute(depth + 1);\n            used[i] = 0;\n        }\n"
                "    }\n}\n\nint main(void) {\n    permute(0);\n    return 0;\n}")
        cap = pick(f"Print all permutations of \"{letters}\" with backtracking.",
                   f"Use recursion to list every ordering of the letters {', '.join(letters)}.")
        plan = ["Fill current one position at a time.", "At each position try every unused letter.",
                "Mark it used, recurse, then unmark it (backtrack).", "Print current when every position is filled."]
        expl = "Unmarking a letter after the recursive call lets the next branch use it, so every ordering is tried once."
        return cap, ["stdio.h"], code, expl, plan, "", out, ("permutations", letters)
    if task == "subsets":
        k = R.randint(2, 4)
        vals = sorted(R.sample(range(1, 20), k))
        res = []

        def rec(i, chosen):
            if i == k:
                res.append("{" + ", ".join(map(str, chosen)) + "}")
                return
            rec(i + 1, chosen + [vals[i]])
            rec(i + 1, chosen)
        rec(0, [])
        out = "".join(r + "\n" for r in res)
        code = (f"#define K {k}\n\nint values[K] = {braces([str(v) for v in vals])};\nint chosen[K];\n\n"
                "void subsets(int i, int size) {\n    if (i == K) {\n        printf(\"{\");\n        for (int j = 0; j < size; j++) {\n"
                "            printf(j > 0 ? \", %d\" : \"%d\", chosen[j]);\n        }\n        printf(\"}\\n\");\n        return;\n    }\n"
                "    chosen[size] = values[i];\n    subsets(i + 1, size + 1);   /* with values[i] */\n"
                "    subsets(i + 1, size);       /* without it */\n}\n\nint main(void) {\n    subsets(0, 0);\n    return 0;\n}")
        cap = pick(f"Print every subset of {{{', '.join(map(str, vals))}}} using backtracking.",
                   f"List all subsets of the numbers {int_list(vals)} with recursion (include or skip each one).")
        plan = ["Decide for each value in turn: take it or leave it.", "First take it and recurse, then leave it and recurse.",
                "When every value is decided, print the chosen ones."]
        expl = f"Each of the {k} values doubles the number of branches, so there are 2^{k} subsets in all."
        return cap, ["stdio.h"], code, expl, plan, "", out, ("subsets", tuple(vals))
    n = R.randint(4, 8)
    sols = {4: 2, 5: 10, 6: 4, 7: 40, 8: 92}[n]
    code = (f"#define N {n}\n\nint cols[N];\nint solutions = 0;\n\nint safe(int row, int col) {{\n"
            "    for (int r = 0; r < row; r++) {\n        if (cols[r] == col || abs(cols[r] - col) == row - r) {\n"
            "            return 0;\n        }\n    }\n    return 1;\n}\n\nvoid place(int row) {\n    if (row == N) {\n"
            "        solutions++;\n        return;\n    }\n    for (int col = 0; col < N; col++) {\n        if (safe(row, col)) {\n"
            "            cols[row] = col;\n            place(row + 1);\n        }\n    }\n}\n\nint main(void) {\n    place(0);\n"
            "    printf(\"Solutions for %d queens: %d\\n\", N, solutions);\n    return 0;\n}")
    cap = pick(f"Count the solutions of the {n}-queens problem with backtracking.",
               f"In how many ways can {n} queens be placed on a {n} x {n} board so that none attack each other?")
    plan = ["Place one queen per row.", "safe() rejects a column already used or a shared diagonal.",
            "Try every safe column, recurse to the next row, and count when all rows are filled."]
    expl = ("Two queens share a diagonal when their column distance equals their row distance. Trying the next column "
            "after a recursive call returns is the backtracking step.")
    return cap, ["stdio.h", "stdlib.h"], code, expl, plan, "", f"Solutions for {n} queens: {sols}\n", ("queens", n)


def t_bits():
    """Bit manipulation on an unsigned number: count set bits, power of two, binary form, set/clear/toggle/test a bit."""
    task = pick("count", "power", "binary", "set", "clear", "toggle", "test")
    n = R.choice([1 << R.randint(0, 10), R.randint(1, 1000)]) if task == "power" else R.randint(1, 1000)
    k = R.randint(0, 9)
    head = f"int main(void) {{\n    unsigned int n = {n};\n"
    if task == "count":
        code = (head + "    int bits = 0;\n    unsigned int x = n;\n    while (x != 0) {\n        x &= x - 1;   /* clears the lowest set bit */\n"
                "        bits++;\n    }\n    printf(\"Set bits in %u: %d\\n\", n, bits);\n    return 0;\n}")
        out = f"Set bits in {n}: {bin(n).count('1')}\n"
        cap = pick(f"Count the 1 bits in {n}.", f"How many bits are set in the binary form of {n}? Use bit operations.")
        plan = ["Copy n to x.", "Clear the lowest set bit with x &= x - 1 and count, until x is 0.", "Print the count."]
        expl = "x - 1 flips the lowest set bit and the zeros below it, so x & (x - 1) removes exactly one set bit per pass."
    elif task == "power":
        p = n & (n - 1) == 0
        code = (head + "    if (n != 0 && (n & (n - 1)) == 0) {\n        printf(\"%u is a power of two\\n\", n);\n    } else {\n"
                "        printf(\"%u is not a power of two\\n\", n);\n    }\n    return 0;\n}")
        out = f"{n} is {'' if p else 'not '}a power of two\n"
        cap = pick(f"Check whether {n} is a power of two with bit operations.", f"Is {n} a power of 2? Use n & (n - 1).")
        plan = ["A power of two has exactly one set bit.", "n & (n - 1) clears the lowest set bit, so it is 0 only then.",
                "Print the answer."]
        expl = "The n != 0 check matters because 0 & (0 - 1) is also 0, but 0 is not a power of two."
    elif task == "binary":
        code = (head + "    int top = 31;\n    while (top > 0 && ((n >> top) & 1) == 0) {\n        top--;\n    }\n"
                "    printf(\"%u in binary: \", n);\n    for (int b = top; b >= 0; b--) {\n        putchar((n >> b) & 1 ? '1' : '0');\n"
                "    }\n    putchar('\\n');\n    return 0;\n}")
        out = f"{n} in binary: {bin(n)[2:]}\n"
        cap = pick(f"Print {n} in binary without leading zeros.", f"Show the binary form of {n} using shifts.")
        plan = ["Find the highest set bit.", "From there down to bit 0, print (n >> b) & 1.", "End the line."]
        expl = "(n >> b) & 1 moves bit b to the lowest position and keeps only that bit."
    elif task in ("set", "clear", "toggle"):
        expr, val = {"set": ("n | (1u << k)", n | (1 << k)), "clear": ("(n | (1u << k)) ^ (1u << k)", n & ~(1 << k)),
                     "toggle": ("n ^ (1u << k)", n ^ (1 << k))}[task]
        word = task.capitalize()
        code = (head + f"    int k = {k};\n    unsigned int result = {expr};\n"
                f"    printf(\"{word} bit %d of %u: %u\\n\", k, n, result);\n    return 0;\n}}")
        out = f"{word} bit {k} of {n}: {val}\n"
        cap = pick(f"{word} bit {k} of {n} and print the result.", f"Use a bit mask to {task} bit {k} in {n}.")
        plan = [f"Make the mask 1u << {k}.", f"Combine it with n: {expr}.", "Print the result."]
        expl = {"set": "OR with the mask turns the bit on and leaves the others alone.",
                "clear": "OR turns the bit on, then XOR with the same mask turns it off, leaving the others alone.",
                "toggle": "XOR with the mask flips that one bit."}[task]
    else:
        code = (head + f"    int k = {k};\n    printf(\"Bit %d of %u is %u\\n\", k, n, (n >> k) & 1);\n    return 0;\n}}")
        out = f"Bit {k} of {n} is {(n >> k) & 1}\n"
        cap = pick(f"Is bit {k} of {n} set? Print 0 or 1.", f"Read bit {k} of {n} with a shift and a mask.")
        plan = [f"Shift n right by {k}.", "Keep the lowest bit with & 1.", "Print it."]
        expl = "Bits are numbered from 0 at the right, so shifting by k brings bit k to position 0."
    return cap, ["stdio.h"], code, expl, plan, "", out, ("bits", task, n, k)


def t_matrix_ops():
    """Small matrices: add, multiply, transpose, or the sum of the main diagonal."""
    task = pick("add", "multiply", "multiply", "transpose", "diagonal")
    r, c, m = R.randint(2, 3), R.randint(2, 3), R.randint(2, 3)
    if task == "diagonal":
        c = r
    mk = lambda rows, cols: [[R.randint(-9, 9) for _ in range(cols)] for _ in range(rows)]
    lit = lambda M: "{" + ", ".join("{" + ", ".join(map(str, row)) + "}" for row in M) + "}"
    txt = lambda M: ", ".join("(" + ", ".join(map(str, row)) + ")" for row in M)
    show = lambda M: "".join(" ".join(map(str, row)) + "\n" for row in M)
    pr = ("    for (int i = 0; i < {R}; i++) {{\n        for (int j = 0; j < {C}; j++) {{\n"
          "            printf(j > 0 ? \" %d\" : \"%d\", {M}[i][j]);\n        }}\n        printf(\"\\n\");\n    }}\n")
    A = mk(r, m if task == "multiply" else c)
    if task == "add":
        B = mk(r, c)
        S = [[A[i][j] + B[i][j] for j in range(c)] for i in range(r)]
        code = (f"#define ROWS {r}\n#define COLS {c}\n\nint main(void) {{\n    int a[ROWS][COLS] = {lit(A)};\n"
                f"    int b[ROWS][COLS] = {lit(B)};\n    int sum[ROWS][COLS];\n    for (int i = 0; i < ROWS; i++) {{\n"
                "        for (int j = 0; j < COLS; j++) {\n            sum[i][j] = a[i][j] + b[i][j];\n        }\n    }\n"
                + pr.format(R="ROWS", C="COLS", M="sum") + "    return 0;\n}")
        out = show(S)
        cap = pick(f"Add the matrices with rows {txt(A)} and {txt(B)}.",
                   f"Matrix addition: A has rows {txt(A)}, B has rows {txt(B)}. Print A + B.")
        plan = ["Store both matrices in 2D arrays.", "Add them element by element.", "Print the result row by row."]
        expl = "Matrices of the same size are added position by position: sum[i][j] = a[i][j] + b[i][j]."
        sig = ("add", r, c)
    elif task == "multiply":
        B = mk(m, c)
        P = [[sum(A[i][t] * B[t][j] for t in range(m)) for j in range(c)] for i in range(r)]
        code = (f"#define R {r}\n#define M {m}\n#define C {c}\n\nint main(void) {{\n    int a[R][M] = {lit(A)};\n"
                f"    int b[M][C] = {lit(B)};\n    int product[R][C] = {{{{0}}}};\n    for (int i = 0; i < R; i++) {{\n"
                "        for (int j = 0; j < C; j++) {\n            for (int t = 0; t < M; t++) {\n"
                "                product[i][j] += a[i][t] * b[t][j];\n            }\n        }\n    }\n"
                + pr.format(R="R", C="C", M="product") + "    return 0;\n}")
        out = show(P)
        cap = pick(f"Multiply the {r} x {m} matrix with rows {txt(A)} by the {m} x {c} matrix with rows {txt(B)}.",
                   f"Matrix product: A has rows {txt(A)} and B has rows {txt(B)}. Print A times B.")
        plan = ["Store A (R x M) and B (M x C).", "For each row i of A and column j of B, add up a[i][t] * b[t][j] over t.",
                "Print the R x C product."]
        expl = "Each result entry is the dot product of a row of A and a column of B, so A's columns must match B's rows."
        sig = ("multiply", r, m, c)
    elif task == "transpose":
        T = [[A[i][j] for i in range(r)] for j in range(c)]
        code = (f"#define ROWS {r}\n#define COLS {c}\n\nint main(void) {{\n    int a[ROWS][COLS] = {lit(A)};\n"
                "    int t[COLS][ROWS];\n    for (int i = 0; i < ROWS; i++) {\n        for (int j = 0; j < COLS; j++) {\n"
                "            t[j][i] = a[i][j];\n        }\n    }\n" + pr.format(R="COLS", C="ROWS", M="t") + "    return 0;\n}")
        out = show(T)
        cap = pick(f"Transpose the matrix with rows {txt(A)}.", f"Print the transpose of the {r} x {c} matrix {txt(A)} (given by rows).")
        plan = ["Store the matrix.", "Copy a[i][j] to t[j][i].", "Print t row by row."]
        expl = "The transpose swaps rows and columns, so a ROWS x COLS matrix becomes COLS x ROWS."
        sig = ("transpose", r, c)
    else:
        code = (f"#define N {r}\n\nint main(void) {{\n    int a[N][N] = {lit(A)};\n    int trace = 0;\n"
                "    for (int i = 0; i < N; i++) {\n        trace += a[i][i];\n    }\n"
                "    printf(\"Sum of the main diagonal: %d\\n\", trace);\n    return 0;\n}")
        out = f"Sum of the main diagonal: {sum(A[i][i] for i in range(r))}\n"
        cap = pick(f"Find the sum of the main diagonal of the matrix with rows {txt(A)}.", f"Trace of the {r} x {r} matrix {txt(A)}.")
        plan = ["Store the square matrix.", "Add a[i][i] for every i.", "Print the sum."]
        expl = "The main diagonal holds the entries whose row and column numbers are equal."
        sig = ("diagonal", r)
    return cap, ["stdio.h"], code, expl, plan, "", out, sig + (tuple(map(tuple, A)),)


# ----------------------------------------------------------------------------- version 2 corpus: held-out test set and checks
# Captions the notebook and app use as "not in the training data"; any generated document that asks for one is dropped.
UNSEEN_CAPTIONS = ["Find the second largest number in an array.", "Count the uppercase letters in a string.",
                   "Print the sum of the even numbers from 1 to 100.", "Reverse an array but skip the first element.",
                   "Count the vowels in a sentence, but not the letter e.",
                   "Print the numbers from 1 to n, but only the multiples of 3."]
# family: number of training programs
NEW_FAMILIES = {t_chain: 10000, t_params: 6000, t_loop_count: 5000, t_pattern: 5000, t_list_ops: 5000,
               t_bracket_check: 2000, t_stack_queue_ops: 2500, t_bst: 5000, t_graph: 5000, t_dp: 7000,
               t_algorithms: 5000, t_modified: 9000, t_intervals: 2500, t_two_pointers: 2500, t_sliding_window: 2500,
               t_trie: 2000, t_coloring: 2500, t_grid_dp: 2500, t_heap: 3000, t_hash: 2500, t_union_find: 2500,
               t_topo_sort: 2500, t_dijkstra: 2500, t_backtracking: 2000, t_bits: 2500, t_matrix_ops: 2500}
REFUSALS = 2500                                          # "not trained on this topic" documents on the training topics
HELD_OUT_PER_FAMILY = 150     # test programs per family from held-out combinations, plus as many familiar ones


def held_out(sig):
    """About 1 in 20 combinations never appears in training (stable across runs and Python versions)."""
    # A hash turns the signature into a fixed number, like a fingerprint. The same combination always gets the same
    # number, so it is always left out, on every computer and every run, without storing a list.
    import hashlib
    every = 8 if sig and sig[0] == "mod" else 20      # modifiers are tested by whole task-and-modifier combinations
    return int(hashlib.md5(repr(sig).encode()).hexdigest(), 16) % every == 0


def caption_of(doc):
    return doc[len("/* Caption: "):doc.index(" */")]


def base_caption(cap):
    """The caption without the wording rephrase() adds, so the same request is recognized however it is asked."""
    c = cap.lower().rstrip(".?")
    for p in ("write a c program to ", "write a program to ", "c program to ", "program to ", "how do i ", "can you ",
              "could you ", "please ", "i need a c program to ", "help me ", "c code to ", "show me how to "):
        if c.startswith(p):
            c = c[len(p):]
            break
    return c[:-len(" in c")] if c.endswith(" in c") else c


def make_v2(seed):
    """New training documents, plus held-out test items and the (source, stdin, expected) checks for --verify."""
    R.seed(seed + 1)               # a fixed starting point for the random choices, so the file is always the same
    unseen = [u.lower().rstrip(".") for u in UNSEEN_CAPTIONS]
    docs, tests, checks, seen = [], [], [], set()
    # For each family: keep asking it for programs until there are enough for training (quota) and for the test.
    for task, quota in NEW_FAMILIES.items():
        n_train, n_test, tries = 0, 0, 0
        while (n_train < quota or n_test < HELD_OUT_PER_FAMILY) and tries < quota * 20:
            tries += 1
            out = make_program_v2(task)
            if out is None or out[0] in seen or any(u in out[0].lower() for u in unseen):
                continue
            doc, source, stdin, expected, sig = out
            seen.add(doc)
            # A left-out combination goes only into the test file; everything else can go into training.
            if held_out(sig):
                if n_test < HELD_OUT_PER_FAMILY:
                    n_test += 1
                    tests.append({"kind": "program", "family": task.__name__[2:], "caption": caption_of(doc),
                                  "stdin": stdin, "expected": expected, "reference": doc})
            elif n_train < quota:
                n_train += 1
                docs.append(doc)
                checks.append((source, stdin, expected))
                if n_train % (quota // HELD_OUT_PER_FAMILY) == 0 and n_train // (quota // HELD_OUT_PER_FAMILY) <= HELD_OUT_PER_FAMILY:
                    tests.append({"kind": "familiar", "family": task.__name__[2:], "caption": caption_of(doc),
                                  "stdin": stdin, "expected": expected, "reference": doc})
    # Safety net: drop any training program whose request matches a test request in other words.
    held = {base_caption(t["caption"]) for t in tests if t["kind"] == "program"}
    keep = [i for i, d in enumerate(docs) if base_caption(caption_of(d)) not in held]
    docs, checks = [docs[i] for i in keep], [checks[i] for i in keep]
    tests = [t for t in tests if t["kind"] != "familiar" or base_caption(t["caption"]) not in held]
    docs += make_refusals(REFUSALS)                   # the "not trained on this topic" documents
    # Test items for topics the model never sees at all, to check whether it says it was not trained on them.
    for topic in sorted(HELD_OUT_TOPICS):
        tests += [{"kind": "unknown", "family": topic, "caption": c} for c in UNKNOWN_TOPICS.get(topic, [])]
        tests += [{"kind": "unknown_question", "family": topic, "question": q} for q in UNKNOWN_QUESTIONS.get(topic, [])]
    tests += [{"kind": "unseen", "family": "original", "caption": c} for c in UNSEEN_CAPTIONS]
    return docs, tests, checks


def verify(checks, limit=None):
    """Compile and run programs, comparing their output with the expected output. Returns the number of failures."""
    import os, tempfile
    from concurrent.futures import ThreadPoolExecutor
    cc = find_compiler()
    if cc is None:
        print("--verify needs a C compiler: install gcc (or set CC to its path), or run this in Colab, which has gcc.")
        return -1
    if limit:
        checks = random.Random(0).sample(checks, min(limit, len(checks)))
    work = tempfile.mkdtemp(prefix="c_caption_verify_")

    def check(i):
        source, stdin, expected = checks[i]
        ok, out = run_c(cc, source, stdin, work, f"p{i}")
        return None if ok and out == expected else (source, out, expected)

    with ThreadPoolExecutor(max(2, os.cpu_count() or 2)) as pool:
        failures = [f for f in pool.map(check, range(len(checks))) if f]
    for source, out, expected in failures[:3]:
        print(f"FAILED:\n{source}\ngot:      {out!r}\nexpected: {expected!r}\n")
    print(f"verified {len(checks)} programs with {cc}: {len(checks) - len(failures)} passed, {len(failures)} failed")
    return len(failures)


# ----------------------------------------------------------------------------- stage 2: more wordings, more "not trained on this topic"
# Wordings kept out of training: the test asks with them, to measure requests worded in new ways.
TEST_WORDINGS = ["figure out", "work out", "lowest", "tally", "apart from"]
# The six README test tasks stay out of training (the new families already teach some of them in other words; no more are added).
README_TASKS = re.compile(r"second (largest|biggest|greatest)|(uppercase|capital) letters|(sum|total) of (the )?even")
# Training synonyms: each rule applies with probability 1/2; the first form of each word is the one families write.
SYNONYMS = [(r"Find", ["Determine", "Get"]), (r"Compute|Calculate", ["Determine", "Evaluate"]),
            (r"Print", ["Display", "Show", "Write out"]), (r"Check whether", ["Test whether", "Determine whether"]),
            (r"Count", ["Get the count of"]), (r"smallest", ["minimum", "least"]),
            (r"largest", ["biggest", "greatest", "maximum"]), (r"except", ["but not", "other than", "excluding"]),
            (r"sum", ["total"])]
UNKNOWN_QUESTIONS_MORE = {   # C features the Q&A does not cover and the programs do not use
    "pragma": ["What does #pragma do?", "What is #pragma once?", "How do I use #pragma pack?", "When should I use a pragma?"],
    "assert": ["What does assert do?", "How do I use assert.h?", "When should I use assert in C?", "What happens when an assert fails?"],
    "memcpy": ["What does memcpy do?", "What is the difference between memcpy and memmove?", "How do I copy an array with memcpy?", "What does memset do?"],
    "void_pointers": ["What is a void pointer?", "How do I use a void * in C?", "Why can't I dereference a void pointer?", "What is a generic pointer?"],
    "register": ["What does the register keyword do?", "Is register still useful in C?", "Can I take the address of a register variable?", "What is a register variable?"],
    "undefined_behavior": ["What is undefined behavior?", "Why is signed overflow undefined?", "What are sequence points?", "Why does i = i++ give strange results?"],
    # held out
    "errno": ["What is errno?", "How do I check errno after a failed call?"],
    "argv": ["What are argc and argv?", "How do I read command line arguments in C?"],
    "wide_chars": ["What is wchar_t?", "How do I print wide characters?"],
}
UNKNOWN_TOPICS_MORE = {
    "pdf": ["Create a PDF file with a title page.", "Extract the text from a PDF document.", "Merge two PDF files into one.", "Add a page number to every page of a PDF."],
    "webcam": ["Capture a photo from the webcam.", "Record a video from the camera.", "Show the webcam picture in a window.", "Detect motion with the webcam."],
    "gps": ["Read the current GPS position.", "Show the distance to a GPS coordinate on a map.", "Log GPS coordinates every second.", "Find the nearest city from GPS data."],
    "game_controller": ["Read the buttons of a game controller.", "Make a joystick move a character.", "Vibrate a game controller.", "List the connected gamepads."],
    "printer": ["Send a document to the printer.", "List the printers on this computer.", "Print a photo on a color printer.", "Check whether the printer is out of paper."],
}
HELD_OUT_MORE = {"errno", "argv", "wide_chars"}
STAGE2_LINE = f"/* Stage 2: the notebook trains on the documents below only in its last steps. */\n{END}\n"
STAGE2_SHARE = 0.3        # new documents per family, as a share of its quota in NEW_FAMILIES
STAGE2_REFUSALS = 2000    # three quarters of them questions


def synonyms(cap):
    for word, alts in SYNONYMS:
        if R.random() < 0.5:
            alt = R.choice(alts)
            cap = re.sub(rf"\b({word})\b", lambda m: alt if m.group(1)[0].isupper() else alt[0].lower() + alt[1:], cap, count=1)
            cap = re.sub(rf"\b({word.lower()})\b", alt[0].lower() + alt[1:], cap, count=1) if word[0].isupper() else cap
    return cap


def make_stage2(seed, v2_docs):
    """More wordings of the new families, and more "not trained on this topic" documents. Returns (docs, tests, checks)."""
    R.seed(seed + 2)
    seen, unseen = set(v2_docs), [u.lower().rstrip(".") for u in UNSEEN_CAPTIONS]
    docs, checks = [], []
    for task, quota in NEW_FAMILIES.items():
        n, tries = 0, 0
        while n < int(quota * STAGE2_SHARE) and tries < quota * 20:
            tries += 1
            out = make_program_v2(task)
            if out is None or held_out(out[4]):
                continue
            doc, source, stdin, expected, sig = out
            cap = caption_of(doc)
            new_cap = synonyms(cap)
            doc = doc.replace(cap, new_cap, 1)
            low = new_cap.lower()
            if (doc in seen or len(doc) > MAX_DOC or any(u in low for u in unseen) or README_TASKS.search(low)
                    or any(w in low for w in TEST_WORDINGS) or low.startswith("output ")):
                continue
            seen.add(doc)
            docs.append(doc)
            checks.append((source, stdin, expected))
            n += 1
    questions = {**{k: v for k, v in UNKNOWN_QUESTIONS.items() if k not in HELD_OUT_TOPICS}, **UNKNOWN_QUESTIONS_MORE}
    questions = {k: v for k, v in questions.items() if k not in HELD_OUT_MORE}
    programs = {**{k: v for k, v in UNKNOWN_TOPICS.items() if k not in HELD_OUT_TOPICS}, **UNKNOWN_TOPICS_MORE}
    for _ in range(STAGE2_REFUSALS):
        if R.random() < 0.75:
            q = R.choice(questions[R.choice(sorted(questions))])
            q = "In C, " + q[0].lower() + q[1:] if R.random() < 0.3 and not q.startswith("What does #") else q
            docs.append(f"/* Question: {q} */\n{comment_block('Answer', REFUSAL_QA)}\n{END}\n")
        else:
            req = casual(R.choice(programs[R.choice(sorted(programs))]))
            docs.append(f"/* Caption: {req} */\n{comment_block('Answer', REFUSAL)}\n{END}\n")
    tests = [{"kind": "unknown_question", "family": k, "question": q} for k in sorted(HELD_OUT_MORE) for q in UNKNOWN_QUESTIONS_MORE[k]]
    return docs, tests, checks


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser(description="Write the C-Caption dataset.")
    ap.add_argument("n", nargs="?", type=int, default=10000, help="programs from the version 1 families")
    ap.add_argument("out", nargs="?", default="c_caption_dataset_v2.txt")
    ap.add_argument("qa", nargs="?", type=int, default=12, help="Q&A repeats per topic")
    ap.add_argument("--original", action="store_true", help="only the version 1 dataset (c_caption_dataset.txt)")
    ap.add_argument("--verify", nargs="?", type=int, const=0, default=None, metavar="N",
                    help="compile and run the new programs (all, or a random sample of N) and check their output")
    args = ap.parse_args()
    # Part 1: the version 1 dataset, unchanged.
    docs = make_corpus(args.n, seed=1337, qa_per_topic=args.qa)
    n_old = len(docs)
    new, more = [], []
    if not args.original:
        new, tests, checks = make_v2(1337)          # Part 2: the version 2 families and "not trained on this topic" answers
        docs += new
        more, tests2, checks2 = make_stage2(1337, new)   # Part 3: more wordings, more "not trained on this topic"
        docs += [STAGE2_LINE] + more   # the notebook trains on the part after this line only in stage 2
        tests += tests2
        checks += checks2
        held = os.path.splitext(args.out)[0].replace("dataset", "heldout") + ".jsonl"
        with open(held, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps(t) + "\n" for t in tests)
        print(f"wrote {len(tests)} held-out test items to {held}")
    text = "\n".join(docs)
    # The model only knows the characters of the version 1 data, so the new parts may not add any new character.
    extra = set(text) - set("\n".join(docs[:n_old]))
    if extra:
        raise SystemExit(f"new characters outside the version 1 vocabulary: {sorted(extra)}")
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"wrote {n_old + len(new) + len(more)} documents ({n_old} from version 1, {len(new) + len(more)} new, "
          f"of them {len(more)} for stage 2), "
          f"{len(text) / 1e6:.1f} MB, to {args.out}")
    if args.verify is not None and not args.original:
        raise SystemExit(1 if verify(checks, args.verify) else 0)
