"""Balance check for a C-Caption dataset file.

WHAT IT DOES
    Reads a dataset file (documents separated by "// END") and reports, in plain numbers, where the data is
    one-sided. A model learns whatever the data repeats, so each number below is a way the model could learn
    a shortcut instead of the task:

    1. Document types: programs, Q&A and "not trained on this topic" answers.
    2. Caption openers: if most captions start the same way, the model expects that wording.
    3. Numbers in captions: if values are always small and positive, the model may fail on others.
    4. Data types and function parameters in the code: if everything is int, other types look unfamiliar.
    5. Explanations: how often the exact same sentence shape repeats (numbers and names masked), and how
       often the explanation says what the program prints.
    6. Q&A: topics and how many ways each question is asked.

USAGE
    python check_dataset.py c_caption_dataset_v3.txt            # report
    python check_dataset.py c_caption_dataset_v3.txt --skip 10876   # leave out the first N documents (version 1)
"""
import argparse
import collections
import re
import statistics


def split_docs(text):
    """The documents of a dataset file, without the // END lines and marker lines."""
    docs = [d.strip() for d in text.split("// END")]
    return [d for d in docs if d and not d.startswith("/* Stage 2")]


def comment(doc, label):
    """The text of the /* label: ... */ comment in a document, on one line, or ''."""
    m = re.search(r"/\* " + label + r":(.*?)\*/", doc, re.S)
    return " ".join(m.group(1).split()) if m else ""


def shape(sentence):
    """A sentence with numbers, quoted text and identifiers masked, to find repeated sentence shapes."""
    s = re.sub(r'"[^"]*"', "Q", sentence)
    s = re.sub(r"-?\d+(\.\d+)?", "N", s)
    s = re.sub(r"\b[a-z_]+\(\)", "F()", s)                      # function names such as sum_and_average()
    s = re.sub(r"\b[a-z]+_[a-z_0-9]+\b", "V", s)                # snake_case names
    return s


def code_of(doc):
    """The C code of a program document: everything except its Caption, Plan, Trace and Explanation comments."""
    return re.sub(r"/\* (Caption|Plan|Trace|Explanation):.*?\*/", "", doc, flags=re.S)


def share(counter, total, top=8):
    return ", ".join(f"{k!r} {100 * v / total:.1f}%" for k, v in counter.most_common(top))

# ----------------------------------------------------------------------------- C concept checklist
# Every C concept the dataset should cover: (area, concept, where, pattern in program code, pattern in Q&A text).
# where: "PQ" = run-checked programs and Q&A; "Q" = Q&A only (cannot be built or run with gcc on Linux as one file,
# or is about tools rather than code). The check counts documents per concept, so a gap shows as 0.
C_CONCEPTS = [
    ("basics", "hello world", "PQ", r'"Hello', r"hello,? world"),
    ("basics", "main and program structure", "PQ", r"int main\(", r"\bmain\(\)|structure of a c program"),
    ("basics", "comments", "PQ", r"^\s*//(?! END)|/\*(?! (Caption|Plan|Explanation|Answer|Question))", r"\bcomments?\b"),
    ("printf", "%d", "PQ", r"%d", r"%d"), ("printf", "%i", "PQ", r"%i", r"%i"), ("printf", "%u", "PQ", r"%u", r"%u"),
    ("printf", "%ld / %lld", "PQ", r"%l{1,2}d", r"%l{1,2}d"), ("printf", "%f", "PQ", r"%f", r"%f"),
    ("printf", "%.Nf precision", "PQ", r"%\.\d+f", r"%\.\d+f|precision"), ("printf", "%e / %g", "PQ", r"%[eg]", r"%[eg]\b"),
    ("printf", "%c", "PQ", r"%c", r"%c"), ("printf", "%s", "PQ", r"%s", r"%s"), ("printf", "%x / %o", "PQ", r"%[xXo]", r"%[xo]\b|hexadecimal|octal"),
    ("printf", "%p", "PQ", r"%p", r"%p"), ("printf", "%%", "PQ", r"%%", r"%%"),
    ("printf", "field width and flags", "PQ", r"%[-+0 #]*\d+(\.\d+)?[dsfcxu]", r"field width|width"),
    ("printf", "escape sequences", "PQ", r'\\t|\\"|\\\\', r"escape sequence|\\t|\\n"),
    ("input", "scanf", "PQ", r"\bscanf\(", r"\bscanf"), ("input", "getchar / putchar", "PQ", r"\b(getchar|putchar)\(", r"getchar|putchar"),
    ("input", "puts / fgets", "PQ", r"\b(puts|fgets)\(", r"\bputs\b|fgets"),
    ("types", "short", "PQ", r"\bshort\b", r"\bshort\b"), ("types", "long long", "PQ", r"\blong long\b", r"long long"),
    ("types", "unsigned", "PQ", r"\bunsigned\b", r"unsigned"), ("types", "char", "PQ", r"\bchar\b", r"\bchar\b"),
    ("types", "float", "PQ", r"\bfloat\b", r"\bfloat\b"), ("types", "double", "PQ", r"\bdouble\b", r"\bdouble\b"),
    ("types", "long double", "PQ", r"\blong double\b", r"long double"), ("types", "bool", "PQ", r"\bbool\b|_Bool", r"\bbool\b|_Bool"),
    ("types", "sizeof", "PQ", r"\bsizeof\b", r"sizeof"), ("types", "limits.h / float.h", "PQ", r"limits\.h|float\.h", r"limits\.h|INT_MAX|float\.h"),
    ("types", "stdint.h fixed-width types", "PQ", r"\b(u?int(8|16|32|64)_t)\b", r"stdint|int32_t|uint8_t"),
    ("types", "hex and octal literals", "PQ", r"\b0[xX][0-9a-fA-F]+|\b0[0-7]+\b", r"hex(adecimal)? literal|octal"),
    ("types", "literal suffixes", "PQ", r"\b\d+(\.\d+)?([uU][lL]{0,2}|[lL]{1,2}[uU]?|f)\b", r"suffix"),
    ("types", "char constants and ASCII", "PQ", r"'(\\.|[^'\\])'", r"ascii|character constant"),
    ("types", "overflow and wraparound", "PQ", r"INT_MAX|UINT_MAX|wrap", r"overflow|wrap"),
    ("types", "casts and conversions", "PQ", r"\((int|double|float|char|long|unsigned|short)\)\s*[\w(]", r"\bcast|conversion"),
    ("operators", "integer division and %", "PQ", r"\w \% \w|\w % \w", r"integer division|remainder|modulo|%"),
    ("operators", "precedence", "PQ", r'printf\("[-(]?a [^"]* = %d', r"precedence"),
    ("operators", "++ / --", "PQ", r"\+\+|--", r"\+\+|increment|decrement"),
    ("operators", "compound assignment", "PQ", r"[+\-*/%&|^]=(?!=)", r"compound assignment|\+="),
    ("operators", "ternary ?:", "PQ", r"\?[^:;\n]+:", r"ternary|conditional operator"),
    ("operators", "comma operator", "PQ", r"for \([^;]*,[^;]*;|;[^;)]*,[^;)]*\)", r"comma operator"),
    ("operators", "bitwise & | ^ ~ << >>", "PQ", r"[^&]&[^&=\w]|\|(?!\|)|\^|~|<<|>>", r"bitwise|shift"),
    ("operators", "logical && || ! and short-circuit", "PQ", r"&&|\|\|", r"logical|short-circuit"),
    ("control", "if / else", "PQ", r"\bif \(", r"\bif\b"), ("control", "else-if chain", "PQ", r"else if \(", r"else if"),
    ("control", "switch / case / default", "PQ", r"\bswitch \(", r"\bswitch\b"),
    ("control", "fall-through", "PQ", r"case [^:]+:\n\s*case", r"fall[- ]?through"),
    ("control", "while", "PQ", r"\bwhile \(", r"\bwhile\b"), ("control", "do-while", "PQ", r"\bdo \{", r"do[- ]while"),
    ("control", "for", "PQ", r"\bfor \(", r"\bfor loop"), ("control", "nested loops", "PQ", r"for \([^\n]*\n(?:[^\n]*\n){0,2}\s+for \(", r"nested loop"),
    ("control", "break", "PQ", r"\bbreak;", r"\bbreak\b"), ("control", "continue", "PQ", r"\bcontinue;", r"\bcontinue\b"),
    ("control", "goto and labels", "PQ", r"\bgoto\b", r"\bgoto\b"),
    ("control", "infinite loops", "PQ", r"while \(1\)|for \(;;\)|never ends", r"infinite loop|never ends"),
    ("functions", "prototypes", "PQ", r"^[\w][\w \*]*\w\([^)]*\);", r"prototype|declaration"),
    ("functions", "void functions", "PQ", r"^(static )?void \w+\(", r"\bvoid\b"),
    ("functions", "returning double / char", "PQ", r"^(static )?(double|char|float) \w+\(", r"return type"),
    ("functions", "returning a pointer", "PQ", r"^(static )?[\w ]+\*\s*\w+\([^)]*\)\s*\{", r"return(s|ing)? a pointer"),
    ("functions", "returning a struct", "PQ", r"^(static )?struct \w+ \w+\(", r"return(s|ing)? a struct"),
    ("functions", "recursion", "PQ", "RECURSION", r"recursi"),
    ("functions", "static locals", "PQ", r"^\s+static ", r"\bstatic\b"), ("functions", "extern", "PQ", r"\bextern\b", r"\bextern\b"),
    ("functions", "register / auto", "PQ", r"\b(register|auto)\b", r"\bregister\b|\bauto\b"),
    ("functions", "inline", "PQ", r"\binline\b", r"\binline\b"), ("functions", "variadic (stdarg.h)", "PQ", r"stdarg\.h|va_list", r"variadic|va_list|stdarg"),
    ("functions", "function pointers and callbacks", "PQ", r"\(\s*\*\s*\w+\s*\)\s*\(", r"function pointer|callback"),
    ("functions", "argc / argv", "PQ", r"\bargc\b", r"argc|argv|command[- ]line"),
    ("arrays", "1-D arrays", "PQ", r"\w+\[\d*\] = \{", r"\barray"), ("arrays", "2-D arrays", "PQ", r"\w+\[\w*\]\[\w+\]", r"2-?d array|two-dimensional"),
    ("arrays", "3-D arrays", "PQ", r"\w+\[\w*\]\[\w+\]\[\w+\]", r"3-?d array|multi-?dimensional"),
    ("arrays", "passing arrays to functions", "PQ", r"\w+\(\s*(const )?\w+ \w+\[\]", r"pass(ing)? an array"),
    ("strings", "char arrays and string literals", "PQ", r"char \w+\[\w*\] = \"", r"string literal|char array"),
    ("strings", "strlen", "PQ", r"\bstrlen\(", r"strlen"), ("strings", "strcpy / strncpy", "PQ", r"\bstrn?cpy\(", r"strn?cpy"),
    ("strings", "strcat", "PQ", r"\bstrn?cat\(", r"strn?cat"), ("strings", "strcmp", "PQ", r"\bstrn?cmp\(", r"strn?cmp"),
    ("strings", "strchr / strstr", "PQ", r"\bstr(r?chr|str)\(", r"strr?chr|strstr"), ("strings", "strtok", "PQ", r"\bstrtok\(", r"strtok"),
    ("strings", "memset / memcpy / memmove", "PQ", r"\bmem(set|cpy|move|cmp)\(", r"mem(set|cpy|move)"),
    ("strings", "ctype.h", "PQ", r"\b(isdigit|isalpha|isspace|isupper|islower|toupper|tolower|isalnum|ispunct)\(", r"ctype|isdigit|toupper"),
    ("strings", "sprintf / snprintf", "PQ", r"\bs?n?printf\(\s*\w+,", r"sn?printf"), ("strings", "sscanf", "PQ", r"\bsscanf\(", r"sscanf"),
    ("strings", "atoi / strtol / strtod", "PQ", r"\b(atoi|atof|strtol|strtoul|strtod)\(", r"atoi|strtol|strtod"),
    ("pointers", "address-of and dereference", "PQ", r"&\w+[,)]|\*\w+ =", r"pointer|address"),
    ("pointers", "pointer arithmetic", "PQ", r"\*\(\w+ \+ \w+\)|\w+\+\+;.*\*\w|\bp\+\+|ptr\+\+", r"pointer arithmetic"),
    ("pointers", "pointer to pointer", "PQ", r"\*\*\s*\w+", r"pointer to (a )?pointer|double pointer"),
    ("pointers", "const pointers", "PQ", r"const \w+ \*|\* const", r"const pointer|pointer to const|const int \*p and int \*const"),
    ("pointers", "void pointers", "PQ", r"void \*", r"void pointer|void \*"), ("pointers", "NULL", "PQ", r"\bNULL\b", r"\bnull\b"),
    ("pointers", "arrays of pointers", "PQ", r"\w+ \*\w+\[\w*\]", r"array of pointers"),
    ("pointers", "dangling pointers", "Q", None, r"dangling"),
    ("memory", "malloc", "PQ", r"\bmalloc\(", r"malloc"), ("memory", "calloc", "PQ", r"\bcalloc\(", r"calloc"),
    ("memory", "realloc", "PQ", r"\brealloc\(", r"realloc"), ("memory", "free", "PQ", r"\bfree\(", r"\bfree\b"),
    ("memory", "dynamic 2-D arrays", "PQ", r"\*\*\w+ = (malloc|calloc)", r"dynamic 2-?d|allocate a 2-?d"),
    ("memory", "memory leaks", "Q", None, r"memory leak"), ("memory", "stack vs heap", "Q", None, r"\bheap\b.*\bstack\b|\bstack\b.*\bheap\b"),
    ("user types", "struct", "PQ", r"\bstruct \w+ \{", r"\bstruct"), ("user types", "-> operator", "PQ", r"->", r"->|arrow"),
    ("user types", "arrays of structs", "PQ", r"struct \w+ \w+\[\w*\]", r"array of structs?"),
    ("user types", "nested structs", "PQ", r"struct \w+ \{[^}]*\n\s+struct \w+ \w+[,;]", r"nested struct"),
    ("user types", "union", "PQ", r"\bunion\b", r"\bunion\b"), ("user types", "enum", "PQ", r"\benum\b", r"\benum"),
    ("user types", "typedef", "PQ", r"\btypedef\b", r"typedef"), ("user types", "bit fields", "PQ", r"\w+ \w+ : \d+;|\w+ \w+:\d+;", r"bit[- ]field"),
    ("user types", "self-referential structs", "PQ", r"struct (\w+) \{[^}]*struct \1 \*", r"self-referential|linked list"),
    ("preprocessor", "#define constants", "PQ", r"#define [A-Z_][A-Z_0-9]* ", r"#define"),
    ("preprocessor", "function-like macros", "PQ", r"#define \w+\(", r"macro"),
    ("preprocessor", "#if / #ifdef / #ifndef", "PQ", r"#if(n?def)?\b", r"#ifn?def|#if\b|conditional compilation"),
    ("preprocessor", "# and ## operators", "PQ", r"##|#define \w+\(\w+\) #\w", r"stringiz|token pasting|##"),
    ("preprocessor", "__FILE__ / __LINE__", "PQ", r"__(FILE|LINE|func)__", r"__line__|__file__"),
    ("preprocessor", "include guards", "Q", None, r"include guard"),
    ("files", "fopen modes", "PQ", r"\bfopen\(", r"fopen"), ("files", "fprintf / fscanf", "PQ", r"\bf(printf|scanf)\(\s*\w+,", r"fprintf|fscanf"),
    ("files", "fgets / fputs", "PQ", r"\bf(gets|puts)\(", r"fgets|fputs"), ("files", "fread / fwrite", "PQ", r"\bf(read|write)\(", r"fread|fwrite"),
    ("files", "fseek / ftell / rewind", "PQ", r"\b(fseek|ftell|rewind)\(", r"fseek|ftell|rewind"),
    ("files", "feof / ferror", "PQ", r"\bf(eof|error)\(", r"feof|ferror"), ("files", "remove / rename", "PQ", r"\b(remove|rename)\(\"", r"\bremove\(|\brename\("),
    ("library", "math.h", "PQ", r"\b(sqrt|pow|fabs|floor|ceil|sin|cos|log|exp|round|fmod)\(", r"math\.h|sqrt|pow"),
    ("library", "abs / labs", "PQ", r"\bl?abs\(", r"\babs\b"), ("library", "rand / srand", "PQ", r"\bs?rand\(", r"\brand\b|random"),
    ("library", "qsort", "PQ", r"\bqsort\(", r"qsort"), ("library", "bsearch", "PQ", r"\bbsearch\(", r"bsearch"),
    ("library", "exit", "PQ", r"\bexit\(", r"\bexit\b"), ("library", "time.h", "PQ", r"time\.h", r"time\.h|clock\(\)"),
    ("library", "assert", "PQ", r"\bassert\(", r"assert"), ("library", "errno", "PQ", r"\berrno\b", r"errno"),
    ("library", "signal.h", "PQ", r"signal\.h", r"\bsignal"), ("library", "setjmp / longjmp", "PQ", r"setjmp", r"setjmp|longjmp"),
    ("library", "threads", "PQ", r"pthread|threads\.h", r"thread"),
    ("bugs", "undefined behavior and common bugs", "PQ", r"Bug:|bug", r"undefined behavio|common mistake|bug"),
    ("language rules", "global variables", "PQ", r"^(static )?(int|double|char|long|float|unsigned)[^(\n]*(=|;)\s*$", r"global variable"),
    ("language rules", "block scope and shadowing", "PQ", r"shadow|\{\n\s+int (\w+) =[^}]*\}", r"\bscope\b|shadow"),
    ("language rules", "const variables and parameters", "PQ", r"\bconst (int|double|char|long|float)\b", r"\bconst\b"),
    ("language rules", "designated initializers", "PQ", r"\{\s*\.\w+ =|\[\d+\] = ", r"designated initiali"),
    ("language rules", "compound literals", "PQ", r"\((struct \w+|int\[\])\)\s*\{", r"compound literal"),
    ("language rules", "variable-length arrays", "PQ", r"^\s+\w+ \w+\[[a-z_]\w*\];", r"variable[- ]length array|\bvla"),
    ("language rules", "flexible array members", "PQ", r"^\s+\w+ \w+\[\];", r"flexible array"),
    ("language rules", "anonymous structs and unions", "PQ", r"(struct|union) \{[^}]*\};\n(?!\s*\w+;)", r"anonymous (struct|union)"),
    ("language rules", "struct assignment and comparison", "PQ", r"struct \w+ \w+ = \w+;", r"copy a struct|compare (two )?structs?"),
    ("language rules", "enum values and flags", "PQ", r"enum \w* ?\{[^}]*= ", r"enum"),
    ("language rules", "array decay and sizeof", "PQ", r"sizeof\(\w+\) / sizeof\(\w+\[0\]\)", r"decay|sizeof.*(array|pointer)"),
    ("language rules", "pointer to an array", "PQ", r"\(\*\w+\)\[\d+\]", r"pointer to an array"),
    ("language rules", "read-only string literals and '\\0'", "PQ", r"'\\0'", r"\\0|null terminator|string literal"),
    ("language rules", "arrays of strings", "PQ", r"char \*?\w+\[\w*\](\[\w+\])? = \{\s*\"", r"array of strings"),
    ("language rules", "pre vs post increment", "PQ", r"\+\+\w|\w\+\+", r"pre-?increment|post-?increment|\+\+i"),
    ("language rules", "integer promotion and signed/unsigned pitfalls", "PQ", r"\bunsigned\b[^;]*<[^;]*-", r"promotion|signed and unsigned"),
    ("language rules", "floating-point precision", "PQ", r"fabs\([^)]*\) < |EPSILON|1e-\d", r"floating[- ]point|precision|0\.1"),
    ("language rules", "complex declarations", "PQ", r"\(\*\w+\)\([^)]*\)|typedef \w+ \(\*", r"complex declaration|read .*declaration"),
    ("language rules", "undefined / unspecified / implementation-defined", "Q", None, r"unspecified|implementation-defined"),
    ("language rules", "keywords and identifier rules", "Q", None, r"keyword|identifier"),
    ("io and errors", "EOF and reading until end of input", "PQ", r"\bEOF\b", r"\beof\b|end of (file|input)"),
    ("io and errors", "checking scanf's return value", "PQ", r"scanf\([^;]*\) != \d|if \(scanf", r"scanf.*return"),
    ("io and errors", "unsafe input (gets)", "Q", None, r"\bgets\b"),
    ("io and errors", "stdin / stdout / stderr and fflush", "PQ", r"\bstderr\b|fflush\(", r"stderr|stdout|fflush|buffer"),
    ("io and errors", "perror / strerror", "PQ", r"\b(perror|strerror)\(", r"perror|strerror"),
    ("io and errors", "exit codes, EXIT_SUCCESS / EXIT_FAILURE", "PQ", r"EXIT_(SUCCESS|FAILURE)", r"exit code|exit_success|return 0"),
    ("course programs", "menu-driven programs", "PQ", r"Menu|menu|&choice", r"menu"),
    ("course programs", "student or employee records", "PQ", r"struct (Student|Employee|Record)", r"record"),
    ("course programs", "bank account simulation", "PQ", r"[Bb]alance|deposit|withdraw", r"bank"),
    ("course programs", "tic-tac-toe board check", "PQ", r"tic|board\[3\]\[3\]", r"tic-tac-toe"),
    ("course programs", "day of the week", "PQ", r"day of the week|weekday|Monday", r"day of the week"),
    ("course programs", "big-number arithmetic with arrays", "PQ", r"digits\[\d{2,}\]|big", r"big number|large factorial|too big for long long|very large numbers"),
    ("course programs", "base conversion", "PQ", r"to_base|base \d+|% 16|% 8", r"base conversion|convert .* (binary|hex|octal)"),
    ("course programs", "perfect, strong and Armstrong numbers", "PQ", r"perfect|strong|armstrong|Armstrong", r"perfect number|strong number|armstrong"),
    ("course programs", "sieve of primes", "PQ", r"sieve|is_composite|composite\[", r"sieve"),
    ("data structures", "doubly linked lists", "PQ", r"->prev\b|\*prev;", r"doubly linked"),
    ("data structures", "circular linked lists", "PQ", r"circular|->next = head", r"circular linked"),
    ("data structures", "deques and circular queues", "PQ", r"deque|push_front|rear = \(rear \+ 1\) %|% CAPACITY|% SIZE", r"deque|circular queue"),
    ("data structures", "priority queues", "PQ", r"priority|sift_up|sift_down", r"priority queue"),
    ("data structures", "AVL rotations", "PQ", r"rotate_(left|right)|balance_factor|avl|AVL", r"\bavl\b|rotation"),
    ("data structures", "red-black trees", "Q", None, r"red-black"),
    ("algorithms", "bubble / selection / insertion sort", "PQ", r"bubble|selection|insertion", r"bubble sort|selection sort|insertion sort"),
    ("algorithms", "merge / quick / heap sort", "PQ", r"merge_sort|quick_sort|heap_sort|mergesort|quicksort|partition\(", r"merge sort|quick ?sort|heap ?sort"),
    ("algorithms", "counting / radix sort", "PQ", r"counting|radix", r"counting sort|radix sort"),
    ("algorithms", "LCS, edit distance, 0/1 knapsack", "PQ", r"[Cc]ommon subsequence|[Ee]dit distance|best\[c - weight\[i\]\]|lcs|LCS|knapsack", r"longest common subsequence|edit distance|knapsack"),
    ("algorithms", "mutual recursion", "PQ", "MUTUAL", r"mutual recursion|mutually recursive"),
    ("algorithms", "tail recursion", "Q", None, r"tail recursi"),
    ("memory", "program memory layout (text, data, bss, stack, heap)", "Q", None, r"\bbss\b|memory layout|data segment"),
    ("advanced", "stdatomic.h", "Q", None, r"atomic"), ("advanced", "complex.h", "Q", None, r"complex\.h|complex number"),
    ("advanced", "wide characters and locales", "Q", None, r"wchar|wide char|locale"),
    ("system software", "two-pass assembler (SYMTAB, OPTAB, LOCCTR)", "PQ", r"SYMTAB|OPTAB|LOCCTR|locctr|symtab|sym_addr\[", r"assembler"),
    ("system software", "macro processor (NAMTAB, DEFTAB, ARGTAB)", "PQ", r"DEFTAB|NAMTAB|ARGTAB|deftab|namtab|MACRO", r"macro processor|macro expansion"),
    ("system software", "absolute loader", "PQ", r"absolute loader|Text record|load address", r"absolute loader|\bloader\b"),
    ("system software", "relocating loader", "PQ", r"relocat|Modification record|PROGADDR|progaddr", r"relocat"),
    ("system software", "linker / linking loader (ESTAB)", "PQ", r"ESTAB|estab|external symbol|CSADDR|csaddr", r"\blink(er|ing)\b|external symbol"),
    ("system software", "symbol tables", "PQ", r"[Ss]ymbol table|symtab|SYMTAB|sym_name\[", r"symbol table"),
    ("system software", "lexical analyzer", "PQ", r"token|TOKEN|lexer|lexical", r"lexical|token"),
    ("headers", "standard headers (stdio, stdlib, string, math, ctype, ...)", "PQ",
     r"#include <(stdio|stdlib|string|math|ctype|stdbool|stdint|limits|time|assert|errno|signal|setjmp|stdarg|stddef|float)\.h>",
     r"header file|\.h\b"),
    ("headers", "writing your own header file", "Q", None, r"own header|create a header|write a header"),
    ("kernel", "system calls from user space (write, read, open, close)", "PQ", r"unistd\.h|fcntl\.h|\bwrite\(\d|\bopen\(\"", r"system call"),
    ("kernel", "user space vs kernel space", "Q", None, r"kernel space|user space"),
    ("kernel", "kernel modules (module_init / module_exit)", "Q", None, r"kernel module|module_init"),
    ("kernel", "printk and kmalloc", "Q", None, r"printk|kmalloc"),
    ("kernel", "interrupts, drivers and character devices", "Q", None, r"interrupt|device driver|character device"),
    ("tools", "multi-file programs and linkage", "Q", None, r"linkage|multiple files|separate files"),
    ("tools", "compilation stages", "Q", None, r"compil(e|ation) (stage|step)|preprocess.*compil.*link"),
    ("tools", "make", "Q", None, r"makefile|\bmake\b"), ("tools", "gdb debugging", "Q", None, r"\bgdb\b|debugger"),
    ("advanced", "volatile", "Q", None, r"volatile"), ("advanced", "restrict", "Q", None, r"restrict"),
    ("advanced", "_Generic", "Q", None, r"_generic"), ("advanced", "_Static_assert", "Q", None, r"static_assert"),
    ("advanced", "alignment and padding", "Q", None, r"alignment|padding"), ("advanced", "endianness", "Q", None, r"endian"),
    ("non-standard", "conio.h", "Q", None, r"conio"), ("non-standard", "graphics.h", "Q", None, r"graphics\.h"),
    ("non-standard", "port I/O", "Q", None, r"inportb|outportb|outb|port i/o"),
]


def has_recursion(code):
    """True if a function (other than main) calls itself inside its own body."""
    for m in re.finditer(r"^[\w][\w \*]*?\b(\w+)\([^;{]*\)\s*\{", code, re.M):
        name, depth, i = m.group(1), 1, m.end()
        if name == "main":
            continue
        while i < len(code) and depth:
            depth += {"{": 1, "}": -1}.get(code[i], 0)
            i += 1
        if re.search(r"\b" + name + r"\(", code[m.end():i]):
            return True
    return False


def has_mutual_recursion(code):
    """True if two functions call each other (each body contains a call of the other)."""
    bodies = {}
    for m in re.finditer(r"^[\w][\w \*]*?\b(\w+)\([^;{]*\)\s*\{", code, re.M):
        depth, i = 1, m.end()
        while i < len(code) and depth:
            depth += {"{": 1, "}": -1}.get(code[i], 0)
            i += 1
        bodies[m.group(1)] = code[m.end():i]
    return any(a != b and re.search(r"\b" + b + r"\(", bodies[a]) and re.search(r"\b" + a + r"\(", bodies[b])
               for a in bodies for b in bodies if "main" not in (a, b))


def concept_report(progs, qa):
    """Documents per concept: programs whose code matches, and Q&A whose question or answer matches."""
    codes = [code_of(d) for d in progs]
    texts = [(comment(d, "Question") + " " + comment(d, "Answer")).lower() for d in qa]
    gaps = []
    print("\n7. C CONCEPTS (programs / Q&A documents; PQ = both expected, Q = Q&A only):")
    area = None
    for ar, name, where, code_pat, qa_pat in C_CONCEPTS:
        if code_pat == "RECURSION":
            p = sum(has_recursion(c) for c in codes)
        elif code_pat == "MUTUAL":
            p = sum(has_mutual_recursion(c) for c in codes)
        else:
            p = sum(bool(re.search(code_pat, c, re.M)) for c in codes) if code_pat else 0
        q = sum(bool(re.search(qa_pat.lower(), t)) for t in texts)
        missing = (where == "PQ" and code_pat is not None and p == 0) or q == 0
        if missing:
            gaps.append(name)
        if ar != area:
            print(f"   {ar}:")
            area = ar
        print(f"     {'!!' if missing else '  '} {name:<38} {where:<3} {p:>7,} / {q:>5,}")
    print(f"   concepts with a gap (!!): {len(gaps)} of {len(C_CONCEPTS)}")


def check(docs):
    progs = [d for d in docs if "/* Explanation:" in d and "/* Answer:" not in d]     # with or without a caption
    refusals = [d for d in docs if "/* Answer: I was not trained" in d]
    qa = [d for d in docs if d.startswith("/* Question:") and "/* Answer: I was not trained" not in d]
    n = len(docs)
    print(f"1. DOCUMENTS: {n:,} | programs {len(progs):,} ({100 * len(progs) / n:.1f}%) | "
          f"Q&A {len(qa):,} ({100 * len(qa) / n:.1f}%) | not-trained answers {len(refusals):,} "
          f"({100 * len(refusals) / n:.1f}%)")
    print(f"   programs without a caption (explain the code): {sum(not d.startswith('/* Caption:') for d in progs):,}; "
          f"with a trace: {sum('/* Trace:' in d for d in progs):,}")

    caps = [comment(d, "Caption") for d in progs if d.startswith("/* Caption:")]
    openers = collections.Counter(" ".join(c.split()[:2]) for c in caps)
    first = collections.Counter(c.split()[0] if c else "" for c in caps)
    print(f"\n2. CAPTION OPENERS: {len(openers):,} different first-two-word openers; "
          f"the most common one is {100 * openers.most_common(1)[0][1] / len(caps):.1f}% of captions")
    print("   first word:", share(first, len(caps)))
    print("   first two words:", share(openers, len(caps)))
    lengths = [len(c.split()) for c in caps]
    print(f"   caption length in words: median {statistics.median(lengths)}, "
          f"10th-90th percentile {sorted(lengths)[len(lengths) // 10]}-{sorted(lengths)[9 * len(lengths) // 10]}")

    nums = [float(x) for c in caps for x in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", c)]
    if nums:
        buckets = collections.Counter(
            "negative" if v < 0 else "0" if v == 0 else "1-10" if v <= 10 else "11-50" if v <= 50
            else "51-100" if v <= 100 else "101-1000" if v <= 1000 else "over 1000" for v in nums)
        dec = sum(1 for v in nums if v != int(v))
        print(f"\n3. NUMBERS IN CAPTIONS: {len(nums):,} values; "
              + ", ".join(f"{k} {100 * buckets[k] / len(nums):.1f}%" for k in
                          ("negative", "0", "1-10", "11-50", "51-100", "101-1000", "over 1000"))
              + f"; with decimals {100 * dec / len(nums):.1f}%")

    types = collections.Counter()
    params = collections.Counter()
    for d in progs:
        code = code_of(d)
        for t in ("unsigned", "long", "short", "char", "float", "double", "int", "bool", "struct"):
            types[t] += len(re.findall(r"\b" + t + r"\b", code))
        for m in re.finditer(r"^\w[\w\s\*]*?\b(\w+)\(([^)]*)\)\s*\{", code, re.M):
            if m.group(1) != "main":
                args = m.group(2).strip()
                params[0 if args in ("", "void") else args.count(",") + 1] += 1
    total = sum(types.values())
    print(f"\n4. CODE: type keywords: {share(types, total, top=9)}")
    if params:
        print(f"   parameters per function (besides main): "
              + ", ".join(f"{k}: {100 * v / sum(params.values()):.1f}%" for k, v in sorted(params.items())))

    expls = [comment(d, "Explanation") for d in progs]
    expls = [e for e in expls if e]
    sentences = [s for e in expls for s in re.split(r"(?<=[.!?])\s+", e) if s]
    shapes = collections.Counter(shape(s) for s in sentences)
    top100 = sum(v for _, v in shapes.most_common(100))
    sample = sentences[:20000]                                  # a fixed-size slice, so files of any size compare
    distinct = len({shape(x) for x in sample})
    starts = collections.Counter(" ".join(e.split()[:2]) for e in expls)
    prints = sum(1 for e in expls if re.search(r"\b(prints?|output|shows?|displays?|never ends|runs forever)\b", e))
    print(f"\n5. EXPLANATIONS: {len(expls):,}; {len(shapes):,} different sentence shapes in {len(sentences):,} sentences")
    print(f"   the 100 most common shapes cover {100 * top100 / len(sentences):.1f}% of sentences; "
          f"different shapes in the first {len(sample):,} sentences: {distinct:,}")
    print(f"   say what the program prints: {100 * prints / len(expls):.1f}%")
    print("   first two words:", share(starts, len(expls), top=6))
    print("   most repeated shapes:")
    for s, v in shapes.most_common(5):
        print(f"     {v:>6,}  {s[:110]}")

    qs = [comment(d, "Question") for d in qa]
    answers = collections.Counter(comment(d, "Answer")[:60] for d in qa)
    print(f"\n6. Q&A: {len(qs):,} questions, {len(answers):,} different answers (about one per topic); "
          f"{len(set(qs)):,} different question wordings, {len(set(qs)) / max(1, len(answers)):.1f} per answer")
    concept_report(progs, qa)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--skip", type=int, default=0, help="leave out the first N documents")
    args = ap.parse_args()
    check(split_docs(open(args.file, encoding="utf-8").read())[args.skip:])
