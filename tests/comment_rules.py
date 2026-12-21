# The rules of commenting_ruleset.md that a script can check (its section 11), for test_comment_rules.py and by hand:
#   python tests/comment_rules.py check [files ...]   each problem as file:line: problem (no files: the package's and
#                                                     the tests' .py files)
#   python tests/comment_rules.py same-code OLD NEW   whether two versions of a file are the same code once docstrings
#                                                     are stripped: a comment-only pass changed no code
# Checked: every def and class line ends with a comment; no line is over WIDTH characters; comments start with '# ';
# docstrings have their quotes on lines of their own and are indented 4 more than their def; in a file with groups,
# the first line names the file, each banner is as the ruleset shows it (numbered 1, 2, ... after two blank lines),
# with a description, a line of only '#', a FLOW heading of the ruleset's forms and one blank line before the code,
# and the header's CONTENTS lists the groups as the banners do. Accuracy, FLOW order and one home per fact are read.
import ast
import glob
import io
import os
import re
import sys
import tokenize

WIDTH = 120  # the banners' width: no line is longer
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # the repository
FILES = (sorted(glob.glob(os.path.join(ROOT, "src", "immersa", "*.py")))  # the files checked by default
         + sorted(glob.glob(os.path.join(ROOT, "tests", "*.py"))))
EDGE = "#" * WIDTH  # a banner's first and last lines
SPACE = "###" + " " * (WIDTH - 6) + "###"  # its second and fourth
TITLE = re.compile(r"###   (\d+)\. ([A-Z0-9][A-Z0-9 ,:'-]*[A-Z0-9]) +###$")  # its title line: number, title
FLOW = re.compile(r"# FLOW( \((in call order|in order|separate )[^()]*(\([^()]*\)[^()]*)*\))?$")  # a FLOW heading
CONTENTS_ENTRY = re.compile(r"#\s+(\d+)\. ([A-Z0-9][A-Z0-9 ,:'-]*?)(?:  |$)")  # a CONTENTS line: number, title


def check(path):  # a file -> [(line number, problem)], in line order
    text = open(path, encoding="utf-8").read()
    lines = text.split("\n")
    comments = _comments(text)
    problems = [(n, f"{len(line)} characters, over {WIDTH}") for n, line in enumerate(lines, 1) if len(line) > WIDTH]
    for n, comment in comments.items():
        if not (comment == "#" or comment.startswith(("# ", "###")) or (n == 1 and comment.startswith("#!"))):
            problems.append((n, f"comment doesn't start with '# ': {comment[:40]!r}"))
    problems += _definitions(ast.parse(text), lines, comments)
    problems += _groups(path, lines)
    return sorted(problems)


def _comments(text):  # line number -> the comment on it (from the tokenizer: a '#' in a string isn't one)
    return {token.start[0]: token.string for token in tokenize.generate_tokens(io.StringIO(text).readline)
            if token.type == tokenize.COMMENT}


def _definitions(tree, lines, comments):  # problems with def / class lines and docstrings
    problems = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if node.lineno not in comments:
            problems.append((node.lineno, f"no comment on the def / class line ({node.name})"))
        if ast.get_docstring(node, clean=False) is None:
            continue
        doc = node.body[0]
        quotes = ('"""', "'''", 'r"""', "r'''")
        if lines[doc.lineno - 1].strip() not in quotes or lines[doc.end_lineno - 1].strip() not in quotes:
            problems.append((doc.lineno, f"docstring quotes not on lines of their own ({node.name})"))
        indent = len(lines[doc.lineno - 1]) - len(lines[doc.lineno - 1].lstrip())
        if indent != node.col_offset + 4:
            problems.append((doc.lineno, f"docstring not indented 4 more than its def ({node.name})"))
        for n in range(doc.lineno + 1, doc.end_lineno):
            if lines[n - 1].strip() and len(lines[n - 1]) - len(lines[n - 1].lstrip()) < indent:
                problems.append((n, f"docstring text indented less than its quotes ({node.name})"))
    return problems


def _groups(path, lines):  # problems with the banners, the groups' layout and the header's CONTENTS
    problems = []
    starts = [i for i in range(len(lines) - 4) if lines[i] == EDGE and lines[i + 4] == EDGE]  # each banner's first
    if not starts:  # a short file with one job: no groups
        return problems
    if lines[0] != f"# {os.path.basename(path)}":
        problems.append((1, f"the first line isn't '# {os.path.basename(path)}'"))
    banners = []  # (number, title) of each
    for i in starts:
        title = TITLE.match(lines[i + 2])
        if lines[i + 1] != SPACE or lines[i + 3] != SPACE:
            problems.append((i + 2, "the banner's 2nd and 4th lines aren't '###', 114 spaces, '###'"))
        if not title or len(lines[i + 2]) != WIDTH:
            problems.append((i + 3, "the banner's title line isn't '###   <n>. <TITLE>' padded to '###'"))
        else:
            banners.append((int(title.group(1)), title.group(2)))
        if not (lines[i - 1] == lines[i - 2] == "" and lines[i - 3] != ""):
            problems.append((i + 1, "the banner isn't preceded by exactly two blank lines"))
        problems += _group_layout(lines, i + 5)
    if [number for number, _ in banners] != list(range(1, len(banners) + 1)):
        problems.append((starts[0] + 3, f"the groups aren't numbered 1, 2, 3, ...: {[n for n, _ in banners]}"))
    problems += _contents(lines, banners)
    for n, line in enumerate(lines, 1):
        if not line.startswith("# FLOW"):
            continue
        heading, k = line, n  # (a long bracket may go on to the next lines)
        while heading.count("(") > heading.count(")") and k < len(lines) and lines[k].startswith("# "):
            heading, k = heading + " " + lines[k][2:], k + 1
        if not FLOW.match(heading):
            problems.append((n, f"not one of the ruleset's FLOW headings: {line[:60]!r}"))
    return problems


def _group_layout(lines, first):  # problems under one banner: description, '#', FLOW, one blank line, code
    flow = first
    while flow < len(lines) and lines[flow].startswith("#") and not lines[flow].startswith("# FLOW"):
        flow += 1
    if flow == first or flow >= len(lines) or not lines[flow].startswith("# FLOW"):
        return [(first + 1, "the group has no description, then a FLOW heading")]
    if lines[flow - 1] != "#":
        return [(flow + 1, "the FLOW heading isn't preceded by a line of only '#'")]
    end = flow
    while end < len(lines) and lines[end].startswith("#"):
        end += 1
    if end + 1 >= len(lines) or lines[end] != "" or lines[end + 1] == "":
        return [(end + 1, "the FLOW isn't followed by exactly one blank line, then code")]
    return []


def _contents(lines, banners):  # problems with the header's CONTENTS: every group, numbered and titled as its banner
    try:
        start = lines.index("# CONTENTS")
    except ValueError:
        return [(1, "a file with groups, but no '# CONTENTS' in its header")]
    entries, n = [], start + 1
    while n < len(lines) and lines[n] != "#":
        entry = CONTENTS_ENTRY.match(lines[n])
        if entry:
            entries.append((n + 1, int(entry.group(1)), entry.group(2).strip()))
        n += 1
    problems = []
    if [number for _, number, _ in entries] != [number for number, _ in banners]:
        problems.append((start + 1, f"CONTENTS numbers {[e[1] for e in entries]} aren't the banners' "
                                    f"{[b[0] for b in banners]}"))
    for (line, number, title), (_, banner) in zip(entries, banners):
        if not (banner == title or banner.startswith(title + ":")):
            problems.append((line, f"CONTENTS title {title!r} isn't group {number}'s banner title {banner!r}"))
    return problems


def same_code(old, new):  # two files -> (whether they are the same code once docstrings are stripped, a message)
    def stripped(path):  # the file's syntax tree without its docstrings
        tree = ast.parse(open(path, encoding="utf-8").read())
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                body = node.body
                if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                        and isinstance(body[0].value.value, str):
                    node.body = body[1:] or [ast.Pass()]
        return tree
    a, b = stripped(old), stripped(new)
    if ast.dump(a) == ast.dump(b):
        return True, "same code"
    for x, y in zip(a.body, b.body):
        if ast.dump(x) != ast.dump(y):
            return False, f"different code from line {getattr(y, 'lineno', '?')} of {new}"
    return False, f"different code: {len(a.body)} top-level statements, then {len(b.body)}"


def main(argv):  # the command line (see the top of this file) -> exit status: 0 if no problem
    if argv[:1] == ["same-code"] and len(argv) == 3:
        same, message = same_code(argv[1], argv[2])
        print(message)
        return 0 if same else 1
    if argv[:1] == ["check"]:
        problems = [(path, n, message) for path in (argv[1:] or FILES) for n, message in check(path)]
        for path, n, message in problems:
            print(f"{os.path.relpath(path)}:{n}: {message}")
        print(f"{len(problems)} problems")
        return 1 if problems else 0
    print(__doc__ or "usage: comment_rules.py check [files ...] | same-code OLD NEW")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
