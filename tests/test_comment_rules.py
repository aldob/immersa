# Tests of the comments' layout (commenting_ruleset.md): the rules a script can check (comment_rules.py), over every
# .py file of the package and of the tests, and comment_rules.py's own same-code check. Accuracy, FLOW order and one
# home per fact are checked by reading (the ruleset, section 11).
import os

import pytest

import comment_rules as R


@pytest.mark.parametrize("path", R.FILES, ids=lambda path: os.path.relpath(path, R.ROOT))
def test_comment_rules(path):  # no problem a script can find in the file (each listed as file:line: problem)
    problems = R.check(path)
    assert not problems, "\n".join(f"{os.path.relpath(path, R.ROOT)}:{n}: {message}" for n, message in problems)


def test_same_code(tmp_path):  # a change to comments and docstrings only is the same code; any other change isn't
    old, comments, code = (tmp_path / name for name in ("old.py", "comments.py", "code.py"))
    old.write_text('def f(x):  # x plus one\n    """\n    Adds one.\n    """\n    return x + 1\n')
    comments.write_text("def f(x):  # x + 1\n    # (no docstring)\n    return x + 1  # one more\n")
    code.write_text("def f(x):  # x plus one\n    return x + 2\n")
    assert R.same_code(str(old), str(comments))[0] and not R.same_code(str(old), str(code))[0]


def test_checks_find_problems(tmp_path):  # each kind of problem is found (so a passing file means something)
    path = tmp_path / "bad.py"
    path.write_text("def f():\n    '''One line.'''\n    return 1  #no space\n" + "x = 1" + " " * 120 + "\n")
    problems = [message for _, message in R.check(str(path))]
    assert any("no comment on the def" in m for m in problems) and any("docstring quotes" in m for m in problems)
    assert any("doesn't start with '# '" in m for m in problems) and any("over 120" in m for m in problems)
