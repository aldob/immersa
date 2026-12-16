# Tests of the immersa-app command (__main__.py): started with no terminal, its output (Python's and what libraries
# write themselves) goes to the log, a start that fails is logged and reported in a message box, and the message box
# uses each system's own dialog. run_app points the process's output elsewhere, so it runs in a child process.
import os
import subprocess
import sys
import textwrap

import pytest

from immersa import __main__ as command

SOURCE = os.path.dirname(os.path.dirname(command.__file__))  # the folder holding the immersa package


def test_failed_start_logged(tmp_path):  # no terminal: output, C-level output and the traceback in the log; exit 1
    code = textwrap.dedent(f"""
        import os, sys
        sys.path.insert(0, {SOURCE!r})
        from immersa import __main__ as command
        def run():  # stands in for the immersa command: prints, writes as a library would, then fails
            print("printed by Python")
            os.write(2, b"written by a library\\n")
            raise RuntimeError("could not start")
        command.run = run
        command._message_box = lambda title, text: print("message box:", title)
        command.run_app()
    """)
    env = {k: v for k, v in os.environ.items() if k not in ("LOCALAPPDATA",)}
    env["HOME"] = str(tmp_path)
    result = subprocess.run([sys.executable, "-c", code], env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
    assert result.returncode == 1
    log = (tmp_path / ".immersa" / "immersa.log").read_text()
    assert log.startswith("Immersa ") and "started" in log.splitlines()[0]
    for line in ("printed by Python", "written by a library", "RuntimeError: could not start",
                 "message box: Immersa couldn't start"):
        assert line in log


def test_message_box_macos(monkeypatch):  # macOS: an AppleScript dialog, the text passed as an argument
    calls = []
    monkeypatch.setattr(command.sys, "platform", "darwin")
    monkeypatch.setattr(command.subprocess, "run", lambda args, **kwargs: calls.append(args))
    command._message_box("Title", 'Text with "quotes" and \\ backslashes')
    (args,) = calls
    assert args[0] == "osascript" and args[-2:] == ["Title", 'Text with "quotes" and \\ backslashes']


@pytest.mark.parametrize("tool", ["zenity", "kdialog", None])
def test_message_box_linux(monkeypatch, tool):  # Linux: zenity, else kdialog, else nothing (and no error)
    calls = []
    monkeypatch.setattr(command.sys, "platform", "linux")
    monkeypatch.setattr(command.shutil, "which", lambda name: f"/usr/bin/{name}" if name == tool else None)
    monkeypatch.setattr(command.subprocess, "run", lambda args, **kwargs: calls.append(args))
    command._message_box("Title", "Text")
    assert [args[0] for args in calls] == ([tool] if tool else [])
