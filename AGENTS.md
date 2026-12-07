# AGENTS.md

Open Interpreter, reworked: a Python CLI (3.12+, developed on 3.14) that lets an LLM act on a
machine by running code. The goal of this branch is a **low-token agentic harness for systems
management and coding, on local and remote models**, where the model acts mainly through
**Python actions** in a persistent kernel and JSON tool calls are optional. Uses LiteLLM,
ipykernel/jupyter-client, Rich, FastAPI.

This is branch `rework` of the fork `velinxs/open-interpreter`. It forked from endolith's
`classic/develop` and is **not expected to merge back**; depend freely on its own structure.
Fixes flow one way, from `upstream/main` and `upstream/classic/develop` into here, by hand:
upstream rewrote `classic/develop`'s history and the files are split differently, so nothing
cherry-picks. The original [openinterpreter/openinterpreter](https://github.com/openinterpreter/openinterpreter)
is an unrelated Rust agent, and openinterpreter.com now belongs to an unrelated product: **no
code here may contact that domain** (`tests/core/test_no_telemetry.py` enforces it).

`docs/REWORK-REVIEW-2026-12-01.md` is the whole-repo review this work follows: what is
off-goal, measured token costs, known defects, and which tests each change touches.

## What matters here

- **Tokens.** Anything in the system prompt or a tool schema is sent with every request, and
  anything printed into the conversation is re-sent with every later one. Measure, don't
  estimate (`tiktoken`, `cl100k_base`); the budget tests record the current figures. Prefer an
  error message at the call site to a standing instruction.
- **Python actions first.** A capability should exist as a call in the kernel
  (`toolbox.files.read`, `toolbox.browser.open`) backed by the same engine as any tool-call
  version of it, so the two ways of working cannot drift apart.
- **Desktop control is a primary feature** and must keep working: `--os`, the toolbox's
  `mouse`/`keyboard`/`display`, and the private Xvfb screen in `toolbox/display/virtual.py`.
- **The browser is obscura** (`toolbox.web.fetch` fallback and `toolbox.browser`), an external
  binary found through `INTERPRETER_OBSCURA`. Tests must not start a real one by accident;
  `tests/conftest.py` points that variable at nothing by default.
- **Headless is a first-class caller.** Nothing may block on a prompt, sleep for effect, or
  swallow an error when there is no terminal: raise instead.

## Development setup

    uv sync --python 3.14 --group dev --extra server
    .venv/bin/ruff check interpreter tests scripts
    env -u OPENAI_API_KEY .venv/bin/python -m pytest -q -m "not integration" --timeout=300 tests

The full suite runs in one process in about five minutes and must be green. Unset
`OPENAI_API_KEY`: with it set, `integration` tests make real, billed API calls. Tests that
need a real kernel, Xvfb or obscura start one and are skipped where it is missing. No module
may exceed 600 lines (`tests/test_module_sizes.py`); put new code in a new module rather than
growing one.

## Configuration

Runtime settings come from profiles: YAML, JSON or Python files in the user config
directory (`~/.config/open-interpreter/profiles/` on Linux). `docs/profiles.md` is
the reference — search order, every settable key with its type and default, the
`version:` key a headless deployment must pin, the four `auto_run` modes and their
rule format, precedence between profile/flag/environment, and a list of known rough
edges in the loader. Read it before changing anything under
`interpreter/terminal_interface/profiles/` or the flag table in
`interpreter/terminal_interface/arguments.py`, and update it when those change.

The default profile is `develop.yaml` (`_DEFAULT_PROFILE` in `arguments.py`).

## Code change guidelines

### Testing

- **Always write or update unit tests** when changing code. New functions/methods need tests; bug fixes need regression tests.
- **Every test function must have a docstring** explaining what behavior it verifies and why. Someone who breaks the test must be able to understand what they broke and what the intended behavior is.

### Documentation

When changing code, update **all** relevant documentation:

- **Code comments and docstrings** — keep them accurate and up-to-date.
- **`docs/` folder** — update any affected documentation pages.
- **README files** — the project has READMEs in multiple languages (`README.md`, `docs/README_ZH.md`, `docs/README_JA.md`, `docs/README_ES.md`, …). If you change something documented in the English README, update the translated versions too.
- **`AGENTS.md`** — update this file if the development guidelines change or there is something non-obvious that an agent needs to know in future jobs.

### Commits

- **Make every commit a small, self-contained, working unit that completes one coherent idea—and nothing else** (i.e., both atomic and logical). Unrelated edits belong in separate commits even when each is small (e.g. a workflow trigger change and a pytest marker are two commits). A commit's idea includes everything that supports it—its tests, documentation, and any CI/workflow changes for it—so keep those in the same commit as the code they describe, not in a later commit for a different feature, and reviewers can read commit-by-commit while `git revert <commit>` undoes one idea cleanly.
- **Fold follow-up fixes into the commit that caused the problem.** If a commit in an unmerged branch needs a small fix (e.g. it broke CI), squash that fix into the original commit with `git rebase -i` (mark it `fixup`) rather than stacking a "fix CI" commit on top. History should read as if each commit was correct the first time, so every commit is one coherent, CI-green unit.  (Actually in `develop` if the fix is several commits later, just leave it clearly marked so it can be folded into the feature PR later.)
- **Write comprehensive commit messages.** The subject line is a concise summary; the body must explain the problem being solved, the chosen approach, and any trade-offs. Provide the *context* that makes the diff understandable—why each change exists and what it achieves. Avoid meta-commentary about the commit itself (e.g., "fixing my commit according to instructions"). Keep process discussion in chat.
- **Use Conventional Commits** (e.g., `feat:`, `fix:`, `docs:`, `test:`, `chore:`) to categorize changes and enable automated changelog generation.

### Comments

- **Code comments** explain *why*: the intent, non-obvious reasoning, edge cases, and business logic. If a comment is needed to restate what the code does, rewrite the code to be clearer instead. Historical context that explains current behavior is acceptable. Remove meta-commentary about the development process (e.g., "fixing my commit according to instructions" or "now following the directions"). Keep process discussions in chat, not in comments or commit messages.
- Don't delete or omit comments while changing things. Comments are just as important as code.

### PRs and Issues

- Work lands on `rework` as commits pushed to the fork; there are no PRs for it and nothing
  here is staged for upstreaming.
- A fix worth offering to endolith is a separate, small PR against `upstream/main`, cut from
  `upstream/main` in its own worktree, never from this branch.
