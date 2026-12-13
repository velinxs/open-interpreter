# Rework review, 2026-12-01

A whole-repo read of branch `rework` (HEAD `1c1c42e8`), with one question:
what has to change for this to be a **low-token agentic harness for systems
management and coding, on local and remote models**, where the model acts
mainly through **Python actions** and JSON tool calls are optional.

This is a plan, not a change. Nothing in the tree was modified to produce it.

## How this was produced, and what it is worth

- **Read by me, in full:** the request path. `core/respond.py`, `core/core.py`,
  `core/llm/{llm,text,completions}.py`, the head of `tool_calling.py`,
  `default_system_message.py`, `assemble_system_message.py`, the default
  profiles, plus (earlier this session) `tool_schema.py`, `tool_dispatch.py`,
  `file_edit.py`, `replace.py`, `read_file.py`, `run_read.py`, `approval.py`,
  `execution_allowlist.py`, `session.py`, `message_stream.py`.
- **Read by four reviewers, in full, with a fixed brief:** `core/terminal/`
  (languages), `core/toolbox/` and `computer_use/`, `terminal_interface/` and
  all 29 bundled profiles, `server/`, `core/utils/`, packaging, installers, CI,
  README, AGENTS.md and the rework spec. Roughly 22,000 of the 31,800 lines.
- **Tests:** not re-read for this note. Test impact below comes from grep
  counts by the reviewers and from the per-test audit done on 2026-11-10.
- **Marks used below.** `[V]` I checked it myself, by reading the lines or by
  running something. `[R]` a reviewer reported it with file:line and I did not
  re-check. Token figures marked "measured" were counted with `cl100k_base` on
  this tree; others are estimates at 4 characters per token.

Nothing here was tested against a real model. Every token saving is arithmetic
on prompt text, not an observed change in behaviour.

---

## 1. Where it stands

### 1.1 Size

31,819 lines of Python in `interpreter/` and `scripts/`, 206 files, 80 test
files (about 19,000 lines).

| Area | Lines | On-goal? |
|---|---|---|
| `core/` loop, llm, tools, utils | ~9,500 | yes |
| `core/terminal/` (12 languages) | ~3,500 | python + bash are; ~890 lines are other languages |
| `core/toolbox/` | 7,395 | ~1,200-1,500 are; the rest is desktop/macOS automation |
| `computer_use/` | 1,400 | no (separate Anthropic-only loop) |
| `terminal_interface/` | ~6,500 | partly; 2,476 lines are bundled profiles, most stale |
| `server/` | 1,364 | the OpenAI route is; the websocket stack is not |
| `scripts/wtf.py` | 450 | no |

### 1.2 What one request costs before the conversation (measured)

Default profile (`develop.yaml`: `gpt-4.1-mini`, toolbox API on):

| Piece | Tokens |
|---|---|
| Base system prompt (`default_system_message`) | 1,453 |
| Language note (React) | 63 |
| System information block | 112 |
| Toolbox listing (names mode) | 452 |
| `execute` schema (describes 12 languages) | 429 |
| `edit` schema | 482 |
| `read` schema | 151 |
| Tool-calling appendix | 252 |
| **Tool-calling mode, toolbox on** | **3,398** |
| Tool-calling mode, toolbox off | 2,946 |
| Text mode (model acts through code blocks), toolbox on | 2,080 + ~26 |

A 20-step task therefore spends about 68,000 prompt tokens on fixed text
alone in the default mode, before any output is counted. Provider prefix
caching hides part of that for remote models; a local model pays it in
context and in prompt evaluation whenever the cache misses.

### 1.3 What each step adds (per code call)

- **Python REPL state trailer**, every Python call, never removed from
  history: `[Python REPL State: CWD … | Already imported … | Variables …]`,
  30-100+ tokens and growing with the namespace; the visible variable list has
  no cap `[R]`. There is no switch that turns it off; `strip_redundant_code`
  only disables the rewrites `[R]`.
- **Text-mode output wrapper**, every code output: `Code output: {content}`
  plus "What does this output mean / what's next (if anything, or are we
  done)?" (`core.py` default `code_output_template`), about 22 tokens `[V]`.
- **Truncation banner**, every output over 2,800 characters: about 105 tokens
  of advice plus about 85 for the spill note `[V]` for the text, `[R]` for the
  counts. The banner embeds the data length, so its own "remove the previous
  banner" check stops matching and banners stack; a reviewer reproduced two
  headers after the second overflow chunk `[R]`.
- **Web toolbox hints**, about 30 tokens on every web call and again in every
  result `__repr__` `[R]`.
- **Hidden completions:** auto-titling the saved conversation makes up to 3
  extra LLM calls with a ~500-token prompt and up to 12k characters of
  transcript `[R]`. On a local model that is a visible stall.

### 1.4 One step per request

Text mode stops at the first closing code fence (`text.py`: "Stop at the first
closing fence: respond() runs the code and asks again") `[V]`. Tool-calling
mode sends `parallel_tool_calls: false` and answers extra calls instead of
running them `[V]`. So every action is a full request. That is a deliberate
correctness choice, and it is also the single largest multiplier on the fixed
cost in 1.2. See 3.3.

---

## 2. Fix first: things that are unsafe or wrong regardless of direction

These are small and do not depend on any design decision.

### 2.1 Data leaving the machine, or code arriving from outside

| # | What | Where | Mark |
|---|---|---|---|
| S1 | `contribute_conversation` POSTs whole conversations to `https://api.openinterpreter.com/v0/contribute/`. AGENTS.md says that domain now belongs to an unrelated product. Opt-in, but the launch logic also advertises `--model i` on first run and sleeps 1 s. | `terminal_interface/contributing_conversations.py:180-193`, `start_terminal_interface.py:305,390` | `[V]` |
| S2 | `--profile i.com/<name>` fetches from `openinterpreter.com/profiles/` and a `.py` result is executed as the profile's start script. Remote code from a domain the project no longer controls. | `profiles/profiles.py:91-95,131-135` | `[V]` |
| S3 | The hosted `i` model: `llm.py` rewrites model `i` to `api.openinterpreter.com/v0`, and `respond.py` offers to switch to it on an access error, noting conversations "will be used to train". | `core/llm/llm.py` (model `i` branch), `core/respond.py` (three prompts) | `[V]` |
| S4 | `computer_use/loop.py` posts name and email to a hard-coded Supabase waitlist, and `--os --server` exposes an unauthenticated completions route on `0.0.0.0:8000`. | `computer_use/loop.py:466,510` | `[R]` |
| S5 | Update check hits PyPI with no timeout, compares versions as strings, and tells the user to `pip install --upgrade open-interpreter`, which would replace this fork with upstream. | `utils/check_for_update.py`, `start_terminal_interface.py:256` | `[R]` |

Proposal: delete S1-S5 outright. None serves the goal.

### 2.2 Approval can be bypassed

| # | What | Where | Mark |
|---|---|---|---|
| A1 | Server `POST /settings` blocks the public names (`auto_run_mode`, …) but then `setattr`s any attribute that exists, so `_auto_run_mode` and `_session_allowlist_rules` are settable by a client. `system_message` and `llm.api_base` are open too. | `server/app.py:55-67,397-417` | `[V]` |
| A2 | `render_message` executes anything between `{{` and `}}` in the system prompt as Python in the kernel, with no approval. The server appends the client's system prompt before that step, so a client can run code by sending a system message. Custom instructions take the same path. | `core/render_message.py`, `utils/assemble_system_message.py:16-18` | `[V]` |
| A3 | A sub-agent is built with `auto_run=True` and ignores the parent's allowlist/denylist; its depth cap is bypassed by writing `OpenInterpreter()` directly. The session API key is in the kernel's environment, readable by model-run code. | `core/subagent.py:46-58`, `llm/session_env.py` | `[R]` |
| A4 | Action files: the import-time check accepts any assignment without inspecting its value, so `x = os.system(...)` at module top level runs on `load()`. Decorators, default arguments and class bodies run too. The action's docstring line is injected into every later system prompt. | `toolbox/actions/actions.py:59-84`, `toolbox.py:107-119` | `[V]` for the Assign case |
| A5 | Spill file is `/tmp/oi_outputs_<pid>.log`, created with exists-then-`O_CREAT` (no `O_EXCL`/`O_NOFOLLOW`), never deleted, shared by every interpreter in the process. | `core/utils/spill.py` | `[R]` |
| A6 | `terminal.py` intercepts `apt install`, runs it outside the shell, installs only the last token and blocks on `getpass`. | `core/terminal/terminal.py:92-111,171-178` | `[R]` |

Proposal: A1 whitelist settable keys and reject `_` names. A2 remove `{{}}`
execution (nothing shipped uses it) or at minimum never apply it to client or
user text. A3 children inherit the parent's mode and rules, plus a turn and
time budget. A4 walk the AST for calls in assignment values, decorators and
defaults; cap the summary length. A5 `mkstemp` per interpreter, delete at exit.
A6 delete.

### 2.3 Plain bugs on the request path

| # | What | Where | Mark |
|---|---|---|---|
| B1 | `if self.temperature:` means the default `temperature = 0` is never sent; the provider's default applies. Same shape for `max_tokens`. Every bundled profile that sets `temperature: 0` is affected. | `core/llm/llm.py:447` | `[V]` read, not confirmed on the wire |
| B2 | When a model rejects tools, the fallback re-converts `interpreter.messages`, which carries no system message, and skips trimming and secret sanitising for that request. | `core/llm/llm.py`, `FunctionCallingNotSupportedError` handler | `[V]` read, not run |
| B3 | Temporary provider errors (429/503/"timeout"/"unavailable", matched by substring) are retried every 2 s with no cap and no backoff. Headless, that is an infinite loop. | `core/respond.py`, `_is_temporary_provider_error` path | `[V]` |
| B4 | Any `gpt-4*` model, including the default `gpt-4.1-mini`, is forced to `context_window=123000, max_tokens=4096`. | `start_terminal_interface.py:233-237` | `[R]` |
| B5 | Default trimming is litellm's sliding window on every request, which moves the cut each turn and defeats prefix caching. `retention_ratio` (cache-aware) is off by default. An unknown model silently gets an 8,000-token window. | `core/llm/llm.py` trim block | `[V]` |
| B6 | `cache_aware_trim` compares its target against messages only while its early exit includes the system message, so with a large prompt and a small window nothing is dropped. | `llm/utils/cache_aware_trim.py` | carried from memory, 2026-11-09 |
| B7 | `toolbox.ai.query`/`summarize`: the reduce loop never reassigns `responses`; more than one chunk loops forever. `fast_llm` swaps `interpreter.messages` from a thread pool. | `toolbox/ai/ai.py:102-131` | `[V]` for the loop |
| B8 | `/tokens` counts the pre-LMC message schema, so modern messages count as 0. | `magic_commands.py:278`, `utils/count_tokens.py` | `[R]` |
| B9 | Blank-line removal in the Python preprocessor corrupts triple-quoted strings (`"""a\n\nb"""` becomes `"""a\nb"""`) when active-line is off or the block has `!`/`%` lines. `ast.unparse` drops comments from executed code. Tracebacks show the injected `print('##active_lineN##')` lines and shifted line numbers. | `languages/python_preprocess.py:301-324` | `[R]` reviewer ran both |
| B10 | After a shell is killed or stopped, its tracked cwd is stale, and the redundant-`cd` stripper then removes the `cd` from `cd /proj && make`, so `make` runs in the launch directory. | `languages/subprocess_language.py`, `cwd_tracking.py` | `[R]` |
| B11 | Ruby drops any output line containing "nil"; JavaScript strips leading/trailing dots; Java uses `file_name` before assignment. | `languages/{ruby,javascript,java}.py` | `[R]` |

### 2.4 The kernel flake now has a mechanism

Two full-suite runs died on 2026-11-25 with `abort()` inside libzmq under
`zmq_poll` in an `iopub_message_listener` thread, and multi-file runs stalled
for minutes. The reviewer's read of `jupyter_language.py` gives a concrete
path `[R]`:

- `terminate()` and `_restart_kernel()` call `kc.stop_channels()` then
  `km.shutdown_kernel()` without setting `finish_flag` or joining the listener.
- The listener is a non-daemon thread; its generic `except` retries 100 times
  with no sleep on a closed channel.
- `_execute_code` starts a new listener without checking the previous one.
  `finish_flag` is one shared boolean, reset at the start of the next run and
  again by the state query, within microseconds of an interrupt, before the
  old listener's 50 ms poll can see it.
- So two listeners can be alive, the old one filtering on the *current*
  execution id and writing to an abandoned queue.

This matches the abort (a socket closed under a polling thread) and the stalls
(a listener swallowing the next execution's idle). It is still an inference
from reading: nobody has yet forced the race on purpose.

Upstream has a fix for exactly this area that rework does not: `d41313053`
"wait for a stuck listener and fence listeners by request generation" (36
lines plus a 95-line test). See section 5.

Also here: `_capture_output` sleeps 0.1 s before every queue read (about 10
chunks/s, at least 0.3 s tail per execution), every Python call is two kernel
executions (code, then the 2.7 KB state snippet), and kernel start is six
executions plus an unconditional `matplotlib.pyplot` import `[R]`.

---

## 3. The target shape

### 3.1 Python actions first, tool calls optional

Today the two modes are unequal in the wrong direction for this goal:

| Capability | Tool-calling mode | Text / Python-action mode |
|---|---|---|
| Run code | `execute` | fenced block |
| Numbered file read | `read` tool | **none**. `toolbox.files.get_reader` prints `N: line` after `line.strip()`, destroying indentation `[V]`, in a different format from `read`. |
| Exact-text replace | `edit` with `replace` | `toolbox.files.edit` (same engine since 2026-11-25), **but only if the toolbox API is on**, and nothing in the base prompt mentions it |
| Preview + approval of an edit | yes (diff) | no: it is just Python the user approves as code |
| Fixed cost | 2,946-3,398 | ~2,100 |

Proposal, in order:

1. **One file API in the kernel, always present:** `read(path, start, end)`,
   `edit(path, old, new)`, `write(path, text)`, backed by the existing engines
   (`read_file.run_read`, `replace.replace_text`). Bare globals or
   `toolbox.files.*`; delete `TextFileReader`/`get_reader`. One number format
   everywhere.
2. **Make the tool-call tools thin wrappers over the same functions**, so the
   two modes cannot drift and "optionally both" is a profile switch, not two
   code paths.
3. **Decide the default per model, not globally.** A model that tool-calls
   reliably and is cached (remote) can afford schemas; an 8B local model is
   usually better served by code blocks plus four functions. This wants a
   measurement on the local Qwen models before it is set (see 7).
4. **Edits made from Python should still be previewable.** Either `edit()`
   returns the numbered result (it does) and the approval prompt is the code
   block, or the kernel helper emits a confirmation chunk the way the tool
   does. Pick one; today the Python path has neither a diff nor a policy hook.
5. **Actions as the extension point.** `toolbox/actions/` is already the
   cheapest model-facing surface: plain `.py` files, listed by first docstring
   line without importing, reloaded by content hash, 18 tests `[R]`. Add a
   project-local `./.oi/actions`, close A4, and write the one missing page of
   docs. Systems-management runbooks belong here, not in the prompt.

### 3.2 A fixed-cost budget

Targets to design against (not measured outcomes):

| Piece | Now | Target | How |
|---|---|---|---|
| Base prompt | 1,453 | ~600 | Drop the 16-line workflow example (it is the largest single block, and it demonstrates `pip install` and R). Keep the rules that change behaviour: one step, verify, ask a command for the answer, prove the target before destroying. The spec's own target was 1,200. |
| Language notes | 63 | 0 | Unregister React by default. |
| `execute` schema | 429 | ~120 | Register python + bash by default. |
| `edit` schema | 482 | ~200 | Describe `replace` and `write`; list the others by name only, or load them on request. |
| Toolbox listing | 452 | ~120 | A sysadmin/coding toolbox has ~10 callables, not 61. Remove the macOS note (~25 tokens on Linux `[R]`). |
| Tool appendix | 252 | ~120 | Once the schemas are short, most of this restates them. |
| Sub-agent line | ~45 | 0 by default | Opt-in. |
| **Tool-calling total** | 3,398 | ~1,400 | |
| **Python-action total** | ~2,100 | ~900 | |

And per step: trailer on change only (or as a delta), a one-line truncation
note (~25 tokens), no "what's next" wrapper, no web hint repetition.

### 3.3 Fewer requests, not just smaller ones

- Let text mode run **several fenced blocks from one reply** when the model
  writes them, stopping at the first failure. Today it stops at the first
  fence by design. This is the largest lever on total tokens and the riskiest:
  it changes the "one operation per step" discipline the prompt teaches, so it
  should be a profile setting and measured.
- Make auto-titling opt-in.
- Make `retention_ratio` the default trim path so the prefix stays cacheable.

### 3.4 One loop, no UI inside it

`respond.py` is 597 lines, about 250 of which render provider errors with
Rich panels inside the loop, label every JSON error "OpenRouterException", and
prompt the terminal `[V]`. Nine files under `core/` import
`terminal_interface` `[V]`: `core.py`, `respond.py`, `llm/llm.py`,
`llm/completions.py`, `utils/execution_allowlist.py`, `utils/prompt_choice.py`,
`toolbox/actions/actions.py`, and two that section 4 removes
(`terminal/utils/html_to_png_base64.py`, `toolbox/display/point/point.py`).
The spec's Phase 2 items that would have fixed this
(`ExecutionPolicy`, typed events from `session.drive`) were not done `[R]`.

Proposal: the loop yields an error event; the terminal renders it. Retries get
a cap and backoff (B3). `core/` stops importing the UI. This is what makes the
headless path (server, sub-agents, future channels) the same code as the CLI.

---

## 4. What to delete

Ordered by lines removed per unit of risk. "Tests" names what would have to
change; see section 6 for the consolidated list.

| # | Delete | Lines | Also removes | Risk |
|---|---|---|---|---|
| D1 | `computer_use/` and the `--os` branch | ~1,400 | `anthropic<0.38` pin, S4 | loses `--os` |
| D2 | Toolbox `mail`, `sms`, `calendar`, `contacts` (AppleScript only) | 744 | the macOS note in every prompt | macOS users |
| D3 | **Withdrawn 2026-12-07: desktop control is a primary feature (section 10).** Still delete from this group: `point.py` (674 lines; cannot import as shipped and loads CLIP at import `[R]`; `display.find` through the vision model does the same job), `browser/browser.py` (Selenium; replaced by obscura), `docs/`, `utils/get_active_window.py`. Keep and fix `mouse`, `keyboard`, `clipboard`, `display`, `ground`. | ~900 | `selenium`, `webdriver-manager` | macOS-only profiles |
| D4 | Languages other than python and bash → opt-in (`ruby`, `r`, `javascript`, `java`, `applescript`, `html`, `react`; keep `powershell`/`cmd` registered only on Windows) | ~600-890 | ~300 tokens per request, `html2image` eager import | profiles that name them |
| D5 | Bundled profiles: keep `default.yaml`, a template, and write `local-ollama` and `coding`; drop the 8 shortcut flags and the "i shortcut" | ~2,300 | prompts of 1,600-2,400 tokens for the 01 device and macOS GUI | `--local`, `--os`, `--fast` users |
| D6 | `contributing_conversations.py`, update check, `i` model, `i.com` shortcut (S1-S3, S5) | ~300 | a startup sleep and two network calls | none functional |
| D7 | `local_setup.py` wizard → a non-interactive Ollama probe | ~450 | `inquirer`, `wget`, `psutil`; the 8,000-token context cap | LM Studio/Jan/Llamafile wizard users |
| D8 | `profiles/migrate.py` and the version prompt | ~500 | the headless exit-1 on a profile without a current `version` | pre-2024 configs |
| D9 | Server websocket/janus/ack stack, home page, `POST /` | ~500 | `janus`; several races `[R]` | websocket clients (the sandbox? check before deleting) |
| D10 | `scan_code`/`safe_mode`/`temporary_file` | ~100 | `semgrep`, `yaspin`; upstream removed it too (`e3a231606`) | flag removal |
| D11 | `scripts/wtf.py` | 450 | `pynput` | `wtf` users |
| D12 | Dead code: `run_function_calling_llm.py` (168, referenced only in comments `[V]`), `async_core.py` shim, `wrap_in_try_except`, `string_to_python`, Java preprocess, "Time elapsed", `@@@HIDE_TRACEBACK@@@`, `_extract_return_format`, `get_active_window.py`, `DEBUG_MODE` branches, the `debug == True and False` blocks, unused imports hidden by the F401 ignore | ~600 | | none |
| D13 | `ai` + `ai2` → one `toolbox.ai.ask(instruction, content)` on the session model | ~600 | OpenAI-only structured calls, `litellm.model_list()` at prompt-build time `[R]` | `interpreter.ai2` export |
| D14 | Web toolbox: keep `direct` fetch + one keyed search backend | up to 900 | four backend SDKs | users of the others |

Rough total (computed before D3 was withdrawn; add back about 1,400 lines for
the kept desktop modules): 31,800 → about 19,000-20,000 lines, with the dependency set
dropping to roughly: `litellm`, `tiktoken`, `pyyaml`, `platformdirs`,
`requests`, `ipykernel`, `jupyter-client`, `pydantic`, `rich`, plus the server
extra. Never imported today: `pyreadline3`, `ipywidgets`, `einops`,
`torchvision` `[R]`.

Packaging and docs that are already wrong `[R]`: the Dockerfile cannot build
(Python 3.11.8 under a 3.12 floor, copies a `poetry.lock` that does not exist,
sets `HOST` where the server reads `INTERPRETER_HOST`); installers pin Python
3.11.7; README still says "Endolith's fork" and documents `interpreter.server()`
and "chat channels" that do not exist; AGENTS.md describes `classic/develop`,
Python 3.10+ and "don't bother running tests", none true here;
`docs/profiles.md` section 10 lists five bugs since fixed.

---

## 5. What to pull from `classic/develop`

`rework` is `origin/classic/develop` (our snapshot, 2026-08-31) plus 231
commits. Upstream then **rewrote that branch's history**: our snapshot is not
an ancestor of `upstream/classic/develop`, and `git rev-list` shows rework 855
ahead and 1,519 behind. Most of the 1,519 are rebased copies of work rework
already has, so commit counts and dates are useless; I checked by distinctive
identifiers in the tree instead. That check finds presence of a name, not
equivalence of behaviour, so every "missing" below is a candidate to read, not
a verdict.

Not portable by `cherry-pick`: upstream still has `run_tool_calling_llm.py`
and one `llm.py`; rework split them.

### Worth pulling

| Upstream | What | Why it fits | Effort |
|---|---|---|---|
| `d41313053` | Wait for a stuck listener; fence listeners by request generation | Directly addresses 2.4. Open since the 2026-11-04 survey. | small, with its test |
| `105dabcf7`, `1632b7211`, `4fbd1602c` | `introspect(obj, 'keyword')`: one line per matching member, stdlib-only, loaded into the kernel by path; error backstop on `AttributeError`/`NameError` | The Python-actions direction needs a cheap "what can I call" that is not `help()` prose. 357 lines + 147 of tests. | medium |
| `1114dbf4a` | Convert only the appended suffix of history each request; index-based synthetic tool ids | CPU only, but long sessions currently re-convert and re-tokenise everything every turn. Touches `convert_to_openai_messages` and `cache_aware_trim`. | large (1,026 lines) |
| `ded0cea11` | Provider quirks from a route table | Replaces the model-string sniffing in `completions.py` (DeepSeek, `"local" in model`). | medium |
| `05521aaea` | Treat a `bash`/`python` tool call as `execute` in that language | Models trained on other harnesses do this; today it is an "unsupported function" turn. | medium, needs re-shaping for `tool_dispatch.py` |
| `3137bbeeb` | `append` edit language | Small, useful for logs and notes. | small |
| `6dec011a1` | Shell chain splitter for the allowlist | The built-in allowlist is `ls`, `dir`, `help(os)`; this is the missing piece for `cd x && ls`. Upstream has not wired it in either. | small |
| `b8f93da9f` | Custom HTTP headers on LLM requests | Needed for some gateways and local guards. | small |
| `e3a231606` | Remove Semgrep safe mode | Same conclusion as D10. | small |
| the 17 `perf: defer …` commits (2026-11-11) | Lazy imports on the CLI path | rework did its own pass in Phase 1; diff the two lists rather than port. | check only |

### Read before deciding

- `a985221c2`, `7d2520e79`, `623724466`: a "decision model" that scores a code
  block for destructive effects, shown beside the prompt. The idea fits
  systems management. The commit message describes it going through
  `litellm.systemone()` and names several providers I cannot confirm exist;
  read the code before trusting the description.
- `dcb44f5b8`, `42e51a452`: an `opencode_go/` provider prefix. Only if wanted.
- `cf4afea3e`: a keyless MCP reader as a web-fetch backend.

### Already in rework (do not port)

Exit status reporting, shell cwd reporting, `retention_ratio`, redundant-code
stripping, reasoning settings, env vars in profile settings, request/response
logging, `markdown_final`, navigator search, conversation ids, `search_page`.
Plus everything listed as verified in the 2026-11-04 survey.

### Still open from the 2026-11-04 survey

`872a4794` (text-mode fence closes on a mid-line ```), `bbf53c1c` and
`26104999` (tool-call guards; need rethinking for rework's shape).

---

## 6. Tests that would need fixing

Counts are test functions per file, from grep `[R]`. "Rewrite" means the
behaviour changes; "delete" means the code under test goes.

| Change | Test files affected |
|---|---|
| S1-S3, S5, D6 | `terminal_interface/test_contributing_conversations.py` (14, delete), `test_start_terminal_interface.py` (26; the update-check and model-`i` cases), `test_validate_llm_settings.py` (11), `core/test_no_telemetry.py` (5), `test_profiles.py` (43; shortcut cases) |
| A1, D9 | `core/test_server_contract.py` (14; 3 on settings, the websocket round trip), `core/test_async_core.py` (8), `tests/test_interpreter.py` (4 server refs, all skipped) |
| A2 | none direct; `core/test_system_information.py` (12), `core/test_respond.py` |
| A3 | `core/test_subagent.py` (14), `core/test_session.py` (4), `core/test_execution_allowlist.py` (15) |
| A4 | `core/toolbox/test_actions.py` (18) |
| A5, truncation banner | `core/test_spill_output.py` (9), `core/test_console_compaction.py` (6), `core/test_token_budget.py` |
| B1, B2, B5, B6 | `core/test_llm_provider_routing.py`, `core/test_cache_aware_trim.py`, `core/llm/test_compaction.py`, `core/test_image_trimming.py`, `core/test_fake_llm.py`; B1 has no test today |
| B3, 3.4 (errors out of the loop) | `core/test_respond.py`, `core/test_prompt_choice.py` (8), `test_terminal_interface.py` (17), `test_import_hygiene.py` (5) |
| B9, drop active-line for the model | `core/terminal/test_python_preprocess.py` (6), `core/test_bash_exit_code.py` (10), `core/test_terminal_languages.py` (119) |
| 2.4 listener lifecycle | `core/terminal/test_jupyter_io.py` (11), `test_process_lifetime.py` (8), `core/test_subagent.py`. These are the flaky ones; fix the race before trusting them. |
| 3.1 file API | `core/computer/files/test_files.py` (14), `core/tools/test_read_file.py`, `core/tools/test_replace.py`, `core/test_read_tool.py`, `core/test_toolbox_listing.py` (10) |
| 3.2 prompt and schema budgets | `core/test_system_prompt_budget.py`, `core/test_tool_calling_instructions.py`, `core/test_toolbox_listing.py`, `core/test_token_budget.py`: every budget constant moves, downward |
| Trailer on change | `core/test_terminal_languages.py` (16 refs), `core/terminal/test_jupyter_io.py` |
| D1 | none import `computer_use`; check `test_start_terminal_interface.py` for `--os` |
| D2, D3 | `core/computer/test_computer.py` (2, tool counts), `core/toolbox/test_display_grounding.py` (10), `core/test_toolbox_injection.py` (5), `core/test_toolbox_listing.py`, `core/test_lazy_import.py` (8), `terminal_interface/test_profile_toolbox_examples.py` (2), ~12 skipped tests in `tests/test_interpreter.py` |
| D4 | `core/test_terminal_languages.py` (PowerShell 24 refs; Ruby/R/Java/JS/AppleScript 3-6 each), `core/terminal/test_perl_execute.py` (6), `core/test_convert_to_openai_messages.py` (2 React refs) |
| D5 | `test_profile_toolbox_examples.py`, `test_start_terminal_interface.py`, `test_arguments.py` (9), `test_profiles.py` |
| D7 | `test_local_setup.py` (18, rewrite) |
| D8 | `test_profile_migration.py` (15, delete), `core/test_profile_deprecated_truncation_step.py` (2), `test_profiles.py` |
| D10 | `core/test_core_utils.py` (13), `test_approval.py` (23), `test_user_input.py` (22) |
| D13 | `core/test_subagent.py` (~4 on Ai2), `test_local_setup.py` (ping), `core/test_toolbox_listing.py` |
| D14 | `core/test_web.py` (42), `core/toolbox/test_web_results.py` (27) |
| Line budget | `tests/test_module_sizes.py`: drop the `file_edit.py` and `point.py` exemptions once those files shrink or go |

Independent of any of the above, the 2026-11-10 audit left about 40 weak
tests unfixed (assertions looser than the test's name), 165 tests without the
docstring AGENTS.md requires, and `tests/test_interpreter.py` with 19
permanently skipped tests, 12 of them dead bodies ending in `assert False`.
Deleting that file's dead tests is free. `test_token_budget.py` fails whenever
`TMPDIR` is long, because the working directory is in every prompt.

---

## 7. Suggested order

Each step leaves the suite green and is useful on its own.

1. **Safety and privacy (section 2.1, 2.2).** Small, no design decisions.
2. **Kernel listener lifecycle (2.4), starting from upstream `d41313053`.**
   Until this is fixed the suite cannot be trusted to finish, which taxes
   every later step.
3. **Request-path bugs (2.3).** B1 and B3 first.
4. **Measure a baseline on the real local models.** A fixed task set
   (edit a file, find a failing test, inspect a service, read a log) run on
   the 27B and a smaller model, in tool-calling and text mode, recording
   requests, prompt tokens and success. Nothing in this note has that data,
   and steps 5-7 are guesses without it.
5. **Python-action file API (3.1), shared by both modes.**
6. **Deletions D1-D6, D10-D12.** Mechanical; they shrink what step 7 has to
   reason about.
7. **Prompt, schemas and per-step text against the budget in 3.2.**
8. **Loop/UI separation (3.4), then server on `session.drive` only (D9).**
9. **Local-model setup (D7), profiles (D5), packaging and docs.**
10. **Channels**, if still wanted (the spec's Phase 4; nothing exists yet).

## 8. Decisions that are the owner's

- **Default mode:** code blocks with Python actions, or tool calls? Proposal:
  Python actions for local models, tool calls available by profile. Decide
  after step 4.
- **Resolved 2026-12-07: desktop control stays and is a primary feature.** See
  section 10. The original question, kept for the record: is `--os` / desktop
  control dead for this fork? D1 and D3 assumed yes. A
  2026-11-04 memory note records computer use verified end to end on an Xvfb
  screen through `--profile qwen-os.py`, which uses the toolbox's
  mouse/keyboard/display, not `computer_use/`. If that is still wanted, D3
  becomes "move to a plugin, keep it working" and D1 still stands.
- **macOS and Windows:** D2 and D4 drop macOS-only tools and stop registering
  Windows shells off Windows. Is anything other than Linux a target?
- **Multiple code blocks per reply (3.3):** a real token win with a real
  behaviour change.
- **The server's websocket clients:** does the sandbox deployment use the
  websocket, or only the OpenAI route?
- **Version and name:** still `0.4.3+rework`, package `open-interpreter`,
  with a PyPI update check that points at upstream.

## 9. Left in the tree by another session

- `suggestions.txt` (untracked, 2026-12-01): six findings on the REPL state
  trailer and code stripping, verified against the IPython history database.
  Its two main points are adopted above: emit the trailer as a delta or on
  change (3.2), and tell the model when its code was rewritten instead of
  only telling the human. Its point 4 (SHA-1 of short string values crosses
  the kernel wire) is a caveat worth a comment, not a change.
- `interpreter/core/run_code.py` (uncommitted, +17 lines): `OI_STRIP_LOG=<path>`
  appends each pre-run rewrite to a file. It imports nothing new and is
  untested. Decide whether to keep it; it is the audit trail for the point
  above.
- `PR-REVIEW-2026-11-02.md`, `output/`: untracked, not examined.

---

## 10. Update, 2026-12-07

Owner's direction after reading the above: **desktop control is a primary
feature and must work; integrate the obscura stealth browser directly, with
2captcha support.** This section revises the plan accordingly. Nothing in it
has been built or run.

### 10.1 Desktop control: keep it, and make it one path

There are two desktop-control implementations in the tree, and only one is the
one that works here:

| | `core/toolbox/{mouse,keyboard,display,ground}` | `interpreter/computer_use/` |
|---|---|---|
| Driven by | the normal loop, any model, as Python actions | its own loop, Anthropic SDK only |
| Reached by | a profile (`qwen-os.py`) | `interpreter --os` |
| Verified | yes, 2026-11-04, on an Xvfb `:99` screen with a local vision model: capture, click, typing, and `display.find("…")` returning usable coordinates (memory note; not re-run for this review) | no test imports it; reviewer reports the `__main__` guard runs before its names are defined and the tool type is `computer_20241022` `[R]` |
| Extra | | posts name/email to a hard-coded waitlist (S4) |

Proposal: the toolbox path is *the* desktop-control feature. `computer_use/`
is still deleted (D1), and `--os` becomes "load the desktop profile" instead
of a second loop. This also matches the Python-actions direction: clicking is
`toolbox.mouse.click("the Save button")`, not a tool schema.

What "must work" needs, from the reviews:

- **Fix the reported defects in the kept modules `[R]`:**
  `display.get_text_as_list_of_lists` passes an argument `screenshot` does not
  accept; `mouse.move` has unreachable code after a `return` and prints `None`
  in its icon error; the mouse coordinate warning is ~110 tokens on every
  x/y call and the screenshot notice ~35 on every capture.
- **Own the screen setup.** Today the Xvfb launcher (`~/.local/bin/oi-xvfb`)
  and the environment fix-ups (`XDG_SESSION_TYPE=x11`, unset
  `WAYLAND_DISPLAY`, `scrot` installed) live outside the repo, in a user
  profile. That is why it works on one machine. Move it in: a
  `toolbox.display.start_virtual()` or a `--desktop` flag that starts Xvfb and
  a window manager, plus a shipped `desktop` profile. The memory note says the
  launcher was written to double as a container entrypoint.
- **Say plainly what cannot be driven.** The real GNOME/Wayland session cannot
  be captured or driven by any X11 route on this machine (memory note). The
  prompt's Desktop line already reports Wayland vs X11; the desktop profile
  should state that the agent's screen is the virtual one.
- **Tests.** `tests/core/toolbox/test_display_grounding.py` (10) covers
  grounding; there is no test that a click lands. An Xvfb-gated integration
  test (skip when `Xvfb` is absent) is the missing piece for "must work".
- **Token cost.** Desktop steps are image-heavy: `llm.py` keeps the last two
  screenshots in OS mode, three otherwise `[V]`. Keep that, and keep the
  desktop callables out of the default listing unless the desktop profile is
  loaded, so a coding session does not pay for them.
- **Dependencies** stay, as an extra that the desktop profile requires:
  `pyautogui`, `pywinctl`, `screeninfo`, `opencv`, and `scrot`/Xvfb on the
  system.

### 10.2 Obscura as the browser

What is on this machine `[V]`: `/home/velinxs/obscura-bin/obscura`
(`0.1.0-dev+8bdeba8`, a local build off `linux-platform`; two ~100 MB
binaries, `obscura` and `obscura-worker`). Subcommands: `fetch` (one URL to
markdown/text/html/links/cookies, `--eval` JS in the page, `--screenshot`),
`scrape` (many URLs, concurrent), `serve` (a CDP server), `mcp`. `--stealth`
forges a Chrome TLS/HTTP2 fingerprint. It is headless: it is the web path, not
something that appears on the Xvfb screen.

It is not on `PATH`, and it is a development build, so the integration must
take the binary's location from a setting and fail with one clear line when it
is missing.

Three layers, cheapest first:

1. **`web.fetch` backend (small).** `core/toolbox/web/backends/` already has a
   backend seam (`direct`, `brave`, `tavily`, …). Add `obscura.py`: run
   `obscura --stealth fetch --dump markdown <url>` and return it through the
   existing page object, so `page.find(term)` and `search_page` keep working.
   Order: `direct` first (free, fast), obscura when the direct fetch is
   blocked or the page needs JS. This alone removes the need for four keyed
   fetch backends.
2. **`toolbox.browser` rewritten on `obscura serve` (medium).** Replaces the
   Selenium module, which today opens perplexity.ai for "search_google" and is
   always headed `[R]`. A small CDP client (the existing
   `~/agent-harness/tools/webcdp.py` is the reference) gives
   `browser.open(url)`, `browser.read()` (markdown), `browser.click(selector
   or text)`, `browser.type(...)`, `browser.eval(js)`, `browser.screenshot()`.
   One session per interpreter, started lazily, terminated with the kernels
   through the existing atexit registry in `terminal.py`.
3. **Optionally its `mcp` mode**, if the harness grows an MCP client. It has
   none today; do not add one just for this.

Design rules that follow from the low-token goal: `read()` returns markdown
scoped by a selector or a search term, never a whole DOM; results go through
the same truncation and spill path as console output; the listing shows the
browser callables only when the binary is configured.

Settings: `toolbox.browser.obscura_path`, `stealth` (default on), `timezone`
(the local skill notes stealth is inconsistent without `OBSCURA_TIMEZONE`),
`proxy`, `storage_dir` for persistent sessions.

Tests: a fake `obscura` executable that echoes canned markdown and a canned
CDP exchange, so the suite stays offline; one opt-in integration test against
the real binary. `tests/core/test_web.py` (42) and
`tests/core/toolbox/test_web_results.py` (27) cover the seam the fetch backend
plugs into.

### 10.3 Captcha solving (2captcha)

Shape: `toolbox.browser.solve_captcha()` on the current page. Detect the
widget and its site key from the DOM (reCAPTCHA v2/v3, hCaptcha, Turnstile),
submit to the solver's HTTP API, poll, inject the returned token and fire the
page's callback. A few hundred lines and a dependency-free HTTP client.

- **Key handling:** from a profile setting that names an environment variable
  (the `${VAR}` mechanism for credential settings). Never in the prompt, never
  in conversation history; `sanitize_secrets` should treat it as a secret.
- **Cost and approval:** each solve is a paid call to a third party and sends
  the page URL and site key off the machine. It should go through approval
  like any other action in `prompt` mode, and the result line should state the
  cost the API reports.
- **Opt-in:** off unless a key is configured; the callable is not listed
  otherwise.
- **"Buster":** if this means the audio-challenge browser extension, obscura
  is headless and I have not checked whether it loads extensions at all. Treat
  the API solver as the plan and the extension as unverified.
- Use is the owner's responsibility under the target site's terms; the harness
  should make the action visible (logged like any other step), not silent.

### 10.4 What changes in sections 3-7

- 3.2 budget: add a row for the desktop profile's own text. The bundled
  `os.py` profile carries ~1,760 tokens of prompt and the macOS variants
  490-660 `[R]`; the working `qwen-os.py` was cut to ~327 tokens on
  2026-11-03 (memory note). Target for the shipped desktop profile: under 350.
- Section 4: D3 withdrawn (edited in place). D1 stands. D14 changes: keep
  `direct` + obscura for fetch, one keyed backend for search.
- Section 6: desktop tests stay; add the Xvfb-gated click test and the
  fake-obscura tests; `test_display_grounding.py` and
  `test_toolbox_injection.py` are no longer on the delete list.
- Section 7 order: insert after step 5, "desktop control in-repo (10.1)", then
  "obscura fetch backend, then browser session (10.2)", then captcha (10.3).

### 10.5 GitHub and the working tree, as of 2026-12-07

- **`upstream/classic/develop`:** 3 new commits since the review, all small
  fixes (repair surrogate-corrupted text before LLM requests, a PowerShell
  status stamp, Java output lines). No second history rewrite: the previous
  tip is an ancestor of the new one. The surrogate fix (`d11e74a3d`) is worth
  reading for rework; the other two touch languages section 4 removes.
- **`upstream/main`:** unchanged since 2026-11-19.
- **New upstream feature branches, not merged:** `custom_instructions` from a
  Markdown file, and honouring `default.json`/`default.py` when no profile is
  named.
- **Our PRs on endolith's repo:** three open (#503 edit-tool review fixes,
  #350 vision-image trim cost, #342 exit word); twelve merged or closed since
  October. That repo shows 100 or more open PRs.
- **The fork:** no open PRs; last push 2026-11-13. **`origin/rework` is 26
  commits behind local `rework`** and has not moved since 2026-10-22, so every
  rework commit from November (compaction, slash commands, the test fixes,
  `replace`, `read`) exists only on this machine.
- **The project virtualenv is gone.** `oi-pr/.venv` existed on 2026-12-01 and
  does not on 2026-12-07; `~/oi-venv` still does. The suite cannot be run from
  this checkout until `uv sync --group dev --extra server` is run again.

### 10.6 Should the rework be done?

Yes, as a continuation, not a restart.

- The rework is already 231 commits past the fork point, and the structure it
  produced (split `llm/`, `session.drive`, the fake LLM, module budgets) is
  the right base. Nothing found in this review argues for starting over.
- What the review argues for is a change of emphasis. The first phases
  optimised structure and prompt size. The remaining value is in (a) removing
  the off-goal part so the rest can be reasoned about, (b) making the three
  things that matter here first-class and tested: Python actions, desktop
  control, the browser, and (c) fixing the kernel so the suite can be trusted.
- The measurement in section 7 step 4 should still gate the larger design
  choices. Sections 2.1-2.4 and pushing the branch do not need to wait for it.
- Risk to name: deleting several thousand lines across 80 test files while the
  kernel tests are flaky makes regressions hard to see. Fix 2.4 before the
  deletions, and delete in the order of section 4, one group per commit.

---

## 11. Progress, 2026-12-07

Work done against this review, on `rework`, each item its own commit with
tests. The full suite passes in one process (1,251 passed, 35 skipped, about
six minutes); before this work it could not finish a full run.

### Done

| Section | What | Result |
|---|---|---|
| 2.1 S1 | Conversation upload removed | no code path uploads a conversation |
| 2.1 S2, S3 | Hosted `i` model and `i.com` profile shortcut removed | a test fails if the package names those hosts again |
| 2.1 S4, D1 | `computer_use/` removed; `--os` is a profile in the normal loop | `anthropic` dependency gone |
| 2.1 S5 | PyPI update check removed | |
| 2.2 A1 | `/settings` refuses underscore-prefixed names | checked by mutation |
| 2.2 A2 | `{{ }}` execution in the system prompt removed | |
| 2.2 A6 | `apt install` interception removed | |
| 2.3 B1 | `temperature = 0` is sent | |
| 2.3 B3 | Temporary provider errors: 6 retries with backoff, then handled; headless raises | |
| 2.3 B4 | `gpt-4*` / `gpt-3.5` limit table removed; LiteLLM's registry sizes the model | |
| 2.4 | Kernel: listener fenced by generation and joined before close; `wait_for_ready` on start; bare `except:` narrowed | the stall was reproduced on purpose (6 parallel kernel starts hung; 5.7 s after) |
| 3.1 | `toolbox.files.read/edit/write` on the tools' engines; text-mode instructions | old reader removed |
| 3.2 | Languages default to Python and the shell; edit schema lists only installed engines | tool-calling fixed cost 3,398 → 2,880 tokens |
| 1.3 | Truncation notice: one line, no stacking, real total. State line: on change only, lists capped | scripted session 35,534 → 33,268 tokens (1,600 of that was pytest's temp path being counted) |
| D2, D3 | macOS toolbox modules, `docs`, offline icon locator removed | |
| D5 | 23 stale bundled profiles and 5 shortcut flags removed | |
| 10.1 | Desktop control in the repo: `toolbox/display/virtual.py`, lean `os.py` | a real Xvfb test moves the pointer and captures the screen |
| 10.2 | obscura: `web.fetch` backend and `toolbox.browser` session | a real session test reads, clicks, types and follows a link |
| 10.3 | `toolbox.browser.solve_captcha()` through 2captcha | page side verified in a real browser; no live solve (needs a paid key) |
| docs | `AGENTS.md` rewritten for this branch | |

Size: 31,819 → 26,721 lines of Python, counting what was added.

### Measured now (default profile, `cl100k_base`)

| | Before | Now |
|---|---|---|
| Tool-calling request, fixed | 3,398 | 2,880 |
| Python-action request, fixed | ~2,106 | 2,142 (includes the new 106-token file paragraph) |
| `execute` schema | 429 | 202 |
| `edit` schema | 482 | 268 (on a machine with sed, jq, patch) |

### Not done, and why

- **The base prompt (1,453 tokens) is untouched.** It is the largest single
  piece left, and cutting it changes behaviour. Nothing here has been run
  against a model, so it needs the comparison in section 7 step 4 first.
- **No real model has exercised any of this.** Token counts are measured;
  "a small model follows the read-then-edit instructions", "a vision model
  completes a GUI task with `--os`" and "the browser is used sensibly" are not.
- **Still open from section 2:** A3 (sub-agents ignore the parent's approval
  policy), A4 (action files can run code at import through an assignment),
  A5 (spill file in /tmp, predictable name, never deleted), B2 (text-mode
  fallback sends no system message), B5/B6 (default trimming busts the prefix
  cache; `cache_aware_trim` target ignores the system prompt), B8-B11.
  B7 (`toolbox.ai.query` looping forever) was fixed on 2026-12-13.
- **Still open from section 4:** D4's file deletions (the languages are
  opt-in but still shipped), D7 (`local_setup.py` wizard and its 8,000-token
  cap), D8 (profile migration), D9 (server websocket stack), D10 (`safe_mode`),
  D11 (`wtf`), D13 (`ai`/`ai2`), D14 (keyed web backends), and the dependency
  list (pyautogui and friends are still core dependencies, not an extra).
- **Section 3.4** (provider-error rendering out of the loop; `core/` still
  imports the terminal UI) and **section 5** (nothing ported from upstream
  beyond the listener-generation idea).
- obscura on this machine is a build without rendering, so
  `toolbox.browser.screenshot()` reports that it cannot.
