# Gemma 4 developer agent

I built a notebook that packages a coding agent for the
[Gemma 4 Developer Agent](https://www.kaggle.com/competitions/gemma-4-developer-agent)
competition. Kaggle does not score the notebook. It scores the zip the notebook
writes, then runs that agent on hidden Python tasks and counts the fraction
whose patches pass. This submission scored 0.17 on the public leaderboard.

The notebook is
[gemma-4-development-agent.ipynb](gemma-4-development-agent.ipynb).

## What gets scored

Each task is a repository at a fixed commit, plus an issue. The agent edits
`/workspace`. `submit_patch` freezes `git diff HEAD` and ends that turn. If the
agent never submits, the harness still grades the worktree. An unedited tree
scores zero. An edit already on disk still counts.

The hidden tests run on a fresh checkout. The task counts only when pytest
exits 0. Edits to test files, `pytest.ini`, and `conftest.py` are wiped before
that run, so they cannot be the fix. Any file the agent creates under
`/workspace` becomes part of the patch. Scratch belongs in `/tmp`.

The public leaderboard is about half of the hidden set, 58 tasks. One displayed
point is about one solved task (0.017). The 129 tasks the notebook can see are
a different collection, from FastAPI, Rich, Requests, and HTTPX. A prompt that
memorizes those four libraries looks better in a smoke run than on the
leaderboard.

The whole hidden run has a 12 hour budget. vLLM startup and per-task sandbox
setup sit inside it. The hidden pytest does not, but I still wait for it. One
submission per day, and the next one cannot start until the current one leaves
"Notebook Running."

## How the notebook runs

I run this on Kaggle with the competition data, the Gemma 4 model, and the
wheelhouse attached. `RUN_SMOKE_EVAL` stays `False` on a submission. `True`
starts vLLM and grades one Rich task and one Requests task, which spends the
GPU session and is not the leaderboard.

1. **Install an offline runtime.** Telemetry is off. Packages come from the
   competition wheelhouse, installed with `--no-deps`. The cell looks for that
   directory under the scoring mount and under `/kaggle/input`, and it refuses
   to call pip with an empty list. Kaggle strips `+` from CUDA wheel names, so
   the cell restores `+cu128` with a symlink.
2. **Copy the sample and load the dev tasks.** `sample_submission` is copied to
   `/kaggle/working/sample_submission`. `tasks.jsonl` is loaded through
   `swegemma`. The model is `gemma-4-31b-it-qat-w4a16-ct`. The sample folder
   carries LoRA tensors shaped for that checkpoint. This zip deletes them, so
   the scorer runs the base model itself.
3. **Replace the sample agent.** The build cell removes `adapters/`,
   `sub_agents/`, and `skills/`, then writes the prompt, the sampling config,
   the per-task limits, and `agent.yaml`. The prompt is checked for `{` and
   `}`. The harness treats those as template fields, so a brace in the
   instruction breaks the run.
4. **Zip it, before any GPU work.** Symlinks are rejected. `agent.yaml` has to
   sit at the archive root. The unpacked archive has to stay under 3 GiB. This
   zip is a few kilobytes.
5. **Print a code graph.** For the first dev task, the notebook loads a
   precomputed graph and prints neighbors and similar symbols. This cell does
   not change the zip. On that sample, the similarities sit near 1.0, so the
   index does not separate the buggy symbol from unrelated ones. The agent
   therefore does not register the graph tools.
6. **Smoke test, off by default.** With the flag false, the notebook prints
   that vLLM was not started and stops. A submission run of the notebook itself
   is about 100 seconds. Scoring is a separate job, up to 12 hours, after the
   zip exists.

## What the agent does on a task

The scorer compiles `agent.yaml` into an agent and serves Gemma 4 31B with
vLLM, a 32,768 token context, on 4× L4. The model sees the issue, a file
listing, the remaining budget, and six tools: `run_command`, `read_file`,
`edit_file`, `write_file`, `get_status`, and `submit_patch`. The last two do
not spend the tool-call budget.

`read_file` returns at most about 150 lines. `edit_file` replaces one unique
`old_string`, and a call that omits `old_string` is an error that does not
spend the budget, so a bad retry can spin until the clock dies. `run_command`
cuts output near 5,000 characters. A command is capped at 120 seconds.

The prompt is a call plan. If the issue names a file, call 1 reads about 60
lines around the symbol and call 2 edits it. Otherwise the agent locates the
code in calls 1–8 and edits it by call 12. Calls 13–20 run one test file. If
that test fails, the agent fixes the source once and reruns it. If it already
passes, the hidden tests cover the behaviour in the issue, so the agent edits
the function that implements that behaviour. Then `git diff` and
`submit_patch`. A `python -c` that checks a message the model invented is not
verification.

The agent never sees the hidden pytest. The only test signal it can use is the
one command it runs before it submits.

## Settings

| Setting | Value |
|---|---|
| Model | `gemma-4-31b-it-qat-w4a16-ct` |
| Temperature, top-p | 0.2, 0.95 |
| Max output tokens | 8192 |
| Thinking | 4096 tokens, thoughts included |
| Tool calls | 28 |
| Per-task time | 6 minutes |
| Command timeout | 120 seconds |
| Hidden-test timeout | 120 seconds |
| Turns | 80 |
| Tools | shell, read, edit, write, status, submit |
| Included in the zip | prompt, sampling, eval limits, `agent.yaml` |
| Smoke eval | off for a submission |

120 tasks at 6 minutes is 12 hours of agent time before vLLM startup and the
sandboxes, so a task that is still searching has to submit. The extra minute
is for one test and one fix. The hidden tests stay capped at 120 seconds, so
a slow suite cannot add another several hours of waiting after the agent has
stopped. Thoughts stay on, with a 4096 token budget, so the model can plan
the edit and still have time left to make it. Temperature stays at 0.2
because the task is one specific change.

## Why this works

The grade is a diff, so the prompt is a loop that produces one. The model
never sees the hidden tests. It sees the issue, and those tests were written
from that text. Each step either writes the patch or checks it. A step that
only rereads a file spends a call and leaves the tree empty, which scores
zero and uses up the minutes the later tasks needed.

1. **Read the issue before any tool call.** Pull out the file, the function
   or class, the error text, and the behavior that should change. Those
   strings are the spec. They have to show up in the patch.
2. **Open the place the issue names.** If it names a file, call 1 reads about
   60 lines around that symbol and call 2 edits it. Searches wait until that
   edit exists. If the issue names no file, calls 1–8 locate the code and
   calls 9–12 edit it. A source edit still has to be on disk by call 12. An
   unsure edit can be corrected. An empty tree cannot.
3. **Change the source, and only the source.** `edit_file` replaces one
   unique span copied from the file just read. A new file is created only
   when the issue names that path. Tests, `pytest.ini`, and `conftest.py`
   stay untouched, because grading restores them. Scratch goes in `/tmp`,
   because a file under `/workspace` ships in the diff.
4. **Run one test, then fix at most once.** Calls 13–20 run a single test
   file, with `-k` when the issue names a keyword. If that test fails, the
   agent edits the source once and reruns it once. If it already passes, the
   hidden tests cover the behaviour in the issue, so the agent edits the
   function that implements that behaviour. A `python -c` that checks a
   message the model wrote is not that test. If the failure is a fixture or
   `conftest` problem, the source edit is already the patch, and the agent
   submits it.
5. **Freeze the diff.** `git diff`, then `submit_patch`, as the last tool
   call. That call ends the task. From call 20 on, the agent does not open
   new files. If time runs out first, the harness grades whatever edit is
   already on disk.
6. **The grader starts over.** Kaggle checks the repo out fresh, applies the
   frozen patch, applies the hidden tests, and runs pytest. The task counts
   only when that pytest exits 0. The agent's own test was a hint. This run
   is the score.

The tool list is the six calls that produce a patch. A graph lookup on this
dataset returns neighbors that all look the same. A second agent would be
another full generation on the same 12 hour clock. A skill that runs pytest
would spend extra calls to do what one shell command already does. The sample
LoRA weights are not a trained policy, so they are deleted and the base model
runs alone.

The prompt has no braces, because the harness templates the instruction.
Every required tool field is stated, so a missing `old_string` or `filepath`
is not retried until the task clock dies.

## The zip

```
submission.zip
  agent.yaml
  eval_config.yaml
  prompts/system.md
  configs/sampling.yaml
```

`agent.yaml` names the model, includes the prompt and the sampling file, and
lists the six tools. A successful notebook log prints `Created
/kaggle/working/submission.zip` and those entries. The `mistune` lines after
that are the notebook exporter.
