# Testing Guide

How to run the tests, write them and measure coverage. Lint and format commands are in
{doc}`Development <development>`.

## Test stack

| Package | Role |
|---|---|
| `pytest` | runner |
| `pytest-mock` | `mocker` fixture |
| `pytest-cov` | coverage |
| `pytest-qt` | `qtbot` fixture for widgets, signals and threads |
| `Pillow` | synthetic test images in memory |
| `hypothesis` | generated examples for the property tests |

---

## Running the tests

Bazel brings its own toolchain and isolates every test; use it in CI. A venv runs the coverage
job (`Coverage` below) and ad-hoc `pytest` runs.

```bash
bazel test //tests:fast_tests --test_output=errors       # domain + architecture, seconds
bazel test //tests:gui_tests --test_output=errors        # pytest-qt, offscreen
bazel test //tests:test_config --test_output=errors      # one test file
pytest tests/ -m "not needs_ollama"                      # ad hoc, without Bazel
```

**Targets.** `app_test()` (`tests/defs.bzl`) makes one target per test file and tags it with its
folder; each folder has one `test_suite` on that tag, and `fast_tests` is `domain` plus
`architecture`. `tests/architecture/test_test_targets.py` keeps targets, files and folders in step.

**Folders.** A test's folder says what it tests:

| Folder | Holds |
|---|---|
| `domain/` | the pure layers (`domain`, `core`, `texts`) |
| `adapters/` | `infrastructure` |
| `services/` | `application` and the CLI |
| `architecture/` | the scanners and ratchets over the tree and the suite |
| `release/` | build, packaging, licences, locks |
| `harness/` | what the walk's scripts may import, and the suite's own doubles |
| `gui/`, `integration/`, `tools/` | the same as before |

`test_a_layer_folder_holds_no_test_of_a_layer_above_it` fails when a test sits in a folder below
the layer its deps name.

**Real model files.** The built-in reader's tests (`//tests:test_ppocr_models`, the multi-page PDF
scenario, and `//tests:test_ppocr_golden_reading`, which pins one drawn page's reading) and the
page models' tests (`//tests:test_page_models`) run the real, pinned files, which Bazel fetches
once (`http_file` in `MODULE.bazel`). Under plain pytest they skip: there the reader and the page
models are not in `_models` unless `tools/build/fetch_models.py` ran. Every other test
fakes them: patch `teachers_teammate.composition.PpOcrProcessor`;
`fake_page_models_store()` makes empty files of the pinned sizes; `conftest.py` points the model
store and the bundle at nothing, so no test sees a model it did not ask for.

**Leaks between files.** Bazel runs each file in its own process, which hides a test that leaves
`sys.modules`, `sys.path` or the environment changed. A single `pytest tests` run shows such leaks.
A test that replaces modules restores them (`with patch.dict(sys.modules):`).

**Platform tests.** The `platform` job of `tests.yml` runs the tests marked `platform`
(`PLATFORM_TEST_FILES` in `tests/conftest.py`) in a plain venv on Windows and macOS, with the
versions the bundle ships. They cover paths, processes, Ollama and locale. Use `Path`, `tmp_path`
and `os.sep`, never a POSIX-only path or call. They are part of the gate: a system the app no longer
starts on blocks the merge. On a pull request the macOS leg reports without blocking, since the
runner pool loses macOS runs to "not acquired"; a release blocks on it.

### Test groups in CI

`tests.yml` runs `//tests/...` on one machine per group, each with its own disk cache. A test is in
the first group that claims it:

| Group | Tests that |
|---|---|
| `walkthrough` | carry the tag `walkthrough`: the whole app, end to end |
| `gui` | depend on `gui_layer_lib` |
| `application` | depend on `application_lib`, not on the GUI |
| `rest` | everything else |

`tools/ci/target_groups.py` makes the split with `bazel query`; `CLAIMS` names the groups and
`--matrix` feeds the workflow. Only `walkthrough` and `gui` install Qt's system library. The script
fails on an empty group.

```bash
python tools/ci/target_groups.py gui
bazel test --target_pattern_file=<(python tools/ci/target_groups.py application) --test_output=errors
bazel test //tests:walkthrough_tests --test_output=errors
```

### Coverage

```bash
python tools/build/make_venv.py .venv --for dev          # whatever pytest imports
source .venv/bin/activate
python tools/build/fetch_models.py coverage/models       # or the walks are skipped
export TEACHERS_TEAMMATE_TEST_MODELS="$PWD/coverage/models"
python -m pytest tests -m "not needs_ollama" \
    --cov --cov-config=pyproject.toml --cov-report=lcov:coverage/all.dat
genhtml coverage/all.dat -o coverage_html/
```

The names walk also needs spaCy (the `privacy` extra) and `SPACY_XX_ENT_WIKI_SM` naming the model
wheel `MODULE.bazel` pins, as the `Coverage` workflow sets them up; without them it fails.

`[tool.coverage.run]` in `pyproject.toml` names the package and writes relative paths; its `patch =
subprocess` also counts the walks the tests start as processes of their own.

Weekly and on dispatch, the `Coverage` workflow measures the whole suite and the end-to-end set
(`tests/integration` and the walks). `tools/ci/coverage_summary.py --e2e` writes two tables into the
job's summary: each layer under both, then the modules of `application/` and `gui/` with the most
lines only the unit tests reach. Nothing gates a merge; a report with no line reached fails the job.

Not with `bazel coverage`: rules_python resolves `py_test` to its own 3.14 toolchain, which carries
no coverage tool, and the report comes out with every file at `LF:0`.

### Mutation testing

Coverage says which line a test ran; it does not say whether the test would notice the line
changed. `mutmut` answers that: it edits one line at a time — invert a condition, drop a call,
return `None` — and runs the selected tests that reach that function. A mutant they do not notice
is a behaviour they do not hold, which is where a refactor can change what a teacher gets without a
red test.

The scopes are the four places where such a change costs the most: `domain/proofreading/`,
`domain/text.py`, `application/run/` and `application/anonymization.py`. Weekly and on dispatch,
the `Mutation` workflow mutates each of them in a copy of the tree, one after another and each into
its own cache, against the test folders it names for that scope. `tools/ci/mutation_summary.py`
writes two tables into the job's summary: the mutants of each module by what the tests said of them,
then the ones no selected test noticed, with the line and the name `mutmut show` reads.

Nothing gates a merge, and a survivor is a question, not a bug: a mutant of a line whose behaviour
another line already holds changes nothing. A scope with no checked mutant fails the job.

On a laptop, `mutmut` goes into the development environment, at the version the workflow pins: it
runs pytest in its own process.

```bash
source .venv/bin/activate                  # tools/build/make_venv.py .venv --for dev
pip install -c pyinstaller-work/constraints.txt -r tools/ci/mutation_requirements.txt
cp -a . /tmp/mutation && cd /tmp/mutation
export TEACHERS_TEAMMATE_TMPDIR=$PWD/store  # the tests write there, as under Bazel
cat > setup.cfg <<'EOF'
[mutmut]
source_paths=teachers_teammate/domain/text.py
also_copy=teachers_teammate
pytest_add_cli_args_test_selection=
    -q
    -p
    no:cacheprovider
    tests/domain
EOF
python -m mutmut run                       # `mutmut show <name>` for one mutant
python tools/ci/mutation_summary.py mutants
```

`also_copy` is what makes the copy importable: `source_paths` is only what gets mutated, so the
rest of the package has to be named too, and `tools` for a selection whose tests import it. mutmut
reads `setup.cfg` only while `pyproject.toml` has no `[tool.mutmut]`, which would override it. It
refuses to start when a test of its clean run fails — that is a test that needs the state of another
test or a file the copy lacks, not a mutant.

Bazel stays out of it: mutmut edits files and reruns pytest in one process, which is the opposite
of a hermetic test target.

### A real Ollama server

Every other test replaces the server with `tests/fakes/fake_ollama.py`. One test asks a real one:
`tests/integration/test_real_ollama.py` reads the server's snapshot, pulls a small model through
the app's own client, and proofreads one text file from the command line. It asserts only what any
model satisfies — the server answers, the model is listed, the run exits 0 and a Word file is
there — and nothing about the wording.

It is `manual` under Bazel and skips unless `TEACHERS_TEAMMATE_OLLAMA_URL` names the server. The
model is `TEACHERS_TEAMMATE_OLLAMA_MODEL`, or `smollm2:135m` without it:

```bash
export TEACHERS_TEAMMATE_OLLAMA_URL=http://127.0.0.1:11434
export TEACHERS_TEAMMATE_OLLAMA_MODEL=smollm2:135m
ollama pull "$TEACHERS_TEAMMATE_OLLAMA_MODEL"
python -m pytest tests/integration/test_real_ollama.py
```

Weekly and on dispatch, the `Real Ollama` workflow unpacks a pinned server release, checked
against the SHA-256 written in the workflow, and runs that test against it. It blocks nothing.

---

## Writing a test

- **Docstring:** `Given … / When … / Then …` (see the end of this page).
- **Config:** `make_config(tmp_path, **overrides)` from `tests/conftest.py` (a plain function).
  Input fixtures: `sample_png`, `sample_pdf`.
- **Patch at the import site**, e.g. `teachers_teammate.composition.PpOcrProcessor`.
  `make_config` defaults to the built-in reader.
- **Ollama:** a test that needs a server (real client, threads, pull stream) uses
  `tests/fakes/fake_ollama.py:FakeOllama`; teach it a new switch rather than writing a second fake.
  `tests/harness/test_fake_ollama.py` pins its answers to Ollama's source. Only a test of
  `OllamaClient`'s own library handling patches `sys.modules["ollama"]`.
- **Ports:** a double of a port in `application/ports.py` lives in `tests/fakes/`, typed as that
  protocol (`as_ollama_server`, `as_hardware_probe`), and a service test hands it to
  `build_app_services(hardware=…, ollama=…, program=…, server_discovery=…, releases=…)` instead of
  patching an adapter's module.  `FakeOllamaServer` is the Ollama server port — what a test
  scripted, and the asks it recorded; `FakeOllamaProgram` says whether the program is there, and
  `FakeServerDiscovery` answers with the servers of this computer and of the network, recording
  every search.  `tests/fakes/fake_ollama_server.py:service_over` puts the app's server service
  over them, so a service test keeps the real memory and policy.  `FakeHardwareProbe` answers for
  this computer, `FakeReleaseFeed` for the release feed.
- **Optional packages:** under Bazel only `langchain-core` is installed. Mock provider imports with
  `patch.dict(sys.modules, {...})`; `{"langchain_anthropic": None}` simulates a missing one and
  `create()` raises `RuntimeError` ("is not installed").
- **Proofreading step:** a pipeline test that scripts the corrector's answers hands in
  `tests/fakes/fake_corrector.py:FakeCorrector` through `proofreading_factory(corrector)`, which
  also stands in for the LangChain model; it records the texts it was asked for. A test of the exchange itself runs the real corrector against `FakeOllama`.
- **A run's narrative:** `tests/fakes/recorded_events.py:RecordedEvents` is the run's event sink — it
  keeps the list and hands out the events by type. A test checks events, not sentences; the lines a
  teacher reads are held to the byte by `tests/integration/test_run_narrative.py`.
- **Property:** an invariant, not an example. `hypothesis` draws the examples from a strategy in
  `tests/_properties.py` (`PLAIN`, `WORD`, `word_edits`, `word_replacements`); the profile that
  `tests/conftest.py` registers is derandomized, and under Bazel it writes no example database.
  The text arithmetic — `word_diff`, `OffsetMap`, `split_for_budget`, `sentences` — is held to its
  properties rather than to hand-picked strings.
- **Doubles and waits:** `tests/architecture/test_double_budgets.py` counts the `Mock()`s without a spec and
  the fixed waits, and lists the files that call `services_of`. Two of its lists are empty and stay
  empty: no test patches `OllamaClient` (a test's server is `FakeOllama`) or `gpu_detector`
  (`HardwareProbe` is the port). The numbers only go down: give a double its `spec`, wait for a
  state (`qtbot.waitUntil`) or for what is queued (`deliver_queued_events`, `drain`).
- **Network:** the autouse guard in `tests/conftest.py` refuses every connection that is not
  loopback, naming the host, so a forgotten double fails here instead of depending on the runner.
  The one server a test may reach is its own `FakeOllama`.
- **GUI:** pytest-qt (`qtbot`). `tests/gui/_service_stubs.py:services_of` hands a flat stub to a
  widget as `AppServices` groups that check every name and call against the real classes. A GUI
  test ends with no background task running: the autouse fixture in `tests/conftest.py` lets a
  leftover finish and fails the test when it is still running a wait round later.
  `tests/gui/_gui_harness.py:drain` waits for the late answers of the pool, not for timers.
  The window is driven through `tests/e2e/_drivers.py:MainWindowDriver`, which looks a widget up
  by the name `gui/_handles.py` gives it; the walkthrough uses it, so a test and the bundle walk
  click the same thing. The harness's `main_window` comes with `driver`, `app_services` (what the
  window is built over) and `workers` (what its runs started).
- **A run in a GUI test:** the window starts `tests/fakes/scripted_worker.py:ScriptedWorker`, which
  says the `domain/run_events.py` events the test writes: `pretend_a_run_is_going(main_window,
  monkeypatch)` for a run already going, `workers[-1]` for the one a `start()` made, and
  `worker.play(FileStarted(...), Hold(), RunFinished(...))` for a script, each `Hold` a point where
  the test clicks Stop and then `worker.resume()`. A test never calls a private slot or private
  controller method by name, so the window is driven exactly as the run drives it; what it cannot
  drive that way, it clicks. `MainWindowDriver.tick()` is the progress timer's turn.
- **A rule is not a GUI test:** which models are offered, which step a run requires, what a
  setting means — that belongs to the service that owns the rule, tested there. A page keeps one
  test that it shows what the service says and sends what the teacher does.
- **Reach:** `tests/architecture/test_gui_reach.py` counts the private reads and patches of the
  window, also through the driver, the private methods a test calls by name, and the sentences a
  GUI test writes itself; all three numbers only go down. No GUI test asserts on a hex colour,
  written in the assert or under a module name.

## Test dependencies and Bazel's cache

`//teachers_teammate` has one library per layer (`pkg_lib`, `domain_lib`, `core_lib`, `texts_lib`,
`infrastructure_lib`, `application_lib`, `cli_lib`, `gui_layer_lib`), each depending on the layers
it imports. A test lists only the **highest layer it imports** (`_DOMAIN_LIB`,
`_INFRASTRUCTURE_LIB`, … in `tests/BUILD`), so it reruns only when that layer or a lower one
changes.

- Never use `//teachers_teammate:ocr_lib` or `:gui_lib` in a test: they hold the whole package and
  are for the wheel, the docs and lint.
- Lazy imports and `patch("teachers_teammate.…")` strings count as imports.
- `texts_lib` depends on `domain_lib` and `pkg_lib`, and the composition root, the CLI and the GUI
  depend on it, so a `texts/` change reruns their tests.
- `tests/architecture/test_layer_imports.py` fails on an import up a layer. A new module goes into its
  layer's `_*_SRCS` list in `teachers_teammate/BUILD`; a new top-level folder needs a library there
  and a row in `_TARGET_OF_FOLDER`.

---

## Test markers

| Marker | Meaning |
|---|---|
| `needs_reader_models` | runs the built-in reader's real model files (skipped without them) |
| `needs_page_models` | runs the page models' real files (skipped without them) |
| `needs_ollama` | needs a running Ollama |
| `gui` | uses PySide6 widgets and the event loop |
| `platform` | code that differs per operating system; runs on Linux, Windows and macOS |
| `needs_bazel` | reads Bazel's runfiles; skipped unless `TEST_SRCDIR` is set |
| `criterion` | links the test to a `Criterion` of `docs/requirements/use_cases.trlc` |
| `use_case` | links the test to a `UseCase` of `docs/requirements/evaluation_tools.trlc` |
| `rule` | links the test to a product `Rule` of `docs/requirements/rules.trlc` |
| `real_update_check` | keeps the window's own update check, with a stand-in release feed |

Two tests read the private evaluation repository and skip unless it is named:

```bash
bazel test //tests:test_evaluation_machines //tests:test_evaluation_convert_v1 --test_output=errors \
  --test_env=GEC_EVALS=$HOME/git/teachers-teammate-evals --test_env=GEC_RESULTS=$HOME/gec-testset
```

One test is `manual`: `//tests:test_real_ollama` asks a real server, so no wildcard run collects it
and only the weekly `Real Ollama` job runs it ("A real Ollama server" above). Name it with
`--test_env=TEACHERS_TEAMMATE_OLLAMA_URL=…` to run it under Bazel; without the address it skips.

---

## The journeys

`tests/e2e/walkthrough.py` plays a teacher in the real main window, one journey at a time. It writes
that journey's settings and input files, builds the window the app builds, and clicks through what
the journey is about. Each step checks what a teacher would see: the rows of the queue, the Check
tab, the stored texts, the Word files on disk, the summary of a run. The first failure ends that
journey's walk, naming the step and what it waited for; every other journey is a walk of its own and
fails on its own.

What the journeys share is `tests/e2e/_walk.py`: the guards, the waiting and the `Walk` base class. A
journey is a `Journey` — name, settings, inputs, steps, criteria, needs — in a module of its own.
`--journey` chooses it and names `teacher` when it names none, so the call CI makes is the one it
always made; the result says which journey was walked.

| Journey | Needs | Where it runs |
| --- | --- | --- |
| `teacher` | `reader_models`, `proofreading` | the gate, every bundle build, every install job |
| `upgrade` | `reader_models`, `network` | the gate, every install job after the update |
| `privacy` | `proofreading` | the gate, every bundle build |
| `names` | `proofreading`, `name_model`, `network` | the gate, every bundle build |
| `keys` | `secret_store` | the install jobs |
| `maintenance` | `proofreading` | the gate, every bundle build |
| `worksheets` | `proofreading` | the gate, every bundle build |
| `setup` | `proofreading` | the gate, every bundle build |

A *need* is what the machine has to have: the reader models of `tests/conftest.py`, a server that
proofreads, the name model `xx_ent_wiki_sm`, or the network an add-on install reads. Which criterion
sits on which step is a journey's `CRITERIA`; {doc}`Test Specifications by Use Case <test_specs>`
lists the steps (`<journey>/<step>`) by requirement. The name model's wheel goes onto the path of the
walk, so the `privacy` journey checks it against the digest `MODULE.bazel` pins before it unpacks it.

The `names` journey hides names, so it needs spaCy and that model. A checkout has spaCy from the
`privacy` extra; a bundle carries no add-on at all, and its script runs without the teacher's add-on
folder (`frozen_entry.py` leaves it out). There the walk installs the add-on into a folder of its own
with the bundle's own pip — the one download the journey makes, which is why its `needs` name the
network — and unpacks the model's wheel from the path `SPACY_XX_ENT_WIKI_SM` names. Nothing of the
teacher's add-on folder is read or written.

**Guards.** An unexpected dialog is declined and recorded; an unexpected window is closed and
recorded with its title and text; an exception in a slot fails its step; warnings and Qt messages
are collected. A watchdog ends a hung walk with a result holding every thread's stack (`hang`)
before the CI job's limit. All guards live in `_walk.py`, so a bundle reports like a test run.

**Waiting.** A run is over when the summary has arrived and the window has taken it in; Stop is
clicked at a fixed point of the worker, not on a timer. Text read from the drawn pages is compared
with a slack of one character in eight (the reader picks CPU kernels per machine); typed text and
the text file are compared exactly.

**Result.** One JSON file (journey, steps, dialogs, exceptions, warnings, Qt messages, readings,
screenshots, platform, versions), written on failure too. Exit 0 only when every step passed.

### From source

```bash
bazel test //tests:test_gui_main_walkthrough --test_output=errors   # the teacher's journey
bazel test //tests:test_gui_walk_privacy --test_output=errors       # one journey
bazel test //tests:walkthrough_tests --test_output=errors           # all of them
```

A test names its journey with `--journey` (the teacher's when it names none), links the models that
journey needs via `models_store(tmp_path)`, and calls `walkthrough.main`, the bundle runner's entry
point. Each walk runs in its own process (`tests/e2e/walk_checked.py`); the targets are `large`. A
journey whose needs name `proofreading` gets `FakeOllama` behind `ProofreadingAnswers` — the privacy
journey's model carries a cloud tag, so the app takes the step for an online service and asks before
the run, while nothing leaves the machine.

The teacher's walk is the work of the whole app on three documents (PNG, scanned PDF, TXT): choosing
the folder, a run, the Check tab, the sentence under the cursor, a correction and its card, the
checked mark and its export, a DOCX and a text export, a cached second run, both Stop clicks, a
broken PDF that fails alone, closing during a run, closing and reopening, every settings window, and
shutdown. Further tests break one thing each
and check the report: a raising reader, an unexpected dialog or window, a raising slot, a reader that
never returns, a saved config; the plain walk also checks that no thread is left running.

One of its walks runs with proofreading on: the settings name a model on `127.0.0.1` and `FakeOllama`
answers the exchange (`ProofreadingAnswers`). The walk reads and ticks the items in the Check tab,
finds the model's word in the Word file, and spoils a stored review, which the app must drop with a
logged warning (`application/documents/_merged.py`). It also compares that model with a second one
that writes another word in the same place: one disagreement in *Changes*, the answer under
`compare/`, a verdict under `compare_marks/`, and *Use for proofreading* in the settings file and
back. The bundle walks the same journey with the same proofreading: `tests/fakes/serve_stand_in.py`
is `FakeOllama` in a process of its own, and `--proofreading <file>` points the run at it.

The `setup` journey is the one walk without a settings file: the app has seen neither a
configuration nor a version, so the assistant opens by itself. Its pages are read, *Cancel* leaves
nothing pulled, and a set up from the menu pulls the writing model from the stand-in — the journey
answers "typed texts", so the stand-in serves no installed model and nothing is pip-installed. *Run
again* starts from the answers the assistant wrote. The settings then show a computer type that is
still there after a restart and in the assistant too, the reading and writing models the add-ons
list, and an output folder that cannot be made, reported before a page is read.

Three of its checks follow the machine rather than the app. The notice a first start gives about
the models waits for hardware detection, so the step takes it as it comes. A system that names no
language the app knows stores none when the assistant is cancelled, so the step holds only that a
stored language is the one the assistant offered. And no catalogued model is too large for a
machine with plenty of memory, so the "Won't fit" mark is compared with a row only where the list
shows one.

### Against a bundle

`--_run_script` runs the script inside the app, so a bundle runs the script from its own commit.
A bundle runs only the files its build recorded digests for (`tools/build/run_scripts.py`): the
walkthrough, the update banner, and the modules they import from beside themselves, such as
`tests/e2e/_drivers.py`. Any other file is refused with exit 2 and the result says why. The
script's folder is importable for the run for those digests and no others, from the bytes the
build checked, so a planted module of a driver's name runs no code — which is why no script adds
its folder to `sys.path`.

```bash
gh run download <run-id> -n teachers-teammate-linux    # then unpack
./teachers-teammate --_run_script tests/e2e/walkthrough.py e2e.json --screenshots shots
```

A bundle works only if the walk exits 0; a missing Qt platform plugin aborts before the script
starts, leaving no `e2e.json`. On a Wayland desktop Qt follows `WAYLAND_DISPLAY`, even under
`xvfb-run`; `QT_QPA_PLATFORM=xcb` uses `DISPLAY` instead and needs the `libxcb-*` packages that
`build_package.yml` installs.

The walk makes its own temporary folder and removes it at the end. `--root <dir>` runs it in a
folder of yours instead, and `--keep` leaves that folder as the walk left it (settings file,
documents, stored results, add-on folder, log), which is what a failed walk or an upgrade is looked
into with. Without `--keep` the walk removes only a folder it made itself; one that exists already,
such as the data root an earlier version left, is never removed.

### Over the data an earlier version left

`--after-upgrade <root>` walks the `upgrade` journey, which checks the folder an earlier version
left instead of playing teacher: it reads the settings file that version wrote and fails on a notice
this version gives about it, builds the real window on the folder and fails if the app copies the
file aside as broken, queues the documents the old run listed, and runs them. It fails when none of
those documents has a stored result, when a stored text or a teacher's correction is gone, when the
log holds an `ERROR` line or a traceback, or when the settings file lost a value it held. A stored
result comes back unless `READER_VERSION` or `AUTO_VERSION` asks for a new reading; a review that no
longer fits is dropped with a warning, as everywhere else.

The add-on folder is the one the old version filled: a folder the update made outdated shows
`ADDONS_OUTDATED` in readiness, and the walk clicks *Update add-ons* on the Settings window's
Add-ons page and requires the banner to go. That click installs from the network, so this walk
needs one. `--root` is refused beside `--after-upgrade`: the folder is the old one's, and the walk
never removes one that was there before.

Upgrades are tested from the newest release only, and on Windows from v0.5.6 as well: an older
version's folder is what that release left, not a chain of them.

### Platform steps

`PLATFORM_STEPS` (`tests/e2e/_journey_teacher.py`) adds steps to the teacher's journey for one
system's behaviour, each after a given step:

- `export-held-open` (Windows): a Word file held open without sharing while the queue is exported
  over it — one notice, the other files written, the held file untouched.
- `long-output-path` (Windows, Linux): a results folder path over 260 characters. On Windows the
  step records `LongPathsEnabled` and fails when it is off, since the app adds no long-path prefix.
- `case-spelling` (macOS, Windows): the documents reached through the folder name in capitals —
  one cache entry per document and a second run that recognizes nothing (`document_stem` keys by
  the spelling the volume stores).
- `native-picker` (macOS, Windows): the input folder is chosen again with the system's own picker,
  which the step closes from a timer while the app waits in it. The walk asks for it with
  `_dialogs.SHOW` — an answerer's way of saying "let the real one open" — and requires
  `DontUseNativeDialog` to be off and the folder to be unchanged. Linux is left out: the bundle
  ships the desktop-portal theme alone and the build machine runs no portal.

### In CI

Every journey runs from source in the `walkthrough` group of the gate. On a shipped copy, the
journeys that need nothing but the app run where that copy is:

| Where | Journeys |
| --- | --- |
| the gate, from source | all of them |
| every build machine (`xvfb-run` on Linux) | `teacher`, `privacy`, `maintenance`, `worksheets`, `setup` and `names`, proofreading against a stand-in |
| the `.deb` in ubuntu:24.04, ubuntu:26.04 and debian:13 | `teacher`, `keys`, and under `weston --backend=headless` `teacher` again, which requires `platform: wayland` in the result |
| the `.app` on macOS 15 and 26, the setup on Windows Server 2022 and 2025 | `teacher` and `keys` |

The build machines' proofreading is the stand-in of `tests/fakes/serve_stand_in.py`: the walk runs
inside the signed app, so it cannot share a test's server. The step runs the walk as the command
after `--`; the stand-in serves for as long as it runs and ends with its status. Its models and its
words are `tests/e2e/_stand_in.py`, which the walk mounts too. The gate builds the bundles and the
wheel for the paths of `tools/ci/changed_paths.py` and not for a docs-only pull request; the macOS
legs are advisory there (`macos_advisory`), since the runner pool loses macOS runs to "not
acquired".

The first four steps of `keys` run in the walk's own folder, where the app keeps keys in a file of
its own: the page's note says so, the file has mode `0600`, and *Remove* empties it. The last step,
`system-store`, writes a key of its own into the machine's credential store and removes it again,
in a `finally` as well: Credential Manager on Windows and the login keychain on macOS, where a
store that refuses and leaves the key in the app's file fails the step; on Linux either the Secret
Service or the file. It runs only on an install job, never on a developer's machine; the gate
walks the journey with a home folder of its own and no session bus. The teacher's journey also runs
the platform step `keep-awake` where the system has a tool to ask (`powercfg /requests`,
`pmset -g assertions`, `systemd-inhibit --list`), which lists the app while a run is held at a
stop point; a container and WSL have none, and the step is recorded as skipped. logind refuses
the lock to a process outside a desktop session, so the Linux build machine grants it to the
runner's user with a polkit rule, and its job fails when the reading says skipped.

Each of the three install jobs also upgrades from the newest published release. Before the update,
that release walks its own window with the walkthrough of its tag
(`latest_release.py walkthrough`), `--root <dir> --keep`, and installs the name-detection add-on
with its own pip, which the update then finds outdated. After the update the installed copy walks
that folder with `--after-upgrade`, before the uninstaller removes the data. A release's walk has
to leave its documents and their results behind; the upgrade walk fails when it finds none.
The walk ends on a corrected text and names it in `walk-corrections.json`; the upgrade walk fails
when that correction is gone, and records a release that left no such file.

Each walk writes one result file per journey, `e2e-<journey>.json` with its `-shots/`, and every
job uploads them even on failure (`<prefix>-<platform>-e2e`, or `…-installed-e2e-<image or os>`).
A container adds `e2e-teacher-wayland.json` and `weston.log`; an install job adds `e2e-old.json` and
`e2e-upgrade.json` for the old version's walk and the one over its data; a build machine adds
`stand-in-<journey>.json`, the address the walk proofread against. The build job walks
after uploading the packages, so a failed walk never costs a platform its installers.

The wheel is the fourth shipped form: `build_wheel.yml` runs `tests/e2e/cli_walk.py` on the
installed command line, which reads two texts and proofreads them against the same stand-in, once
into Word files, once with the model on the command line against the one in `ocr.toml`, and once
against an address nobody answers. It imports only the standard library and python-docx, as a
machine with the wheel installed has; `tests/harness/test_cli_walk.py` runs it against this
checkout's command line in the gate.

### Adding a journey or a step

A journey is a module `tests/e2e/_journey_<name>.py` holding a `Walk` subclass whose `JOURNEY` says
what it is: its `name`, the `settings` and `inputs` it hands its folder, its `steps`, the `CRITERIA`
it verifies, and its `needs`. Copy the nearest one, register it in `walkthrough.py:JOURNEYS`, and
give it a target `tests/gui/test_gui_walk_<name>.py` (`large`, tag `walkthrough`, one call of
`tests/gui/_walk_runner.py:assert_journey_passes`) — one target per
journey, so a failing journey costs the others nothing. A module of the folder joins three lists:
`tools/build/run_scripts.py:MODULES` (a bundle runs only the files its build recorded digests for),
`tests/harness/test_walkthrough_imports.py` (what a bundle may import) and `tests:BUILD`'s
`_WALK_SRCS`; `//docs:test_specs_rst` reads the journey's module for its `--walkthrough`.

A step is one method on the journey's walk and one row in its `STEPS` (or in `PROOFREADING_STEPS`,
which needs a model behind it, or in `PLATFORM_STEPS`), each with the step it follows; the steps of
the walk over an earlier version's data are `UPGRADE_STEPS`.

- Click through `_handles` (the window's own reads go through
  `tests/e2e/_drivers.py:MainWindowDriver`); declare expected dialogs with `self._answers.expect`
  before triggering them — any other dialog fails the step.
- Open menus and windows through `_in_modal`.
- Wait with `_settle` (a condition with a deadline) or `_wait_run`, never sleep.
- New settings go into `write_settings`, new input files into `write_inputs`.

**Imports.** The bundle has no test framework: the walkthrough, the journey and driver modules
beside it and the update banner's script may import only the standard library, Qt, Pillow,
python-docx and `teachers_teammate` (`tests/harness/test_walkthrough_imports.py`). A container mounts
`tests/e2e/` whole, so a new module of the folder is there without a mount list.

---

## The plain start

Every other check starts a bundle in a hidden mode (`--_smoke_test`, `--_run_script`), which skips
the start a teacher gets: the splash, the logging, the error net and the window of a first start.
`tools/build/check_plain_start.py` starts the bundle with no argument on a folder of its own and
`TEACHERS_TEAMMATE_DIAGNOSE=1`. It waits for the diagnostics to report the window's first turn of
its event loop, lets the app run for ten seconds, and ends it. It fails when the app ends on its
own, the window does not come up, the crash log holds a stack, or the log holds an `ERROR` line or
a traceback. Every bundle build runs it once per system (`xvfb-run` on Linux) and uploads
`plain-start.json` with the walks' results.

```bash
python tools/build/check_plain_start.py plain-start.json --display xvfb   # after a build
```

---

## The update banner

`tests/e2e/update_banner.py` is the one check of the update check that is not a unit test: the
bundle's own `urllib` against the real feed, and the window that follows it. The unit tests cover
each piece on its own, and a break between them looks exactly like "no update".

It claims to be version `0.0.1`, so a published release is newer, writes an `ocr.toml` with the
check on, builds the window, waits up to 20 s for `UpdateBanner` and reads what it says: the newest
tag under the project's release prefix. It clicks the close button, and a second window built with
the check off must send no request.

Every bundle build runs it once per system (`xvfb-run` on Linux) with the newest tag from
`tools/packaging/latest_release.py tag` as `--tag`. By hand, against a built bundle:

```bash
xvfb-run -a ./dist/teachers-teammate/teachers-teammate \
  --_run_script tests/e2e/update_banner.py banner.json \
  --tag "$(python tools/packaging/latest_release.py tag)"
```

GitHub allows 60 unauthenticated API requests per hour per address, and a hosted runner shares its
address. A `403` or `429` with `x-ratelimit-remaining: 0` is therefore not a failed check: TLS and
the request work, so the script passes and writes "rate limited: TLS and the request work, banner
not checked" into its result and the job summary. To tell the cases apart it asks the feed directly
before it builds a window (two requests per system per build). Every other failure fails, and so
does a `200` that shows no banner.

---

## Given-When-Then

Every test documents its preconditions, action and expected outcome
([Gherkin convention](https://en.wikipedia.org/wiki/Given-When-Then)):

```
Given  <the preconditions and starting state>
When   <the action or call under test>
Then   <the expected outcome>
```

A `Criterion` is one thing a `UseCase` promises the teacher, named
`<UseCase>_<What_It_Promises>`. A test that verifies one is tagged
`@pytest.mark.criterion("NAME")`, a step of a journey names it in that journey's `CRITERIA`; the
catalogue is {doc}`Test Specifications by Use Case <test_specs>`. A test of a product rule is tagged
`@pytest.mark.rule("RULE_NAME")`, a test of the evaluation tools
`@pytest.mark.use_case("UC_NAME")`.

Under `tests/architecture/`, `test_test_docstrings.py` holds every test to the three lines,
`test_use_case_names.py` every tag to a name of `docs/requirements/`, and
`test_requirement_levels.py` every criterion, rule and evaluation use case to a test above the
adapter layer or to a step of a journey, and every use case of the app to a criterion.
