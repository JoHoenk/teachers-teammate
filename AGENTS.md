# AGENTS.md

Rules for coding agents. **Teacher's Teammate** is a batch OCR and proofreading pipeline (CLI +
PySide6 GUI) for handwritten documents.

## Commands

```bash
bazel test //tests:fast_tests --test_output=errors   # fast
bazel test //tests/... --test_output=errors           # full suite
bazel test //tests:test_config --test_output=errors   # one test file
bazel test //:lock_tests --test_output=errors         # after a dependency change
bazel test //:lint --test_output=errors               # ruff + ty; never a local ruff/ty
bazel run //:format.fix
bazel build //docs:html
```

## Architecture

`docs/architecture.md` is the frame: layers, components, ports, stores, words. Before touching an
area, read its section in `docs/extension_points.md`.

Dependencies point inward: domain ← application ← infrastructure, presentation.

| Layer | Modules | May import |
|---|---|---|
| domain | `domain/`, `exceptions.py`, `messages.py`; the values and rules of `config.py`, `settings_schema.py`, `cache_keys.py`, `run_rules.py` | the standard library, `markdown-it-py`; no I/O, no wording |
| application | `application/`; its ports in `application/ports.py`, and the packages `application/run/`, `application/documents/`, `application/engines/`, `application/ai_resources/` | domain, `pydantic`, `rapidfuzz`; no files, environment, Qt or `texts` |
| infrastructure | `infrastructure/`, `atomic_file.py`: one adapter per outside thing | domain, the ports; no policy, no wording |
| presentation | `gui/`, `cli.py`, `texts/` | domain values, application services and the ports they name |
| composition root | `composition.py`, `gui/composition.py`, `gui/__main__.py`, `cli_composition.py`, `tool_composition.py`, `tool_files.py`, `__main__.py`, `frozen_entry.py`, `frozen_modes.py` | everything; the only modules that build concrete classes |

- `tests/architecture/test_layer_imports.py` holds every import in the package to this table, with
  no exception, and to the `deps` of its Bazel library in `teachers_teammate/BUILD`.
- The tools in `tools/` have their own rows in `docs/architecture.md` → "Layers". An import beyond
  them is listed in `TOOL_CROSSINGS` with its reason; new code adds no entry, a fix removes one. A
  build tool's adapter of a shipped file is listed in `BUILD_TOOL_ADAPTERS` with its reason.
- An adapter names the port it satisfies, from `application/ports.py`. The text engines
  (`application/engines/`) are called through their `__init__` only.
- A name has one home; no module re-exports a name it does not define. A component package's
  `__init__` is its API and gathers what its own modules define.
- A stage's contract is a `Protocol` in `application/ports.py`. The Run is `application/run/`:
  `RunBatch` runs the list, `FileProcessor` one file, `RunPreflight` what may start.

## Hard rules

**Privacy**
- Text recognition never uses an online engine (`LOCAL_OCR_ENGINES`). An LLM step is online
  unless its provider is `self_hosted`, its server is this computer or on a private network, and
  the model is no Ollama cloud model: `llm_stage_location()` is the one rule.
- Privacy settings are not part of the proofreading and review fingerprints; what a run sent is
  stored with its result (`SentRecord`).
- A log line never holds a document's text, a prompt or a key.

**Nothing starts by itself**
- Downloads only on request (button, Setup Assistant, CLI flag), never at start-up.
- The one request at start is the release check (`check_for_updates`, on by default): it asks
  GitHub for a newer version, sends nothing about the teacher or the documents.
- The Ollama network search only on a user action; `ollama_url` changes only by the teacher's
  choice. The Setup Assistant writes only keys Settings or the main window own and switches a
  step off only when the teacher's answer asks for it.

**Where code goes**
- No discovery or availability logic in GUI or CLI: it goes in the owning service.
- A name defined in `application/` is the teacher's activity or the domain's thing, never a
  widget's word: no tab, row, panel or dialog (`tests/architecture/test_names_have_one_home.py`).
- Teacher-facing sentences live in `texts/`, never as literals; dialogs and file pickers go through
  `gui/_dialogs.py`.
- Colours, font sizes and widget looks live in `gui/_theme.py`; a widget names a role, never a
  stylesheet.
- An `infrastructure` failure carries a `Message` (key + data), worded in `texts/messages.py`. Pass a
  caught error as `message_of(exc)`, never `str(exc)`. A new key: enum value, factory, renderer,
  golden line in `tests/domain/test_messages.py`; a released key's value never changes.
- A service is built once per entry point (`composition.py`; the tools: `tool_composition.py`) and
  passed in, never built or looked up elsewhere. A window or command takes the services it uses,
  typed, never `AppServices`.
- What the application needs from outside `domain/` and `application/` is passed through the
  constructor: a `Protocol` in `application/ports.py` when policy is tested against a fake of it or
  more than one adapter stands behind it, otherwise a plain callable (the clock, keeping awake).
  `application/` imports no infrastructure, and nothing inside a function.
- A plug-in (provider, OCR engine, exchange) has one declaration (`PROVIDERS`, `EngineInfo`, its
  exchange entry) that every rule asks; add no branch on its name outside it.
- An in-memory cache has one owner, a key and an invalidation rule; one that holds student text,
  personal data or secrets is cleared on *Delete stored results* (`docs/architecture.md` → "In
  memory").
- A setting lives on exactly one page of `gui/settings/` (or in `ConfigPanel` if per batch).
- What a teacher cannot rebuild lives in the config or data root, never the cache.
- Diagnostics go to `logging`; only the output of `cli.py` and of a script in `tools/` is printed
  (ruff `T20`). An `except` that only passes, continues or returns a constant says why in a comment.
- Log once, where the error is handled; never log and re-raise. A catch-all and a failure shown to
  the teacher log through `messages.log_failure`. `docs/error_handling.md` has the rest: expected
  errors against bugs, and the process's nets.
- The GUI shows a failure only through `gui/_errors.py`; a failed file gets its row and the
  end-of-run line, never a dialog. A success line goes to the status bar: the window keeps no log
  pane.

**Results and caches**
- A text and its notation travel as one `Text` (`domain/text.py`): `source`, `format`, `plain` and
  `document`, and `apply(edits)` for plain-position edits. Build one with
  `Text.parse(source, text_format)`, which parses the canonical Markdown of `domain/markdown_parse.py`
  and memoises it; `text_of(...)` beside it takes a stored notation.
  A model's answer in any notation is the *NotationReader* adapter's. A `text_format` parameter
  never has a default (`tests/architecture/test_no_hidden_defaults.py`).
- Positions are offsets in `Text.plain`: use `PlainMap`, never string arithmetic on a widget's text.
- A stored review that fails `fits(review, raw_plain)` is dropped with a warning; readers go through
  `align()`.
- A stopped file is `ProcessingResult.stopped`, never a failure or half stored. Recognition off makes
  a file *skipped*, not an error.
- Reader output changes → bump `READER_VERSION`; automatic image preparation changes → bump
  `AUTO_VERSION`.
- Temperatures only through `request_profile()` / `review_temperature()` in
  `domain/request_profile.py`; a catalogued model's temperatures and prompt variant live on its
  spec, the tag tables are for models the catalog does not list.
- The system prompts in `domain/correction_prompts.py` are fixed: not editable, no output-format
  rules. A measured step ① variant's text never changes; another text is another id.

**Repository**
- Evaluation records live only in the private `teachers-teammate-evals` (`--store`). A gate record
  holds no figures.
- Never hand-edit `third_party_licenses/` (except `curated/`); run `tools/licenses/inventory.py`.
- Nothing points into the git-ignored working-notes folder or cites its ids.

## Conventions

- `ty`: suppress with `# ty: ignore[<rule>]` (ty's own rule names), never `# type: ignore`. An
  unresolvable optional import goes in `allowed-unresolved-imports` in `pyproject.toml`.
- Lazy import inside a function: `# noqa: PLC0415`.
- Commits: branch `joho_<topic>` off `main`; subject `[area, area] Sentence` (areas from `git log`).
  Before a PR, lint and the full suite pass.

## Tests

- Every test has a `"""Given … / When … / Then …"""` docstring.
- Bazel `deps` name the highest layer the test imports (`_DOMAIN_LIB`, `_APPLICATION_LIB`, … in
  `tests/BUILD`), never `:ocr_lib` / `:gui_lib`. A new module goes into its layer's `_*_SRCS` in
  `teachers_teammate/BUILD`.
- A test's folder names its layer (`domain/`, `adapters/`, `services/`) or its kind
  (`architecture/`, `release/`, `harness/`); `docs/testing.md` has the table.
- Configs: `make_config(tmp_path, **overrides)` (plain function). Patch at the import site, e.g.
  `langchain_openai.ChatOpenAI`.
- A page reader in a test is `tests/fakes/fake_page_reader.py:FakePageReader`, handed in where a
  run's parts are built; the pages it answers and the language it is asked in are recorded.
- An Ollama server in a test is `tests/fakes/fake_ollama.py:FakeOllama`; the server service's three
  ports are `fake_ollama_server.py:FakeOllamaServer`, `fake_ollama_program.py:FakeOllamaProgram`
  and `fake_server_discovery.py:FakeServerDiscovery`, with `service_over()` to hand them to the
  real service. Extend them, never write a second one or monkeypatch `OllamaClient`.
- Only `langchain-core` is installed under Bazel: simulate a missing provider with
  `patch.dict(sys.modules, {"langchain_anthropic": None})` and expect `RuntimeError`.
- A double of a port lives in `tests/fakes/`, typed as its Protocol. A service test hands it to
  `build_app_services()`; it never patches the adapter's module.
- A run's narrative in a test is `tests/fakes/recorded_events.py:RecordedEvents`; a test checks
  events, not sentences. The lines a teacher reads are held to the byte by
  `tests/integration/test_run_narrative.py`.
- A teacher-visible change adds or updates its criteria in `docs/requirements/`; its tests carry
  `criterion`. A test of a product rule carries `rule`.
- Real reader models only in tests marked `needs_reader_models`; others use `fake_reader_store`. No
  test touches the network but `tests/integration/test_real_ollama.py`: `manual`, run only by the
  weekly `Real Ollama` job, skipped without the server it names, and asserting nothing about the
  wording. A journey that `needs` the network runs only where `docs/testing.md` → "The journeys"
  says. GUI: pytest-qt.
- An invariant of the text arithmetic is a property test with a strategy from
  `tests/_properties.py`, not a list of hand-picked examples.
- A GUI test drives the window through `tests/e2e/_drivers.py:MainWindowDriver` and the names of
  `gui/_handles.py`, never a private attribute; it compares a line the app renders from `texts/`,
  not a sentence of its own. It emits a signal or clicks; it never calls a private slot or
  private controller method by name. A run's worker is
  `tests/fakes/scripted_worker.py:ScriptedWorker`, which says the events the test writes and waits
  where it needs to click Stop. `tests/architecture/test_gui_reach.py` holds the three counts down.

## Writing

- Short and plain, current state only: no history, upgrade notes, stories or dated figures.
- A rule or number lives in one place, preferably the code; docs point to it.
- `README.md`, `docs/index.md`, `using_the_app.md`, `advanced_user_guide.md` are for teachers, in
  their words; everything else for developers.
- Comments only where the code is not obvious, one or two lines, never history.
