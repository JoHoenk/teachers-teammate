# Extension points

Where to make a change and the rules that come with it, one section per task. The rules every
change keeps are in `CONTRIBUTING.md`; the explanations in {doc}`development` and
{doc}`deployment`.

## New pipeline stage

Add the contract to `application/ports.py`, implement it in `infrastructure/` and build it in the
composition root. What runs per file is a `<name>.py` in `application/run/` (`_reading.py`,
`_proofreading.py`, `_review.py`, `_output.py`), which `FileProcessor.process()` calls in order;
each stage takes what it uses plus `StageShared` (the event sink, the stop event, the sampler, the
cache service, the language) and returns its result as a frozen dataclass from its module. A stage
that cannot do its work raises `StageError` with its `Message`, its `kind` and its `stage`
(`exceptions.py`); `FileProcessor.process()` has the one `except` that turns it into a `FAILED`
file, and turns `Stopped` into a stopped result. What a stage produced with a remark is an outcome,
not an exception. The name a teacher reads for it goes into `texts/app.py:STAGE_TITLES`; the layers
pass the stage key. See {doc}`development` → "One error contract".

## New LLM provider

One entry in `domain/providers.py:PROVIDERS` and, for an online provider, one file `<name>.py` in
`infrastructure/providers/` under the same id; `tests/adapters/test_providers.py` checks that the
folder holds exactly the online ids (`online_providers()`). The facts live in the table, which
`config.py`, the settings schema, the model pickers, Add-ons, the privacy wording, the installer
and the bundle spec all read — no module of the folder is imported for them. The module names its
entry (`PROVIDER = PROVIDERS["<id>"]`) and offers the two functions `llm_factory.ProviderPlugin`
names, both held by a test: `create(model, *, temperature, api_key) -> BaseChatModel` and
`models(*, api_key) -> ModelListing`. `api_key` is the key the app holds (`""` for none); a module
reads no key of its own. A provider the app reaches over the wire itself (Ollama) has an entry and
no module.

- `name`: the module name; `display_name`: what a teacher reads.
- `default_model`: the model a run uses when the teacher names none — proofreading and the content
  review share it. A property test wants one on every entry.
- `self_hosted=True` only for a server the user runs themselves — **anything else is shown
  (and confirmed) as an online service**.
- `package`: the pip package it needs (`AddonPackage(module, pip, version_spec)`); the Add-ons page
  and the run preflight take it from there. Leave it `None` for a provider the app talks to itself
  (its server is the connection, so there is no package and no row in the Add-ons list) and for one
  that ships in the base install.
- `data_region`: `eu`, `non_eu` or `unknown` (the default). `vendor_country` is the tooltip only.
  It is a fact about the provider, never about a setting: one service, one region.
- `key_url` (optional): the vendor page where a key is created; Settings links to it.
- `strict_json_schema=True` only where the review schema works in the provider's strict mode.
- Import the package only inside `create()` (`import_guard`): the Add-ons installer loads the
  module before the add-on folder is on `sys.path`.

## New output format

One output file. `OutputDocument` (`domain/output_document.py`) is what it says — texts, notation,
title, layout, review, task, source image — and `domain/output_document.py:OutputKind` says which
kind of file it is. `infrastructure/document_writer.py:OutputFiles.write()` writes it: the Word
file through `DocxDocumentCreator`, a text file as it stands. A further format is a new
`OutputKind` and one branch in `write()`; the run and the export keep handing over an
`OutputDocument`, so neither learns about the format. The port is `DocumentWriter`.

The Word file's labels follow the document's language, not the app's, and stay with the Word
writer.

## Anonymization (who runs spaCy)

`AnonymizationService.anonymizer_for(config)` (`application/anonymization.py`) returns the cached
anonymizer and its notice: it wraps the per-settings `SpacyAnonymizer` in a `CachedAnonymizer`. The
composition root hands it to the run as `RunDependencies.names_for`; the run asks it in
`application/run/_stages.py:RunStages.build_anonymizer`, which keeps the anonymizer as a
`NameHider` and warns the notice.

Never build a `SpacyAnonymizer` per file or per run: a second spaCy pass makes a run disagree
with the previews.

A name model is a model file, not a package: `domain/name_models.py:NAME_MODELS` pins each one as
a `LocalModel`, `ModelStore` unpacks it and `infrastructure/spacy_models.py:SpacyModels` loads the
folder. A new language is a row there, its licence in the row, and — if it ships — its place in
`BUNDLED_NAME_MODELS`, `tools/build/fetch_models.py` and the licence list. A model the app does not
carry is downloaded on the teacher's click; French is the one, for its licence.
`domain/anonymization.py:resolve_anonymizer_config` is what falls back to
`FALLBACK_SPACY_MODEL` when the language's own model is not installed; a chosen primary model is
strict, and the preflight refuses the run instead.

What is hidden is settings only: `AnonymizerConfig.patterns`, `.hide` and `.keep`. The GUI writes
a rule through `AnonymizationService.with_hiding()` — `domain/anonymization.py:config_hiding()` /
`config_keeping()` — and never decides itself what a rule looks like. All three are part of the
settings' fingerprint (`cache_keys.anonymization_fingerprint()`), so a stored result made under
other rules says so.

## Where a step runs / what leaves the computer

Rules in `domain/data_location.py` (`StageLocation`, `DataRegion`, `PrivacyLevel`, `DataFlow`),
classification in `application/data_flow.py`; GUI/CLI only render colour, and the badges, lines
and advice sentences come from `texts/privacy.py`. Whether a provider runs on the teacher's own
server is `domain/providers.py:is_self_hosted()`; no rule compares a provider with a name, and a
name is needed as a value only through `OLLAMA_PROVIDER`.

## Text recognition on/off

`Config.recognition_enabled` is not part of `OcrConfig`, so no cache key changes. Off:
`RecognitionSwitchedOffError` → `ProcessingResult.skipped` → `RunSummary.skipped` →
`FileDone(outcome.status is FileStatus.SKIPPED)`. Gate anything that needs the OCR model/engine on
it.
`RunChecks` (`application/run/_preflight.py`) works out what a run can use; it opens PDFs,
so background thread only. See {doc}`development` → "Text recognition switch".

## Ollama server: finding, installing, starting

- Finding: rules in `domain/ollama_discovery.py`, probing in `infrastructure/ollama_discovery.py`,
  WSL host in `infrastructure/wsl.py`; the GUI only calls
  `OllamaServerService.discover_ollama_servers(scope)`. See {doc}`development` →
  "Finding the Ollama server"
- Found / running: the *OllamaProgram* port (`infrastructure/ollama_install.py`: program search,
  start, free space, `OLLAMA_DOWNLOAD_URL`), asked through `OllamaServerService`;
  `IssueKind.OLLAMA_NOT_FOUND` / `OLLAMA_NOT_RUNNING` and their
  fix rows in `gui/_fix_targets.py`. `RequirementIssue.startable` is `False` on Linux (the
  tooltip names the service command). The readiness line re-checks every 10 s for all three
  Ollama kinds; `gui/_ollama_status_line.py` shows the same state on *This computer*.
- What the server answered — its version, the installed models with their digests and sizes, and
  what a model can do — is held by `OllamaServerService` alone: `snapshot(url)` asks when the held
  answer is older than `SNAPSHOT_TTL_S` (`domain/ollama_snapshot.py`) or lists no model,
  `cached_snapshot(url)` never asks, `forget(url)` drops it and a pull forgets by itself. Nothing
  else caches an answer of the server.
- Every client is built by the composition root; no stage and no service builds one. A job's
  engines send through the one client the root makes of that job (`composition._engines_for`):
  the job's address, its stop event and its two notes (`EngineJob.on_wait`, `on_first_token`). A
  run asks one further client of
  `application/ports.py:OllamaClientFactory`, on the same address and stop, which checks the
  reading model alone — what it drives is `RunClient`. `OllamaServerClient` is given
  `OllamaClient` itself.

## Stopping a run / its result

`domain/run_summary.py:RunSummary` is what every run returns (`status` failed > stopped > done;
`exit_code` 1 only for failed). Two events: `stop_after_file_event` ("Stop") and `stop_event`
("Stop now"); `OllamaClient(cancel_event=)` cancels the request; `RunStoppedError` is a fast exit
only, the event is the truth. Wording in `gui/_run_status.py`. See {doc}`development` →
"Stopping a run and run outcomes"

## A run event

What a run says while it works is a domain value: a frozen dataclass in `domain/run_events.py`,
listed in its `RunEvent` union, sent through the one `events` callable the run is handed. It
carries facts, never a sentence and no clock — but it does carry the seconds a file took, which the
run measured and the presentation shows, and the id of the file it is about, stamped once by the run
so no presentation resolves a path per event. Its line is one branch under `texts/report.py:lines`,
which also names the level (status, warning, error), and that one function words the command line
and the window alike. `lines` and the window's dispatch name every event, so `ty` fails on one
that is missing. Hold it in the golden of `tests/integration/test_run_narrative.py`: one fake
run's lines, in order, to the byte. Which events a run sends is in {doc}`architecture` →
"Run events".

## Task text (the printed text of a worksheet)

`domain/task_text.py` is the whole rule: the thresholds at its top (similarity, share of a group,
how many documents make a worksheet, how few words a lone line may have), `detect_task_text` for a
queue and `locate` for one text. A document's marks are the passages the detection found
(`DocumentState.task_passages`, rebuilt by the next detection); the teacher's "not task" entries
over them are their work (`TeacherWork.not_task`), hold for that document alone, and win.

- A run reads the queue first (`application/run/_task_text_pass.py`, reported through the run's
  events), marks what it found through the `TaskTextMarker` port (`application/run/_task_text.py`,
  only lines not marked yet), then proofreads. A stop in the reading pass ends the run.
- The detection reads the reading itself; everything else looks for the marks in the current
  transcription, the teacher's where they fixed it.
- `CacheContext.task_marks` / `.not_task` are what a run applies: empty while `skip_task_text` is
  off.
- `ProofreadText` cuts the transcription at the located segments and sends the student's only; in
  Markdown it cuts at whole lines, and a text whose lines do not pair with the plain text's goes out
  whole.
- What the marks cover (`domain.document_state.task_text_of`) is the document's part of the
  correction key; `expected_hashes` requires it, so marking re-proofreads that document alone.
- The Check tab draws them grey over the text, the strip above it says how many, and Word writes
  them grey and italic.

## New OCR engine

One `EngineInfo` in `ENGINES` (`domain/ocr_engines.py`): the id (the `ocr_engine` setting's value),
the `name`, where it reads (`EnginePlace`: this computer, the Ollama server), the `LocalModel`s it
downloads, whether it marks where a line of the page sits, what the automatic preparation hands it
(`page_output`: `"colour"` or `"gray"`), and the retired ids it takes over. Its name and the
constants of its id stay in that module: a rule reads the field, never compares an id.

One adapter — a *PageReader* (`application/ports.py`): `read(image, *, language)` returns a
`PageReading(text, lines)` (`domain/page_layout.py`); an engine that gives no line places answers
the text alone, and the built-in reader reads its pages alongside for the Check tab's marks
(`application/run/_stages.py:RunStages.build_scan_places`). One entry in `composition.py:page_readers`, where
the id meets the adapter that builds it — the one place a run's engines are put together. One label in `texts/addons.py:OCR_ENGINE_LABELS`, and a hint in
`OCR_ENGINE_HINTS` beside it.

`cache_keys.ocr_key` reads the declaration: an engine with model files of its own is keyed by the
reader's fingerprint (`domain/local_models.py:READER_VERSION`), one that reads with a vision model
on the Ollama server by that model and the document language. A retired id is declared on the
engine that reads its pages, so `RETIRED_OCR_ENGINES` and the notice are read off the table. The
built-in reader is `ppocr` (`infrastructure/ppocr/`). Its model files come with every install, so
no run waits for them. See {doc}`development` → "Text recognition engines"

## A model file the app runs itself

A `LocalModel` (repo, pinned revision, size and SHA-256 per file) in `domain/local_models.py`:
the reader's two and the two **page models** `DOC_ORI` / `UVDOC` (`PAGE_MODELS`).
`infrastructure/model_files.py:ModelStore` reads the bundled folder first; `CvDnnNet` runs them.
The reader's and the page models' files ship with the app — the bundle from
`tools/build/fetch_models.py`, the wheel from `//tools/build:place_models` — and the app downloads
none of them; only `fetch_models.py` does. Tests get the files as Bazel `http_file`s
(`MODULE.bazel`). See {doc}`development` →
"Local model files"

## New image preparation step

Add a `Step` (`name`, `apply(image, ctx) -> StepResult`) to `auto_steps` in
`infrastructure/preprocessing/auto.py` (bump `AUTO_VERSION` in `domain/local_models.py`). The
settings get **no switch of its own** (teachers see "Automatic" or "Original page"). Thresholds
are named constants in `auto.py`. Regenerate the digests of
`tests/adapters/test_preprocessing_auto_golden.py` only when the pixel change is on purpose. See
{doc}`development` → "Image preparation"

## New input kind

A file suffix a run can read. The kind is a declaration, not a branch: add it to
`domain/input_payload.py:INPUT_KINDS` (suffix → kind, the one table `SUPPORTED_SUFFIXES` is read
from), and add a builder for that kind to `infrastructure/input_provider_factory.py:_BUILDERS`,
which returns an `InputProvider` — `PdfInputProvider`, `ImageInputProvider`, `TextInputProvider`;
a new one follows the same shape (`load()` into pages or into a text). Nothing else asks a
suffix: the file pickers, the queue and the run's checks read `InputFolder.suffixes()`.
`tests/adapters/test_input_provider_factory.py` builds a provider for every offered suffix.

The ports are `InputFolder` (`files`, `files_below`, `suffixes`) and `InputFile` (`load`,
`page_count`, `has_text_layer`, `content_hash`, `is_present`, `stamp`) in `application/ports.py`,
both implemented by `infrastructure/input_files.py:InputFiles`. A page count or a text layer opens
a file, so a window asks from a background thread.

PDF embedded text: thresholds/modes in `domain/pdf_text_layer.py`; measurement in
`PdfInputProvider` (`infrastructure/input_providers.py`); the setting is
`OcrConfig.pdf_text_layer` (default `auto`), passed via `InputOptions`.

## New OCR output notation (HTML/Markdown/…)

Add a parser to `infrastructure/ocr_formats/` and list it in `default_parsers()`;
model in `domain/formatted_text.py`; a reader is given `domain/text.py:Text.parse` and the postprocessor
renders with `domain/markdown_render.py:render_markdown`. See
{doc}`development` → "OCR output formats"

## New run requirement

Add an `IssueKind` and its check to `check_stage_requirements` / `check_run_preflight`
(`application/run/_preflight.py`), and a row in `gui/_fix_targets.py:fix_for`: the readiness line, the
requirement guard and the "run can't start" dialog all take their line and buttons from it.
Preselect entries for Add-ons are `InstallItem`s (`domain/install_item.py`): a kind and a
name, never a string key.

## Setup Assistant

Rules in `application/ai_resources/_setup.py` (`build_setup_plan`, a pure function of `SetupAnswers` +
`SetupFacts`), page order in `gui/setup/_flow.py:next_page`, wording in `gui/setup/_summary.py`.
No new `Config` key, no migration. Downloads need *Set up*; the network search, *Start Ollama*
and *Test speed* each need their own click. **Start with the walkthrough**
`tests/gui/test_gui_setup_walkthrough.py` (real wizard, service, threads and `MainWindow`
against a fake Ollama). See {doc}`gui` → "Setup Assistant"

## A service needs something from infrastructure

1. Add the method to a `Protocol` in `application/ports.py` — narrow: only what the caller asks
   (`OllamaServer` carries a server's answers, `ProviderPlugins` what a vendor's service answers,
   `HardwareProbe` this computer's cards and memory, `AddonPackages` the packages folder,
   `NameModels` the spaCy models). A provider's facts are no port: they are the domain's table.
2. Give the service the protocol as a required constructor argument and call it; the method body
   imports nothing.
3. Build the implementation in `composition.py`: an adapter class whose methods call
   its module's functions (see `SystemHardwareProbe`, `LlmFactoryProviders`, `PipAddons`,
   `SpacyModels`). The adapter's own test replaces those functions where the adapter module
   imports them; a service test hands a fake of the port to `build_app_services()`.
4. Import nothing inside a method: `tests/architecture/test_lazy_import_budget.py` fails on a
   `# noqa: PLC0415` in `application/`.

## Add-on packages (installed app)

`infrastructure/addon_folder.py`. `get_packages_dir()` comes **first** on `sys.path`, so every
pip call goes through `pip_policy_arguments()` (`--only-binary :all:`, `-c addon_constraints.txt`
= the bundle's versions, written by `tools/build/addon_constraints.py`). After an app update
`outdated_shared_packages()` / `foreign_python_packages()` keep stale folders **off**
`sys.path`; `IssueKind.ADDONS_OUTDATED` and the Add-ons banner offer **Update add-ons**
(`AddonService.update_addons()`). Every entry point calls
`composition.inject_addon_packages_dir()` first. A new add-on = its requirement
in `ADDON_PACKAGES`; `tools/build/check_addon_resolution.py` (CI) proves it fits the bundle.
See {doc}`development` → "The bundle's constraints and add-ons after an app update"

## New GUI setting

Per-batch choices (documents, language, which steps run, Results) belong in `ConfigPanel`;
anything set once belongs on a page of the Settings window (`gui/settings/`). Add the widget to
the owning page and its key to that page's `load` / `values` / `owned_keys`. Say where to change
it with the `WHERE_*` constants in `texts/settings.py`, not a hard-coded menu path. See
{doc}`gui` → "Settings window"

## A failure, and what the log says about it

Failures are logged where they are handled, once; a catch-all logs through `messages.log_failure`:
an error that carries a `Message` is expected (WARNING, the message), everything else is a bug
(ERROR, its type and frames, never its message). The hooks `start_logging()` installs catch what reaches no
handler at all; a Qt slot, a `QThread.run` and a plain thread all end there. The GUI shows a failure
only through `gui/_errors.py`: one notice about the action that failed, a row for a file that did
not work. See {doc}`error_handling`

## New user-facing text

Dynamic parts are functions (`dlg.no_files_found(folder)`), one module per surface in `texts/`.
`tests/architecture/test_user_text_centralised.py` fails on a literal handed to a sink that shows text, on
a module constant whose name says a teacher reads it and on a template of `texts` filled with
`.format` at a call site; the sinks and the name suffixes are in `tools/user_text/inventory.py`. The
allowlist in `tools/user_text/allowlist.py` is empty and stays empty. A constant whose name says
text but whose value no teacher reads is listed in `inventory.NON_TEXT_CONSTANTS`. See
{doc}`architecture` → "Where text lives"

A failure raised in `infrastructure` is a `Message`, not a `texts` call: add the `MessageKey`, its
factory in `messages.py` (the name and parameters of the `texts` function), the line in
`_RENDERERS` of `texts/messages.py` and the key to the golden list in
`tests/domain/test_messages.py`. A released key's value never changes. A test of the raise site
checks `raised.value.args[0].key`, not the wording.

## New colour, font size or widget look

Two homes, no third: `gui/_theme.py` for a colour, a size and a widget's role, `gui/_html.py` for
the words of a `style` attribute in rich text. `tools/style/inventory.py` finds a hex value, an
`rgb()`, a `color`/`background`/`font-weight` declaration, a `font-size`, a `QColor` from numbers,
a Qt colour (`Qt.white`), a sized `QFont`, a theme value renamed or imported by name, a
`setProperty("role"|"tone")`, or a `setStyleSheet` / `setPointSize` / `setPixelSize` call in
`gui/` and `texts/`;
`tests/architecture/test_styles_centralised.py` fails on a finding that is not in
`tools/style/allowlist.py`, which is empty and may only shrink.

A colour is a named value in `_theme.py` and a role that uses it, or a `Tone` where a line's
colour says the state it reports. A size is a `step` in the role's `RoleRule`: the platform's font
plus points, never a number at the widget. A widget calls `set_role(widget, Role.NOTE)` — again
when its state changes, so it redraws — and paints through `QColor(_theme.X)`. A new role is one
`Role` member and one `RULES` entry; a sentence that needs a colour of its own in rich text calls
`_html`, never writes the `style` where it is shown. `tests/gui/test_theme.py` holds every role to
a rule and every role × tone pair at 4.5:1 against `BACKGROUND` and against its fill.
See {doc}`gui` → "The theme"

## The window's tabs

Tab 0 *Documents*, tab 1 *Check* (`gui/check/_page.py:CheckPage`, driven by `CheckController`;
views in `_text_views.py`, list and card in `_side_panel.py`, scan in `_scan_view.py`). Only the
teacher or a run start switches tabs; a finished file reloads the open document
and never changes the tab. Edits go to the open document, never to
the selected row, and land in `DocumentCommands` through `CheckController`. Marks are overlays (`ExtraSelection`), never
document formatting. A document the run will redo is read-only from the run's start
(`CheckPage.set_lock()`). The scan's mark of the sentence under the cursor comes from the places
stored with the reading (`domain/page_layout.py`,
`application/documents/_check.py:mark_for_cursor`);
the window only carries a view's offset over (`gui/check/_scan_link.py`). See {doc}`gui` →
"The window tabs
and the Check page"

## Model temperatures

Teachers set none. A catalogued model carries them on its spec: `step_one_temperature` (measured,
step ①) and `maker_temperature` (the model card: steps ②, ③ and the content review).
`domain/request_profile.py` holds `STEP_ONE_TEMPERATURES` and `MAKER_TEMPERATURES` for models the
catalog does not list. A `RequestProfile` carries one `StepProfile` (temperature, `think`,
`options`) per step; `options` are sampling values besides the temperature (`SAMPLING_OPTIONS`),
empty = the model's own tag decides. The cache key and the evaluation tools use the same
`request_profile(tag, provider)` / `review_temperature()`. See {doc}`development` → "Request
profiles: temperatures and prompts per model"

## New proofreading exchange

Implement `Exchange` (`proofread`, `max_text_chars`, `prompts`, `cost_model`) in a private module of
`application/engines/` and list its factory in `APP_EXCHANGES` under its id (the app's own ids are
the `ExchangeKind` values, `domain/proofreading/result.py`); it is built through `build_exchange()`,
so the port, the notation reader, the cut-off tries and the clause check arrive the same way. An
exchange of your own, outside the app, is a table of its own that you pass beside `APP_EXCHANGES`
(the evaluation tools' one-request baseline is one). Map the exchange's own answer schema to
`ExchangeResult`: nothing outside `application/engines/` may see it.

What step ① sends is not quite the text it was given: `domain/proofreading/markdown_shield.py`
strips the notation of a Markdown text, and `domain/proofreading/paragraph_gaps.py` narrows a run
of three or more line breaks of a plain text to one blank line, because a model reads a wide gap
as a break between two texts; both put the source back into the answer afterwards. A step judges
its answer against the text it sent, never against the raw text. See {doc}`development` →
"Proofreading exchange"

## Proofreading steps / prompts

The three system prompts (`CORRECT_SYSTEM`, `EXPLAIN_SYSTEM`, `UNCLEAR_SYSTEM`,
`PROMPT_VERSION`) are in `domain/correction_prompts.py`; languages, level and the teacher's notes
travel in the user message. Step ① variants: `CORRECT_VARIANTS`, adopted per model on its spec
(`OllamaModelSpec.step_one_prompt`), hashed into the cache key by `prompt_identity()`. A step's key
is what travels; the heading a teacher reads over its prompt is
`texts/prompts.py:PROMPT_STEP_TITLES`. Answer schemas of steps ② and ③:
`application/engines/_schemas.py`; retry and repair rules:
`application/engines/_runner.py:StepRunner`. See {doc}`development` → "Request profiles:
temperatures and prompts per model"

## Stored review / Word file explanations

`domain/proofreading/review.py` is the one review: `EditNote`s with `EditPart`s, and
`UnclearNote`s. Its offsets are in the **plain text of the stored `transcription`**
(`Text.parse(transcription, text_format).plain`), so a producer that changes that text fixes them
first: `ChunkingCorrector` merges the pieces (`merge_reviews`), `FileProcessor` restores the
names (`restore_with_offsets`); both check `fits()`. A teacher's fix of the reading goes through
`domain/proofreading/carry.py`, which carries the review and the corrected text over the fix or
gives `None` (`DocumentCommands.edit_transcription` then resets the stage). It moves offsets with
`OffsetMap` (`domain/offset_map.py`, `OffsetMap.between()`), which counts layout whitespace, and
checks that the carried text differs from the new reading by the model's own changes, each where the
review says. Every reader goes through `align()` (CLI, queue, export, both Word layouts, evaluation
tools). The sentence-based review lives only in
`tools/evaluation/run/one_request/sentence_review.py`; no module of `teachers_teammate/` may import
it (`tests/tools/test_no_sentence_review_in_the_app.py`). See
{doc}`development` → "Correction review"

## Comparing models

One text, several writing models, side by side. Not a stage and not a run: it asks several
correctors about the same transcription, one after another.

- `domain/proofreading/model_comparison.py:compare(source_plain, versions)` is pure: the edits of
  every version (`ordered_edits`) grouped where their word spans touch (`spans_touch`) into a
  `ChangeSite` with one `Option` per replacement, the `Row`s through `sentence_spans`, and a
  `VersionFigures` per version (changes, shared, alone, explained of needed, orphans, unclear,
  added marks, text loss, failed, fell back, seconds, and what the teacher's verdicts come to). A
  new figure is a `VersionFigures` field plus a line in `gui/compare/_rows.py:_CELLS`.
- A version is one **model**, not one answer: `Version.repeats` holds the answers of a second run,
  so a change the model made twice is *in both runs* and one it made in one answer only is *once*
  (`VersionFigures.in_every_run` / `.once`, `Option.once`). The counts stay those of the first
  answer; the sites are built from every run.
- `application/model_comparison.py:ModelComparisonService` is the entry the GUI has for the text,
  the answers and the comparison. It imports nothing from `infrastructure`: `ComparisonParts`
  brings the store (`CompareResults`), the unit builder (`ProofreadUnitBuilder`), the documents,
  the key of a config, the key facts, the run session and the Ollama server. `run()` asks a list
  of models inside one `running()`, skips a model that answered already, builds each model's
  `Config` variant, unloads what it loaded and stores the answer.
- `application/compare_candidates.py:ComparisonCandidates` lists the models to tick: the installed
  ones rated through `ModelRecommendationService.rate_for` (the rating the AI models page shows)
  and the online ones whose key and package are there. `candidates()` reads only the lists the
  app holds; `refresh()` asks for expired ones again and runs off the GUI thread.
- `domain/proofreading/option_marks.py` says what a teacher called right or wrong: a mark is on
  the option (the wording at one place), keyed by the text's hash, the character span and the hash
  of the replacement, so it holds no text; `MarkCount` holds right, wrong, unmarked and missed per
  version (counted in `model_comparison.py`) and gives F0.5 once every change of that version is
  marked.
  `infrastructure/option_mark_store.py:OptionMarkStore` keeps `compare_marks/<text sha>.json` in
  the data root, where the retention does not reach; only *Delete stored results* with the
  teacher's work deletes it.
- `infrastructure/compare_store.py:CompareStore` keeps one JSON file per answer under
  `<cache>/compare/<text sha>/<key>.json`, beside `<key>~2.json` when the model ran twice, writes
  atomically and counts into the retention and
  *Delete stored results*. The retention expires one model's answers together. It is the only place that writes `ComparedResult`
  (`domain/proofreading/compared_result.py`); the answer holds the text and is never logged.
- `TextEngines.proofreader(spec)` (`application/engines/`) is the one unit that hides names,
  proofreads and restores them; a comparison and `FileProcessor` both take it, so a compared
  answer goes the way a run's text goes (`SentRecord` included).
- `gui/compare/` is the window: `_window.py:CompareWindow` and `CompareHooks`, `_job.py` the models
  in a `LongJobThread`, `_models.py` the ticks (which answers are compared) and row states, `_changes.py` / `_side_by_side.py` /
  `_overview.py` the three tabs, `_rows.py` the `Comparison` turned into rows. Words are
  `texts/compare.py`. See {doc}`gui` → "The compare window"

A new model appears by itself: the list of models is the installed Ollama models rated for writing
plus the online providers with a key, so a new provider only has to be in `PROVIDERS`.

## New evaluation corpus

Add `<name>.py` with an `ADAPTER` to `tools/evaluation/input/corpora/`; a new test set is a module
in `tools/evaluation/input/recipes/` that sets `RECIPE`. Both packages find their modules. Recipes
of whole texts in bands share `input/recipes/_bands.py` (`select_texts`); each recipe holds its own
`Rules` and never imports another's numbers. Details: `evaluations/TOOLS.md` → "Extending".

## Third-party licenses

`third_party_licenses/inventory.csv` is written by `tools/licenses/inventory.py`. The tool reads
the app's own lists (`[project] dependencies`, `addon_packages.addon_package_names()`, the
`LocalModel` sets) and the two locks, so a new dependency, add-on, model or spaCy
language is a red test until the tool runs. `tools/licenses/policy.toml` holds the allow list —
the ids and `WITH` exceptions a component may state — the deny rules that explain a refusal, and
the components a person accepted. A component that states none of them goes in `[accepted]`; a
copyleft part inside a wheel that its own license does not name goes in `[vendored]`; a package
whose Windows or macOS wheel carries other texts than the Linux one goes in `[variants]`.
`NOTICE` is hand-written; a test keeps its versions on the locked ones. See
{doc}`deployment` → "Third-party licenses"

## Also in `development.md`

No rules beyond the code, only explanation: slow start or a frozen window
(`infrastructure/diagnostics.py`, "Diagnosing a slow start or a window that freezes") and
keeping the computer awake (`infrastructure/power.py`, "Keeping the computer awake").
