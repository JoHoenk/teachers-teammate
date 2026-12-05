# Architecture

The layers, the components, what they offer and need, where data lives, and the words for all of
it. The code does not follow every part yet; "The code today" says where it differs and which
test holds the difference. How each area works in detail is in
{doc}`development`; where a change goes, in {doc}`extension_points`.

## Overview

```{uml} assets/architecture_context.puml
:align: center
:alt: The app and what it talks to
:width: 100%
```

The app is one process per start: the desktop window or the command line. Page images go only to
an Ollama server the teacher controls; online services receive text only, names hidden on request;
downloads happen only on request, except the release check at start. The evaluation tools run the
same code in-process and keep their records in a private store.

## Layers

```{uml} assets/architecture_layers.puml
:align: center
:alt: The layers, their tasks and the dependency rule
:width: 90%
```

**Reading the arrows.** `A ← B` (in the diagram B → A) says *B depends on A*: B imports A, and A
knows nothing of B. Dependencies point inward: `domain ← application ← presentation` and
`domain ← application ← infrastructure`. The presentation calls the APIs the application offers;
the infrastructure implements the ports the application declares. Only the composition root sees
every layer.

| Layer | Task — the question it answers | Holds | May use | Never | Tested with |
|---|---|---|---|---|---|
| **Domain** | What is true, however the app runs | Values and pure rules: `Text` and its notation (render and parse), review, edits, word diff, offsets, document state, freshness and cache keys, task text, run outcomes and run events, `Message` keys and error types, model catalog and request profiles, privacy rules, settings schema | the standard library; approved pure libraries | I/O of any kind (files, network, environment, clock, processes), threads, Qt, provider SDKs, wording | plain unit tests, no fakes |
| **Application** | What the app does | The components below with their APIs; the per-file workflow; the text engines; the ports for everything outside; in-memory caches, one owner each | domain; approved pure libraries | infrastructure, Qt, `texts`, printing, files, network, `os.environ` | fakes of its ports |
| **Infrastructure** | How the app talks to one outside thing | One adapter per outside resource: Ollama client, provider plug-ins, OCR engines, page preparation, input readers, notation parsers, Word writer, JSON and TOML stores, keychain, add-on installer, model files, GPU probe, power, release feed, logging | application ports, domain, third-party libraries | policy (what runs, what is sent, which model), wording (it returns `Message` keys) | fakes of the outside (`FakeOllama`, temporary folders) |
| **Presentation** | How a person, or a script, drives the app | Desktop GUI (windows, controllers, view models), CLI, packaging entry, `texts`, theme, dialogs, window layout | application APIs, domain values | infrastructure, policy, availability logic, model state in widgets | pytest-qt with fake APIs |
| **Composition root** | Who builds what | One module per entry point (GUI, CLI, packaging): builds each adapter once, plugs it into the ports, hands each driving adapter the APIs it uses | every layer | logic of its own | the app walkthrough, the smoke test |
| **Evaluation tools** | How a developer measures models | A second driving app with its own adapters (record store, GPU agent) | the Engine and AI-resources APIs, domain values | the app's infrastructure | their own tests |
| **Build tools** | How the app is built, pinned and licensed | The scripts of `tools/build/` and `tools/licenses/`, run by the build, not by the app | domain values; the adapter of a file the app ships, each with its reason | the application, any other adapter | their own tests |

Approved pure libraries do no I/O: `markdown-it-py` for the domain; `pydantic` (answer schemas) and
`rapidfuzz` (line places) for the application.

**May import** (the row imports the column):

| | domain | application | infrastructure | presentation | composition root |
|---|---|---|---|---|---|
| domain | — | no | no | no | no |
| application | yes | — | no | no | no |
| infrastructure | yes | ports only | — | no | no |
| presentation | values | APIs only | no | — | no |
| composition root | yes | yes | yes | yes | — |
| evaluation tools | values | Engine and AI-resources APIs | no | no | its own |
| build tools | values | no | the adapter of a shipped file | no | no |

**Where the other parts belong.**
- `config.py`, `settings_schema.py`, `cache_keys.py`, `run_rules.py` (today "core"): values,
  schema, keys and rules are domain; reading and writing `ocr.toml` is the *SettingsStore*
  adapter; the Qt store location is presentation. The stage contracts are application ports
  (`application/ports.py`).
- `messages.py`, `exceptions.py` (today "pkg"): domain — keys and error types, no sentences.
- `texts/`: presentation.
- `composition.py`: the composition root, outside the application.
- `frozen_entry.py`, `frozen_modes.py`: the packaging entry; the smoke test and the script runner
  belong to CI builds only.

The layers, their tasks and the import table are the frame. The components, their APIs and their
ports are refined inside it.

## Words

| Word | Meaning | Example |
|---|---|---|
| Layer | A ring with one task and one import rule | application |
| Component | A part of one layer with one API, its own memory and the ports it needs | Run, Text engines |
| API | What an application component offers to the presentation and the tools | Run API |
| Port | What the application needs from outside: an interface it declares | ResultCache, ModelPort |
| Adapter | Code that connects the app to one outside thing. *Driving*: someone uses the app through it (GUI, CLI). *Driven*: the app uses something through it (Ollama client, JSON store) | `OllamaPort` |
| Extension point | A port with a registry, where variants are added without changing the caller | providers, OCR engines, exchanges, input kinds, OCR notations, preparation steps |
| Plug-in | A variant at an extension point, **shipped with the app's code**, with one declaration every rule asks (`ProviderInfo`, `EngineInfo`, `ExchangeKind`). A teacher never installs one | `PROVIDERS["mistral_eu"]` and `providers/mistral_eu.py` |
| Add-on | The teacher's word: **something installed on request after the app**. An *add-on package* is a Python package pip installs into `packages/` (a provider's LangChain package, spaCy and its language models); a *model download* is a model's files (the reader's and page models into `models/`; Ollama models pulled into the server). An add-on adds no code beyond what a plug-in already expects | `langchain-mistralai`; the reader's files |
| Provider | A plug-in that connects a writing-model service | OpenAI, Ollama |
| OCR engine, reader | A plug-in that reads a page image into text | built-in reader, Ollama |
| Exchange | A plug-in that says how a text travels to a writing model and back | text-first: ① ② ③ |
| Model | One network an engine or a provider runs, by its tag | `gemma4:e4b` |

A plug-in may *need* an add-on package (`ProviderInfo.package`); an add-on never extends the app on
its own. The teacher reads "Add-ons"; the code says *add-on package* and *model download*.

"Ollama" names four things, and the code keeps them apart: the **Ollama engine** reads pages; the
**`ollama` provider** proofreads; it is an entry of the domain's table and has no plug-in module: its requests go through `OllamaPort`;
the **Ollama server** (*OllamaServer*) is asked and administered (models, pull, unload); the
**Ollama program** (*OllamaProgram*) is found and started on this computer. No add-on package
belongs to Ollama.

**The code's word and the teacher's word.** Both are in use, and neither renames the other: the
code keeps the word the pipeline was built with, `texts/` and the interface use the one a teacher
knows.

| Code | What a teacher reads |
|---|---|
| correction, corrector, `Stage.CORRECTION` | proofreading — each change explained |
| evaluation, evaluator, `Stage.EVALUATION` | content review — remarks on the text as a whole |
| anonymization, anonymizer, `AnonymizationMap` | removing personal info: `[PERSON_1]` in place of a name |
| OCR, `Stage.OCR`, recognition | text recognition — the write-up read into text |
| review | three things: the *correction review* is the explanations of one proofreading (`domain/proofreading/review.py`), the *content review* is the evaluation, a *stored review* is what a run stored about a file, which the Check tab reads back. The module says which |
| run | a batch — one start over the selected files |

## Principles

- **Dependencies point inward.** Nothing inner knows anything outer; only the composition root
  sees all.
- **Use cases live in the application.** The per-file workflow, the proofreading exchange and the
  content review are policy. An adapter talks to one outside thing and holds none.
- **One adapter per outside resource, one owner per memory.** Every file area, OS facility and
  network service is reached through one adapter behind one port. Every in-memory cache has one
  owning component, a key, an invalidation rule and a sensitivity.
- **Outcomes, not sentences.** Failures, warnings, remarks and the run's narrative are `Message`
  keys and run events. Only the presentation words them.
- **Narrow APIs.** GUI, CLI, the packaging entry and the evaluation tools call application APIs,
  and each gets the APIs it uses.
- **A plug-in has one declaration.** Providers, OCR engines, exchanges, input kinds and OCR
  notations; every rule asks the declaration, and nothing outside a plug-in branches on its name.
  A provider's declaration is its entry in the domain's table; an online provider's module only
  talks to the vendor.
- **One engine, one request shape.** The run, the comparison, the speed test and the evaluation
  tools build readers and proofreaders through the same Engine API.

## Components

```{uml} assets/architecture_components.puml
:align: center
:alt: The components in their layers, their APIs, ports and stores
:width: 100%
```

Read it in bands, top to bottom: the presentation layer (with the evaluation tools beside it); the
application layer with its APIs (rounded), components, the memory each owns (purple), the domain
nested inside, and the ports (blue) along its lower edge; the infrastructure layer, whose adapters
realise the ports; and what lies outside the process.

**`texts`** is the catalogue of every sentence a teacher reads: labels, dialogs, the readiness line,
the run log, the wording of every `Message` key and every run event. It is no adapter by itself:
GUI and CLI share it, which is why it is presentation. The application and the infrastructure
return keys and values; the presentation turns them into sentences. The Word file's labels follow
the *document's* language, not the app's, and stay with the Word writer. The rules:
"Where text lives" below.

| Component | Does | Memory it owns |
|---|---|---|
| **Run** | Preflight, the task-text pass, the per-file workflow with its freshness check, preview | run activity, PDF text-layer answers |
| **Text engines** | Reading a page and proofreading a text, the same for every caller | — |
| **Documents** | The queue, the Check view, the teacher's edits and marks, export | parsed texts, diffs, Check views |
| **Comparison** | Several writing models on one text; the teacher's verdicts | — |
| **AI resources** | Ollama server, providers and their models, reader model files, add-ons, hardware and ratings, context window, speed test and estimates, setup plan | server snapshots, capabilities, provider model lists, hardware probe, speed memo |
| **Privacy** | Where each step runs; name hiding and its rules; what is sent | anonymizers, anonymization results |
| **Settings & keys** | Load, normalise and save the settings; restore defaults; API keys | API keys held |
| **Housekeeping** | Stored results and retention; the update check; log detail | — |

A component's API is what its package's `__init__` exports; this page names what a component
does, not its operations.

A port is a `Protocol` in `application/ports.py` when the application's policy is tested against a
fake of it or more than one adapter stands behind it. A need of one call with no policy around it
is a callable the composition root passes in, not a port: the clock, keeping the computer awake,
the newest release, the log folder and its detail.

| Port | Operations | Used by | Adapter | Reaches |
|---|---|---|---|---|
| InputReader | a file into pages or text; page count | Run, Text engines (a preview's first page) | input providers | Input folder |
| PagePreparer | run a preparation recipe's steps | Text engines | OpenCV and ONNX page models | model files |
| PageReader | page → text, lines, request figures | Text engines | built-in reader; Ollama vision reader | model files; Ollama server |
| NotationReader | a model's answer → document | Text engines | notation parsers (`markdown-it-py`, `lxml`) | — |
| NameHider | hide names → text and map; restore | Text engines, Privacy, Documents | spaCy anonymizer | `packages/` |
| DocumentWriter | write Word or text output | Run, Documents | Word writer, text writer | Output folder |
| ModelConnections | open a `ModelPort` for a provider and model: ask for text, ask for a schema, its window | Text engines | `OllamaPort`, `LangChainPort` | Ollama server, online services |
| OllamaServer | a server's snapshot (version, models, sizes), a model's capabilities, activity; pull, unload | AI resources | Ollama client | Ollama server(s) |
| OllamaProgram | found, can start, start, the free space its models go on | AI resources | Ollama install | OS |
| ServerDiscovery | Ollama servers on this computer, and on the local network on a user action | AI resources | discovery | local network |
| ProviderPlugins | an online provider's model list | AI resources | provider plug-ins | online services |
| ResultCache | per-document results and page images, by output folder | Run, Documents, Housekeeping | state repository, preview image store | Cache root `artifacts/` |
| TeacherWork | load and update by source hash | Run (read), Documents | teacher work store | Data root `work/` |
| CompareResults | answers per text and model | Comparison, Housekeeping | compare store | Cache root `compare/` |
| OptionMarks | verdicts per text | Comparison | option mark store | Data root `compare_marks/` |
| SpeedStore | samples and measurements | Run (write), AI resources | speed store | Data root `speed/` |
| SettingsStore | read and write `ocr.toml`; keep a broken copy | Settings & keys | TOML settings file | Config root |
| SecretStore | get, set, remove a key | Settings & keys | keychain with fallback | OS keychain; where none is usable, a file in the Config root only the user can read |
| SendingAnswers | the remembered "don't ask again" answers: read, keep | Privacy | sending answers file | Config root |
| ModelFiles | folder, missing, bundled, download | AI resources | model store | app bundle, `models/`, Hugging Face |
| AddonPackages | state, install, update | AI resources | add-on folder and pip | `packages/`, PyPI |
| NameModels | installed, install | Privacy, AI resources | spaCy models | `packages/`, GitHub |
| HardwareProbe | cards, memory, usage | AI resources | GPU detector | OS GPU tools |
| Locality | this computer's names; the WSL host | Privacy, AI resources | host names, WSL | OS, DNS |

The window layout (geometry, splitters, last page, text size) is no application port: the GUI
keeps it through `QSettings`.

## Outside the process

| Store or service | Holds | Rebuildable | Personal data | Removed by |
|---|---|---|---|---|
| Input folder (the teacher's) | scans, PDFs, text files | — | yes | never by the app |
| Output folder (the teacher's) | `.docx`, `.txt`, `_anonymized.txt` | yes, by a run | yes | never by the app |
| Cache root (`user_cache_dir`, or the override) | `artifacts/<output key>/state/*.json` (readings, corrections, reviews, hashes, `SentRecord`), page images; `compare/<text sha>/*.json` | yes | yes | retention, *Delete stored results* |
| Data root (`user_data_dir`, or the override) | `work/` (the teacher's edits and decisions), `compare_marks/`, `speed/`, `logs/` | no | `work/` yes; logs never | `work/`: *Delete stored results*, when the teacher includes their work; `logs/` rotate; the rest never by the app |
| Config root (`user_config_dir`, or the override) | `ocr.toml`: the settings | no | no | restore defaults rewrites it |
| Config root, send acknowledgements (`sending_answers.json`) | the "don't ask again" answers, one fingerprint each; not in `ocr.toml`, so a copied setup carries no consent | no | no | restore defaults |
| Config root, key fallback (`keys.json`) | API keys in plain text where no keychain is usable; readable by the user only | no | secrets | the uninstaller (`forget_keys`) |
| App data (`user_data_dir`) | `packages/` (add-on packages), `models/` (model downloads) | yes, by download | no | the teacher, on the Add-ons page |
| App bundle (read only) | bundled model files, add-on constraints, assets | — | no | — |
| Native settings store (`QSettings`) | window layout | yes | no | — |
| OS keychain | API keys | no | secrets | the uninstaller (`forget_keys`) |
| Ollama server(s) | models, pulled on request | — | requests carry text and page images | — |
| Online AI services | — | — | requests carry text, names hidden on request | — |
| Download sources: Hugging Face, PyPI, GitHub | model files, wheels, spaCy models, the release feed | — | no | — |

## In memory

| State | Owner | Key | Lifetime | Sensitivity |
|---|---|---|---|---|
| Server snapshot, capabilities | AI resources | Ollama URL; URL and digest | `SNAPSHOT_TTL_S`; forgotten after a pull | — |
| Provider model lists | AI resources | provider (a self-hosted one's: the server snapshot) | `ProviderService._MODEL_CACHE_TTL_S` | — |
| Hardware probe | AI resources | — | once per process; refreshed on request | — |
| Speed memo | AI resources (its store) | the file's stamp | until the file changes | — |
| Anonymizers | Privacy | language, resolved settings | until the name models change | — |
| Anonymization results | Privacy | settings, text hash | bounded LRU | **personal data** |
| API keys held | Settings & keys | provider | process | **secrets** |
| Parsed texts, diffs, Check views | Documents | text, notation | bounded LRUs | **student text** |
| Run activity | Run | — | while a run or a comparison is going | — |
| PDF text-layer answers | Run | file, size, time, mode | until *Delete stored results* | file names |
| Host names, WSL hosts | Privacy | — | process | — |
| Queue rows, open document | GUI | — | window | student text |

Memory that holds student text, personal data or secrets has one owner, which clears it on *Delete
stored results* and on a settings change that makes it wrong. API keys are the exception: *Delete
stored results* leaves them, because a key is the teacher's own setup and not something a run
wrote — *Remove key* on the Settings page deletes it.

## Text engines

```{uml} assets/architecture_text_engines.puml
:align: center
:alt: The text engines: API, inside, ports and adapters
:width: 100%
```

The one place a page is read and a text is proofread. Run, Comparison, the speed test, *What is
sent* and the evaluation tools ask it the same way, so they send the same requests.

**Engine API.** For a spec it gives a proofreader (it also says how many pieces a text takes), a
content reviewer and a page reader (prepares, reads, turns the answer into a canonical `Text` with
the lines' places and the request figures); the system prompt of each step as sent; the
exchange's part of the cache key; the requests and answer length per step, for the time
estimates. Exchanges register at it. Without a spec it previews what a preparation recipe does to
the first page of a file (`PagePreview`).

A *spec* is a domain value. For proofreading: provider and model, the model's request profile
(`request_profile()`, from the catalog's facts), the steps to run (all of them, step ① alone for
*Corrections only*, any subset for the tools), level, explanation language, the teacher's notes,
the window, and whether the connection is online (it sets the cut-off tries). For reading: the
engine, its model, the preparation recipe, the language.

**Inside.**
- *Proofread unit* — cuts out the task text, hides the names, proofreads, puts the names back and
  moves the review with them. One per proofreading; Run and Comparison share it.
- *Chunking* — splits a text into the pieces a bounded window carries and merges their reviews; a
  connection that brings its own window is not split.
- *Exchanges* — the extension point, kind → factory. Text-first is the app's; the one-request
  review and text exchanges are registered by the evaluation tools.
- *Text-first* — ① the corrected text, ② the explanations of its edits, ③ the unclear wording.
- *Content review* — remarks on the text as a whole.
- *Step runner* — one place that sends a step: cut-off tries, one repair, the window check, the
  timeout, a report per request.
- *Answer schemas* — the shapes of steps ② and ③.
- *Readers* — one declaration per OCR engine (`EngineInfo`): id, label, where it runs, the model
  files it needs, whether it gives line places, its model category, its cache-key parts.
- *Page reading* — the preparation recipe (automatic or original page) → *PagePreparer* →
  *PageReader* → the answer cleaned → *NotationReader* for a model's notation → canonical `Text`.
- *Scan places* — where each line stands in the text; a reader without line places is joined by
  the built-in reader.

**Run events and request figures.** The step reports, "waiting for the server" and "first token"
reach the caller as run events; the engines word nothing. Every answer carries its `RequestFigures`
— tokens, seconds, how it ended, the model that answered and whether the request waited — and a
caller that measures (the run, the speed test, the evaluation tools) reads them there. No client
keeps a sink.

**The evaluation tools** call the Engine API as the app does: a proofreader with the steps they
measure, a reader for a page, and the one-request baseline registered as their own exchange. What
they keep is one wrapper around the `ModelPort`: `Recorder` (`tools/evaluation/run/recording.py`),
whose `wrap(model, port)` the composition root hands to `tool_engines`, so every connection a
measured run opens records its answer, its figures and how it ended. Where a check measures the
request body itself (the request goldens, the protocol fingerprint), it sends through that same
wrapper, so what it hashes is what the server receives. Nothing subclasses an adapter.

## Run

```{uml} assets/architecture_run.puml
:align: center
:alt: The run: API, inside, the components it asks, ports and adapters
:width: 100%
```

One start over the selected files: whether it may start, then each file through reading,
proofreading, the content review and the output. GUI and CLI start it the same way.

**Run API.** Whether a run may start and what blocks it; what one step needs when the teacher
runs it by hand; the input folder's files and their pages; the run itself, which sends run events
while it goes and the summary at the end; the preview of the prepared pages, with nothing read
or proofread; whether a run or a comparison is going.

A run is given its stop, which carries two: *stop now* abandons the request being made, *stop
after this file* starts no other. A run works on the caller's thread; a stop is set from any
thread.

**Inside.**
- *Preflight* — the output folder, the recognition rule, the server, the models, the steps, the
  free memory. It asks AI resources whether the server and the models are ready and Privacy
  whether a step may run where it would. The run session asks it again at start, so GUI and CLI
  meet the same refusal.
- *Run session* — keeps the computer awake and counts the run; opens the output folder's
  *ResultCache*; gets a reader, a proofreader and a reviewer from the Text engines by spec, and the
  windows from AI resources; ends with the summary.
- *Task-text pass* — when the run leaves the printed text alone: reads every file up to its
  transcription first, finds the lines that repeat across the queue, and stores the marks with
  each document.
- *File loop* — one file after another. A stop leaves the rest *not started*; an error no step
  expected fails that file alone.
- *Freshness* — the file's hash, its stored state and the teacher's work (*TeacherWork*); the
  domain's cache keys say which stored step is still valid.
- *Reading step* — the stored reading, the teacher's fixed transcription, the PDF text layer
  (*InputReader*), or the pages read by the Text engines.
- *Proofreading step*, *Review step* — the stored answer while its key matches, otherwise the Text
  engines; what was sent is stored with the answer (`SentRecord`).
- *Output step* — claims each output file once per run and writes Word, text and the anonymized
  text (*DocumentWriter*; the names hidden through Privacy).
- *Speed samples* — the request figures of each answer, one sample per step, into the
  *SpeedStore*.

One way out per file: a step that cannot do its work ends the file *failed*, with a `Message`; a
file left out is *skipped*; a stop is *stopped*. The steps before keep what they stored.

**Run events.** Domain values in the order a run sends them, one closed union `RunEvent`
(`domain/run_events.py`). A run hands them to one callable, `events(event)`, with no policy
around it. The CLI prints them and the GUI shows and logs them, both through one function,
`texts/report.py:lines(event)`, so the two entry points cannot drift. An event carries no clock,
only the seconds a thing took: a duration is a fact, so the run keeps the time of its own files
(`FileDone.seconds`, on the monotonic clock the root hands in) and the presentation keeps none.
Every run and every preview that returns ends with `RunFinished`, also a refused one and one over
no files.

The events about one file carry its id (`source_id`), stamped once where they are said, so a row,
a stored result and a run meet on one string: `source_id_of` (`application/queue.py`) makes it,
the store's `source_path_of` (`infrastructure/storage_root.py`) is its counterpart, and no
presentation resolves a path per event.

| Event | Carries |
|---|---|
| `RunStarted` | the settings, the config file, the storage root, whether the computer is kept awake |
| `ServerCheck` | what the server said of the reading model, as `Message`s |
| `StepBuilt` | the model step that is ready |
| `FilesQueued` | how many files, and whether this is a preview |
| `NoSupportedFiles` | the suffixes a run would have read |
| `QueueStarted` | how many files the reading pass reads |
| `Remark` | a `Message`, the file it is about or none, whether it is a note, a warning or a failure |
| `QueueReading` | file, its id, number, total |
| `QueueRead` | documents, files, worksheets |
| `PreviewStarted` | the settings, where the pages go |
| `PagePrepared` | file, page, the preparation steps that made it |
| `FileStarted` | file, its id, number, total |
| `StepStarted` | step, where its text comes from, the file and its id |
| `PagesPrepared` | file, steps applied, pages |
| `TextLayerUnused` | why the PDF's text layer is not used |
| `PlacingLines` | file |
| `PageRead` | page *n* of *m* |
| `TextInParts` | step, how many parts |
| `NamesHidden` | step, how much was hidden, before a request of its own or the step's |
| `ReadingDone` | file, its id, pages, whether the reading pass read it |
| `Waiting` | file, its id, what the server is doing |
| `FirstToken` | file, its id |
| `FileDone` | the outcome, the files saved, the review's counts, the file's seconds |
| `RunFinished` | the summary, files left, the kept debug folder |

## AI resources

```{uml} assets/architecture_ai_resources.puml
:align: center
:alt: AI resources: API parts, inside, the components it asks, ports and adapters
:width: 100%
```

The models the app can use: which servers and providers there are and what they offer, what to
download, what suits this computer, how fast it is, and the Setup Assistant's plan. Nothing here
reads or proofreads a teacher's text.

**AI resources API.** One part per question — servers, providers, downloads, advice, speed,
setup — each described under "Inside"; a window gets only the parts it uses.

A pull, a download, an install, the speed test and the search for servers start only on the
teacher's request, report progress as events and work on the caller's thread.

**Inside.**
- *Servers* — the address the teacher chose, never replaced by this computer (`ServerAddress`, a
  domain value). One snapshot per address: version, models and sizes are one answer, held for
  `SNAPSHOT_TTL_S` and forgotten after a pull. Capabilities per model. Whether an address is this
  computer: *Locality*.
- *Providers* — the plug-ins' declarations (`ProviderInfo`): label, region, key, package, whether
  self-hosted, known models. A self-hosted provider gets its models from *Servers*; an online
  provider from its plug-in. A self-hosted provider's list is held per address, an online
  one's per provider; a caller hands over the address it has and the service decides which list
  needs it. Keys come from Settings & keys; the model for a task from the catalog. Rules ask
  `is_self_hosted()`, never a provider's name; where a name is needed as a value it is
  `OLLAMA_PROVIDER`.
- *Downloads* — the model files each OCR engine declares (`EngineInfo`), the page models, the
  add-on packages a plug-in names, the name models.
- *Advice* — this computer, probed once per process and again on request; how each catalog model
  fits and runs on it; the models a new install starts with; what the context setting resolves to
  and the windows a run uses. Pure over the catalog, the hardware and the server's facts.
- *Speed* — the speed test asks the Text engines for a proofreader and a reader by spec, so it
  sends the requests a run sends, on a drawn page and paragraph; it stores the measurement in the
  *SpeedStore*. The estimates combine the measurements, the run samples and `cost(spec)`.
- *Setup plan* — the teacher's answers and this computer's facts → the settings to write, the rows
  the summary shows, the downloads the install round runs. Pure; the Setup Assistant saves the
  settings through Settings & keys and runs the downloads through *downloads*.

**Not here.** Where a step runs and whether it may is Privacy's one classification. The
preparation preview of a page is the Text engines'. The settings file's path and the
first start's settings are Settings & keys.

## Data

```{uml} assets/architecture_data.puml
:align: center
:alt: Who writes and who reads each store
:width: 100%
```

Two kinds of fact are kept apart. What the models produced is a cache: it can be made again, and
the retention and *Delete stored results* remove it. What the teacher did — their work, their
marks, the settings, the keys — is never in the cache and goes only when the teacher names it.
Each store in detail: {doc}`development` → "Storage, hashing & caching".

| Data | Identity | Written by | Read by | Valid while |
|---|---|---|---|---|
| Document state | output folder and path, checked against the content hash | Run, the one writer | Run, Documents, Housekeeping | per step, while its key is unchanged |
| Comparison answers | text and proofreading key, a repeat number | Comparison | Comparison, Housekeeping | the key |
| Teacher's work | the document's content hash | Documents, the one writer | Run, Documents | the content |
| Comparison marks | the text's hash | Comparison | Comparison | the text |
| Speed | model and step | AI resources (tests), Run (samples) | AI resources | real runs win over the test |
| Settings | — | Settings & keys | every component, as the `Config` it is handed | — |
| API keys | provider | Settings & keys | Settings & keys, for the providers | — |
| Model files, add-ons | engine, model, package | AI resources | Text engines, Privacy | their version |
| Output files | output folder and name | Run, Documents (export) | the teacher | until a run writes them again |

- **A key says what a result was made from**: a pure function of the settings, the run's windows
  and the computer's facts (`cache_keys.py`). It changes only with an intended version bump;
  golden digests hold it.
- **What was sent stays with the result** (`SentRecord`). The privacy settings are no part of a
  key, so hiding names does not send a text again.
- **The teacher's fix wins.** A run reads the teacher's transcription where they fixed it, and
  their corrections apply while the stored answer is the one they corrected; the machine's texts
  stay in the cache untouched.
- **A finished step is stored at once**, so a stop or a crash keeps it. Every store writes a whole
  file and swaps it in.
- **Versions.** A state file of another schema is read as missing and made again; a work file
  from a newer app is left alone.

## Threads

```{uml} assets/architecture_threads.puml
:align: center
:alt: The threads, who starts them and how they talk back
:width: 100%
```

| Thread | Started by | Runs | Talks back | Stops |
|---|---|---|---|---|
| GUI thread | Qt | widgets and view models; API calls that answer from memory | — | — |
| Query pools, local and network | a widget's task | one API call; the network pool for model lists, the release check and the server search | the result, queued; dropped when superseded or the widget is gone | not at all; closing waits a bounded moment |
| Long job | a window | a pull, a download, an install, a comparison, a run | progress, run events and the end, queued | between chunks; a run stops now or after this file |
| CLI main thread | the command | one call after another | prints the run events | — |
| Scan places | the reading step | the built-in reader beside the Ollama reader | joined by the step | the run's stop |
| Stream pump | the Ollama client, per streaming request | reads the answer | a queue | abandoned; the connection is closed |
| Discovery pool | the server search | one probe per address | joined | its timeout |
| Short helpers | the start (this computer's names); keep awake (a helper's first line) | one lookup or read | — | daemon |
| Diagnostics watcher | the GUI's start | watches the GUI thread's heartbeat | `logs/diagnostics.log` | daemon |

- **The presentation owns the threads that call the APIs**, in the kinds above
  (`tests/architecture/test_thread_kinds.py`; {doc}`gui` → "Background tasks in the GUI"). A call blocks;
  progress and run events come on the calling thread, and the GUI moves them to its own with a
  queued signal.
- **An API is safe from any thread.** Each component guards its memory with its own lock.
- **The application starts one thread**, scan places, where one use case does two things at once.
  An adapter keeps a thread only to wait on its outside thing.
- **One run at a time.** `busy()` counts runs and comparisons; Housekeeping deletes nothing under
  one.
- **A stop is passed in**, never looked up: the run's two, a long job's one. The Ollama client and
  the built-in reader honour it ({doc}`development` → "Stopping a run and run outcomes").

## Decisions

- **The canonical Markdown parser is domain.** The domain reads the notation it writes
  (`markdown-it-py`), so a `Text` can be built in every layer, and `parse(render(doc)) == doc` is
  tested where both live. A model's answer — any notation, HTML included — goes through the
  *NotationReader* port.
- **Four layers and a composition root**, as above. "Core" and "pkg" are no layers; the composition
  root is outside the application.
- **A port earns a `Protocol`** when policy is tested against a fake of it or more than one
  adapter stands behind it; a single call with no policy around it is a callable passed in.
- **The run's narrative is events.** One stream of run events carries the run's lines, the
  engines' remarks and what the server is doing; the CLI prints them and the GUI shows and logs
  them, both through `texts/report.py`.
- **The one-request baseline is an exchange of the evaluation tools.** It runs on the same step
  runner, chunking and connections as text-first; its request stays byte-identical, held by the
  tools' request tests and the protocol fingerprint.
- **Words** as in "Words".
- **OCR engines are declared, not discovered.** One `EngineInfo` per engine in the domain, one
  factory; the branches on an engine's id become lookups.
- **Application components with several modules are packages**: Run, Text engines, Documents, AI
  resources. The package's `__init__` names its API, the rest is private, a test holds the other
  components to the API, and each is one Bazel library.
- **Each window gets its APIs.** A window's context holds only the APIs it uses, typed.
- **The window layout keeps only the window layout.** Whether the app asks before it sends is a
  file of its own in the config root (*SendingAnswers*), listed on the Privacy page; not in
  `ocr.toml`, so a setup passed on carries no consent. The plain-text key fallback is a file in
  the config root that only the user can read, owned by the *SecretStore* adapter. Geometry,
  splitters, the last page and the text size stay in `QSettings`.
- **AI resources is one component with six API parts**: servers, providers, downloads, advice,
  speed, setup. The parts share their memory; a window takes the parts it uses.
- **The Ollama port is three**: *OllamaServer* (ask, pull, unload), *OllamaProgram* (found, start)
  and *ServerDiscovery*. Whether an address is this computer is *Locality*.
- **A provider is one declaration, and an online one also a module**, as an engine is: the
  declaration in `domain/providers.py:PROVIDERS` (the domain needs the facts), the module with
  `create` and its model list, both given the key the app holds. No glob, no build-spec entry.
  *ProviderPlugins* asks an online provider for its models. A self-hosted provider gets its models
  from the server, chosen by `self_hosted`, not by name, and has no module, no add-on package and
  no connection check — the readiness line asks the status and the snapshot.
- **The speed test goes through the Text engines**, so it measures the requests a run sends.

## The code today

Where the code differs, a test holds the difference and it only shrinks:

| Test | Holds |
|---|---|
| `tests/architecture/test_layer_imports.py` | `BAZEL_DEPS`: the libraries `teachers_teammate/BUILD` makes and what each depends on, so an import stays inside what the build hands a module; `ALLOWED`: the "May import" table of "Layers"; `TOOL_CROSSINGS` the same for the evaluation tools' row; `BUILD_TOOL_ADAPTERS` the shipped-file adapters of the build tools' row, each with its reason. `CROSSINGS`: the modules that still cross it. `UNAPPROVED_LIBRARIES`, `REACHES_OUT`: the inner modules that still import an outside library, or touch files, the environment or processes. `ALIASES`: the `NAME = imported` that a module still passes on |
| `tests/architecture/test_lazy_import_budget.py` | the lazy imports in the application |
| `tests/architecture/test_names_have_one_home.py` | the windows and the command line that still ask a provider's kind (`is_self_hosted`) themselves |
| `tests/architecture/test_component_apis.py` | `PRIVATE_USERS`, `RUN_PRIVATE_USERS`, `AI_RESOURCES_PRIVATE_USERS`: the tests that import a private module of the engines, of the run, or of the AI resources; `TRANSITIONAL`, `ROOT_ONLY`, `AI_RESOURCES_ROOT_ONLY`: the names the engines, the run or the AI resources export only for the composition root; `API`, `RUN_API`, `AI_RESOURCES_API`: the names they export to the app and the tools, held to their `__all__`; each name of `RUN_API` and `AI_RESOURCES_API` has a caller in the app or the tools |

| Component or part | Lives today in |
|---|---|
| Run | `application/run/` (the API in `__init__`); what it says is the events of `domain/run_events.py`, worded by `texts/report.py` |
| Text engines | `application/engines/` (the API in `__init__`; the names it exports only for the run and the tools are listed in `tests/architecture/test_component_apis.py`); `infrastructure/preprocessing/recipes.py` (the *PagePreparer*), `infrastructure/ocr_formats/` (the *NotationReader*) |
| Documents | `application/documents.py`, `commands.py`, `check_document.py`, `check_items.py`, `merged_view.py`, `queue.py`, `export.py`, `sent_text.py`; the view it hands a reader is the domain value `domain/document_view.py` |
| Comparison | `application/model_comparison.py`, `compare_candidates.py` (with `ModelAdvice`, `PageTimes` and `ProviderCatalogue`, its narrow views of the AI resources) |
| AI resources | `application/ai_resources/` (the API in `__init__`, in six parts: `_servers`, `_providers`, `_downloads`, `_advice`, `_speed`, `_setup`, with the speed test in `_speed_test`) |
| Privacy | `application/data_flow.py`, `anonymization.py`, `sending_answers.py` |
| Settings & keys | `infrastructure/settings_store.py` (the file itself), `application/settings.py` (which file this start reads, loading and saving it, for the window and the command line), `config.py` (values), `settings_schema.py` (keys), `application/api_keys.py`, `gui/_settings_file.py` |
| Housekeeping | `application/stored_results.py`, `releases.py`; the logging helpers of `composition.py` |
| Ports | `application/ports.py` (a library of its own, so an adapter can name a port); `Corrector` and `Evaluator` among them |
| `ModelPort` adapters | `infrastructure/proofreading/ollama_port.py`, `langchain_port.py`; `infrastructure/model_connections.py` opens them |
| Composition root | `composition.py`, `gui/composition.py`, `gui/__main__.py`, `cli_composition.py`, `tool_composition.py` and `tool_files.py` (the evaluation tools'), `__main__.py`, `frozen_entry.py`, `frozen_modes.py` |
| One-request baseline | `tools/evaluation/run/one_request/exchange.py`, an exchange the tools register |
| Ollama ports | `OllamaServer`, `OllamaProgram` and `ServerDiscovery` in `application/ports.py`, each keeping nothing, over `infrastructure/ollama_server_client.py`, `ollama_install.py` and `ollama_discovery.py`; the memory and the policy are `OllamaServerService`'s (`application/ai_resources/_servers.py`), which names no infrastructure module |
| Provider contract | Declared in `domain/providers.py:PROVIDERS`, asked by `ProviderService` (`application/ai_resources/_providers.py`), which caches the model lists; the module is a `ProviderPlugin` in `infrastructure/llm_factory.py` (`PROVIDER`, `create`, `models`), which `LlmFactoryProviders` answers for *ProviderPlugins*; a listed model carries its `ModelLabel`, and the presentation words it |
| Speed test | `application/ai_resources/_speed_test.py`, a run's spec per step asked of the Text engines with the rates read off `RequestFigures`, whose `fault` says why a request got no answer; the page drawn by `infrastructure/test_page.py`; the server's facts and the warm-up asked through *OllamaServer* |
| Send acknowledgements | `sending_answers.json` in the config root, through `infrastructure/sending_answers_file.py` and `application/sending_answers.py`; `gui/_privacy_settings.py` words them |
| Key fallback | `keys.json` in the config root, through `infrastructure/credential_store.py` |

### What a run is made of

```{uml} assets/runtime_components.puml
:align: center
:alt: The parts of a run and the stores
:width: 100%
```

`composition.py` builds `AppServices` once per entry point (the tools build theirs in
`tool_composition.py`); every other class is given the service it uses. The run is
`application/run/`: `RunBatch` iterates over the files, `FileProcessor` runs all stages for one
file.
Two stores keep two kinds of fact apart: the cache (`StateRepository`) holds what the models
produced and no edit writes to it; `TeacherWorkStore` holds what the teacher changed and decided,
and `DocumentCommands` is its one writer (see {doc}`development` → "Storage, hashing & caching").

### One run, one file

```{uml} assets/sequence_run_documents.puml
:align: center
:alt: Run selected documents
:width: 100%
```

```{uml} assets/activity_file_processor.puml
:align: center
:alt: The stages of one file and how it ends
:width: 70%
```

### Stages and where they run

```{uml} assets/pipeline_stages.puml
:align: center
:alt: The pipeline stages and the choices at each
:width: 100%
```

```{uml} assets/data_flow.puml
:align: center
:alt: What runs where and what leaves the computer
:width: 100%
```

## Where text lives

Every sentence a teacher reads is *defined* in `teachers_teammate/texts/` and *used* by
reference everywhere else. The package is Qt-free, so `gui/`, `cli.py` and, today,
`infrastructure/` import it; `application/` and `domain/` do not. One module per surface:

| Module | Owns |
|---|---|
| `texts/_types.py` | The shapes: `Notice`, `Question`, `Choice`, `FilePrompt`, `Answer`. Text and nothing else. |
| `texts/dialogs.py` | Every message box, question and file picker. |
| `texts/settings.py` | Settings page titles, the `WHERE_*` "where do I change this" sentences, tab names. |
| `texts/privacy.py` | The "what is sent for this file" wording, and what each privacy level and each place means (the levels, the places, the advice, the tooltips of the data-flow summary). |
| `texts/check.py` | What the Check tab's widgets say around its text: the two editable views' tooltips, the ⋯ button, the source dialog's button, the scan switch, the strips, the side panel's tabs and its filter row. |
| `texts/cli.py` | The command line's own words: the arguments' help and what it prints while it works (the download counter, the data-flow block). |
| `texts/report.py` | What a run writes to its log: the banner, the progress lines under each file and the closing block. |
| `texts/fixes.py` | The readiness line's fixes: the line for what is missing and the label of the button that fixes it. |
| `texts/main_window.py` | The main window itself: the input and results rows, the step switches, the panel's buttons, the results table and its menu, the export entries, the System Monitor. |
| `texts/credentials.py` | The Settings list of access keys (API keys): its buttons, placeholder and the notes under the group and each key. |
| `texts/menus.py` | The main window's menu bar: the four menus, their entries and what each entry offers. |
| `texts/app.py` | The app's name, the update banner, and the Help, About and licence windows. |
| `texts/setup.py` | Every sentence of the Setup Assistant's pages. |
| `texts/issues.py` | One sentence per unmet requirement of a step or a run, worded from a `RequirementIssue`. |
| `texts/run.py` | What a run says: the battery warning, a file it cannot use, a stage that failed, the output files it could not write, where they go. |
| `texts/servers.py` | An Ollama server: its card, the models it offers and what it answered. |
| `texts/review.py` | The review and the unclear expressions, the warnings of the proofreading and review requests, the prompt dialogs, the image-preparation caption, the settings wording that is not a page name, what is sent for a file, how a stored result was sent, the speed test, and the Check tab's panels and marks. |
| `texts/models.py` | This computer, the suitability of a model, the download warnings, the model list, the labels of the recognition and model fields and the status line under a model field. |
| `texts/addons.py` | The reading engines, the downloads of the built-in reader and the page models, and what the Add-ons page says during an install. |
| `texts/messages.py` | The English wording of every `MessageKey`: one renderer per key, installed when `texts` is imported. |

`texts/__init__.py` is the map — a docstring naming which module owns what, no logic.

Wording that is built from application data (a stored result's `SentRecord`, an install
failure, a model rating) lives here too: the function takes that data as an argument and
returns the sentence — `sent_lines(status, stage, location)`, never a lookup of the service.
So `texts` imports `domain` and `pkg`, nothing else.

Rules:

- **Dependencies point inward.** `texts` may import `domain` ids and enums; `domain` and
  `application` never import `texts`. `infrastructure` does today, for the warnings and reasons it
  puts into a result and the lines it prints; in the layers above those are `Message` keys and run
  events, and only the presentation imports `texts`.
- **A failure carries a `Message`, not a sentence.** `teachers_teammate/messages.py` holds the
  `MessageKey` (the name of a sentence, never changed once released), the `Message` (a key and
  plain data: text, numbers, other messages), `message_of(exc)` and one factory per key, named
  and parameterised like the `texts` function that words it. `infrastructure` raises
  `OCRError(download_damaged(name))` and passes a caught error on as `message_of(exc)`.
  `str(message)` gives the sentence once `texts` is imported, and `"key: args"` before.
  `tests/domain/test_messages.py` holds the factories, the renderers and the golden key list
  together and fails on a caught error handed to a factory as text.
- **Dynamic parts are functions**, never `%`-formatting at the call site:
  `dlg.no_files_found(folder)`, not `"No files found in %s" % folder`.
- **One helper shows them.** `gui/_dialogs.py` is the only module that touches
  `QMessageBox` or `QFileDialog`:

  ```python
  from ..texts import dialogs as dlg
  from . import _dialogs

  _dialogs.notify(self, dlg.no_files_found(str(folder)))
  if _dialogs.ask(self, dlg.replace_existing_files(count, shown)):
      ...
  folder = _dialogs.pick_folder(self, dlg.select_output_folder(start))
  ```

  `notify(parent, notice)`, `choose(parent, question) -> Answer`,
  `ask(parent, question) -> bool`, `pick_folder` / `pick_file` / `pick_files` /
  `save_file(parent, prompt)`. A prompt carries where the dialog opens in `start` (for
  `save_file`, the path it proposes); build it with that argument — `dlg.save_export_to_folder(label, start)` —
  or the picker opens wherever Qt last was. A test patches this module once instead of every window.

- **A failure goes through `gui/_errors.py`**, the only module that shows one:
  `show_failure(parent, notice, error)` writes the error down and shows the notice, and
  `show_unexpected(parent, error)` is a bug's generic notice with "Open Log Folder". A failed file
  gets no dialog at all: the row says why, and the end-of-run line counts it.

**The ratchet test.** `tests/architecture/test_user_text_centralised.py` parses `gui/`, `cli.py`,
`application/`, `infrastructure/` and `domain/` with `ast` and fails on:

- a string literal or f-string handed to a sink that shows text: widget calls, dialogs, the
  readiness line's fixes, a log line, a CLI line, a prose keyword, a raised exception (the tables
  `_QUALIFIED`, `_SIMPLE`, `_MARKED`, `_KEYWORDS`, `_FIELD_KEYWORDS` in
  `tools/user_text/inventory.py`);
- a module constant whose name says a teacher reads it (`_CONSTANT_SUFFIXES`, `_SHORT_SUFFIXES`
  for one-word values; list, tuple and dict constants item by item);
- a sentence handed to a `texts` function (`dlg.copy_failed("Could not copy")`; a word without a
  space is an id and passes);
- a `texts` template filled with `.format` at a call site.

A sentence only *returned* or kept in a local variable is not a sink and goes unseen: build it in
`texts/`. Not sinks, listed in the same module: invariant raises (any in `domain/`,
`INVARIANT_MESSAGES`), the step reasons of `infrastructure/preprocessing/` (debug log),
`NON_TEXT_CONSTANTS`, and the Word file's label tables. A test fails on a listed entry whose literal
is gone. The allowlist `tools/user_text/allowlist.py` is empty and stays empty: move the sentence to
`texts/` instead. `bazel run //tools/user_text:inventory -- --out user_text.csv` writes a CSV of
what the scan finds.

**Out of scope, and must stay where it is:** the LLM prompts in
`domain/correction_prompts.py` (versioned and hashed into the protocol fingerprint and the
cache key — moving text changes cache keys), the developer log (`logging`, `logs/`), developer
exceptions that never reach a teacher, `tools/`, tests and docs. The Word output's en/de
label tables follow the *document* language, not the UI language, and stay in
`docx_builder.py` / `docx_comments.py`.
