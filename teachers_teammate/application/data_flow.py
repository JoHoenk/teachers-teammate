"""Where each step of a run takes place — answers "does anything leave my computer?".

Combines the pure rules in :mod:`teachers_teammate.domain.data_location` with the facts
only the outside world can answer (*locate*: whose computer an Ollama address is; is a
provider hosted by a vendor, and where does that vendor process the data?).  The GUI and CLI
render the result; neither decides anything.  The service also answers the single questions a
page asks before anything is saved: where a step runs, why recognition is refused, and whether
a run would send text online.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

from ..config import Config
from ..domain.data_location import (
    STAGE_ANONYMIZATION,
    DataFlow,
    DataFlowStage,
    DataLocation,
    DataRegion,
    SentRecord,
    StageLocation,
    anonymization_badge,
    anonymization_languages,
    classify_ollama,
    llm_stage_location,
)
from ..domain.ocr_engines import engine_info
from ..domain.ollama_address import ServerLocator
from ..domain.providers import ProviderInfo, display_name_of, provider_info
from ..domain.stages import Stage
from ..settings_schema import DEFAULTS, normalize_saved_ollama_url
from .engines import reading_refusal

#: Answers what a provider is and needs (``None`` for a name that is no provider).
ProviderLookup = Callable[[str], ProviderInfo | None]


def _ollama_location(model: str, ollama_url: str, locate: ServerLocator) -> StageLocation:
    return classify_ollama(model, server=locate(ollama_url))


def ocr_refusal(engine: str, model: str, ollama_url: str, locate: ServerLocator) -> str:
    """Return why text recognition with these settings is refused, or ``""`` when allowed.

    The rule a run meets before it reads a page (:func:`~.engines.reading_refusal`).
    """
    return reading_refusal(engine, model, locate=locate, ollama_url=ollama_url, recognition=True)


def ocr_location(engine: str, model: str, ollama_url: str, locate: ServerLocator) -> StageLocation:
    """Classify text recognition with *engine*; only engines the user controls are supported."""
    info = engine_info(engine)
    if info is None:
        # Not a supported engine: a run is refused, so assume the worst for display.
        return StageLocation(DataLocation.ONLINE, engine)
    if info.reads_with_model:
        return _ollama_location(model, ollama_url, locate)
    return StageLocation(DataLocation.THIS_COMPUTER, info.name)


def data_region_of(info: ProviderInfo | None) -> DataRegion:
    """Return where a provider processes the data, defaulting to "not declared".

    The answer is the provider's ``PROVIDER.data_region``.  A value that is not one of the
    known regions counts as :attr:`DataRegion.UNKNOWN`: a school can only rely on what a
    vendor declares.
    """
    value: object = info.data_region if info is not None else DataRegion.UNKNOWN
    try:
        return DataRegion(str(value or ""))
    except ValueError:
        return DataRegion.UNKNOWN


def llm_location(
    provider: str,
    model: str,
    ollama_url: str,
    provider_info: ProviderLookup,
    locate: ServerLocator,
) -> StageLocation:
    """Classify a LangChain provider: self-hosted ones follow the server, others are online.

    "Self-hosted" is judged by the Ollama server settings (*ollama_url*, the model's cloud
    tag): the only self-hosted provider today is Ollama.  A second one would need its own
    server setting passed in here.

    A provider that does not declare ``self_hosted`` in its ``PROVIDER`` is treated as a
    vendor-hosted online service — the safe default for a new provider.
    """
    info = provider_info(provider)
    name = display_name_of(provider, info)
    region = data_region_of(info)
    country = info.vendor_country if info is not None else ""
    self_hosted = info is not None and info.self_hosted
    where = llm_stage_location(self_hosted=self_hosted, model=model, server=locate(ollama_url))
    if not self_hosted:
        # The Ollama server settings say nothing about a vendor's own service.
        return StageLocation(DataLocation.ONLINE, name, region=region, vendor_country=country)
    location = _ollama_location(model, ollama_url, locate)
    if where is DataLocation.ONLINE:
        # An Ollama cloud model keeps its own, more telling name.
        return replace(location, region=region, vendor_country=country)
    return replace(location, service=name)


def llm_online(
    provider: str,
    model: str,
    ollama_url: str,
    *,
    provider_info: ProviderLookup,
    locate: ServerLocator,
) -> bool:
    """Return whether a request to *model* on *provider* leaves this computer.

    The privacy badge's classification (:func:`llm_location`), asked by a run and a comparison so
    the number of tries of a cut-off answer agrees with what the badge shows.
    """
    where = llm_location(provider, model, ollama_url, provider_info, locate)
    return where.location is DataLocation.ONLINE


def sent_location(record: SentRecord, locate: ServerLocator) -> StageLocation:
    """Return where a stored result was made, from the inputs its record kept.

    The record holds the inputs of the classification, not the classification, so a changed
    rule changes the wording and not the stored data.  Its ``endpoint`` is the Ollama host,
    which is all :func:`llm_location` needs to tell this computer from another one.
    """
    return llm_location(record.provider, record.model, _endpoint_url(record), provider_info, locate)


def _endpoint_url(record: SentRecord) -> str:
    """Return the record's endpoint as a URL: a bare IPv6 host (``::1``) gets its brackets.

    Without them the host cannot be read back out of the URL, and a run on this computer
    would be shown as one on another computer.
    """
    endpoint = record.endpoint
    if ":" in endpoint and "://" not in endpoint and not endpoint.startswith("["):
        return f"[{endpoint}]"
    return endpoint


def llm_steps(correction_enabled: bool, evaluation_enabled: bool) -> tuple[Stage, ...]:
    """Return the text steps a run takes, in order (``Stage.CORRECTION``, ``Stage.EVALUATION``).

    The content review reads the proofread text, so it only runs after proofreading.  The one
    place that says which steps exist: the data-flow box and the Settings window both ask it.
    """
    if not correction_enabled:
        return ()
    return (Stage.CORRECTION, Stage.EVALUATION) if evaluation_enabled else (Stage.CORRECTION,)


def ticked_steps(
    steps: DataFlow,
    *,
    correction_enabled: bool,
    evaluation_enabled: bool,
    recognition_enabled: bool = True,
) -> DataFlow:
    """Return the part of *steps* (every step as if it were ticked) that a run takes.

    The same stages, in the same order, that :func:`describe_data_flow` lists for a config with
    these ticks — so a caller that already has the all-steps flow does not ask for the places
    and regions a second time.
    """
    text_steps = set(llm_steps(correction_enabled, evaluation_enabled))
    return DataFlow(
        tuple(
            stage
            for stage in steps.stages
            if (stage.stage != Stage.OCR or recognition_enabled)
            and (
                stage.stage not in (Stage.CORRECTION, Stage.EVALUATION) or stage.stage in text_steps
            )
        )
    )


#: The settings-key prefix of each text step.
_LLM_STEP_SETTINGS: dict[Stage, str] = {
    Stage.CORRECTION: "correction",
    Stage.EVALUATION: "evaluate",
}


def text_goes_online(
    settings: Mapping[str, object],
    describe: Callable[[str, str, str], StageLocation],
    effective_model: Callable[[str, str], str],
) -> bool:
    """Return whether a run with *settings* sends text to an online service.

    Only the steps that run count (:func:`llm_steps`), each with the model it really uses
    (*effective_model*: provider, model), classified by *describe* (provider, model,
    Ollama URL) -- the classification the data-flow box uses, but from settings, so a page can
    ask before anything is saved.
    """
    steps = llm_steps(
        bool(settings.get("correction_enabled", DEFAULTS["correction_enabled"])),
        bool(settings.get("evaluation_enabled", DEFAULTS["evaluation_enabled"])),
    )
    ollama_url = normalize_saved_ollama_url(settings.get("ollama_url"))
    for step in steps:
        prefix = _LLM_STEP_SETTINGS[step]
        provider = str(settings.get(f"{prefix}_provider") or DEFAULTS[f"{prefix}_provider"])
        model = effective_model(provider, str(settings.get(f"{prefix}_model") or ""))
        if describe(provider, model, ollama_url).location is DataLocation.ONLINE:
            return True
    return False


class DataFlowService:
    """Where each step of a run takes place, for the settings this process was built with.

    The rules are the functions of this module; this holds the facts only the process can
    answer (the providers' metadata and the spaCy models name removal would load), so the GUI
    and the CLI ask one object and decide nothing themselves.
    """

    def __init__(
        self,
        *,
        provider_info: ProviderLookup,
        locate: ServerLocator,
        effective_model: Callable[[str, str], str],
        anonymizer_models: Callable[[Config], Sequence[str]] = lambda _config: (),
    ) -> None:
        self._provider_info = provider_info
        self._locate = locate
        self._effective_model = effective_model
        self._anonymizer_models = anonymizer_models

    def describe_data_flow(self, config: Config) -> DataFlow:
        """Return where each enabled step of *config* runs (this computer, another, online)."""
        return describe_data_flow(
            config, self._provider_info, self._locate, self._anonymizer_models(config)
        )

    def describe_steps(self, config: Config) -> DataFlow:
        """Return where every step would run if it were ticked, whatever *config* ticks.

        The main window shows the model and place of each step even while it is unticked, so
        the teacher sees what ticking it would use.  Asking here keeps the GUI from deciding
        a place itself.
        """
        return self.describe_data_flow(
            replace(
                config,
                recognition_enabled=True,
                proofreading=replace(config.proofreading, enabled=True),
                review=replace(config.review, enabled=True),
            )
        )

    def sent_location(self, record: SentRecord) -> StageLocation:
        """Return where the stored result *record* describes was made."""
        return sent_location(record, self._locate)

    def describe_data_region(self, provider: str) -> DataRegion:
        """Return where *provider* processes the data."""
        return data_region_of(self._provider_info(provider))

    def describe_ocr_location(self, engine: str, model: str, ollama_url: str) -> StageLocation:
        """Return where text recognition with these settings runs."""
        return ocr_location(engine, model, ollama_url, self._locate)

    def describe_ocr_refusal(self, engine: str, model: str, ollama_url: str) -> str:
        """Return why text recognition with these settings is refused, or ``""`` when allowed."""
        return ocr_refusal(engine, model, ollama_url, self._locate)

    def describe_llm_location(self, provider: str, model: str, ollama_url: str) -> StageLocation:
        """Return where proofreading / content review with *provider* and *model* runs."""
        return llm_location(provider, model, ollama_url, self._provider_info, self._locate)

    def sends_text_online(self, settings: Mapping[str, object]) -> bool:
        """Return whether a run with *settings* sends text to an online service.

        Only the steps that run count (proofreading on, and the content review on top of it),
        each with the model it really uses -- the same classification as the data-flow box
        (:meth:`describe_data_flow`), but from settings, so a page can ask before anything is
        saved.
        """
        return text_goes_online(settings, self.describe_llm_location, self._effective_model)


def describe_data_flow(
    config: Config,
    provider_info: ProviderLookup,
    locate: ServerLocator,
    anonymizer_models: Sequence[str] = (),
) -> DataFlow:
    """Return where every enabled step of *config* runs.

    Text recognition is listed even for text-only inputs: the answer is for the settings,
    not for the files that happen to be selected.  Only a switched-off recognition
    (``recognition_enabled``) leaves it out: no page is read, so no page image goes anywhere.
    Personal-info removal is listed too —
    although it is not a pipeline step, it is the one place where names are taken out, so
    the box has to say whether it is on.  *anonymizer_models* are the spaCy models it will
    load, shown next to it.
    """
    hidden = config.anonymizer.enabled
    ocr = ocr_location(config.ocr.engine, config.ocr.model, config.ollama_url, locate)
    stages = [DataFlowStage(Stage.OCR, ocr, "page images")] if config.recognition_enabled else []
    stages += [
        DataFlowStage(
            STAGE_ANONYMIZATION,
            StageLocation(DataLocation.THIS_COMPUTER, "spaCy"),
            "text",
            personal_info_hidden=hidden,
            detail=anonymization_badge(anonymizer_models) if hidden else "Off",
            languages=anonymization_languages(anonymizer_models) if hidden else (),
        ),
    ]
    for step in llm_steps(config.proofreading.enabled, config.review.enabled):
        if step == Stage.CORRECTION:
            provider, model = config.proofreading.provider, config.proofreading.effective_model
        else:
            provider, model = config.review.provider, config.review.effective_model
        stages.append(
            DataFlowStage(
                step,
                llm_location(provider, model, config.ollama_url, provider_info, locate),
                "text",
                personal_info_hidden=hidden,
            )
        )
    return DataFlow(tuple(stages))
