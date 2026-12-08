"""GUI tests for the shared OcrConfigSelector widget."""

from __future__ import annotations

import html

import pytest

from teachers_teammate.domain.providers import ProviderInfo
from teachers_teammate.domain.setting_values import PreprocessMethod
from teachers_teammate.config import OcrConfig
from teachers_teammate.domain.data_location import DataLocation, StageLocation
from teachers_teammate.domain.install_item import InstallItem, InstallKind
from teachers_teammate.domain.hardware_profile import HardwareProfileSetting
from teachers_teammate.domain.model_catalog import DEFAULT_OCR_MODEL
from teachers_teammate.gui import _theme
from teachers_teammate.gui._model_item_delegate import ITEM_LABEL_ROLE
from teachers_teammate.gui._ocr_config_selector import OcrConfigSelector
from teachers_teammate.texts import addons as addons_text

from ._gui_harness import drain
from ._service_stubs import RecommendationServiceStub, ocr_services_of


class _DummyAppService(RecommendationServiceStub):
    def list_providers(self) -> list[str]:
        return ["ollama", "openai"]

    def list_ocr_engines(self) -> list[str]:
        return ["ollama", "ppocr"]

    def get_provider_info(self, provider: str) -> ProviderInfo:
        return ProviderInfo(
            name=provider,
            display_name=provider,
            default_model=f"{provider}-model",
            models=(f"{provider}-model",),
        )

    def list_provider_models(self, provider: str, *, base_url: str = "") -> list[str]:
        _ = base_url
        return [f"{provider}-model"]

    def list_ocr_models(self, base_url: str = "") -> list[str]:
        return [
            m for m in self.list_provider_models("ollama", base_url=base_url) if "cloud" not in m
        ]

    def get_cached_models(self, provider: str, *, base_url: str = "") -> list[str] | None:
        return [f"{provider}-cached"]

    def invalidate_model_cache(self, provider: str, base_url: str = "") -> None:
        _ = (provider, base_url)

    def is_addon_available(self, addon: str) -> bool:
        _ = addon
        return True


@pytest.fixture
def selector(qtbot) -> OcrConfigSelector:
    widget = OcrConfigSelector(services=ocr_services_of(_DummyAppService()))
    qtbot.addWidget(widget)
    drain(qtbot)  # the selector resolved the hardware profile when it was built
    return widget


@pytest.mark.gui
def test_get_ocr_config_for_native_engine(selector) -> None:
    """
    Given  the selector set to a native engine (the built-in reader)
    When   get_ocr_config() is called
    Then   it returns an OcrConfig with that engine
    """
    selector._picker.set_engine("ppocr")
    ocr = selector.get_ocr_config()
    assert ocr.engine == "ppocr"


@pytest.mark.gui
def test_online_providers_are_not_offered_as_recognition_methods(selector) -> None:
    """
    Given  an app service that also lists online LLM providers (openai)
    When   the recognition-method choices are read
    Then   only engines that run on the user's computer are offered, shown by their labels
           while the engine ids stay the data behind them
    """
    combo = selector._picker._ocr_engine
    labels = [combo.itemText(i) for i in range(combo.count())]
    ids = [combo.itemData(i) for i in range(combo.count())]

    assert ids == ["ollama", "ppocr"]
    assert labels == ["Ollama (AI model)", "Built-in reader (PP-OCR)"]
    assert selector._picker.engine() == "ollama"


@pytest.mark.gui
def test_load_ocr_config_round_trips(selector) -> None:
    """
    Given  an OcrConfig loaded into the selector
    When   get_ocr_config() is read back
    Then   the engine, preprocess method, and temperature are preserved
    """
    selector.load_ocr_config(
        OcrConfig(
            engine="ppocr", model="", preprocess_method=PreprocessMethod.NONE, temperature=0.3
        )
    )
    ocr = selector.get_ocr_config()
    assert ocr.engine == "ppocr"
    assert ocr.preprocess_method == "none"
    assert ocr.temperature == 0.3


@pytest.mark.gui
@pytest.mark.use_case("Preview_Preprocessing")
def test_load_ocr_config_round_trips_preprocessing_fields(selector) -> None:
    """
    Given  an OcrConfig with "Original page" and a non-default PDF DPI loaded into the selector
    When   get_ocr_config() is read back
    Then   the preparation and the PDF DPI spin box round-trip
    """
    selector.load_ocr_config(
        OcrConfig(engine="ppocr", preprocess_method=PreprocessMethod.NONE, pdf_render_dpi=150)
    )
    ocr = selector.get_ocr_config()
    assert ocr.pdf_render_dpi == 150
    assert ocr.preprocess_method == "none"


@pytest.mark.gui
@pytest.mark.use_case("Preview_Preprocessing")
def test_preview_button_emits_full_ocr_config(selector, qtbot) -> None:
    """
    Given  the selector with "Original page" and another PDF DPI chosen
    When   the Preview… button is clicked
    Then   preprocess_preview_requested carries the complete OcrConfig

    Regression guard: previously the signal emitted only the preprocess-method string, so
    the preview dialog silently ignored every other choice.
    """
    from PySide6.QtWidgets import QPushButton  # noqa: PLC0415

    selector._scan.set_preprocess_method("none")
    selector._scan._pdf_dpi.setValue(144)

    preview_btn = next(
        w for w in selector.findChildren(QPushButton) if w.text().startswith("Preview")
    )
    with qtbot.waitSignal(selector.preprocess_preview_requested, timeout=1000) as blocker:
        preview_btn.click()

    (emitted,) = blocker.args
    assert isinstance(emitted, OcrConfig)
    assert emitted.preprocess_method == "none"
    assert emitted.pdf_render_dpi == 144
    assert emitted == selector.get_ocr_config()


@pytest.mark.gui
def test_native_non_ollama_engine_hides_model_row(selector, qtbot) -> None:
    """
    Given  the selector
    When   a non-ollama native engine is selected
    Then   the model row is hidden (the built-in reader takes no model name)
    """
    selector._picker.set_engine("ppocr")
    assert selector._picker._ocr_model_row.isHidden() is True
    selector._picker.set_engine("ollama")
    drain(qtbot)  # the model list of the engine it went back to has been asked for
    assert selector._picker._ocr_model_row.isHidden() is False


@pytest.mark.gui
def test_choosing_a_recognition_method_does_not_change_the_image_preparation(
    selector, qtbot
) -> None:
    """
    Given  the selector with "Original page" chosen
    When   the recognition method changes to the built-in reader and back
    Then   the preparation stays "Original page": it no longer follows the method
    """
    selector._scan.set_preprocess_method("none")

    selector._picker.set_engine("ppocr")
    selector._picker.set_engine("ollama")
    drain(qtbot)  # the model list of the engine it went back to has been asked for

    assert selector._scan.preprocess_method() == "none"


@pytest.mark.gui
def test_load_ocr_config_shows_the_label_of_the_method(selector) -> None:
    """
    Given  an OcrConfig with preprocess_method="none"
    When   load_ocr_config() populates the selector
    Then   the combo shows "Original page" while the stored id stays "none"
    """
    selector.load_ocr_config(OcrConfig(engine="ppocr", preprocess_method=PreprocessMethod.NONE))
    assert selector._scan._preprocess.currentText() == "Original page"
    assert selector._scan.preprocess_method() == "none"


# ── Ollama model guidance (sorting, hints, use-best button) ────────────────


class _OllamaCatalogAppService(_DummyAppService):
    """Dummy service whose Ollama server has catalog models installed."""

    def __init__(self, models: list[str]) -> None:
        super().__init__()
        self._models = models

    def list_provider_models(self, provider: str, *, base_url: str = "") -> list[str]:
        _ = base_url
        return list(self._models) if provider == "ollama" else [f"{provider}-model"]


_INSTALLED = [DEFAULT_OCR_MODEL, "qwen3-vl:8b", "glm-ocr:q8_0", "qwen3.5:9b", "mistral:latest"]


def _ollama_selector(
    qtbot, models: list[str] | None = None, open_downloads=None
) -> OcrConfigSelector:
    widget = OcrConfigSelector(
        services=ocr_services_of(
            _OllamaCatalogAppService(models if models is not None else _INSTALLED)
        ),
        hardware_profile=HardwareProfileSetting.CARD_8GB,
        open_downloads=open_downloads,
    )
    qtbot.addWidget(widget)
    with qtbot.waitSignal(widget._picker._hw_selector.resolved_changed, timeout=5000):
        pass
    widget.refresh()  # starts the (always threaded) Ollama model fetch
    installed = models if models is not None else _INSTALLED
    qtbot.waitUntil(lambda: widget._picker._guidance._models == list(installed), timeout=5000)
    qtbot.waitUntil(lambda: widget._picker._busy.isHidden(), timeout=5000)
    return widget


@pytest.mark.use_case("Model_Recommendation_By_Hardware")
def test_ollama_models_sorted_best_first_with_raw_tags(qtbot) -> None:
    """
    Given  the selector with a mixed set of installed Ollama models
    When   the model list is populated
    Then   the BEST reading model comes first and the combo text stays the raw tag (AC8)
    """
    selector = _ollama_selector(qtbot)
    combo = selector._picker._ocr_model
    assert combo.itemText(0) == DEFAULT_OCR_MODEL
    # No decoration in the item text: raw tags only; GOOD models follow, sorted by name,
    # and a separator line sets off the models that are not suitable for reading.
    assert [combo.itemText(i) for i in range(combo.count())] == [
        DEFAULT_OCR_MODEL,
        "glm-ocr:q8_0",
        "qwen3-vl:8b",
        "qwen3.5:9b",  # writing model that also reads scans → GOOD
        "",  # separator between "suggested" and "not suitable"
        "mistral:latest",  # general model → WRONG_KIND, sorted last
    ]
    combo.setCurrentText("qwen3-vl:8b")
    assert selector.get_ocr_config().model == "qwen3-vl:8b"


@pytest.mark.use_case("Model_Recommendation_By_Hardware")
def test_every_model_shows_its_rating_next_to_the_name(qtbot) -> None:
    """
    Given  the selector with a mixed set of installed Ollama models
    When   the model list is populated
    Then   each row carries a short rating label while its text stays the raw tag
    """
    selector = _ollama_selector(qtbot)
    combo = selector._picker._ocr_model
    labels = {combo.itemText(i): combo.itemData(i, ITEM_LABEL_ROLE) for i in range(combo.count())}
    assert labels[DEFAULT_OCR_MODEL].startswith("★ Best")
    assert labels["qwen3-vl:8b"].startswith("Good")
    assert labels["mistral:latest"].startswith("Can't read scans")
    assert labels[""] in (None, "")  # the separator row stays unlabelled


@pytest.mark.use_case("Model_Recommendation_By_Hardware")
def test_picking_a_model_from_the_last_group_saves_its_raw_tag(qtbot) -> None:
    """
    Given  a grouped list whose last group holds the models that cannot read scans
    When   one of them is picked by index
    Then   the saved setting is the raw tag, without the rating label
    """
    selector = _ollama_selector(qtbot)
    combo = selector._picker._ocr_model
    combo.setCurrentIndex(combo.findText("mistral:latest"))
    assert selector.get_ocr_config().model == "mistral:latest"


@pytest.mark.use_case("Model_Category_Guidance")
def test_selecting_general_model_shows_wrong_kind_hint(qtbot) -> None:
    """
    Given  the selector with a general model installed
    When   the general model is selected for the reading task
    Then   the hint warns that the model cannot read scans (AC6)
    """
    selector = _ollama_selector(qtbot)
    selector._picker._ocr_model.setCurrentText("mistral:latest")
    hint = selector._picker._guidance._hint_lbl.text()
    assert "cannot read scans" in hint
    assert DEFAULT_OCR_MODEL in hint  # suggests a reading model example


@pytest.mark.use_case("Model_Recommendation_By_Hardware")
def test_use_best_choice_selects_installed_best_model(qtbot) -> None:
    """
    Given  the BEST reading model is installed
    When   the "Use best choice" button is clicked
    Then   the combo selects that model
    """
    selector = _ollama_selector(qtbot)
    selector._picker._ocr_model.setCurrentText("glm-ocr:q8_0")
    selector._picker._guidance._best_btn.click()
    assert selector._picker._ocr_model.currentText() == DEFAULT_OCR_MODEL


@pytest.mark.use_case("Recommended_Models_On_First_Start")
def test_download_best_choice_calls_open_downloads(qtbot) -> None:
    """
    Given  the BEST reading model is not installed and a callback is injected
    When   the "Download best choice…" button is clicked
    Then   the callback receives the BEST model, as an install item
    """
    received: list[list[InstallItem]] = []

    def open_downloads(items: list[InstallItem], parent) -> None:
        _ = parent
        received.append(items)

    selector = _ollama_selector(
        qtbot, models=["glm-ocr:q8_0", "qwen3.5:9b"], open_downloads=open_downloads
    )
    selector._picker._guidance._best_btn.click()
    assert received == [[InstallItem(InstallKind.OLLAMA, DEFAULT_OCR_MODEL)]]


@pytest.mark.use_case("Model_Category_Guidance")
def test_non_ollama_engines_have_no_hint_and_button(qtbot) -> None:
    """
    Given  the selector set to the built-in reader
    When   the engine is switched
    Then   no hint line and no "Use best choice" button are shown, and they stay hidden for
           Ollama until its freshly fetched list is in (a stale hint is never shown)
    """
    selector = _ollama_selector(qtbot)
    selector._picker.set_engine("ppocr")
    assert selector._picker._guidance.isHidden() is True
    selector._picker.set_engine("ollama")
    assert selector._picker._guidance.isHidden() is True  # still asking, so no stale hint
    qtbot.waitUntil(lambda: selector._picker._guidance.isHidden() is False, timeout=5000)


@pytest.mark.use_case("Model_Category_Guidance")
def test_ollama_cloud_models_are_not_offered_for_reading_pages(qtbot) -> None:
    """
    Given  an Ollama server that also lists a cloud model (processed on ollama.com)
    When   the reading-model list is populated
    Then   the cloud model is left out, so pages cannot be sent there by accident
    """
    models = ["qwen3-vl:8b", "qwen3-vl:235b-cloud"]
    selector = OcrConfigSelector(
        services=ocr_services_of(_OllamaCatalogAppService(models)),
        hardware_profile=HardwareProfileSetting.CARD_8GB,
    )
    qtbot.addWidget(selector)
    with qtbot.waitSignal(selector._picker._hw_selector.resolved_changed, timeout=5000):
        pass
    selector.refresh()
    qtbot.waitUntil(lambda: selector._picker._guidance._models == ["qwen3-vl:8b"], timeout=5000)

    combo = selector._picker._ocr_model
    assert [combo.itemText(i) for i in range(combo.count())] == ["qwen3-vl:8b"]


class _LocationAppService(_DummyAppService):
    """Service reporting a chosen place for text recognition."""

    def __init__(self, location: StageLocation) -> None:
        super().__init__()
        self._location = location

    def describe_ocr_location(self, engine: str, model: str, ollama_url: str) -> StageLocation:
        _ = engine, model, ollama_url
        return self._location

    def describe_ocr_refusal(self, engine: str, model: str, ollama_url: str) -> str:
        _ = engine, model, ollama_url
        if self._location.location is DataLocation.ONLINE:
            return "The model runs on Ollama's servers, not on your computer."
        return ""


@pytest.mark.gui
@pytest.mark.parametrize(
    ("location", "url", "expected"),
    [
        (
            StageLocation(DataLocation.THIS_COMPUTER, "Ollama"),
            "http://127.0.0.1:11434",
            "pages never leave it",
        ),
        (
            StageLocation(DataLocation.OTHER_COMPUTER, "Ollama", "school-server"),
            "https://school-server:11434",
            "pages are sent there",
        ),
        (
            StageLocation(DataLocation.OTHER_COMPUTER, "Ollama", "school-server"),
            "http://school-server:11434",
            "unencrypted (http://)",
        ),
    ],
)
def test_selector_says_where_pages_are_read(qtbot, location, url, expected) -> None:
    """
    Given  the selector and a service that reports where the engine runs
    When   the hint is rendered
    Then   it names the place and what that means for the pages, and says so when the
           connection to another computer is not encrypted
    """
    widget = OcrConfigSelector(
        services=ocr_services_of(_LocationAppService(location)), ollama_url=url
    )
    qtbot.addWidget(widget)

    text = widget._picker._where_hint.text()

    assert location.label in text
    assert expected in text


@pytest.mark.gui
def test_selector_refuses_a_hosted_ollama_server_even_for_a_plain_model(qtbot) -> None:
    """
    Given  a service that places the engine online because the server is Ollama's hosted API
    When   the selector shows a model without a cloud tag
    Then   the hint says it is not allowed, as it does for cloud models
    """
    widget = OcrConfigSelector(
        services=ocr_services_of(
            _LocationAppService(StageLocation(DataLocation.ONLINE, "Ollama cloud"))
        )
    )
    qtbot.addWidget(widget)

    widget._picker._ocr_model.setCurrentText("qwen3-vl:8b")

    assert "not allowed" in html.unescape(widget._picker._where_hint.text())


@pytest.mark.gui
def test_selector_warns_when_a_cloud_model_is_typed_in(qtbot) -> None:
    """
    Given  the selector with Ollama chosen
    When   an Ollama cloud model is typed into the model box
    Then   the hint says it is not allowed and its tooltip explains the model runs on
           Ollama's servers
    """
    widget = OcrConfigSelector(
        services=ocr_services_of(
            _LocationAppService(StageLocation(DataLocation.ONLINE, "Ollama cloud"))
        )
    )
    qtbot.addWidget(widget)

    widget._picker._ocr_model.setCurrentText("qwen3-vl:235b-cloud")

    assert "not allowed" in html.unescape(widget._picker._where_hint.text())
    assert "Ollama's servers" in widget._picker._where_hint.toolTip()


@pytest.mark.gui
def test_switching_the_engine_drops_a_running_model_fetch(qtbot, monkeypatch) -> None:
    """
    Given  a selector whose Ollama model fetch is still running
    When   the engine is switched to the built-in reader
    Then   the running fetch is cancelled, so its late answer cannot reach the widgets
    """
    widget = OcrConfigSelector(services=ocr_services_of(_DummyAppService()))
    qtbot.addWidget(widget)
    widget._picker.set_engine("ollama")
    cancelled: list[bool] = []
    monkeypatch.setattr(widget._picker._fetcher, "cancel", lambda: cancelled.append(True))

    widget._picker.set_engine("ppocr")

    assert cancelled == [True]


@pytest.mark.gui
def test_a_late_ollama_answer_does_not_touch_another_engines_widgets(qtbot) -> None:
    """
    Given  a selector switched from Ollama to the built-in reader
    When   an Ollama model list arrives afterwards
    Then   the Ollama hint line stays hidden and the model field is not refilled
    """
    widget = OcrConfigSelector(services=ocr_services_of(_DummyAppService()))
    qtbot.addWidget(widget)
    widget._picker.set_engine("ppocr")
    before = widget._picker._ocr_model.currentText()

    widget._picker._on_models_fetched(["llama3.2-vision:11b"])

    assert widget._picker._guidance.isHidden()
    assert widget._picker._ocr_model.currentText() == before
    assert widget._picker._ocr_model.findText("llama3.2-vision:11b") < 0


@pytest.mark.gui
def test_the_ollama_hint_comes_back_when_ollama_does_not_answer(qtbot) -> None:
    """
    Given  an Ollama selector that hid its hint line while it waited
    When   the answer is an empty list
    Then   the hint line is shown again and the status shows the error
    """
    widget = OcrConfigSelector(services=ocr_services_of(_DummyAppService()))
    qtbot.addWidget(widget)
    widget._picker.set_engine("ollama")
    widget._picker._busy.wait(
        widget._picker._status_lbl, widget._picker._guidance, "Asking Ollama…"
    )
    assert widget._picker._guidance.isHidden()

    widget._picker._on_models_fetched([])

    assert not widget._picker._guidance.isHidden()
    assert _theme.ERROR in widget._picker._status_lbl.text()


# ── the built-in reader ─────────────────────────────────────────────────────


class _ReaderService(_DummyAppService):
    """A service whose reader is (not) downloaded and that records downloads."""

    def __init__(self, *, present: bool) -> None:
        super().__init__()
        self.reader_present = present


@pytest.mark.gui
def test_the_reader_choice_shows_its_hint_and_hides_the_model_row(qtbot) -> None:
    """
    Given  a selector whose reader is downloaded
    When   the engine is set to the built-in reader
    Then   the hint line explains it, the model row is hidden, and there is no download button
    """
    widget = OcrConfigSelector(services=ocr_services_of(_ReaderService(present=True)))
    qtbot.addWidget(widget)
    widget.show()

    widget._picker.set_engine("ppocr")

    assert widget._picker.engine() == "ppocr"
    assert "without a server" in widget._picker._engine_hint.text()
    assert not widget._picker._ocr_model_row.isVisible()
    assert not widget._picker._install_btn.isVisible()
    assert not widget._picker._extra_warn.isVisible()


@pytest.mark.gui
def test_the_download_button_shows_only_while_the_reader_is_missing(qtbot) -> None:
    """
    Given  a selector whose reader is not downloaded
    When   the engine is set to the built-in reader, then back to Ollama
    Then   "Not downloaded yet." and the Download button show for the reader only
    """
    widget = OcrConfigSelector(services=ocr_services_of(_ReaderService(present=False)))
    qtbot.addWidget(widget)
    widget.show()

    widget._picker.set_engine("ppocr")
    assert widget._picker._extra_warn.isVisible()
    assert widget._picker._extra_warn.text() == addons_text.READER_NOT_DOWNLOADED
    assert widget._picker._install_btn.isVisible()
    assert widget._picker._install_btn.text() == "Download built-in reader (31 MB)"

    widget._picker.set_engine("ollama")
    assert not widget._picker._install_btn.isVisible()
    assert not widget._picker._extra_warn.isVisible()


@pytest.mark.gui
def test_a_finished_reader_download_is_reported_and_hides_the_button(qtbot, monkeypatch) -> None:
    """
    Given  a selector on the built-in reader whose models are missing
    When   the download dialog reports success
    Then   addon_installed("reader") is emitted and the button is gone
    """
    from teachers_teammate.gui import _addon_installer_dialog  # noqa: PLC0415

    service = _ReaderService(present=False)
    widget = OcrConfigSelector(services=ocr_services_of(service))
    qtbot.addWidget(widget)
    widget.show()
    widget._picker.set_engine("ppocr")
    seen: list[str] = []
    widget.addon_installed.connect(seen.append)

    def fake_exec(dialog) -> int:
        service.reader_present = True
        dialog.downloaded.emit()
        return 0

    monkeypatch.setattr(_addon_installer_dialog.ReaderDownloadDialog, "exec", fake_exec)

    widget._picker._install_btn.click()

    assert seen == ["reader"]
    assert not widget._picker._install_btn.isVisible()
