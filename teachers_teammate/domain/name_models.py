"""Which spaCy model recognises people's names in which language, and how it arrives.

Which model belongs to which language is data, so both the anonymizer and the resolver of the
"extra detection model" setting can ask for it without loading spaCy.  What a model *is* lives
here too: a pinned file set the model store downloads and unpacks, not a pip package, so spaCy
loads it by folder and the app needs no pip for it.

Five of the six models ship with the app (:data:`BUNDLED_NAME_MODELS`); the French one is a
download the teacher clicks, because its licence (LGPL-LR, copyleft for linguistic data) is not
one we ship.  Every other language, including Spanish and Italian, is hidden with the
multilingual model (:data:`FALLBACK_SPACY_MODEL`).

The version of each model is pinned here, so the download builds its URL from this table instead
of asking spaCy's compatibility table at run time: the model a teacher gets is the one this file
names, whatever spaCy release happens to be installed.  A unit test holds each pin's major.minor
to the locked spaCy's.
"""

from __future__ import annotations

from .local_models import LocalModel, ModelFile

#: Language name (lower case) to the spaCy model that recognises people's names in it.
SPACY_MODELS: dict[str, str] = {
    "english": "en_core_web_sm",
    "german": "de_core_news_sm",
    "french": "fr_core_news_sm",
    "portuguese": "pt_core_news_sm",
    "dutch": "nl_core_news_sm",
}

#: Model used for a language that has no model of its own.
FALLBACK_SPACY_MODEL = "xx_ent_wiki_sm"

#: Where spaCy publishes its model wheels: one GitHub release per model and version.  The wheel
#: holds the model in a folder of its own, which is what :attr:`LocalModel.archive_root` names.
_RELEASE_URL = (
    "https://github.com/explosion/spacy-models/releases/download/{repo}-{revision}/{file}"
)


def _model(name: str, version: str, size: int, sha256: str, licence: str) -> LocalModel:
    """Return the pinned file set of one spaCy model: its release wheel and the model inside."""
    return LocalModel(
        key=name,
        repo=name,
        revision=version,
        files=(ModelFile(f"{name}-{version}-py3-none-any.whl", size, sha256),),
        licence=licence,
        archive_root=f"{name}/{name}-{version}",
        url_template=_RELEASE_URL,
    )


#: Every name-detection model the app knows, by the model's own name, at its pinned version.
NAME_MODELS: dict[str, LocalModel] = {
    model.key: model
    for model in (
        _model(
            "xx_ent_wiki_sm",
            "3.8.0",
            11_099_251,
            "6f3c4b853852ea9e9d2dc76cc950dddb10a7e4c42d813308caefe6c5e8be2f0a",
            "MIT",
        ),
        _model(
            "de_core_news_sm",
            "3.8.0",
            14_639_490,
            "fec69fec52b1780f2d269d5af7582a5e28028738bd3190532459aeb473bfa3e7",
            "MIT",
        ),
        _model(
            "en_core_web_sm",
            "3.8.0",
            12_806_118,
            "1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85",
            "MIT",
        ),
        _model(
            "nl_core_news_sm",
            "3.8.0",
            12_825_227,
            "a76978477821f213ca76a46c686df1b1d41462905d4868bc53eac086adca8b7e",
            "CC-BY-SA-4.0",
        ),
        _model(
            "pt_core_news_sm",
            "3.8.0",
            12_985_007,
            "c304fa04db3af73cd08a250feacf560506e15a2ec2469bd1b09f06847f6b455c",
            "CC-BY-SA-4.0",
        ),
        _model(
            "fr_core_news_sm",
            "3.8.0",
            16_271_721,
            "7d6ad14cd5078e53147bfbf70fb9d433c6a3865b695fda2657140bbc59a27e29",
            "LGPL-LR",
        ),
    )
}

BUNDLED_NAME_MODELS: frozenset[str] = frozenset(
    {
        "xx_ent_wiki_sm",
        "de_core_news_sm",
        "en_core_web_sm",
        "nl_core_news_sm",
        "pt_core_news_sm",
    }
)
"""The models the app carries itself; the French one is downloaded on request."""


def spacy_model_for(language: str) -> str:
    """Return the spaCy model for *language*, falling back to the multilingual model."""
    return SPACY_MODELS.get(language.strip().lower(), FALLBACK_SPACY_MODEL)
