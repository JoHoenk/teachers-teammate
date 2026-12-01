"""One module per online provider, named by its id in ``domain/providers.py:PROVIDERS``.

Each module satisfies :class:`~teachers_teammate.infrastructure.llm_factory.ProviderPlugin`:
``PROVIDER``, ``create(model, *, temperature, api_key)`` and ``models(*, api_key)``.
"""
