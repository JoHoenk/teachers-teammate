"""Run the teachers-teammate CLI via ``python -m teachers_teammate``."""

from .texts.messages import install

# First: the start-up below can fail, and a teacher reads that failure as a sentence, not as a
# key with its data.
install()

from .cli_composition import main  # noqa: E402

main()
