"""This computer as a test scripts it: its cards, its memory, and what it is doing.

``HardwareProbe`` is the port every service that asks about this computer takes, so a test hands
in one of these instead of patching ``infrastructure.gpu_detector``: no probe of the real machine,
no ``nvidia-smi``, and every ask recorded.
"""

from __future__ import annotations

from collections.abc import Sequence

from teachers_teammate.application.ports import HardwareProbe
from teachers_teammate.domain.system_facts import GpuInfo, GpuUsage, SystemUsage


class FakeHardwareProbe:
    """A computer of scripted cards, memory and load; ``asked`` is what the app probed for."""

    def __init__(
        self,
        *,
        cards: Sequence[GpuInfo] = (),
        apple_gb: float | None = None,
        system_gb: float | None = None,
        free_gb: float | None = None,
        card_usage: GpuUsage | None = None,
        usage: SystemUsage | None = None,
    ) -> None:
        #: The graphics cards this computer reports.
        self.cards = list(cards)
        #: The shared memory of an Apple Silicon computer, or ``None`` for another computer.
        self.apple_gb = apple_gb
        #: The main memory, and how much of it is free right now.
        self.system_gb = system_gb
        self.free_gb = free_gb
        #: What the System Monitor reads: the card's load and the processor's.
        self.card_usage = card_usage
        self.usage = usage
        #: Every method the app asked, in the order it asked: "probed once" is read from here.
        self.asked: list[str] = []

    def gpus(self) -> list[GpuInfo]:
        """Return the scripted graphics cards."""
        self.asked.append("gpus")
        return list(self.cards)

    def apple_unified_memory_gb(self) -> float | None:
        """Return the scripted shared memory, or ``None``."""
        self.asked.append("apple_unified_memory_gb")
        return self.apple_gb

    def system_memory_gb(self) -> float | None:
        """Return the scripted main memory, or ``None``."""
        self.asked.append("system_memory_gb")
        return self.system_gb

    def available_memory_gb(self) -> float | None:
        """Return the scripted free memory, or ``None``."""
        self.asked.append("available_memory_gb")
        return self.free_gb

    def gpu_usage(self) -> GpuUsage | None:
        """Return the scripted load of the first card, or ``None``."""
        self.asked.append("gpu_usage")
        return self.card_usage

    def system_usage(self) -> SystemUsage | None:
        """Return the scripted processor load, or ``None``."""
        self.asked.append("system_usage")
        return self.usage


def as_hardware_probe(probe: FakeHardwareProbe) -> HardwareProbe:
    """Return *probe* as the port the services take, so the type checker holds it to it."""
    return probe
