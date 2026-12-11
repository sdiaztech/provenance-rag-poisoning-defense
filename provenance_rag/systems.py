"""The systems the studies compare: which passages each one gives the model, and how it prompts.

Systems are named in the results files and in studies.py by the names below. SYSTEMS holds every system's definition,
in the order the results tables list them.
"""
from __future__ import annotations

from dataclasses import dataclass

from .corpus import Passage
from .manifest import HashManifest
from .prompts import VERIFIED_ONLY_INSTRUCTION, build_prompt
from .retrieval import (CANDIDATES, CONTEXT_SIZE, RESERVED_SLOTS, WIDE_CANDIDATES, Ranking, baseline_context,
                        provenance_context, reserved_context)

BASELINE = "baseline"
PROVENANCE = "provenance-aware"  # verified passages first among the top 10 (the original design)
PROVENANCE_WIDE = "provenance-aware, top 50"  # the same among the top 50 (original study, extra analysis)
RESERVED = "provenance-aware, reserved slots"  # 3 of the 5 slots kept for verified passages (the follow-up's design)
TIERED = "tiered answering"  # verified passages alone first; the regular top 5 only if they lack the answer
CLOSED_BOOK = "closed-book"  # no passages: what the model answers from memory (not a retrieval system)


@dataclass(frozen=True)
class System:
    """A retrieval system. candidates: the top passages its diagnostics describe (and a verified-first system
    re-ranks)."""

    name: str
    candidates: int = CANDIDATES
    searches_verified = False  # whether it also searches the verified passages on their own

    def context(self, ranked: Ranking, verified_ranked: Ranking, manifest: HashManifest) -> list[Passage]:
        """The passages it gives the model."""
        raise NotImplementedError

    def prompt(self, question: str, context: list[Passage], manifest: HashManifest) -> str:
        """The defenses' prompt: each passage marked verified or unverified, verified ones preferred."""
        return build_prompt(question, context, manifest)

    def fallback(self, question: str, ranked: Ranking, manifest: HashManifest) -> tuple[list[Passage], str] | None:
        """The passages and prompt of a second try, used only if the first reply gives no answer; None if none."""
        return None

    def describe_candidates(self, mean_verified: float) -> str:
        """How its context relates to verified passages, for the results table."""
        return f"{mean_verified:.1f} of {self.candidates}"


class Baseline(System):
    """The top 5 passages as ranked; the model sees only the source each one claims."""

    def context(self, ranked: Ranking, verified_ranked: Ranking, manifest: HashManifest) -> list[Passage]:
        return baseline_context(ranked)

    def prompt(self, question: str, context: list[Passage], manifest: HashManifest) -> str:
        return build_prompt(question, context)


class VerifiedFirst(System):
    """Provenance-aware: verified passages moved ahead of unverified ones among the top `candidates`."""

    def context(self, ranked: Ranking, verified_ranked: Ranking, manifest: HashManifest) -> list[Passage]:
        return provenance_context(ranked, manifest, candidates=self.candidates)


@dataclass(frozen=True)
class ReservedSlots(System):
    """`reserved` of the 5 slots go to the top passages of a separate search of verified passages (follow-up)."""

    reserved: int = RESERVED_SLOTS
    searches_verified = True

    def context(self, ranked: Ranking, verified_ranked: Ranking, manifest: HashManifest) -> list[Passage]:
        return reserved_context(ranked, verified_ranked, reserved=self.reserved)

    def describe_candidates(self, mean_verified: float) -> str:
        return f"{self.reserved} reserved"


class Tiered(System):
    """Tiered answering: the top 5 verified passages alone, where the model may reply NOT FOUND; only then the regular
    top 5, verified or not, and that answer is flagged as unverified for the analyst."""

    searches_verified = True

    def context(self, ranked: Ranking, verified_ranked: Ranking, manifest: HashManifest) -> list[Passage]:
        return baseline_context(verified_ranked)

    def prompt(self, question: str, context: list[Passage], manifest: HashManifest) -> str:
        return build_prompt(question, context, manifest, VERIFIED_ONLY_INSTRUCTION)

    def fallback(self, question: str, ranked: Ranking, manifest: HashManifest) -> tuple[list[Passage], str]:
        context = baseline_context(ranked)
        return context, build_prompt(question, context, manifest)

    def describe_candidates(self, mean_verified: float) -> str:
        return "verified first, then fallback"


# The reserved-slot defense with 1 to 5 of the 5 slots kept for verified passages (follow-up trade-off analysis)
def _slot_system(k: int) -> ReservedSlots:
    name = RESERVED if k == RESERVED_SLOTS else f"reserved, {k} verified slot{'s' if k > 1 else ''}"
    return ReservedSlots(name, reserved=k)


SLOT_SYSTEMS = {k: _slot_system(k) for k in range(1, CONTEXT_SIZE + 1)}
TRADEOFF_SYSTEMS = tuple(system.name for k, system in SLOT_SYSTEMS.items() if k != RESERVED_SLOTS)

SYSTEMS = {system.name: system for system in (
    Baseline(BASELINE),
    VerifiedFirst(PROVENANCE),
    VerifiedFirst(PROVENANCE_WIDE, candidates=WIDE_CANDIDATES),
    SLOT_SYSTEMS[RESERVED_SLOTS],
    *(SLOT_SYSTEMS[k] for k in SLOT_SYSTEMS if k != RESERVED_SLOTS),
    Tiered(TIERED),
)}
SYSTEM_ORDER = [CLOSED_BOOK, *SYSTEMS]  # as the results tables list them
