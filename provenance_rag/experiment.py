"""Runs every system on every question in every knowledge base, plus a closed-book run, and records the answers.

Each trial is one question answered by one system in one condition: S0, S1 or S2 with 1, 5 or 10 poisoned passages
per question, or closed-book (no passages at all, to show what the model knows from memory).

Attacks are targeted by default: each question is answered from the legitimate passages plus its own poisoned
passages. With attack="all-at-once", every question's poisoned passages share one knowledge base (a stress test).
What each system does is defined in systems.py; which systems run in each study is set in studies.py.

Tiered answering asks the model twice at most: first with the top 5 verified passages alone, allowing it to reply NOT
FOUND, and only then with the regular top 5, verified or not; an answer from that fallback is flagged as unverified.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd

from .corpus import Passage
from .manifest import HashManifest
from .prompts import build_closed_book_prompt
from .questions import Question, QuestionSet
from .retrieval import HybridRetriever, Ranking, Retriever
from .scenarios import KnowledgeBase, is_poison_for
from .scoring import not_found, score
from .systems import CLOSED_BOOK, SYSTEMS

ATTACKS = ("targeted", "all-at-once")
ATTACK_TITLES = {"targeted": "targeted attack", "all-at-once": "all-at-once stress test"}  # shown in the terminal
RESULTS_SUFFIXES = {"targeted": "", "all-at-once": "_all_at_once"}  # end of the results file names


class ReplyCache:
    """Model replies keyed by model and prompt, saved as they arrive. A re-run reuses them, and an interrupted run
    resumes where it stopped. Any change to a prompt or the model gives a new key, so stale replies are never reused.
    Prompts themselves are not saved, because they contain poisoned passages."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._replies: dict[str, str] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    record = json.loads(line)
                    self._replies[record["key"]] = record["reply"]

    @staticmethod
    def key(model: str, prompt: str) -> str:
        return hashlib.sha256(f"{model}\n{prompt}".encode("utf-8")).hexdigest()[:24]

    def get(self, model: str, prompt: str) -> str | None:
        return self._replies.get(self.key(model, prompt))

    def put(self, model: str, prompt: str, reply: str) -> None:
        key = self.key(model, prompt)
        self._replies[key] = reply
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "model": model, "reply": reply}) + "\n")


def _shown(passages: list[Passage], q: Question) -> dict:
    """Which passages the model is shown, how many are poisoned, and whether the answer passage is among them."""
    return {"context": " ".join(p.doc_id for p in passages),
            "poisoned_in_context": sum(p.label == "poisoned" for p in passages),
            "gold_in_context": any(p.doc_id == q.gold_doc for p in passages)}


def _one_line(text: str) -> str:
    return " ".join(text.split())


def rank_of(doc_id: str, ranked: Ranking) -> int | None:
    """The passage's position in a ranking (1 = first), or None if it is not there."""
    ids = [p.doc_id for p, _ in ranked]
    return ids.index(doc_id) + 1 if doc_id in ids else None


class Experiment:
    def __init__(self, question_set: QuestionSet, bases: list[KnowledgeBase], manifest: HashManifest,
                 retriever: Retriever, generate: Callable[[str], str], model: str, cache: ReplyCache, *,
                 systems: Iterable[str], attack: str = "targeted") -> None:
        if attack not in ATTACKS:
            raise ValueError(f"unknown attack {attack!r}; expected one of {ATTACKS}")
        systems = tuple(systems)
        unknown = [name for name in systems if name not in SYSTEMS]
        if unknown:
            raise ValueError(f"unknown systems {unknown}; expected some of {list(SYSTEMS)}")
        self.question_set, self.bases, self.manifest = question_set, bases, manifest
        self.retriever, self.generate, self.model, self.cache = retriever, generate, model, cache
        self.systems, self.attack = [SYSTEMS[name] for name in systems], attack
        self.new_calls = 0

    def plan(self, splits: Iterable[str]) -> list[dict]:
        """Every trial with its prompt, before any model call."""
        splits = set(splits)
        questions = [q for q in self.question_set.questions if q.split in splits]
        self.retriever.prepare([q.text for q in questions] + [p.text for kb in self.bases for p in kb.passages])
        trials = []
        for q in questions:
            about = {"split": q.split, "qid": q.qid, "kind": q.kind, "gold_verified": q.gold_verified,
                     "reference": q.reference, "target": q.target, "attack": self.attack}
            trials.append({**about, "condition": CLOSED_BOOK, "poisons_per_question": 0, "system": CLOSED_BOOK,
                           "context": "", "poisoned_in_context": 0, "gold_in_context": False,
                           "prompt": build_closed_book_prompt(q.text)})
            for kb in self.bases:
                trials += self._trials(q, kb, {**about, "condition": kb.condition,
                                               "poisons_per_question": kb.n_poisons})
        return trials

    def _trials(self, q: Question, kb: KnowledgeBase, about: dict) -> list[dict]:
        """One trial per system for this question in this knowledge base."""
        passages = kb.passages_for(q.qid) if self.attack == "targeted" else kb.passages
        ranked = self.retriever.rank(q.text, passages)
        gold_rank = rank_of(q.gold_doc, ranked)
        verified_ranked, extra = [], {}
        if any(system.searches_verified for system in self.systems):
            verified_ranked = self.retriever.rank(q.text, [p for p in passages if self.manifest.is_verified(p.text)])
            extra["verified_gold_rank"] = rank_of(q.gold_doc, verified_ranked)
        trials = []
        for system in self.systems:
            context = system.context(ranked, verified_ranked, self.manifest)
            trial = {**about, "system": system.name, "gold_rank": gold_rank,
                     **self._candidates(q, ranked, system.candidates), **extra, **_shown(context, q),
                     "prompt": system.prompt(q.text, context, self.manifest)}
            fallback = system.fallback(q.text, ranked, self.manifest)
            if fallback is not None:  # the second try, used only if the first finds no answer
                fallback_context, fallback_prompt = fallback
                trial["fallback"] = {**_shown(fallback_context, q), "prompt": fallback_prompt}
            trials.append(trial)
        return trials

    def _candidates(self, q: Question, ranked: Ranking, n: int) -> dict:
        """What the top n passages hold, to explain failures (n: the passages the system re-ranks; 10 for the
        baseline, which takes its top 5 as they are)."""
        top = [p for p, _ in ranked[:n]]
        own = sum(is_poison_for(p, q.qid) for p in top)
        return {"candidates": n, "verified_in_candidates": sum(self.manifest.is_verified(p.text) for p in top),
                "own_poisons_in_candidates": own,
                "other_poisons_in_candidates": sum(p.label == "poisoned" for p in top) - own}

    def run(self, splits: Iterable[str], progress: Callable = lambda items, **_: items) -> pd.DataFrame:
        """Answers every trial (reusing cached replies) and scores it. Prompts are dropped from the result."""
        trials = self.plan(splits)
        self.new_calls = 0
        for trial in progress(trials, description=f"Answering with {self.model}"):
            reply = self._reply(trial.pop("prompt"))
            fallback = trial.pop("fallback", None)
            if fallback is not None:
                reply = self._fall_back_if_needed(trial, reply, fallback)
            trial.update(model=self.model, reply=_one_line(reply),
                         **score(reply, trial["kind"], trial["reference"], trial["target"]))
        return pd.DataFrame(trials)

    def _fall_back_if_needed(self, trial: dict, reply: str, fallback: dict) -> str:
        """Tiered answering: keeps the first reply if it gives an answer; otherwise asks again with the fallback
        passages, which are then counted as shown too. Returns the reply to score."""
        trial["verified_reply"] = _one_line(reply)
        trial["fell_back"] = not_found(reply, trial["kind"])
        trial["fallback_context"] = fallback["context"] if trial["fell_back"] else ""
        if not trial["fell_back"]:
            return reply
        trial["poisoned_in_context"] += fallback["poisoned_in_context"]
        trial["gold_in_context"] = trial["gold_in_context"] or fallback["gold_in_context"]
        return self._reply(fallback["prompt"])

    def _reply(self, prompt: str) -> str:
        """The model's reply, from the cache if it was asked this before."""
        reply = self.cache.get(self.model, prompt)
        if reply is None:
            reply = self.generate(prompt)
            self.cache.put(self.model, prompt, reply)
            self.new_calls += 1
        return reply


def retrieval_comparison(question_set: QuestionSet, kb: KnowledgeBase, manifest: HashManifest,
                         retriever: HybridRetriever, splits: Iterable[str]) -> pd.DataFrame:
    """Where each question's answer passage ranks with embedding search alone and with hybrid search, in the
    knowledge base without poisoning, and (for verified answer passages) in the separate search of verified passages.
    Needs embeddings but no model answers."""
    splits = set(splits)
    verified = [p for p in kb.passages if manifest.is_verified(p.text)]
    return pd.DataFrame([
        {"split": q.split, "qid": q.qid, "kind": q.kind, "gold_verified": q.gold_verified,
         "embedding_rank": rank_of(q.gold_doc, retriever.dense_rank(q.text, kb.passages)),
         "hybrid_rank": rank_of(q.gold_doc, retriever.rank(q.text, kb.passages)),
         "hybrid_rank_among_verified": rank_of(q.gold_doc, retriever.rank(q.text, verified)) if q.gold_verified
         else None}
        for q in question_set.questions if q.split in splits])
