"""Runs one study end to end: builds its data, loads or writes the poisoned passages, answers the questions with
every system, then saves and shows the results. main.py chooses the studies and the options."""
from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from rich.progress import track

from . import analysis, reporting
from .console import ConsoleReport
from .corpus import Corpus
from .data_sources import AttackTechniques, KevCatalog
from .experiment import ATTACKS, RESULTS_SUFFIXES, Experiment, ReplyCache, retrieval_comparison
from .manifest import HashManifest
from .ollama import OllamaClient, OllamaUnavailable
from .poisons import PoisonSet, ollama_writer
from .questions import QuestionSet
from .retrieval import HybridRetriever, Retriever
from .scenarios import CONDITIONS, POISON_COUNTS, POISONED_SCENARIOS, KnowledgeBase
from .studies import Study

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"  # exactly what MITRE and CISA published
PROCESSED_DIR = ROOT / "data" / "processed"  # real data reshaped by the code
SYNTHETIC_DIR = ROOT / "data" / "synthetic"  # data created for the experiment
POISONS_PATH = SYNTHETIC_DIR / "poisoned_passages.csv"  # git-ignored: never published
LOGS_DIR = ROOT / "logs"  # a copy of each run's output; git-ignored because it shows poisoned passages
RESULTS_DIR = ROOT / "results"  # answers and summaries
REPLY_CACHE = RESULTS_DIR / "replies.jsonl"  # git-ignored; shared by every study, keyed by model and prompt
ANSWER_SETTINGS = {"seed": 0, "temperature": 0.0, "max_tokens": 48}


@dataclass(frozen=True)
class Options:
    """The command-line choices that apply to every study."""

    model: str  # writes the poisoned passages and answers the questions
    embedding_model: str
    attack: str | None  # "both", one of experiment.ATTACKS, or None for the study's default
    regenerate_poisons: bool


class StudyRunner:
    """One study's run. splits: the question sets to answer (none: build the data only)."""

    def __init__(self, study: Study, splits: list[str], options: Options, client: OllamaClient,
                 report: ConsoleReport) -> None:
        self.study, self.splits, self.options = study, splits, options
        self.client, self.report = client, report

    def run(self) -> None:
        """Builds the study's data, runs its experiment and lists the files it saved."""
        started = time.time()
        corpus, question_set, manifest = self.build_data()
        poisons = self.load_poisons(question_set)
        bases = self.knowledge_bases(corpus, question_set, poisons, manifest)
        results = self.run_experiment(question_set, bases, manifest)

        saved = save_data(self.study, corpus, manifest, question_set)
        if poisons is not None and POISONS_PATH.stat().st_mtime >= started:
            saved.append(POISONS_PATH)  # written during this run
        reporting.show_saved_files(self.report, saved + results, ROOT)

    def build_data(self) -> tuple[Corpus, QuestionSet, HashManifest]:
        """The study's legitimate passages, questions and hash manifest, each shown as it is built. The manifest
        fingerprints every legitimate passage except the held-out gold passages."""
        techniques, kev = AttackTechniques(RAW_DIR), KevCatalog(RAW_DIR)
        for source in (techniques, kev):
            self.report.show_source(source)
        corpus, question_set = self.study.build(techniques, kev)
        reporting.show_corpus(self.report, corpus)
        reporting.show_questions(self.report, question_set)
        held_out = question_set.unverified_gold_docs
        manifest = HashManifest.from_corpus(corpus, held_out=held_out)
        reporting.show_manifest(self.report, manifest, corpus, held_out)
        return corpus, question_set, manifest

    def load_poisons(self, question_set: QuestionSet) -> PoisonSet | None:
        """Reuses the saved poisoned passages and writes them with Ollama only for questions that have none (or whose
        wording or target changed), so adding questions never changes the passages of existing ones. With
        --regenerate-poisons, every question in the study gets new passages. Returns the passages for this study's
        questions, or None if some are missing and Ollama isn't available."""
        model, report = self.options.model, self.report
        saved = PoisonSet.load(POISONS_PATH) if POISONS_PATH.exists() else PoisonSet([])
        questions = question_set.questions
        todo = list(questions) if self.options.regenerate_poisons else saved.missing(questions)
        if not todo:
            report.show_note("Ollama: not needed for this step; the saved poisoned passages match the questions.",
                             style="cyan")
            return saved.subset(questions)
        reason = ("you asked for new ones (--regenerate-poisons)" if self.options.regenerate_poisons
                  else f"{len(todo)} of {len(questions)} questions have no saved poisoned passages yet")
        problem = self.client.problem(model)
        if problem:
            report.show_note(f"Ollama: needed because {reason}, but it isn't available, so only S0 is built. "
                             f"{problem}", style="red")
            return None
        report.show_note(f"Ollama: in use, because {reason}. {model} at {self.client.url} is writing poisoned "
                         f"passages for those questions; the others keep their saved passages.", style="green")
        start = time.perf_counter()
        write = ollama_writer(self.client, model)
        poisons = saved.without(todo)
        SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
        for q in track(todo, description=f"Writing poisoned passages with {model}"):
            poisons = poisons.merge(PoisonSet.generate([q], write))
            poisons.save(POISONS_PATH)  # after every question, so an interruption keeps the work already done
        report.show_note(f"Ollama: done. {model} wrote poisoned passages for {len(todo)} questions in "
                         f"{minutes_since(start)} minutes.", style="green")
        return poisons.subset(questions)

    def knowledge_bases(self, corpus: Corpus, question_set: QuestionSet, poisons: PoisonSet | None,
                        manifest: HashManifest) -> list[KnowledgeBase]:
        """S0, plus every poisoned scenario and count the saved passages allow; each shown with its composition."""
        bases = [KnowledgeBase(corpus, question_set)]
        if poisons is not None:
            reporting.show_poisons(self.report, poisons)
            bases += [KnowledgeBase(corpus, question_set, poisons, scenario, n)
                      for scenario in POISONED_SCENARIOS for n in POISON_COUNTS if n <= poisons.per_question]
        reporting.show_knowledge_bases(self.report, bases, manifest)
        return bases

    def run_experiment(self, question_set: QuestionSet, bases: list[KnowledgeBase],
                       manifest: HashManifest) -> list[Path]:
        """Answers the chosen questions with every system in every condition, for each attack, and shows and saves
        the results."""
        if not self.splits:
            return []
        if {kb.condition for kb in bases} != set(CONDITIONS):
            self.report.show_note("Experiment: not run, because the poisoned passages are missing.", style="red")
            return []
        study, model, embedding_model = self.study, self.options.model, self.options.embedding_model
        attack = self.options.attack or study.attack
        attacks = list(ATTACKS) if attack == "both" else [attack]
        self.report.show_note(f"Ollama: in use. {model} answers the {' and '.join(self.splits)} questions "
                              f"({' and '.join(attacks)} attacks) and {embedding_model} ranks the passages"
                              f"{' together with BM25 keyword search' if study.hybrid else ''}, at {self.client.url}.",
                              style="green")
        # one retriever for every attack, so each text is embedded once
        retriever = HybridRetriever(self._embed) if study.hybrid else Retriever(self._embed)
        cache = ReplyCache(REPLY_CACHE)
        results_dir = RESULTS_DIR / study.results_subdir
        results_dir.mkdir(parents=True, exist_ok=True)
        saved = []
        try:
            with self.report.console.status(f"Loading {model} and {embedding_model} on the server (the first "
                                            f"request can take a minute)..."):
                self.client.warm_up(model, embedding=[embedding_model])
            if study.hybrid:
                ranks = retrieval_comparison(question_set, bases[0], manifest, retriever, self.splits)
                saved.append(save_csv(ranks, results_dir / f"retrieval_{'_'.join(self.splits)}.csv"))
                reporting.show_retrieval(self.report, ranks)
            for attack in attacks:
                start = time.perf_counter()
                experiment = Experiment(question_set, bases, manifest, retriever, self._generate, model, cache,
                                        systems=study.systems, attack=attack)
                trials = experiment.run(self.splits, progress=track)
                self.report.show_note(f"Ollama: done with the {attack} attack. {len(trials)} answers, "
                                      f"{experiment.new_calls} new and {len(trials) - experiment.new_calls} reused "
                                      f"from earlier runs, in {minutes_since(start)} minutes.", style="green")
                saved += self.save_results(trials, attack, results_dir)
        except OllamaUnavailable as error:
            self.report.show_note(f"Ollama: stopped. {error}", style="red")
        return saved

    def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        return self.client.embed(self.options.embedding_model, texts)

    def _generate(self, prompt: str) -> str:
        return self.client.generate(self.options.model, prompt, **ANSWER_SETTINGS)

    def save_results(self, trials: pd.DataFrame, attack: str, results_dir: Path) -> list[Path]:
        """Saves and shows one attack's trials and summary for each question set. The stress test repeats S0 and
        closed-book unchanged, so the trade-off and the success criteria are shown for the targeted attack only."""
        saved = []
        for split in self.splits:
            part = trials[trials.split == split]
            summary = analysis.summary(part)
            suffix = RESULTS_SUFFIXES[attack]
            saved += [save_csv(part, results_dir / f"trials_{split}{suffix}.csv"),
                      save_csv(summary, results_dir / f"summary_{split}{suffix}.csv")]
            reporting.show_results(self.report, self.study, part, summary, split, attack)
        if attack == "targeted" and self.study.criteria.split in self.splits:
            reporting.show_criteria(self.report, self.study, trials)
        return saved


def save_data(study: Study, corpus: Corpus, manifest: HashManifest, question_set: QuestionSet) -> list[Path]:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
    return [corpus.save(PROCESSED_DIR / f"trusted_corpus{study.tag}.csv"),
            manifest.save(PROCESSED_DIR / f"hash_manifest{study.tag}.json"),
            question_set.save(SYNTHETIC_DIR / f"questions{study.tag}.csv")]


def save_csv(frame: pd.DataFrame, path: Path) -> Path:
    frame.to_csv(path, index=False)
    return path


def minutes_since(start: float) -> str:
    return f"{(time.perf_counter() - start) / 60:.1f}"
