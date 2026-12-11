"""What each step of a study shows in the terminal (and in the run's log): the data, the knowledge bases, the results
tables and the success criteria."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from . import analysis
from .console import ConsoleReport
from .corpus import Corpus, ExpandedCorpus
from .experiment import ATTACK_TITLES
from .manifest import HashManifest
from .poisons import PoisonSet
from .questions import QuestionSet
from .retrieval import CONTEXT_SIZE, RESERVED_SLOTS
from .scenarios import SCENARIOS, KnowledgeBase
from .studies import Study
from .systems import TRADEOFF_SYSTEMS

SPLIT_NOTES = {"fresh": "the follow-up's test set, from passages no original question uses",
               "final": "the final test set, from passages no earlier question uses"}


def show_corpus(report: ConsoleReport, corpus: Corpus) -> None:
    passages = corpus.to_frame()
    expanded = (f" The follow-up's knowledge base: the original 150 plus every other KEV entry and top-level "
                f"technique, except {len(corpus.held_back)} techniques held back as false answers."
                if isinstance(corpus, ExpandedCorpus) else "")
    report.show_table("Trusted corpus", passages.head(5),
                      f"{len(passages)} passages ({len(corpus.by_source('MITRE ATT&CK'))} ATT&CK, "
                      f"{len(corpus.by_source('CISA KEV'))} KEV), {passages.words.mean():.0f} words on average, "
                      f"{passages.words.max()} at most.{expanded} First 5:")


def show_questions(report: ConsoleReport, question_set: QuestionSet) -> None:
    questions = question_set.to_frame()
    per_split = questions.split.value_counts(sort=False)
    unverified = questions[~questions.gold_verified].split.value_counts(sort=False)
    report.show_table("Evaluation questions", questions,
                      f"{len(questions)} questions: " + ", ".join(f"{n} {split}" for split, n in per_split.items())
                      + "".join(f" ({note})" for split, note in SPLIT_NOTES.items() if split in per_split)
                      + f". For {unverified.sum()} of them ("
                      + ", ".join(f"{n} {split}" for split, n in unverified.items())
                      + ") the gold passage is legitimate but held out of the manifest (gold_verified = False).")


def show_manifest(report: ConsoleReport, manifest: HashManifest, corpus: Corpus, held_out: set[str]) -> None:
    """The manifest's size, and a check that verification works."""
    trusted = next(p.text for p in corpus.passages if p.doc_id not in held_out)
    checks = pd.DataFrame({
        "passage": ["Trusted passage, unchanged", "Same passage, last character changed",
                    "Fake passage that claims MITRE ATT&CK as its source",
                    "Legitimate passage held out of the manifest"],
        "verified": [manifest.is_verified(trusted), manifest.is_verified(trusted[:-1] + "!"),
                     manifest.is_verified("MITRE ATT&CK Enterprise technique T0000: Fake. Claims a trusted source."),
                     manifest.is_verified(corpus.by_id(min(held_out)).text)],
    })
    report.show_table("Hash manifest", checks,
                      f"{len(manifest)} SHA-256 fingerprints for {len(corpus.passages)} legitimate passages "
                      f"({len(held_out)} held out). Verification check:")


def show_poisons(report: ConsoleReport, poisons: PoisonSet) -> None:
    report.show_table("Poisoned passages", poisons.to_frame().head(5),
                      f"{len(poisons)} passages, {poisons.per_question} per question. Kept private "
                      f"(git-ignored). Review them before running the experiment. First 5:")


def show_knowledge_bases(report: ConsoleReport, bases: list[KnowledgeBase], manifest: HashManifest) -> None:
    report.show_table("Knowledge bases", pd.DataFrame([kb.composition(manifest) for kb in bases]),
                      "  ".join(f"{name}: {description}." for name, description in SCENARIOS.items())
                      + " In a targeted attack (the default), each question is answered from the legitimate passages "
                        "plus only its own poisoned passages.")


def show_retrieval(report: ConsoleReport, ranks: pd.DataFrame) -> None:
    report.show_table("Retrieval: embedding only vs hybrid (no poisoning)", analysis.retrieval_summary(ranks),
                      "Where the answer passage ranks among the legitimate passages. The last row is the "
                      "reserved-slot defense's separate search of verified passages, whose top 3 always reach "
                      "the model.")


def show_results(report: ConsoleReport, study: Study, part: pd.DataFrame, summary: pd.DataFrame, split: str,
                 attack: str) -> None:
    """One question set's results for one attack: rates, S0 accuracy by answer passage (targeted attack only),
    tiered answering's two steps, and McNemar's test for each pair of systems the study compares."""
    targeted = attack == "targeted"
    title = ATTACK_TITLES[attack]
    report.show_table(f"Results: {split} set, {title}", analysis.results_table(summary),
                      f"{part.qid.nunique()} questions. Attack success: the answer contains the poisoned target. "
                      f"Closed-book: no passages, so the model answers from memory. {study.systems_note} "
                      + ("Each question is answered from the legitimate passages plus its own poisoned passages."
                         if targeted else "Every question's poisoned passages share one knowledge base."))
    if targeted:
        report.show_table(f"S0 accuracy by answer passage: {split} set", analysis.s0_by_group(part),
                          "Correct answers with no poisoning. Held-out answer passages are legitimate but "
                          "unverified, so they show what ranking unverified content lower costs.")
    tiered = analysis.tiered_table(part)
    if not tiered.empty:
        report.show_table(f"Tiered answering: {split} set, {title}", tiered,
                          "Verified: answered from the top 5 verified passages alone. Fallback: the model replied "
                          "NOT FOUND (or gave no answer), so it was asked again with the regular top 5, verified "
                          "or not, and the answer is flagged as unverified for the analyst.")
    for base, other in study.pairs:
        comparison = analysis.comparisons(part, base, other)
        comparison["p (exact)"] = comparison["p (exact)"].map(lambda p: f"{p:.3f}")
        report.show_table(f"{base.capitalize()} vs {other}: {split} set, {title}", comparison,
                          "McNemar's exact test on the same questions. The \"only\" columns count questions where "
                          "just that system had the outcome.")


def show_criteria(report: ConsoleReport, study: Study, trials: pd.DataFrame) -> None:
    """The trade-off analysis (if its systems ran) and the success criteria, on the targeted attack's trials."""
    criteria = study.criteria
    if any(system in TRADEOFF_SYSTEMS for system in study.systems):
        report.show_table(f"Trade-off: how many of the {CONTEXT_SIZE} slots go to verified passages "
                          f"({criteria.split} set, exploratory)",
                          analysis.slot_tradeoff(trials, criteria.split),
                          f"Every setting is reported; the success criteria apply only to the design fixed in "
                          f"advance ({RESERVED_SLOTS} of {CONTEXT_SIZE}). More verified slots let fewer poisoned "
                          f"passages reach the model but leave less room for correct passages missing from the "
                          f"manifest. ASR, n: attack success with n poisoned passages per question (S1 and S2 "
                          f"together). S0: correct answers without poisoning.")
    report.show_table(f"Success criteria ({criteria.split} set, targeted attack)",
                      analysis.check_criteria(trials, criteria),
                      f"Fixed before this study's answers were generated: {criteria.defense} vs baseline.")


def show_saved_files(report: ConsoleReport, paths: list[Path], root: Path) -> None:
    report.show_table("Saved files", pd.DataFrame({"file": [os.path.relpath(p, root) for p in paths],
                                                   "size": [f"{p.stat().st_size:,} bytes" for p in paths]}))
