"""Builds the data and runs the studies. With no options it runs everything: python main.py (see README.md)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from provenance_rag.console import ConsoleReport
from provenance_rag.experiment import ATTACKS
from provenance_rag.ollama import OllamaClient
from provenance_rag.pipeline import LOGS_DIR, ROOT, Options, StudyRunner
from provenance_rag.retrieval import EMBEDDING_MODEL
from provenance_rag.studies import STUDIES, Study

ANY_STUDY_SPLITS = ("auto", "all", "none")  # --split values that every study accepts
QUESTION_SPLITS = tuple(dict.fromkeys(split for study in STUDIES.values() for split in study.question_splits))


def load_env(path: Path) -> None:
    """Reads KEY=VALUE lines from the git-ignored .env file; variables already set in the shell take precedence."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Builds the data and runs the experiments. With no options it runs "
                                                 "everything: the original study, the follow-up, then the final test.")
    parser.add_argument("--study", choices=["all", *STUDIES], default="all",
                        help="all (default): every study, in order. original: embedding retrieval; baseline, "
                             "provenance-aware and its top-50 version; 150 passages. followup: hybrid retrieval; "
                             "baseline, provenance-aware and the reserved-slot defense (plus the trade-off analysis "
                             "and tiered answering), on a larger knowledge base (1,945 passages) with 60 fresh "
                             "questions; targeted attack only. final: baseline, reserved slots and tiered answering "
                             "on 60 new questions; targeted attack only")
    parser.add_argument("--split", choices=[ANY_STUDY_SPLITS[0], *QUESTION_SPLITS, *ANY_STUDY_SPLITS[1:]],
                        default="auto",
                        help="questions to run. auto (default): dev and test for the original study, the fresh "
                             "questions for the follow-up, the final questions for the final test. none: build the "
                             "data only. A named question set runs only in the studies that have it. Answers are "
                             "cached, so re-running reuses them")
    parser.add_argument("--attack", choices=["both", *ATTACKS], default=None,
                        help="both (default): the targeted attack, where each question is answered from the "
                             "legitimate passages plus its own poisoned passages, then the all-at-once stress test, "
                             "where every question's poisoned passages share one knowledge base. The follow-up runs "
                             "the targeted attack only unless you ask for another")
    parser.add_argument("--regenerate-poisons", action="store_true",
                        help="rewrite the poisoned passages for every question in the study with Ollama, even if the "
                             "saved ones still match (passages for questions without them are written automatically)")
    parser.add_argument("--model", default="llama3.1:8b",
                        help="Ollama model that writes the poisoned passages and answers the questions")
    parser.add_argument("--embedding-model", default=EMBEDDING_MODEL,
                        help=f"Ollama embedding model for retrieval (default: {EMBEDDING_MODEL}, all-MiniLM-L6-v2)")
    parser.add_argument("--ollama-url", default=None,
                        help="Ollama address (default: OLLAMA_URL, else http://localhost:11434). For JupyterHub: "
                             "https://<hub>/user/<username>/proxy/11434, with JUPYTERHUB_TOKEN set")
    args = parser.parse_args()
    if args.study != "all" and args.split not in (*ANY_STUDY_SPLITS, *STUDIES[args.study].question_splits):
        parser.error(f"the {args.study} study has no {args.split} questions; it has "
                     f"{', '.join(STUDIES[args.study].question_splits)} (or leave --study out)")
    return args


def selected_studies(args: argparse.Namespace) -> list[Study]:
    """The studies --study names, without those that have no questions in the --split question set."""
    studies = STUDIES.values() if args.study == "all" else [STUDIES[args.study]]
    return [study for study in studies if args.split in ANY_STUDY_SPLITS or args.split in study.question_splits]


def splits_for(study: Study, split: str) -> list[str]:
    """The question sets to answer in this study for --split; none for --split none."""
    if split == "none":
        return []
    if split == "auto":
        return list(study.splits)
    if split == "all":
        return list(study.question_splits)
    return [split]


def main() -> None:
    load_env(ROOT / ".env")  # OLLAMA_URL and JUPYTERHUB_TOKEN, if set there
    args = parse_args()
    report = ConsoleReport()
    client = OllamaClient(args.ollama_url)
    options = Options(model=args.model, embedding_model=args.embedding_model, attack=args.attack,
                      regenerate_poisons=args.regenerate_poisons)
    studies = selected_studies(args)
    try:
        if args.split != "none":  # check the model server once, before building anything
            problem = client.problem(args.model, args.embedding_model)
            if problem:
                report.show_note(f"Ollama: not reachable, so nothing was run. {problem}", style="red")
                raise SystemExit(1)
            report.show_note(f"Ollama: ready at {client.url} ({args.model} and {args.embedding_model}).",
                             style="green")
        for number, study in enumerate(studies, start=1):
            if len(studies) > 1:
                report.show_note(f"Study {number} of {len(studies)}: {study.title}", style="bold")
            StudyRunner(study, splits_for(study, args.split), options, client, report).run()
    except KeyboardInterrupt:
        report.console.print("Stopped with Ctrl+C.", style="red")
        raise SystemExit(130)
    except Exception:
        report.console.print_exception()  # so the error is in the log too
        raise SystemExit(1)
    finally:
        log = report.save_log(LOGS_DIR)
        report.console.print(f"Output saved to {os.path.relpath(log, ROOT)} and latest.txt next to it", style="dim")


if __name__ == "__main__":
    main()
