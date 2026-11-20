"""Log-prob distributions for one model."""

import argparse

from culturalign.config import CONFIGS, RESULTS, experiment_config, model_specs, question_bank
from culturalign.models import LogprobScorer
from culturalign.prompts import PromptBuilder
from culturalign.runner import ExperimentRunner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=None, help="pilot: only the first N prompts")
    args = ap.parse_args()

    cfg = experiment_config()
    spec = model_specs()[args.model]
    scorer = LogprobScorer(spec)
    for lab in "ABCDEFGHIJ":
        scorer.label_token_ids(lab)
    runner = ExperimentRunner(question_bank(), PromptBuilder.from_dir(CONFIGS / "prompts"), scorer,
                              args.model, RESULTS / "raw", cfg["languages"], cfg["cues"],
                              cfg["n_paraphrases"], cfg["batch_size"])
    n = runner.run(limit=args.limit)
    print(f"{args.model}: wrote {n} rows to {runner.path}")


if __name__ == "__main__":
    main()
