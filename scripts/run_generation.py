"""Free-text generation: validation or justifications."""

import argparse

from culturalign.config import CONFIGS, RESULTS, experiment_config, model_specs, question_bank
from culturalign.models import Sampler
from culturalign.prompts import PromptBuilder
from culturalign.runner import JustificationRunner, ValidationRunner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["validation", "justifications"], required=True)
    args = ap.parse_args()

    cfg = experiment_config()
    model_key = cfg[args.what]["model"]
    sampler = Sampler(model_specs()[model_key])
    bank, builder = question_bank(), PromptBuilder.from_dir(CONFIGS / "prompts")
    if args.what == "validation":
        v = cfg["validation"]
        runner = ValidationRunner(bank, builder, sampler, model_key, RESULTS / "raw", cfg["languages"],
                                  cfg["cues"], v["n_prompts"], v["n_samples"], cfg["seed"])
    else:
        runner = JustificationRunner(bank, builder, sampler, model_key, RESULTS / "raw",
                                     cfg["languages"], cfg["cues"], cfg["seed"])
    print(f"{args.what}: wrote {runner.run()} rows to {runner.path}")


if __name__ == "__main__":
    main()
