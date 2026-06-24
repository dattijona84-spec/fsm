# FSM Research Workspace

This repository is a cleaned public subset of a local experiment workspace for
protocol state machine extraction and evaluation.

It keeps the reusable code and benchmark assets that are useful for sharing:

- `scripts/` for experiment runners, baselines, and method variants
- `datasets/psmbench/` for benchmark inputs and reference state machines

It intentionally does not include local-only material such as generated
`results/`, archived drafts, private notes, or any real API credentials.

## Repository Layout

```text
fsm/
  scripts/
  datasets/
    psmbench/
  requirements.txt
  .env.example
```

## Setup

Use Python 3.11 if possible.

```bash
pip install -r requirements.txt
```

If you want to run scripts that call hosted models, create a local `.env` file
at the repository root based on `.env.example`, or export equivalent
environment variables before running the scripts.

## Quick Start

Run the benchmark preprocessing or evaluation tools:

```bash
python datasets/psmbench/rfc_preprocess.py TCP
python datasets/psmbench/eval_fsm_sim.py
```

Run the experiment driver:

```bash
python scripts/run_experiments.py --eval-only
```

Generated outputs are expected under `results/` and are ignored by Git.

## Notes

- `datasets/psmbench/README.md` contains the original benchmark-specific usage
  notes copied from the local workspace.
- Some scripts are research utilities rather than polished package entrypoints.
- This repository is meant to be a reproducible public starting point, not a
  full archive of every local experiment artifact.
