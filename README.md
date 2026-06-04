# Source code: scalability experiments

"Capacitated Fair-Range Clustering: Hardness and Approximation Algorithms", ICML, 2026.

This bundle contains the minimal code needed to run the scalability experiments defined in `python_src/scalability.py`.

## Directory layout

- `python_src/` — experiment and algorithm implementations
- `datasets/` — input datasets used by the real-world scalability experiments
  - `raw/` — original CSVs
  - `processed-t3/`, `processed-t4/` — pre-processed versions used by the code
- `results/` — experiment output text files (created when you run experiments)
- `plots/` — unused in this bundle (kept only because paths exist in `config.ini`)

## Requirements

- Python 3.10+ recommended

Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick sanity check (fast)

Runs a tiny instance to confirm imports and solvers work:

```bash
cd python_src
python sanity_check.py
```

## Running scalability experiments

All experiment entry points are in `python_src/scalability.py`.
A small CLI wrapper is provided so you can run a single experiment without editing code.

List available experiments:

```bash
cd python_src
python scalability.py --list
```

Run one experiment (writes a timestamped `.txt` file into `../results/`):

```bash
cd python_src
python scalability.py --experiment dp_exact_nn
```

Run the full suite (may take a long time):

```bash
cd python_src
python scalability.py --all
```

### Output

Each run creates a timestamped results file in `results/` (path configured in `python_src/config.ini`).
The first lines of each file are commented headers describing the configuration.

## Notes

- The code uses relative paths from `python_src/` via `python_src/config.ini`.
