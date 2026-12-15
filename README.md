# Cache-Bridging Research Code

This repository contains the implementation and experiment code for
cache-bridging research. It intentionally excludes manuscript drafts,
author metadata, figures, response letters, and raw result files.

## Contents

- `cache_bridge_torch/`: PyTorch modules for hierarchical visual KV extraction,
  bridge adaptation, and cache injection, plus structural and forward/backward
  tests.
- `cache_bridge/`: dependency-light NumPy reference implementation and smoke
  tests.
- `experiments/`: dataset loading, training and evaluation runners, exact
  prefix-length audits, image-disjoint splitting, cluster bootstrap,
  mechanism-control experiments, decoding diagnostics, grounding controls,
  reference verification, and the main experiment orchestrators.
- `requirements.txt`: Python dependencies used by the experiment scripts.
- `LICENSE`: MIT license.

## Environment

Python 3.11 and a CUDA-capable GPU are required for the full experiments.
Install dependencies with:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Tests

```powershell
.\.venv\Scripts\python.exe experiments\test_revision_contracts.py
.\.venv\Scripts\python.exe cache_bridge_torch\tests\test_bridge_real.py
.\.venv\Scripts\python.exe cache_bridge_torch\tests\test_prompt_summary.py
.\.venv\Scripts\python.exe cache_bridge\tests\run_all.py
```

The experiment scripts download public model checkpoints and datasets on first
use. All outputs are written locally and are not part of this repository.
