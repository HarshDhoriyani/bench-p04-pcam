# Hyper-Optimized PCAM Precision Agent Engine

This repository contains a lightweight inference-time precision agent for PCAM memory retrieval. Given a corrupted query, the engine predicts a per-dimension precision vector that helps the frozen PCAM dynamics converge more reliably to the correct stored pattern.

## Approach

The agent improves retrieval by reducing the spectral spread
of the precision-weighted Hessian:

κπ(H) =

        λmax(D1/2 H D1/2)
       ───────────────────
        λmin(D1/2 H D1/2)

where

D = diag(π)

A smaller κπ(H) means the local energy landscape
is better conditioned, so convergence becomes more
uniform and retrieval is more stable.

The engine uses:

- **Constrained optimization** to keep precision values positive, bounded, and normalized.
- **Log-space spectral minimization** to directly reduce the Hessian condition number.
- **Structured initialization** to start optimization from stronger candidates than uniform precision.
- **Query-aware blending** to combine retrieval cues with precomputed pattern-wise anisotropy profiles.

## Setup

```text
project-root/
├── engine.py
├── adapter.py
└── pcam_model.py
```

```python
import numpy as np
from engine import Engine

stored_patterns = np.random.randn(50, 64)
model_params = {
    "R": np.eye(64),
    "eta": 0.5,
    "beta": 8.0,
    "pi_min": 0.1,
    "pi_max": 10.0,
}

engine = Engine(stored_patterns=stored_patterns, model_params=model_params)
corrupted_query = stored_patterns[0] + 0.2 * np.random.randn(64)
precision_mask = engine.predict_precision(corrupted_query)
```

## Evaluation

```bash
python self_check.py --adapter adapters.myteam:Engine --quick
```

## Dependencies

- NumPy
- Python standard library only

## Notes

- No retraining is required.
- The PCAM model remains frozen.
- Output precision is clipped to the configured range and normalized to mean 1.
