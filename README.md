# VPRED_Video_SimVP

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 1).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | KITTI-MOTS frames, 48 x 160 grayscale |
| Verdict | **pass** - converged, below mean-frame MSE |
| Metric | test MSE = **0.0107** (reference: chance / trivial baseline = 0.0811) |
| Training loss, first 10 % → last 10 % | 0.01966 → 0.01006 |
| Compute | 0.084 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 4/4 pass |

![training loss](results/curve.png)

## Notes

copy-last-frame MSE 0.02056 (strong baseline, not the pass rule); train windows 5307, test 640; steps 6000

## Method and Workshop deviations

See the docstring at the top of `code/vidpred.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/vidpred.py --model simvp
python - <<'EOF'
import json; print(json.load(open("runs/vid_simvp/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
