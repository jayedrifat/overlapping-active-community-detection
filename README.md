# Overlapping active community detection: experiment code

Code and results for the preprint "Overlapping Active Community Detection in Online Social Networks Using Interaction-Weighted Bayesian Non-negative Matrix Factorization".

## Files

- `bench.py`: LFR-style benchmark generator with overlapping communities, plus the simulation of typed interactions (wall posts, photo tags, page likes).
- `methods.py`: the proposed method (interaction weighting of Dev et al. 2014, then Bayesian NMF of Psorakis et al. 2011), the two ablations, and wrappers for the CDlib baselines (CPM, SLPA, DEMON, BigCLAM).
- `run.py`: main benchmark experiments (mixing, overlap, interaction signal and alpha sweeps; 10 networks per setting). Writes `results/raw.csv`.
- `run2.py`: the raw-interaction-weight ablation on the same networks. Writes `results/raw_ablation.csv`.
- `fb.py`: the Facebook case study. Usage: `python3 fb.py input.txt`. Writes `results/facebook.json`.
- `plot.py`: figures and `results/summary.json`.

## Requirements

Python 3, numpy, pandas, networkx, matplotlib, scipy and cdlib (`pip install cdlib`).

## Reproduce

```
python3 run.py
python3 run2.py
python3 fb.py input.txt
python3 plot.py
```

The full benchmark run takes roughly 40 minutes on two CPU cores. All randomness is seeded, so the results are reproducible.

## Data

`input.txt` is the Facebook interaction dataset of Dev, Ali and Hashem (DASFAA 2014): 221 users, 2,421 rows of `user user wall_posts photo_tags page_likes`. It is not included in this repository; ask the original authors for a copy.

## Credit

The method was first developed in the author's undergraduate thesis (Ahsanullah University of Science and Technology, 2015) with Shakil Ahmed, Md. Golam Rahman Tushar and Md. Newaz Sharif Amit, supervised by S. M. Ferdous. The code here was written with help from Claude, an AI assistant made by Anthropic.
