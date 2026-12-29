"""Extra ablation: BNMF on raw interaction weights, same networks as run.py."""
import warnings; warnings.filterwarnings("ignore")
import time, numpy as np, pandas as pd
from multiprocessing import Pool
from bench import lfr_overlap, simulate_interactions
from methods import bnmf_raw_interactions
from run import evaluate

def job(cfg):
    exp, x, seed, gen, sim = cfg
    G, truth, mem = lfr_overlap(seed=seed, **gen)
    inter = simulate_interactions(G, mem, seed=seed, **sim)
    t = time.time()
    comms = bnmf_raw_interactions(G, inter, seed=seed)
    onmi, omega = evaluate(G, truth, comms)
    return dict(exp=exp, x=x, seed=seed, method="BNMF (raw interaction weights)", onmi=onmi, omega=omega,
                n_comms=len(comms), true_comms=len(truth), seconds=time.time() - t, error="")

cfgs = [("mu", mu, s, dict(mu=mu, on_frac=0.1), {}) for mu in [0.1,0.2,0.3,0.4,0.5,0.6] for s in range(10)]
cfgs += [("overlap", on, s, dict(mu=0.3, on_frac=on), {}) for on in [0.0,0.1,0.2,0.3,0.4] for s in range(10)]
cfgs += [("signal", p, s, dict(mu=0.3, on_frac=0.1), dict(p_active_out=p)) for p in [0.15,0.3,0.5,0.8] for s in range(10)]
if __name__ == "__main__":
    with Pool(2) as p:
        rows = list(p.imap_unordered(job, cfgs))
    pd.DataFrame(rows).to_csv("results/raw_ablation.csv", index=False)
    print("done", len(rows))
