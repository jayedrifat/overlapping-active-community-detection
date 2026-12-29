"""Run all experiments; writes results/raw.csv (one row per method x network)."""
import sys, time, json, warnings, itertools, os
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from multiprocessing import Pool
from bench import lfr_overlap, simulate_interactions
from methods import proposed, bnmf_structure_only, run_cdlib
from cdlib import NodeClustering, evaluation as ev

BASELINES = ["CPM", "SLPA", "DEMON", "BigCLAM"]

def complete(comms, N):
    """Add each uncovered node as a singleton so all methods cover the same nodes."""
    seen = set(x for c in comms for x in c)
    return [list(c) for c in comms] + [[u] for u in range(N) if u not in seen]

def evaluate(G, truth, comms):
    N = G.number_of_nodes()
    T = NodeClustering(complete(truth, N), G, "t", overlap=True)
    C = NodeClustering(complete(comms, N), G, "c", overlap=True)
    return (ev.overlapping_normalized_mutual_information_MGH(T, C).score,
            ev.omega(T, C).score)

def job(cfg):
    exp, x, seed, gen, sim, methods = cfg
    G, truth, mem = lfr_overlap(seed=seed, **gen)
    inter = simulate_interactions(G, mem, seed=seed, **sim)
    N = G.number_of_nodes()
    mu_real = float(np.mean([sum(1 for v in G[u] if not set(mem[u]) & set(mem[v])) / max(1, G.degree(u)) for u in G]))
    rows = []
    for m in methods:
        t = time.time()
        try:
            if m.startswith("Proposed"):
                alpha = float(m.split("=")[1]) if "=" in m else 0.5
                comms = proposed(G, inter, alpha=alpha, seed=seed)
            elif m == "BNMF (structure only)":
                comms = bnmf_structure_only(G, seed=seed)
            else:
                comms = run_cdlib(m, G, seed=seed, K=len(truth))
            onmi, omega = evaluate(G, truth, comms)
            err = ""
        except Exception as e:
            comms, onmi, omega, err = [], np.nan, np.nan, repr(e)[:200]
        rows.append(dict(exp=exp, x=x, seed=seed, method=m, onmi=onmi, omega=omega,
                         n_comms=len(comms), true_comms=len(truth), mu_real=mu_real,
                         seconds=time.time() - t, error=err))
    return rows

MAIN = ["Proposed", "BNMF (structure only)"] + BASELINES
SEEDS = range(10)
cfgs = []
for mu in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]:
    for s in SEEDS:
        cfgs.append(("mu", mu, s, dict(mu=mu, on_frac=0.1), {}, MAIN))
for on in [0.0, 0.1, 0.2, 0.3, 0.4]:
    for s in SEEDS:
        cfgs.append(("overlap", on, s, dict(mu=0.3, on_frac=on), {}, MAIN))
for pout in [0.15, 0.3, 0.5, 0.8]:
    for s in SEEDS:
        cfgs.append(("signal", pout, s, dict(mu=0.3, on_frac=0.1), dict(p_active_out=pout), ["Proposed", "BNMF (structure only)"]))
for s in SEEDS:
    cfgs.append(("alpha", 0, s, dict(mu=0.3, on_frac=0.1), {},
                 [f"Proposed a={a}" for a in [0.0, 0.25, 0.5, 0.75, 1.0]]))

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    out = []
    with Pool(2) as p:
        for i, rows in enumerate(p.imap_unordered(job, cfgs)):
            out += rows
            if i % 20 == 0:
                print(i, "/", len(cfgs), flush=True)
                pd.DataFrame(out).to_csv("results/raw.csv", index=False)
    pd.DataFrame(out).to_csv("results/raw.csv", index=False)
    print("done", len(out))
