"""Analyse the 221-user Facebook interaction dataset (input.txt, from Dev et al. 2014).
No ground-truth labels are available, so we report unsupervised measures."""
import sys, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, networkx as nx
from collections import defaultdict
import bench
from methods import interaction_matrix, bayesian_nmf, memberships_to_communities, bnmf_structure_only, run_cdlib
from cdlib import NodeClustering, evaluation as ev
from networkx.algorithms.community import modularity

lines = open(sys.argv[1]).read().split("\n")
N0, E0 = int(lines[0]), int(lines[1])
raw = [l.split() for l in lines[2:] if l.strip()]
counts = defaultdict(lambda: np.zeros(3, int))
dups = 0; selfloops = 0
for r in raw:
    u, v = int(r[0]) - 1, int(r[1]) - 1
    if u == v: selfloops += 1; continue
    key = (min(u, v), max(u, v))
    if key in counts: dups += 1
    counts[key] += np.array(list(map(int, r[2:5])))
G = nx.Graph(); G.add_nodes_from(range(N0)); G.add_edges_from(counts)
inter = {name: {} for name, _, _ in bench.TYPES}
for (u, v), c in counts.items():
    for (name, _, _), x in zip(bench.TYPES, c):
        if x: inter[name][(u, v)] = int(x)
iso = [u for u in G if G.degree(u) == 0]
info = dict(rows=len(raw), declared_edges=E0, unique_edges=G.number_of_edges(), duplicate_rows=dups,
            self_loops=selfloops, nodes=N0, isolated=len(iso), components=nx.number_connected_components(G.subgraph([u for u in G if G.degree(u)>0])),
            totals=dict(zip([t[0] for t in bench.TYPES], np.sum(list(counts.values()), axis=0).tolist())),
            mean_degree=2*G.number_of_edges()/N0)
# interaction strength per edge for the "activeness" measure (phase-1 raw score, no eps)
w_raw = {}
avg = {name: sum(inter[name].values())/N0 for name,_,_ in bench.TYPES}
for (u,v), c in counts.items():
    w_raw[(u,v)] = sum(W*x/avg[name] for (name,_,W), x in zip(bench.TYPES, c))
Wtot = sum(w_raw.values())
Gw = nx.Graph()
Gw.add_nodes_from(G)
for (u,v),x in w_raw.items(): Gw.add_edge(u,v,weight=x)

def describe(comms):
    comms = [c for c in comms if len(c) >= 3]
    member = defaultdict(set)
    for k,c in enumerate(comms):
        for x in c: member[x].add(k)
    shared = lambda u,v: bool(member[u] & member[v])
    intra_w = sum(x for (u,v),x in w_raw.items() if shared(u,v)) / Wtot
    intra_e = sum(1 for (u,v) in counts if shared(u,v)) / len(counts)
    # greedy (largest community) allocation for modularity, as in Psorakis et al.
    part = {}
    sizes = {k: len(c) for k,c in enumerate(comms)}
    for x in G:
        part[x] = max(member[x], key=lambda k: sizes[k]) if member[x] else -1 - x
    groups = defaultdict(set)
    for x,k in part.items(): groups[k].add(x)
    Q = modularity(G, groups.values()); Qw = modularity(Gw, groups.values(), weight="weight")
    return dict(n_comms=len(comms), covered=len(member), overlapping=sum(len(s)>1 for s in member.values()),
                size_median=float(np.median([len(c) for c in comms])) if comms else 0,
                size_max=max([len(c) for c in comms]) if comms else 0,
                intra_interaction_share=intra_w, intra_edge_share=intra_e, Q=Q, Q_weighted=Qw), comms

out = {"data": info, "methods": {}}
runs = {}
for seed in range(10):
    P = interaction_matrix(G, inter, alpha=0.5)
    W, H, it = bayesian_nmf(P, K0=N0, seed=seed)
    runs.setdefault("Proposed", []).append(memberships_to_communities(W, H))
    A = nx.to_numpy_array(G, nodelist=range(N0))
    W2, H2, _ = bayesian_nmf(A, K0=N0, seed=seed)
    runs.setdefault("BNMF (structure only)", []).append(memberships_to_communities(W2, H2))
    for m in ["SLPA", "DEMON", "CPM"]:
        if m in ("DEMON","CPM") and seed > 0: continue  # deterministic
        runs.setdefault(m, []).append(run_cdlib(m, G, seed=seed))
for m, rs in runs.items():
    ds = [describe(c)[0] for c in rs]
    out["methods"][m] = {k: (float(np.mean([d[k] for d in ds])), float(np.std([d[k] for d in ds]))) for k in ds[0]}
    out["methods"][m]["runs"] = len(rs)
# how different are interaction-aware and structure-only covers? (ONMI between them, seed-matched)
def onmi(a, b):
    comp = lambda c: [list(x) for x in c] + [[u] for u in range(N0) if u not in {y for x in c for y in x}]
    return ev.overlapping_normalized_mutual_information_MGH(NodeClustering(comp(a), G, "a", overlap=True), NodeClustering(comp(b), G, "b", overlap=True)).score
out["agreement_proposed_vs_structure"] = float(np.mean([onmi(a,b) for a,b in zip(runs["Proposed"], runs["BNMF (structure only)"])]))
out["stability_proposed"] = float(np.mean([onmi(runs["Proposed"][i], runs["Proposed"][j]) for i in range(10) for j in range(i+1,10)]))
json.dump(out, open("results/facebook.json","w"), indent=1)
print(json.dumps(out, indent=1))
