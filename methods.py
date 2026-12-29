"""Proposed method (interaction weighting of Dev et al. 2014 + Bayesian NMF of
Psorakis et al. 2011), ablations, and baseline wrappers."""
import numpy as np
import networkx as nx
from bench import TYPES


# ---------- Phases 1 and 2: interaction-weighted graph (Dev et al. 2014) ----------
def interaction_matrix(G, inter, alpha=0.5, eps=0.01):
    N = G.number_of_nodes()
    # Phase 1a: normalise counts by the average count of each type
    w_hat = {}
    for name, _, Wt in TYPES:
        counts = inter[name]
        avg = sum(counts.values()) / N if counts else 1.0
        for (u, v), c in counts.items():
            key = (min(u, v), max(u, v))
            w_hat[key] = w_hat.get(key, 0.0) + Wt * c / avg
    for u, v in G.edges():
        key = (min(u, v), max(u, v))
        w_hat[key] = w_hat.get(key, 0.0) + eps
    # Phase 1b: relative interaction from both endpoints' perspectives
    tot = np.zeros(N)
    for (u, v), x in w_hat.items():
        tot[u] += x
        tot[v] += x
    Wd = np.zeros((N, N))
    for (u, v), x in w_hat.items():
        Wd[u, v] = Wd[v, u] = 0.5 * (x / tot[u] + x / tot[v])
    # Phase 2: group behaviour through common neighbours
    nbrs = [list(G.neighbors(u)) for u in range(N)]
    Wm = np.zeros((N, N))
    for m in range(N):
        nb = nbrs[m]
        for i in range(len(nb)):
            a = nb[i]
            for j in range(i + 1, len(nb)):
                b = nb[j]
                val = min(Wd[a, m], Wd[b, m])
                Wm[a, b] += val
                Wm[b, a] += val
    P = alpha * Wd + (1 - alpha) * Wm
    np.fill_diagonal(P, 0.0)
    return P


# ---------- Phase 3: Bayesian NMF with ARD priors (Psorakis et al. 2011) ----------
def bayesian_nmf(V, K0=100, a=5.0, b=2.0, max_iter=1000, tol=1e-5, seed=0):
    rng = np.random.default_rng(seed)
    N = V.shape[0]
    V = V / V[V > 0].mean()          # rescale so typical nonzero weight is ~1
    W = rng.random((N, K0)) + 1e-3
    H = rng.random((K0, N)) + 1e-3
    beta = np.ones(K0)
    ones = np.ones((N, N))
    prev = np.inf
    for it in range(max_iter):
        WH = W @ H + 1e-12
        H = H / (W.T @ ones + beta[:, None] * H) * (W.T @ (V / WH))
        WH = W @ H + 1e-12
        W = W / (ones @ H.T + W * beta[None, :]) * ((V / WH) @ H.T)
        beta = (N + a - 1) / (0.5 * ((W ** 2).sum(0) + (H ** 2).sum(1)) + b)
        if it % 10 == 0:
            WH = W @ H + 1e-12
            # negative log posterior (up to constants)
            obj = (V * np.log((V + 1e-12) / WH) - V + WH).sum() \
                + 0.5 * (beta * ((W ** 2).sum(0) + (H ** 2).sum(1))).sum() \
                - N * np.log(beta).sum() + (b * beta - (a - 1) * np.log(beta)).sum()
            if abs(prev - obj) / (abs(obj) + 1e-12) < tol:
                break
            prev = obj
    keep = (W.max(0) > 1e-6 * W.max()) & (H.max(1) > 1e-6 * H.max())
    return W[:, keep], H[keep, :], it + 1


def memberships_to_communities(W, H, threshold=0.3, min_size=3):
    """Soft memberships pi_ik ~ w_ik * ||h_k||; each user joins every community
    with pi_ik >= threshold and always joins its strongest one."""
    S = W * H.sum(1)[None, :]  # combine both factors' contribution
    pi = S / (S.sum(1, keepdims=True) + 1e-12)
    comms = [[] for _ in range(pi.shape[1])]
    for i in range(pi.shape[0]):
        ks = set(np.where(pi[i] >= threshold)[0]) | {int(np.argmax(pi[i]))}
        for k in ks:
            comms[k].append(i)
    return [c for c in comms if len(c) >= min_size]


def proposed(G, inter, alpha=0.5, seed=0, **kw):
    P = interaction_matrix(G, inter, alpha=alpha)
    W, H, _ = bayesian_nmf(P, seed=seed, **kw)
    return memberships_to_communities(W, H)


def bnmf_structure_only(G, seed=0, **kw):
    A = nx.to_numpy_array(G, nodelist=range(G.number_of_nodes()))
    W, H, _ = bayesian_nmf(A, seed=seed, **kw)
    return memberships_to_communities(W, H)


# ---------- baselines (structure only) ----------
def run_cdlib(name, G, seed=0, K=None):
    from cdlib import algorithms as al
    import random
    random.seed(seed)
    np.random.seed(seed)
    if name == "CPM":
        res = al.kclique(G, k=4)
    elif name == "SLPA":
        res = al.slpa(G, t=21, r=0.1)
    elif name == "DEMON":
        res = al.demon(G, epsilon=0.25, min_com_size=3)
    elif name == "BigCLAM":
        res = al.big_clam(G, dimensions=K, iterations=300, affiliation_method="threshold")
    else:
        raise ValueError(name)
    return [sorted(int(x) for x in c) for c in res.communities if len(c) >= 3]


def bnmf_raw_interactions(G, inter, seed=0, **kw):
    """Ablation: Bayesian NMF on the type-weighted interaction counts alone
    (phase 1a only: no relative normalisation, no group behaviour)."""
    N = G.number_of_nodes()
    V = np.zeros((N, N))
    for name, _, Wt in TYPES:
        counts = inter[name]
        avg = sum(counts.values()) / N if counts else 1.0
        for (u, v), c in counts.items():
            V[u, v] += Wt * c / avg
            V[v, u] += Wt * c / avg
    for u, v in G.edges():
        V[u, v] += 0.01
        V[v, u] += 0.01
    W, H, _ = bayesian_nmf(V, seed=seed, **kw)
    return memberships_to_communities(W, H)
