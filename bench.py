"""LFR-style overlapping benchmark with synthetic typed interactions.

Python re-implementation of the main ideas of Lancichinetti & Fortunato (2009):
power-law degrees and community sizes, mixing parameter mu, and a fraction of
overlapping nodes that each belong to `om` communities. On top of the friendship
graph we simulate three interaction types (wall post, photo tag, page like).
"""
import numpy as np
import networkx as nx


def _powerlaw_ints(rng, n, exponent, lo, hi):
    """Sample n integers in [lo, hi] from a discrete power law p(x) ~ x^-exponent."""
    xs = np.arange(lo, hi + 1)
    p = xs.astype(float) ** (-exponent)
    p /= p.sum()
    return rng.choice(xs, size=n, p=p)


def lfr_overlap(N=500, k_avg=15, k_max=40, tau1=2.5, tau2=1.5, mu=0.3,
                min_c=15, max_c=50, on_frac=0.1, om=2, seed=0):
    rng = np.random.default_rng(seed)
    # degrees with roughly the requested mean (shift lower bound until mean fits)
    lo = 2
    while True:
        deg = _powerlaw_ints(rng, N, tau1, lo, k_max)
        if deg.mean() >= k_avg or lo >= k_max:
            break
        lo += 1
    n_over = int(round(on_frac * N))
    over_nodes = rng.choice(N, size=n_over, replace=False)
    memberships_needed = N + n_over * (om - 1)

    # community sizes summing to the number of membership slots
    sizes = []
    while sum(sizes) < memberships_needed:
        s = int(_powerlaw_ints(rng, 1, tau2, min_c, max_c)[0])
        rest = memberships_needed - sum(sizes)
        if s >= rest:
            if rest >= min_c:
                sizes.append(rest)
            else:  # spread a too-small remainder over the smallest communities
                for _ in range(rest):
                    sizes[int(np.argmin(sizes))] += 1
            break
        sizes.append(s)
    C = len(sizes)

    # assign nodes to communities: each node needs 1 (or om) distinct communities
    node_slots = np.ones(N, dtype=int)
    node_slots[over_nodes] = om
    comms = [set() for _ in range(C)]
    free = np.array(sizes, dtype=int)
    # overlapping nodes first (they need several distinct communities), then by degree
    order = sorted(range(N), key=lambda u: (-node_slots[u], -deg[u]))
    for u in order:
        need = node_slots[u]
        cand = [c for c in range(C) if free[c] > 0]
        weights = free[cand].astype(float)
        chosen = rng.choice(cand, size=min(need, len(cand)), replace=False, p=weights / weights.sum())
        for c in chosen:
            comms[c].add(int(u))
            free[c] -= 1
    member_of = [[] for _ in range(N)]
    for c, s in enumerate(comms):
        for u in s:
            member_of[u].append(c)

    G = nx.Graph()
    G.add_nodes_from(range(N))
    # internal edges: each node splits (1-mu)*k equally among its communities
    for c, s in enumerate(comms):
        s = list(s)
        stubs = []
        for u in s:
            kin = (1 - mu) * deg[u] / len(member_of[u])
            kin = int(np.floor(kin) + (rng.random() < kin - np.floor(kin)))
            kin = min(kin, len(s) - 1)
            stubs += [u] * kin
        rng.shuffle(stubs)
        for a, b in zip(stubs[::2], stubs[1::2]):
            if a != b:
                G.add_edge(int(a), int(b))
    # external edges: mu*k stubs, paired only between nodes sharing no community
    stubs = []
    for u in range(N):
        kout = mu * deg[u]
        kout = int(np.floor(kout) + (rng.random() < kout - np.floor(kout)))
        stubs += [u] * kout
    rng.shuffle(stubs)
    stubs = list(stubs)
    tries = 0
    while len(stubs) > 1 and tries < 20 * len(stubs) + 1000:
        tries += 1
        i, j = rng.choice(len(stubs), size=2, replace=False)
        a, b = stubs[i], stubs[j]
        if a != b and not (set(member_of[a]) & set(member_of[b])) and not G.has_edge(a, b):
            G.add_edge(int(a), int(b))
            for idx in sorted((i, j), reverse=True):
                stubs.pop(idx)
    truth = [sorted(s) for s in comms]
    return G, truth, member_of


# interaction types: (name, Poisson rate on an active tie, type weight W_t)
TYPES = [("wall_post", 2.0, 0.4), ("photo_tag", 1.5, 0.3), ("page_like", 4.0, 0.3)]


def simulate_interactions(G, member_of, p_active_in=0.8, p_active_out=0.15,
                          background=0.1, seed=0):
    """Return dict type -> {(u,v): count}. A tie is 'active' with probability
    p_active_in if u and v share a community, else p_active_out. Active ties draw
    counts from Poisson(rate); inactive ties from Poisson(background)."""
    rng = np.random.default_rng(seed + 10_000)
    inter = {t[0]: {} for t in TYPES}
    for u, v in G.edges():
        shared = bool(set(member_of[u]) & set(member_of[v]))
        active = rng.random() < (p_active_in if shared else p_active_out)
        for name, rate, _ in TYPES:
            c = rng.poisson(rate if active else background)
            if c:
                inter[name][(u, v)] = c
    return inter
