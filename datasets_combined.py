import time
import random
import math
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import csv
import re

# Load Twitter Graph
G = nx.Graph()
with open("twitter_larger.tsv") as f:
    reader = csv.reader(f, delimiter="\t")
    for row in reader:
        if len(row) < 3:
            continue
        author = row[1]
        text = row[2]
        mentions = set(re.findall(r'@([A-Za-z0-9_]+)', text))
        for m in mentions:
            if m != author:
                G.add_edge(author, m)

largest_cc = max(nx.connected_components(G), key=len)
G = G.subgraph(largest_cc).copy()
nodes = list(G.nodes())
node_to_idx = {v: i for i, v in enumerate(nodes)}
print(f"Twitter GCC: |V|={len(nodes)}, |E|={G.number_of_edges()}")

# Load Email-Eu-core

print("Loading Email-Eu-core...")
G_email = nx.read_edgelist("email-Eu-core.txt", nodetype=int)
G_email = G_email.to_undirected()
G_email.remove_edges_from(nx.selfloop_edges(G_email))

largest_email = max(nx.connected_components(G_email), key=len)
G_email = G_email.subgraph(largest_email).copy()
print(f"Email-Eu-core GCC: |V|={G_email.number_of_nodes()}, |E|={G_email.number_of_edges()}")

# Utilities
def bfs_distances_to_landmark(G, landmark):
    return nx.single_source_shortest_path_length(G, landmark)

def compute_landmark_matrix(G, landmarks, node_to_idx):
    d = len(landmarks)
    n = len(node_to_idx)
    D = np.full((d, n), np.inf, dtype=np.float32)
    for i, u in enumerate(landmarks):
        dist_dict = bfs_distances_to_landmark(G, u)
        for v, dist in dist_dict.items():
            D[i, node_to_idx[v]] = dist
    return D

def estimate_distance_upper(D, node_to_idx, s, t):
    ds = D[:, node_to_idx[s]]
    dt = D[:, node_to_idx[t]]
    return float(np.min(ds + dt))

# Landmark selection
def pick_landmarks_random(nodes, d, rng_py):
    return rng_py.sample(nodes, d)

def pick_landmarks_degree_biased(G, nodes, d, rng_np, excluded=None):
    if excluded is None:
        cand = nodes
    else:
        excluded = set(excluded)
        cand = [v for v in nodes if v not in excluded]

    degrees = np.array([G.degree(v) for v in cand], dtype=float)
    probs = degrees / degrees.sum() if degrees.sum() > 0 else np.full(len(cand), 1/len(cand))
    idxs = rng_np.choice(len(cand), size=d, replace=False, p=probs)
    return [cand[i] for i in idxs]

def compute_approx_betweenness(G, k_samples=256, seed=42):
    print(f"Computing betweenness (k={k_samples})...")
    return nx.betweenness_centrality(G, k=k_samples, seed=seed, normalized=True)

def pick_landmarks_betweenness_seeded(G, nodes, d, betw_scores, rng_np, betw_fraction=0.25):
    k = max(1, int(d * betw_fraction))
    top = sorted(nodes, key=lambda v: betw_scores[v], reverse=True)[:k]
    remain = pick_landmarks_degree_biased(G, nodes, d-k, rng_np, excluded=top)
    return top + remain

# Evaluation
def sample_node_pairs(nodes, num_pairs, rng_py):
    pairs = set()
    while len(pairs) < num_pairs:
        s, t = rng_py.choice(nodes), rng_py.choice(nodes)
        if s != t:
            if s > t: s, t = t, s
            pairs.add((s, t))
    return list(pairs)

def compute_true_distances(G, pairs):
    return np.array([nx.shortest_path_length(G, s, t) for s, t in pairs], dtype=float)

def evaluate_strategy(G, node_to_idx, pairs, true_dist,
                      strategy, d_values, betw_scores=None,
                      global_seed=42, repeats=5):

    results = []
    for d in d_values:
        for r in range(repeats):
            seed = global_seed + d*13 + r*1000
            rng_py = random.Random(seed)
            rng_np = np.random.default_rng(seed)

            # pick landmarks
            if strategy == "random":
                L = pick_landmarks_random(list(G.nodes()), d, rng_py)
            elif strategy == "degree":
                L = pick_landmarks_degree_biased(G, list(G.nodes()), d, rng_np)
            elif strategy == "betw-seeded":
                L = pick_landmarks_betweenness_seeded(G, list(G.nodes()), d, betw_scores, rng_np)

            # offline
            t0 = time.perf_counter()
            D = compute_landmark_matrix(G, L, node_to_idx)
            off_t = time.perf_counter() - t0

            # online
            est = np.zeros(len(pairs))
            t0 = time.perf_counter()
            for i,(s,t) in enumerate(pairs):
                est[i] = estimate_distance_upper(D, node_to_idx, s, t)
            qtime = (time.perf_counter()-t0)/len(pairs)*1000

            abs_err = np.abs(est - true_dist)
            rel_err = abs_err / true_dist

            results.append(dict(
                dataset=None,
                strategy=strategy,
                d=d,
                run=r,
                MRE=rel_err.mean(),
                coverage=float(np.mean(est == true_dist)),
                query_time_ms=qtime
            ))
    return results

def run_dataset_experiment(G, name, D_VALUES, NUM_PAIRS, GLOBAL_SEED):
    nodes = list(G.nodes())
    node_to_idx = {v: i for i, v in enumerate(nodes)}

    rng = random.Random(GLOBAL_SEED)
    pairs = sample_node_pairs(nodes, NUM_PAIRS, rng)
    true_dist = compute_true_distances(G, pairs)

    betw = compute_approx_betweenness(G, 128, GLOBAL_SEED)

    all_results = []
    for strat, offset in [("random",0), ("degree",100), ("betw-seeded",200)]:
        res = evaluate_strategy(G, node_to_idx, pairs, true_dist,
                                strat, D_VALUES, betw, GLOBAL_SEED+offset)
        for r in res:
            r["dataset"] = name
        all_results += res

    df = pd.DataFrame(all_results)

    summary = df.groupby(["dataset","strategy","d"]).agg(
        MRE_mean=("MRE","mean"),
        MRE_std=("MRE","std"),
        coverage_mean=("coverage","mean"),
        coverage_std=("coverage","std")
    ).reset_index()

    q = df.groupby(["dataset","strategy","d"]).agg(
        query_time_mean=("query_time_ms","mean"),
        query_time_std=("query_time_ms","std")
    ).reset_index()

    return summary, q

# L/U histogram functions

def compute_LU_ratios_for_strategy(G, strategy_name, d, NUM_PAIRS, seed, betw_scores=None):
    nodes = list(G.nodes())
    node_to_idx = {v: i for i, v in enumerate(nodes)}
    rng_py = random.Random(seed)
    rng_np = np.random.default_rng(seed)
    pairs = sample_node_pairs(nodes, NUM_PAIRS, rng_py)
    true_dist = compute_true_distances(G, pairs)

    if strategy_name=="random":
        L = pick_landmarks_random(nodes, d, rng_py)
    elif strategy_name=="degree":
        L = pick_landmarks_degree_biased(G, nodes, d, rng_np)
    else:
        L = pick_landmarks_betweenness_seeded(G, nodes, d, betw_scores, rng_np)

    D = compute_landmark_matrix(G, L, node_to_idx)
    ratios=[]
    for (s,t) in pairs:
        ds=D[:,node_to_idx[s]]
        dt=D[:,node_to_idx[t]]
        U=float(np.min(ds+dt))
        Lb=float(np.max(np.abs(ds-dt)))
        if U>0: ratios.append(Lb/U)
    return ratios

def plot_LU_histograms(G_tw,G_email,D_VALUES,NUM_PAIRS,SEED):
    dmax=max(D_VALUES)
    betw_tw=compute_approx_betweenness(G_tw,64,SEED)
    betw_em=compute_approx_betweenness(G_email,64,SEED)

    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,(G,name,betw) in zip(axes,[ (G_tw,"Twitter",betw_tw),
                                      (G_email,"Email-Eu-core",betw_em) ]):

        for strat in ["random","degree","betw-seeded"]:
            ratios = compute_LU_ratios_for_strategy(G,strat,dmax,NUM_PAIRS,SEED+10,betw)
            ax.hist(ratios,bins=np.linspace(0.1,1,19),alpha=0.6,label=strat)

        ax.set_title(name)
        ax.set_xlabel("L/U")
        ax.set_ylabel("Count")

    axes[1].legend()
    plt.tight_layout()
    plt.savefig("LU_ratio_histograms.png",dpi=300)
    plt.show()

# MAIN

if __name__ == "__main__":
    D_VALUES = [8,16,32]
    NUM_PAIRS = 500
    SEED = 42

    # run datasets
    summary_tw, q_tw = run_dataset_experiment(G,"Twitter",D_VALUES,NUM_PAIRS,SEED)

    print("Loading Facebook...")
    G_fb = nx.read_edgelist("facebook_combined.txt", nodetype=int)
    G_fb = G_fb.to_undirected()
    G_fb.remove_edges_from(nx.selfloop_edges(G_fb))
    G_fb = G_fb.subgraph(max(nx.connected_components(G_fb), key=len)).copy()
    summary_fb, q_fb = run_dataset_experiment(G_fb,"Facebook",D_VALUES,NUM_PAIRS,SEED)

    summary_email, q_email = run_dataset_experiment(G_email,"Email-Eu-core",D_VALUES,NUM_PAIRS,SEED)

    # TABLES 

    all_summ = pd.concat([summary_fb, summary_tw, summary_email], ignore_index=True)
    all_q = pd.concat([q_fb, q_tw, q_email], ignore_index=True)

    datasets = ["Facebook","Twitter","Email-Eu-core"]
    strategies = ["random","degree","betw-seeded"]

    print("\n========================= TABLES =========================")

    for d in D_VALUES:
        print(f"\n\n d = {d} ")

        # --- MRE TABLE ---
        mre = (all_summ[all_summ["d"]==d]
               .pivot(index="strategy",columns="dataset",values="MRE_mean")
               .reindex(index=strategies,columns=datasets))
        print("\nMRE TABLE:")
        print(mre.round(4))
        print("\nLaTeX MRE:")
        print(mre.round(4).to_latex())

        # --- COVERAGE TABLE ---
        cov = (all_summ[all_summ["d"]==d]
               .pivot(index="strategy",columns="dataset",values="coverage_mean")
               .reindex(index=strategies,columns=datasets))
        print("\nCOVERAGE TABLE:")
        print(cov.round(4))
        print("\nLaTeX Coverage:")
        print(cov.round(4).to_latex())

        # --- QUERY TIME TABLE ---
        qt = (all_q[all_q["d"]==d]
              .pivot(index="strategy",columns="dataset",values="query_time_mean")
              .reindex(index=strategies,columns=datasets))
        print("\nQUERY TIME TABLE:")
        print(qt.round(6))
        print("\nLaTeX Query Time:")
        print(qt.round(6).to_latex())

    # PLOTS
    # Distance distributions
    dataset_graphs={"Facebook":G_fb,"Twitter":G,"Email-Eu-core":G_email}

    # Multi-panel MRE
    fig,axes=plt.subplots(1,3,figsize=(18,4),sharey=True)
    for ax,ds in zip(axes,datasets):
        sub=all_summ[all_summ["dataset"]==ds]
        for strat in strategies:
            s=sub[sub["strategy"]==strat].sort_values("d")
            ax.plot(s["d"],s["MRE_mean"],marker="o",label=strat)
        ax.set_title(ds)
        ax.set_xscale("log",base=2)
        ax.set_xticks([8,16,32])
        ax.set_xticklabels(["$2^3$","$2^4$","$2^5$"])
        ax.grid(alpha=0.3)
        ax.set_xlabel("Landmarks d")
    axes[0].set_ylabel("MRE")
    axes[-1].legend()
    plt.tight_layout()
    plt.savefig("figure3_multi_panel_mre.png",dpi=300)
    plt.show()

    # L/U histogram
    plot_LU_histograms(G, G_email, D_VALUES, NUM_PAIRS=300, SEED=SEED)