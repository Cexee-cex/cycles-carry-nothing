"""Verify every number in paper.tex and draw its figures.  Needs numpy, scipy, matplotlib."""
from collections import deque
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import expm
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, maximum_flow
from scipy.stats import poisson

SEED = 2026
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
INK, MUTED, BLUE, CLAY, RULE = "#1F1E1D", "#6B6862", "#2466A8", "#C2603A", "#D9D6CF"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def boundaries(n, edges, tris):
    B1, B2 = np.zeros((n, len(edges))), np.zeros((len(edges), len(tris)))
    index = {e: k for k, e in enumerate(edges)}
    for k, (i, j) in enumerate(edges):
        B1[i, k], B1[j, k] = -1, 1
    for t, (a, b, c) in enumerate(tris):          # a < b < c
        B2[index[a, b], t] = B2[index[b, c], t] = 1
        B2[index[a, c], t] = -1
    assert np.allclose(B1 @ B2, 0)
    return B1, B2


def betti1(B1, B2):
    rank = lambda M: np.linalg.matrix_rank(M) if M.size else 0
    return B1.shape[1] - rank(B1) - rank(B2)


# ---- 1. Hodge decomposition, triangulated annulus
tris, es = [], set()
for i in range(6):
    j = (i + 1) % 6
    for t in ((i, j, 6 + i), (j, 6 + i, 6 + j)):
        tris.append(tuple(sorted(t)))
        es.update(combinations(sorted(t), 2))
edges = sorted(es)
B1, B2 = boundaries(12, edges, tris)
assert (len(edges), len(tris), betti1(B1, B2)) == (24, 12, 1)
rng = np.random.default_rng(SEED)
d = np.zeros(12)
d[0], d[3] = -3, 3
L0p = np.linalg.pinv(B1 @ B1.T)
x_star = B1.T @ L0p @ d
curl = B2 @ rng.normal(0, .45, len(tris))
D1 = B1.T @ B1 + B2 @ B2.T
w, V = np.linalg.eigh(D1)
h = V[:, 0] * np.sign(V[edges.index((0, 1)), 0]) * 3
J = x_star + curl + h
grad = B1.T @ L0p @ (B1 @ J)
curl_part = B2 @ np.linalg.lstsq(B2, J, rcond=None)[0]
harm = J - grad - curl_part
assert np.allclose(grad, x_star) and np.allclose(curl_part, curl) and np.allclose(harm, h)
assert np.allclose(B1 @ harm, 0) and np.allclose(B1 @ curl_part, 0)

ang = np.pi - np.arange(6) * np.pi / 3
pos = np.vstack([2.0 * np.c_[np.cos(ang), np.sin(ang)],
                 1.0 * np.c_[np.cos(ang - np.pi / 6), np.sin(ang - np.pi / 6)]])
fig, axs = plt.subplots(1, 4, figsize=(8.4, 2.5))
for ax, flow, title, col in zip(axs, [J, grad, curl_part, harm],
        ["Any flow", "Gradient: delivers", "Curl: delivers 0", "Harmonic: delivers 0"],
        [INK, BLUE, MUTED, CLAY]):
    for k, (i, j) in enumerate(edges):
        a, b = (pos[i], pos[j]) if flow[k] >= 0 else (pos[j], pos[i])
        ax.plot(*np.c_[a, b], color=RULE, lw=.8, zorder=1)
        if abs(flow[k]) > .03:
            ax.annotate("", xy=a + .72 * (b - a), xytext=a + .28 * (b - a),
                        arrowprops=dict(arrowstyle="-|>", color=col, lw=.4 + .9 * min(abs(flow[k]), 2.4)))
    ax.scatter(*pos.T, s=16, color="white", edgecolor=INK, zorder=3)
    ax.set_title(title, fontsize=9, color=col)
    ax.set_aspect("equal")
    ax.axis("off")
save(fig, "fig1_hodge")

# ---- 2. Cycle rank versus edge connectivity
def edge_connectivity(n, E):
    for k in range(1, len(E) + 1):
        for cut in combinations(range(len(E)), k):
            keep = [e for i, e in enumerate(E) if i not in cut]
            A = np.zeros((n, n))
            for i, j in keep:
                A[i, j] = 1
            if connected_components(csr_matrix(A), directed=False)[0] > 1:
                return k


def bouquet(hub, start):
    E = []
    for r in range(3):
        a, b = start + 2 * r, start + 2 * r + 1
        E += [(hub, a), (a, b), (hub, b)]
    return E


bar = sorted(bouquet(0, 2) + bouquet(1, 8) + [(0, 1)])
assert betti1(*boundaries(14, bar, [])) == 6 and edge_connectivity(14, bar) == 1
K6 = list(combinations(range(6), 2))
assert betti1(*boundaries(6, K6, list(combinations(range(6), 3)))) == 0
assert edge_connectivity(6, K6) == 5

# ---- 3. Poisson link failures and the spectral bound
rng = np.random.default_rng(SEED)
n = 40
E = np.array([e for e in combinations(range(n), 2) if rng.random() < .4])


def lam2(mask):
    L = np.zeros((n, n))
    for i, j in E[mask]:
        L[i, i] += 1
        L[j, j] += 1
        L[i, j] -= 1
        L[j, i] -= 1
    return np.linalg.eigvalsh(L)[1]


l0, gamma, rate = lam2(np.ones(len(E), bool)), 1.0, 1.0
kmax = int(np.floor(l0 - gamma - 1))
assert kmax >= 2
Ts = np.linspace(.5, 14, 10)
bound, emp = poisson.cdf(kmax, rate * Ts), []
for T in Ts:
    good = 0
    for _ in range(400):
        N = min(rng.poisson(rate * T), len(E))
        mask = np.ones(len(E), bool)
        mask[rng.choice(len(E), N, replace=False)] = False
        value = lam2(mask)
        assert N == 0 or value >= l0 - (N + 1) - 1e-8
        good += value >= gamma
    emp.append(good / 400)
assert np.all(np.array(emp) >= bound - .03)
print(f"THM3 n={n} m={len(E)} lambda2={l0:.3f} k={kmax} bound(T=4)={poisson.cdf(kmax,4):.3f} "
      f"bound(T=14)={bound[-1]:.3f} empirical(T=14)={emp[-1]:.3f}")

# ---- 4. Feedback, noise, and SIS demand on the annulus
P = np.outer(V[:, 0], V[:, 0])
kappa = 1.0
A = D1 + kappa * P
mu = min(w[1], kappa)
assert np.isclose(np.linalg.eigvalsh(A)[0], mu)
x0 = rng.normal(0, 1.5, 24)
ts = np.linspace(0, 8, 81)
err = np.array([np.linalg.norm(expm(-A * t) @ (x0 - x_star)) for t in ts])
assert np.all(err <= np.exp(-mu * ts) * err[0] + 1e-9)
# Without damping the harmonic part of x0 survives.
lim = x_star + expm(-D1 * 400) @ (x0 - x_star)
assert np.allclose(lim, x_star + P @ x0)
# Noise: exact OU sampling of the harmonic coordinate (Brownian if kappa = 0).
sig, dt, paths = .4, .1, 4000
u = np.zeros((2, paths))
var = [[0.0], [0.0]]
a = np.exp(-kappa * dt)
for _ in ts[1:]:
    z = rng.normal(size=paths)
    u[0] += sig * np.sqrt(dt) * z
    u[1] = a * u[1] + sig * np.sqrt((1 - a * a) / (2 * kappa)) * z
    for i in (0, 1):
        var[i].append(u[i].var())
var = np.array(var)
assert abs(var[0, -1] / (sig**2 * 8) - 1) < .1
assert abs(var[1, -1] / (sig**2 / (2 * kappa)) - 1) < .1

# SIS demand, one-way coupling into the flow.
Adj = np.zeros((12, 12))
for i, j in edges:
    Adj[i, j] = Adj[j, i] = 1
beta, gam, c = .5, .8, 4.0
G = B1.T @ L0p * c                      # x*(I) = G (I - mean I); G annihilates constants


def rhs(y):
    I, x = y[:12], y[12:]
    dI = beta * (1 - I) * (Adj @ I) - gam * I
    return np.r_[dI, B1.T @ (c * (I - I.mean())) - A @ x]


y = np.r_[np.zeros(12), np.zeros(24)]
y[0] = .9
step, hist, speed = .01, [], 0.0
for k in range(3001):
    I, x = y[:12], y[12:]
    hist.append((k * step, np.linalg.norm(x - G @ I)))
    speed = max(speed, np.linalg.norm(G @ rhs(y)[:12]))
    k1 = rhs(y)
    k2 = rhs(y + step / 2 * k1)
    k3 = rhs(y + step / 2 * k2)
    k4 = rhs(y + step * k3)
    y = y + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
tt, track = np.array(hist).T
assert np.all(track <= np.exp(-mu * tt) * track[0] + speed / mu + 1e-8)
assert track[-1] < 1e-3 and y[:12].min() > .2
print(f"THM2 mu={mu:.4f} lambda+={w[1]:.4f} var_free(8)={var[0,-1]:.3f} var_damped(8)={var[1,-1]:.3f} "
      f"track_max={track.max():.3f} track_bound={speed/mu:.3f} track_end={track[-1]:.1e}")

fig, axs = plt.subplots(1, 3, figsize=(8.4, 2.4))
axs[0].plot(Ts, emp, "o-", color=BLUE, ms=3, label="simulated")
axs[0].plot(Ts, bound, "--", color=CLAY, label="proved lower bound")
axs[0].set(xlabel="horizon T", ylabel="P(spectral gap stays ≥ 1)", ylim=(-.03, 1.06))
axs[1].semilogy(ts, err, color=BLUE, label="error")
axs[1].semilogy(ts, err[0] * np.exp(-mu * ts), "--", color=CLAY, label="bound")
axs[1].set(xlabel="time", ylabel="distance to x*")
axs[2].plot(ts, var[0], color=CLAY, label="no damping")
axs[2].plot(ts, var[1], color=BLUE, label="damped")
axs[2].set(xlabel="time", ylabel="harmonic variance")
for ax in axs:
    ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout()
save(fig, "fig2_dynamics")

# ---- 5. Routing under 40% edge loss
side, CAP = 8, 30
node = lambda r, col: r * side + col
grid = []
for r in range(side):
    for col in range(side):
        if col + 1 < side:
            grid.append((node(r, col), node(r, col + 1)))
        if r + 1 < side:
            grid.append((node(r, col), node(r + 1, col)))
        if r + 1 < side and col + 1 < side:
            grid.append((node(r, col), node(r + 1, col + 1)))
GE, N = np.array(grid), side * side


def demand(rng):
    who = rng.choice(N, 18, replace=False)
    src, snk = who[:6], who[6:]
    need = np.ceil(8 * (1 + rng.pareto(1.8, 12))).clip(max=90).astype(int)
    s, t = np.zeros(N, int), np.zeros(N, int)
    t[snk] = need
    s[src] = need.sum() // 6
    s[src[: need.sum() % 6]] += 1
    return s, t


def max_served(alive, s, t, cap=None):
    M = np.zeros((N + 2, N + 2), np.int32)
    for i, j in GE[alive]:
        M[i, j] = M[j, i] = cap or CAP
    M[N, :N], M[:N, N + 1] = s, t
    return maximum_flow(csr_matrix(M), N, N + 1).flow_value


def min_peak(s, t):
    """Smallest uniform capacity that still serves everything (optimal congestion)."""
    lo, hi = 0, 100 * int(t.sum())
    while hi - lo > 1:
        mid = (lo + hi) // 2
        ok = max_served(np.ones(len(GE), bool), 100 * s, 100 * t, mid) == 100 * t.sum()
        lo, hi = (lo, mid) if ok else (mid, hi)
    return hi / 100


def shortest(alive, s, t, cap=None):
    s, t = s.astype(float), t.astype(float)
    left = np.where(alive, float(cap or CAP), 0.0)   # CAP read at call time
    nbr = [[] for _ in range(N)]
    for k, (i, j) in enumerate(GE):
        nbr[i].append((j, k))
        nbr[j].append((i, k))
    plan, load = [], np.zeros(len(GE))
    while True:
        prev = {v: None for v in np.flatnonzero(s > 0)}
        q, end = deque(prev), None
        while q and end is None:
            v = q.popleft()
            if t[v] > 0:
                end = v
                break
            for u_, k in nbr[v]:
                if left[k] > 1e-9 and u_ not in prev:
                    prev[u_] = (v, k)
                    q.append(u_)
        if end is None:
            return plan, load
        v, path = end, []
        while prev[v] is not None:
            v, k = prev[v]
            path.append(k)
        amt = min([s[v], t[end]] + [left[k] for k in path])
        s[v] -= amt
        t[end] -= amt
        for k in path:
            left[k] -= amt
            load[k] += amt
        plan.append((amt, path))


def decompose(flow, out):
    """Split an acyclic potential flow with net outflow `out` into source-sink paths."""
    flow, out, plan = flow.copy(), out.copy(), []
    nbr = [[] for _ in range(N)]
    for k, (i, j) in enumerate(GE):
        if abs(flow[k]) > 1e-9:
            nbr[i if flow[k] > 0 else j].append((j if flow[k] > 0 else i, k))
    for src in np.flatnonzero(out > 1e-7):
        while out[src] > 1e-7:
            v, path = src, []
            while out[v] > -1e-7 or v == src:
                opts = [(abs(flow[k]), u_, k) for u_, k in nbr[v] if abs(flow[k]) > 1e-9]
                if not opts:
                    break
                _, v, k = max(opts)
                path.append(k)
            if not path or out[v] > -1e-7:
                break
            amt = min([out[src], -out[v]] + [abs(flow[k]) for k in path])
            for k in path:
                flow[k] -= np.sign(flow[k]) * amt
            out[src] -= amt
            out[v] += amt
            plan.append((amt, path))
    return plan


def potential_flow(use, s, t):
    """Minimum-energy (Hodge) flow, balanced separately on each component."""
    idx = np.flatnonzero(use)
    B = np.zeros((N, len(idx)))
    for col, k in enumerate(idx):
        B[GE[k][0], col], B[GE[k][1], col] = -1, 1
    Adj_ = csr_matrix((np.ones(len(idx)), (GE[idx, 0], GE[idx, 1])), shape=(N, N))
    ncomp, lab = connected_components(Adj_, directed=False)
    b = np.zeros(N)
    for q in range(ncomp):
        m = lab == q
        S, D = s[m].sum(), t[m].sum()
        if min(S, D) > 1e-7:
            b[m] = (t[m] / D - s[m] / S) * min(S, D)
    x = np.zeros(len(GE))
    if np.abs(b).sum() > 1e-7:
        x[idx] = B.T @ np.linalg.lstsq(B @ B.T, b, rcond=None)[0]
    return x, -b


def laplacian(alive, s, t):
    """Progressive filling: push the potential flow until an edge saturates, drop it, repeat."""
    s, t = s.astype(float), t.astype(float)
    left = np.where(alive, float(CAP), 0.0)
    plan = []
    for _ in range(len(GE) + 1):
        x, out = potential_flow(left > 1e-7, s, t)
        peak = np.abs(x) > 1e-9
        if not peak.any():
            break
        alpha = min(1.0, (left[peak] / np.abs(x[peak])).min())
        plan += decompose(alpha * x, alpha * out)
        left = np.maximum(left - alpha * np.abs(x), 0)
        s = np.maximum(s - alpha * np.maximum(out, 0), 0)
        t = np.maximum(t - alpha * np.maximum(-out, 0), 0)
    return plan


rng = np.random.default_rng(SEED)
trials, q = 300, 0.4
full = np.ones(len(GE), bool)
res = {k: [] for k in ["maxflow", "short", "lap", "stale_short", "stale_lap", "peak_short", "peak_lap", "peak_opt"]}
for _ in range(trials):
    s, t = demand(rng)
    total = t.sum()
    alive = full.copy()
    alive[rng.choice(len(GE), round(q * len(GE)), replace=False)] = False
    res["maxflow"].append(max_served(alive, s, t) / total)
    for name, router in (("short", lambda *a: shortest(*a)[0]), ("lap", laplacian)):
        res[name].append(sum(a for a, _ in router(alive, s, t)) / total)
        stale = router(full, s, t)                     # planned before the failures
        res["stale_" + name].append(sum(a for a, p in stale if alive[p].all()) / total)
        assert res[name][-1] <= res["maxflow"][-1] + 1e-6
    # No capacities, intact network: busiest edge per unit of demand.
    res["peak_short"].append(shortest(full, s, t, cap=10**9)[1].max() / total)
    res["peak_lap"].append(np.abs(potential_flow(full, s, t)[0]).max() / total)
    res["peak_opt"].append(min_peak(s, t) / total)
    assert res["peak_opt"][-1] <= min(res["peak_lap"][-1], res["peak_short"][-1]) + 1e-9

R = {k: np.array(v) for k, v in res.items()}
unmet = {k: 1 - R[k] for k in ["maxflow", "short", "lap", "stale_short", "stale_lap"]}
print(f"ROUTE grid n={N} m={len(GE)} removed={round(q*len(GE))} trials={trials}")
for k, v in unmet.items():
    print(f"  unmet {k:12s} mean={100*v.mean():.2f}% sd={100*v.std():.2f} "
          f"se={100*v.std()/np.sqrt(trials):.2f}")
print(f"  peak short={R['peak_short'].mean():.4f} lap={R['peak_lap'].mean():.4f} "
      f"reduction={100*(1-R['peak_lap'].mean()/R['peak_short'].mean()):.1f}% "
      f"optimal={R['peak_opt'].mean():.4f}")
assert unmet["stale_lap"].mean() > unmet["stale_short"].mean()
assert unmet["stale_lap"].std() < unmet["stale_short"].std()
print(f"  lap vs short unmet reduction={100*(1-unmet['lap'].mean()/unmet['short'].mean()):.1f}%")

# Capacity sweep: is there any tightness at which the Laplacian router gains 34%?
print("SWEEP cap: unmet % (maxflow, short, lap); lap-vs-short and lap-vs-maxflow reduction")
for cap in (8, 12, 18, 30, 60):
    CAP = cap                                   # read by all three routers
    rng = np.random.default_rng(SEED + 1)
    got = []
    for _ in range(150):
        s, t = demand(rng)
        alive = full.copy()
        alive[rng.choice(len(GE), round(q * len(GE)), replace=False)] = False
        got.append([max_served(alive, s, t)] + [sum(a for a, _ in p_) for p_ in
                   (shortest(alive, s, t)[0], laplacian(alive, s, t))])
        got[-1] = [1 - g / t.sum() for g in got[-1]]
        assert min(got[-1][1:]) >= got[-1][0] - 1e-6
    mf, sp, lp = np.mean(got, axis=0)
    table = {8: (49.05, 49.49, 50.18), 12: (33.83, 34.75, 34.30), 18: (20.27, 21.12, 20.32),
             30: (9.77, 9.98, 9.77), 60: (5.46, 5.46, 5.46)}
    assert np.all(np.abs(100 * np.array([mf, sp, lp]) - table[cap]) <= .006)
    assert 1 - lp / sp < .34 and lp >= mf - 1e-9
    print(f"  {cap:3d}: {100*mf:.2f} {100*sp:.2f} {100*lp:.2f}  "
          f"{100*(1-lp/sp):+.1f}%  {100*(1-lp/mf):+.1f}%")
CAP = 30

# Pin the numbers quoted in paper.tex.
near = lambda a, b, tol: np.all(np.abs(np.array(a) - np.array(b)) <= tol)
assert near([l0, poisson.cdf(kmax, 4)], [5.592, .433], 1e-3) and (kmax, len(E)) == (3, 282)
assert near([var[0, -1], var[1, -1], track.max(), speed / mu], [1.263, .080, 1.921, 2.004], 2e-3)
assert near([100 * unmet[k].mean() for k in unmet], [10.92, 11.27, 10.92, 66.39, 71.98], .006)
assert near([100 * unmet[k].std() for k in unmet], [10.48, 10.63, 10.48, 13.87, 9.44], .006)
assert near([R[k].mean() for k in ("peak_short", "peak_lap", "peak_opt")], [.2039, .0884, .0643], 6e-5)

fig, axs = plt.subplots(1, 2, figsize=(8.4, 2.6), gridspec_kw={"width_ratios": [1.5, 1]})
names = ["ker Δ₁ only", "max-flow", "shortest path", "Laplacian", "stale\nshortest", "stale\nLaplacian"]
vals = [1.0] + [unmet[k].mean() for k in ["maxflow", "short", "lap", "stale_short", "stale_lap"]]
axs[0].bar(names, [100 * v for v in vals], color=[CLAY, INK, MUTED, BLUE, MUTED, BLUE])
for i, v in enumerate(vals):
    axs[0].text(i, 100 * v + 1.5, f"{100*v:.1f}", ha="center", fontsize=8)
axs[0].set(ylabel="unmet demand (%)", ylim=(0, 112))
axs[0].tick_params(axis="x", labelsize=7.5)
axs[1].boxplot([R["peak_short"], R["peak_lap"], R["peak_opt"]], showfliers=False)
axs[1].set_xticks([1, 2, 3], ["shortest\npath", "Laplacian", "optimal"])
axs[1].set(ylabel="busiest edge / total demand")
fig.tight_layout()
save(fig, "fig3_routing")
print("All assertions passed.")
