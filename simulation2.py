# h3_route_deadlines_sim.py
import math, random, time
from dataclasses import dataclass
from bisect import bisect_left
from typing import List, Tuple, Dict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------- Hilbert 2D ----------
def _rot(n, x, y, rx, ry):
    if ry == 0:
        if rx == 1:
            x = n - 1 - x
            y = n - 1 - y
        x, y = y, x
    return x, y

def hilbert_xy2d(order_pow2:int, x:int, y:int) -> int:
    n = 1 << order_pow2
    d = 0
    s = n >> 1
    xx, yy = x, y
    while s > 0:
        rx = 1 if (xx & s) else 0
        ry = 1 if (yy & s) else 0
        d += s * s * ((3 * rx) ^ ry)
        xx, yy = _rot(s, xx, yy, rx, ry)
        s >>= 1
    return d

def hilbert_key_2d(xf: float, yf: float, order_pow2:int=16) -> int:
    eps = 1e-12
    xf = min(max(xf, 0.0), 1.0 - eps)
    yf = min(max(yf, 0.0), 1.0 - eps)
    n = 1 << order_pow2
    xi = int(xf * n); yi = int(yf * n)
    return hilbert_xy2d(order_pow2, xi, yi)

# ---------- Core ----------
@dataclass
class Request:
    rid: int
    x: float
    y: float
    priority: int        # 1 (highest) .. 3
    arrival_time: float  # when it appears
    deadline: float      # absolute latest acceptable time

DEPOT = (0.5, 0.5)
SPEED = 1.0
SERVICE = 0.05

def euclid(a:Tuple[float,float], b:Tuple[float,float]) -> float:
    return math.hypot(a[0]-b[0], a[1]-b[1])

def travel_time(a:Tuple[float,float], b:Tuple[float,float]) -> float:
    return euclid(a,b) / SPEED

def priority_weight(p:int) -> int:
    return {1:4, 2:2, 3:1}.get(p,1)

def compute_etas(route: List[Request], start_time: float = 0.0) -> List[float]:
    etas = []
    if not route: return etas
    t = start_time + travel_time(DEPOT, (route[0].x, route[0].y))
    etas.append(t)
    for i in range(1, len(route)):
        prev = route[i-1]
        t += SERVICE + travel_time((prev.x, prev.y), (route[i].x, route[i].y))
        etas.append(t)
    return etas

def lateness_metrics(route: List[Request], etas: List[float]):
    if not route: return 0.0, 0.0, 0.0
    vals = [priority_weight(r.priority)*max(0.0, eta - r.deadline)
            for r, eta in zip(route, etas)]
    arr = np.array(vals, dtype=float)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95)), float(np.percentile(arr, 99))

def generate_requests_with_deadlines(n=100, interarrival=0.5, seed=2025):
    random.seed(seed); np.random.seed(seed)
    reqs = []
    for i in range(n):
        x, y = float(np.random.rand()), float(np.random.rand())
        p = int(np.random.choice([1,2,3], p=[0.25,0.35,0.40]))
        arrival = i*interarrival + float(np.random.rand())*0.05
        base_dist = euclid((x,y), DEPOT)
        # tight windows for P1 so priority matters
        slack = {1:0.30, 2:0.90, 3:1.80}[p] * (0.9 + 0.2*np.random.rand())
        deadline = arrival + 1.15*base_dist + slack
        reqs.append(Request(i, x, y, p, arrival, deadline))
    return reqs

# ---------- Algorithms ----------
class H3Route:
    def __init__(self, freeze_F=6, k=16, order_pow2=14, warp_alpha=2, mu=50.0):
        self.route=[]; self.sorted_hilbert=[]; self.index_in_route={}
        self.freeze_F=freeze_F; self.k=k; self.order_pow2=order_pow2
        self.warp_alpha=warp_alpha; self.prefix_times=[]; self.mu=mu

    def _warped_key(self, r):
        base = hilbert_key_2d(r.x, r.y, self.order_pow2)
        warp = self.warp_alpha * 10**6 * priority_weight(r.priority)  # urgency warp
        return max(0, base - warp)

    def _insert_sorted_hilbert(self, r, rid_idx):
        key = self._warped_key(r)
        pos = bisect_left(self.sorted_hilbert, (key, -1))
        self.sorted_hilbert.insert(pos, (key, rid_idx))

    def _update_indices_after(self, start, delta):
        for rid, idx in list(self.index_in_route.items()):
            if idx >= start: self.index_in_route[rid] = idx + delta
        for i in range(len(self.sorted_hilbert)):
            key, idx = self.sorted_hilbert[i]
            if idx >= start: self.sorted_hilbert[i] = (key, idx + delta)

    def _candidate_edges_from_neighbors(self, r):
        key = self._warped_key(r)
        pos = bisect_left(self.sorted_hilbert, (key, -1))
        lo, hi = max(0, pos-self.k//2), min(len(self.sorted_hilbert), pos+self.k//2)
        neighbors = self.sorted_hilbert[lo:hi]
        idxs = [route_idx for _, route_idx in neighbors] + [len(self.route)-1]
        return sorted(set(i for i in idxs if i >= -1))

    def _disruption_penalty(self, insert_after_idx):
        return 3.0 if insert_after_idx < self.freeze_F - 1 else 0.0

    def _compute_prefix_etas(self):
        self.prefix_times = compute_etas(self.route, 0.0)

    def _eta_if_inserted_after(self, idx, r):
        if not self.prefix_times and self.route: self._compute_prefix_etas()
        if idx < 0:
            t_prev, prev_pt = 0.0, DEPOT
        else:
            t_prev, prev_pt = self.prefix_times[idx], (self.route[idx].x, self.route[idx].y)
        t_prev += (SERVICE if idx >= 0 else 0.0)
        return t_prev + travel_time(prev_pt, (r.x, r.y))

    def insert(self, r):
        if not self.route:
            self.route.append(r); self.index_in_route[r.rid]=0
            self._insert_sorted_hilbert(r, 0); self._compute_prefix_etas(); return
        self._compute_prefix_etas()
        best_cost, best_pos = float('inf'), len(self.route)-1
        for idx in self._candidate_edges_from_neighbors(r):
            prev_pt = DEPOT if idx<0 else (self.route[idx].x, self.route[idx].y)
            nxt_pt = (self.route[idx+1].x, self.route[idx+1].y) if idx+1 < len(self.route) else None
            add = euclid(prev_pt, (r.x, r.y))
            if nxt_pt is not None: add += euclid((r.x, r.y), nxt_pt) - euclid(prev_pt, nxt_pt)
            dist_term = add
            eta_r = self._eta_if_inserted_after(idx, r)
            late_r = max(0.0, eta_r - r.deadline)
            lateness_term = self.mu * priority_weight(r.priority) * late_r
            cost = dist_term + lateness_term + self._disruption_penalty(idx)
            if cost < best_cost: best_cost, best_pos = cost, idx
        insert_at = best_pos + 1
        self.route.insert(insert_at, r)
        self._update_indices_after(insert_at, +1)
        self.index_in_route[r.rid] = insert_at
        self._insert_sorted_hilbert(r, insert_at)
        # tiny local 2-opt
        n=len(self.route); a=max(0,insert_at-7); b=min(n-1,insert_at+7)
        t0=time.perf_counter(); improved=True
        while improved and (time.perf_counter()-t0)*1000.0<6:
            improved=False
            for i in range(a,b-2):
                for j in range(i+2,b):
                    pA = DEPOT if i==-1 else (self.route[i].x, self.route[i].y)
                    pB = (self.route[i+1].x, self.route[i+1].y)
                    pC = (self.route[j].x, self.route[j].y)
                    pD = (self.route[j+1].x, self.route[j+1].y) if j+1<n else None
                    before = euclid(pA,pB) + (euclid(pC,pD) if pD else 0.0)
                    after  = euclid(pA,pC) + (euclid(pB,pD) if pD else 0.0)
                    if after + 1e-12 < before:
                        self.route[i+1:j+1] = reversed(self.route[i+1:j+1]); improved=True
        self._compute_prefix_etas()

class GreedyNearestInsertion:
    def __init__(self, freeze_F=6):
        self.route=[]; self.freeze_F=freeze_F
    def _delta_distance(self, idx, r):
        prev_pt = DEPOT if idx<0 else (self.route[idx].x, self.route[idx].y)
        nxt_pt = (self.route[idx+1].x, self.route[idx+1].y) if idx+1<len(self.route) else None
        add = euclid(prev_pt, (r.x, r.y))
        if nxt_pt is not None: add += euclid((r.x, r.y), nxt_pt) - euclid(prev_pt, nxt_pt)
        return add
    def insert(self, r):
        if not self.route: self.route.append(r); return
        best_cost, best_pos = float('inf'), len(self.route)-1
        for idx in range(-1,len(self.route)):
            pen = 3.0 if idx < self.freeze_F - 1 else 0.0
            delta = self._delta_distance(idx, r) + pen
            if delta < best_cost: best_cost, best_pos = delta, idx
        self.route.insert(best_pos+1, r)

class FifoAppend:
    def __init__(self): self.route=[]
    def insert(self, r): self.route.append(r)

# ---------- Simulation ----------
def run_with_metrics(reqs, alg, name):
    route_lengths, p50s, p95s, p99s = [], [], [], []
    start = time.perf_counter()
    for r in reqs:
        alg.insert(r)
        rt = alg.route
        if rt:
            rl = euclid(DEPOT,(rt[0].x,rt[0].y))
            for i in range(len(rt)-1):
                rl += euclid((rt[i].x,rt[i].y),(rt[i+1].x,rt[i+1].y))
            etas = compute_etas(rt, 0.0)
            p50,p95,p99 = lateness_metrics(rt, etas)
        else:
            rl=p50=p95=p99=0.0
        route_lengths.append(rl); p50s.append(p50); p95s.append(p95); p99s.append(p99)
    elapsed_ms = (time.perf_counter()-start)*1000.0
    return {"name":name,"route_lengths":route_lengths,"p50":p50s,"p95":p95s,"p99":p99s,
            "time_ms":elapsed_ms,"final_length":route_lengths[-1],
            "final_p50":p50s[-1],"final_p95":p95s[-1],"final_p99":p99s[-1]}

if __name__ == "__main__":
    N=100
    reqs = generate_requests_with_deadlines(N, interarrival=0.5, seed=2025)
    h3   = H3Route(mu=50.0)
    gni  = GreedyNearestInsertion()
    fifo = FifoAppend()
    res_h3 = run_with_metrics(reqs, h3,  "H3-Route (priority-aware, μ=50)")
    res_gn = run_with_metrics(reqs, gni, "Greedy Nearest (distance-only)")
    res_ff = run_with_metrics(reqs, fifo,"FIFO Append (arrival order)")

    summary = pd.DataFrame({
        "Algorithm":[res_h3["name"],res_gn["name"],res_ff["name"]],
        "Final route length":[res_h3["final_length"],res_gn["final_length"],res_ff["final_length"]],
        "Final priority-weighted lateness P50":[res_h3["final_p50"],res_gn["final_p50"],res_ff["final_p50"]],
        "Final priority-weighted lateness P95":[res_h3["final_p95"],res_gn["final_p95"],res_ff["final_p95"]],
        "Final priority-weighted lateness P99":[res_h3["final_p99"],res_gn["final_p99"],res_ff["final_p99"]],
        "Total compute time (ms)":[res_h3["time_ms"],res_gn["time_ms"],res_ff["time_ms"]]
    })
    print("\n=== Summary ===\n", summary.to_string(index=False), "\n")

    x = np.arange(1,N+1)
    plt.figure(); plt.plot(x,res_h3["p50"],label=res_h3["name"]); plt.plot(x,res_gn["p50"],label=res_gn["name"]); plt.plot(x,res_ff["p50"],label=res_ff["name"])
    plt.xlabel("Requests inserted"); plt.ylabel("Priority-weighted lateness P50"); plt.title("P50 lateness"); plt.legend(); plt.show()

    plt.figure(); plt.plot(x,res_h3["p95"],label=res_h3["name"]); plt.plot(x,res_gn["p95"],label=res_gn["name"]); plt.plot(x,res_ff["p95"],label=res_ff["name"])
    plt.xlabel("Requests inserted"); plt.ylabel("Priority-weighted lateness P95"); plt.title("P95 lateness"); plt.legend(); plt.show()

    plt.figure(); plt.plot(x,res_h3["p99"],label=res_h3["name"]); plt.plot(x,res_gn["p99"],label=res_gn["name"]); plt.plot(x,res_ff["p99"],label=res_ff["name"])
    plt.xlabel("Requests inserted"); plt.ylabel("Priority-weighted lateness P99"); plt.title("P99 lateness"); plt.legend(); plt.show()

    summary.to_csv("routing_deadlines_summary.csv", index=False)
