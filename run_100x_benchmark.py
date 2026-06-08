#!/usr/bin/env python3
"""
Benchmark com 100 execuções: ASAHIRO (Max d-Club) + TSP com Prazos + MCT (Max Clique)
Gera análise estatística (média, mediana, desvio padrão, quartis) e gráficos separados.

Melhores soluções conhecidas extraídas de:
  Clique: https://iridia.ulb.ac.be/~fmascia/maximum_clique/DIMACS-benchmark
  TSP:    https://raw.githubusercontent.com/mastqe/tsplib/refs/heads/master/solutions
"""

import os, sys, csv, time, json, math, subprocess, platform, socket
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import multiprocessing as mp
from collections import defaultdict

# ── Caminhos ───────────────────────────────────────────────────────────────────
TCC_DIR     = Path(__file__).parent
ASAHIRO_DIR = TCC_DIR / "ASAHIRO"
TSP_DIR     = TCC_DIR / "TSP"
MCT_DIR     = TCC_DIR / "MCT_CPP"

sys.path.insert(0, str(ASAHIRO_DIR))
sys.path.insert(0, str(TSP_DIR))

from star import findstar, refindstar, parse_dimacs, DIMACS_KNOWN
from star import _arm_timeout, _disarm_timeout
import star as _star_mod
_TimeoutError = _star_mod._TimeoutError

from tsp_with_deadlines import TSPWithDeadlines
from run_experiments import (load_tsplib, generate_feasible_deadlines,
                              INSTANCES as TSP_INSTANCES,
                              TIGHTNESS, SEED, run_with_timeout)

# ── Constantes ─────────────────────────────────────────────────────────────────
N_RUNS          = 100
PREFIX          = "bench100x"
D_VALUES        = [2, 3, 4]
TSP_K_VALUES    = [3, 5, 7, 10, 11]
ASAHIRO_TIMEOUT = 300
MCT_TIMEOUT_S   = 30
TSP_TIMEOUT_S   = 300

# ── Melhores soluções conhecidas (extraídas de fontes autoritativas) ───────────
# Clique: https://iridia.ulb.ac.be/~fmascia/maximum_clique/DIMACS-benchmark
DIMACS_BEST_KNOWN = {
    "C125.9": 34, "C250.9": 44, "C500.9": 57, "C1000.9": 68, "C2000.9": 80,
    "DSJC1000_5": 15, "DSJC500_5": 13, "C2000.5": 16, "C4000.5": 18,
    "MANN_a27": 126, "MANN_a45": 345, "MANN_a81": 1100,
    "brock200_2": 12, "brock200_4": 17, "brock400_2": 29, "brock400_4": 33,
    "brock800_2": 24, "brock800_4": 26,
    "gen200_p0.9_44": 44, "gen200_p0.9_55": 55,
    "gen400_p0.9_55": 55, "gen400_p0.9_65": 65, "gen400_p0.9_75": 75,
    "hamming10-4": 40, "hamming8-4": 16,
    "keller4": 11, "keller5": 27, "keller6": 59,
    "p_hat300-1": 8,  "p_hat300-2": 25, "p_hat300-3": 36,
    "p_hat700-1": 11, "p_hat700-2": 44, "p_hat700-3": 62,
    "p_hat1500-1": 12, "p_hat1500-2": 65, "p_hat1500-3": 94,
}
# Mescla com DIMACS_KNOWN de star.py (a fonte web tem prioridade para chaves sobrepostas)
MCT_KNOWN = {**DIMACS_KNOWN, **DIMACS_BEST_KNOWN}

# Soluções ótimas TSP: https://raw.githubusercontent.com/mastqe/tsplib/refs/heads/master/solutions
TSP_OPTIMAL = {
    "a280": 2579, "ali535": 202339, "att48": 10628, "att532": 27686,
    "bayg29": 1610, "bays29": 2020, "berlin52": 7542, "bier127": 118282,
    "brazil58": 25395, "burma14": 3323, "ch130": 6110, "ch150": 6528,
    "eil51": 426, "eil76": 538, "eil101": 629, "fri26": 937,
    "gr17": 2085, "gr21": 2707, "gr24": 1272, "gr48": 5046,
    "gr96": 55209, "gr120": 6942, "hk48": 11461,
    "kroa100": 21282, "krob100": 22141, "kroc100": 20749,
    "lin105": 14379, "lin318": 42029,
    "pr76": 108159, "pr107": 44303, "pr124": 59030,
    "rat99": 1211, "rat195": 2323, "rd100": 7910,
    "st70": 675, "swiss42": 1273, "tsp225": 3916,
    "ulysses16": 6859, "ulysses22": 7013,
}

# Combinações TSP que completaram de forma confiável na execução de referência 5×
TSP_KNOWN_OK = {
    ("burma14",  3), ("burma14",  5), ("burma14",  7), ("burma14", 10), ("burma14", 11),
    ("bayg29",   3), ("bayg29",   5), ("bayg29",   7), ("bayg29",  10),
    ("att48",    3), ("att48",    5), ("att48",    7),
    ("eil51",    3), ("eil51",    5), ("eil51",    7),
    ("berlin52", 3), ("berlin52", 5), ("berlin52", 7),
    ("eil76",    3), ("eil76",    5),
    ("bier127",  3),
    ("ch130",    3),
}

# ── Paleta de cores ────────────────────────────────────────────────────────────
COLORS = {
    "FindStar":   "#2563eb",
    "ReFindStar": "#dc2626",
    "TSP":        "#16a34a",
    "MCT":        "#9333ea",
}
D_COLORS = {2: "#f59e0b", 3: "#3b82f6", 4: "#10b981"}
K_COLORS = {3: "#0ea5e9", 5: "#f59e0b", 7: "#ef4444", 10: "#8b5cf6", 11: "#14b8a6"}


# ══════════════════════════════════════════════════════════════════════════════
# ESPECIFICAÇÕES DA MÁQUINA
# ══════════════════════════════════════════════════════════════════════════════

def collect_machine_specs() -> dict:
    import subprocess, platform, os
    specs = {
        "hostname":  socket.gethostname(),
        "os":        platform.platform(),
        "python":    platform.python_version(),
        "cpu_model": "",
        "cpu_cores_physical": 0,
        "cpu_cores_logical":  0,
        "cpu_freq_max_mhz":   0.0,
        "ram_total_gb":       0.0,
        "ram_available_gb":   0.0,
        "numpy_version":      np.__version__,
        "benchmark_date":     time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_runs":             N_RUNS,
    }

    try:
        lscpu = subprocess.check_output(["lscpu"], text=True)
        for line in lscpu.splitlines():
            if "Nome do modelo" in line or "Model name" in line:
                specs["cpu_model"] = line.split(":", 1)[1].strip()
            elif line.startswith("Núcleo(s) por soquete") or line.startswith("Core(s) per socket"):
                specs["cpu_cores_physical"] = int(line.split(":", 1)[1].strip())
            elif line.startswith("CPU(s):"):
                specs["cpu_cores_logical"] = int(line.split(":", 1)[1].strip())
            elif "CPU MHz máx" in line or "CPU max MHz" in line:
                val = line.split(":", 1)[1].strip().replace(",", ".")
                specs["cpu_freq_max_mhz"] = float(val)
            elif "cache de L3" in line or "L3 cache" in line:
                specs["l3_cache"] = line.split(":", 1)[1].strip()
    except Exception:
        pass

    try:
        meminfo = open("/proc/meminfo").read()
        for line in meminfo.splitlines():
            if line.startswith("MemTotal:"):
                specs["ram_total_gb"] = int(line.split()[1]) / 1024 / 1024
            elif line.startswith("MemAvailable:"):
                specs["ram_available_gb"] = int(line.split()[1]) / 1024 / 1024
    except Exception:
        pass

    return specs


def save_machine_specs(specs: dict, path: Path):
    with open(path, "w") as fh:
        json.dump(specs, fh, indent=2)
    print(f"  → Especificações da máquina salvas: {path}")


def specs_subtitle(specs: dict) -> str:
    cpu = specs.get("cpu_model", "unknown CPU")
    ram = specs.get("ram_total_gb", 0)
    cores = specs.get("cpu_cores_logical", 0)
    freq  = specs.get("cpu_freq_max_mhz", 0)
    return f"{cpu} · {cores} threads · {freq:.0f} MHz max · {ram:.1f} GB RAM"


# ══════════════════════════════════════════════════════════════════════════════
# UTILITÁRIOS
# ══════════════════════════════════════════════════════════════════════════════

def stats(values):
    arr = np.array([v for v in values if v is not None and not np.isnan(v)], dtype=float)
    if len(arr) == 0:
        return dict(n=0, mean=np.nan, median=np.nan, std=np.nan,
                    min=np.nan, max=np.nan, q1=np.nan, q3=np.nan, cv=np.nan)
    mean = float(np.mean(arr))
    return dict(
        n=int(len(arr)),
        mean=mean,
        median=float(np.median(arr)),
        std=float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0),
        min=float(np.min(arr)),
        max=float(np.max(arr)),
        q1=float(np.percentile(arr, 25)),
        q3=float(np.percentile(arr, 75)),
        cv=float(np.std(arr, ddof=1) / mean) if mean > 0 and len(arr) > 1 else 0.0,
    )


def save_csv(records, path, fieldnames=None):
    if not records:
        return
    if fieldnames is None:
        fieldnames = list(records[0].keys())
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(records)
    print(f"  → CSV salvo: {path}")


def running_mean_ci(values_by_run: list, confidence=0.95) -> tuple:
    """
    Dado uma lista de valores médios por execução, retorna arrays de:
    run_indices, cumulative_mean, lower_ci, upper_ci
    """
    from scipy import stats as scipy_stats
    n_runs = len(values_by_run)
    run_idx = np.arange(1, n_runs + 1)
    cum_means  = np.zeros(n_runs)
    lower_ci   = np.zeros(n_runs)
    upper_ci   = np.zeros(n_runs)
    for i in range(1, n_runs + 1):
        arr = np.array(values_by_run[:i])
        cum_means[i-1] = np.mean(arr)
        if i > 1:
            se = np.std(arr, ddof=1) / np.sqrt(i)
            t  = scipy_stats.t.ppf((1 + confidence) / 2, df=i-1)
            lower_ci[i-1] = cum_means[i-1] - t * se
            upper_ci[i-1] = cum_means[i-1] + t * se
        else:
            lower_ci[i-1] = upper_ci[i-1] = cum_means[i-1]
    return run_idx, cum_means, lower_ci, upper_ci


def _fig_subtitle(specs, extra=""):
    hw = specs_subtitle(specs)
    s = f"{N_RUNS} runs · {hw}"
    if extra:
        s = extra + "\n" + s
    return s


# ══════════════════════════════════════════════════════════════════════════════
# PROJETO 1: ASAHIRO – Max d-Club
# ══════════════════════════════════════════════════════════════════════════════

def run_asahiro():
    print("\n" + "═"*60)
    print("  ASAHIRO: Max d-Club  (FindStar & ReFindStar)")
    print("═"*60)
    insts_dir = ASAHIRO_DIR / "instancias"
    files = sorted(list(insts_dir.glob("*.clq")) + list(insts_dir.glob("*.col")))
    records = []

    for run_id in range(1, N_RUNS + 1):
        print(f"\n  [Run {run_id}/{N_RUNS}]  ({len(files)} instâncias × {len(D_VALUES)} valores de d)")
        run_fs_total = run_rs_total = 0.0
        for fpath in files:
            inst = fpath.stem
            try:
                n, adj = parse_dimacs(str(fpath))
            except Exception:
                continue
            m = sum(len(adj[v]) for v in adj) // 2
            known = MCT_KNOWN.get(inst)

            for d in D_VALUES:
                fs_size = fs_time = None
                try:
                    _arm_timeout(ASAHIRO_TIMEOUT)
                    t0 = time.perf_counter()
                    fs_sol = findstar(adj, d)
                    fs_time = time.perf_counter() - t0
                    fs_size = len(fs_sol)
                    _disarm_timeout()
                except _TimeoutError:
                    _disarm_timeout()
                    fs_time = float(ASAHIRO_TIMEOUT)
                except Exception:
                    _disarm_timeout()

                rs_size = rs_time = None
                try:
                    _arm_timeout(ASAHIRO_TIMEOUT)
                    t0 = time.perf_counter()
                    rs_sol = refindstar(adj, d)
                    rs_time = time.perf_counter() - t0
                    rs_size = len(rs_sol)
                    _disarm_timeout()
                except _TimeoutError:
                    _disarm_timeout()
                    rs_time = float(ASAHIRO_TIMEOUT)
                except Exception:
                    _disarm_timeout()

                run_fs_total += fs_time or 0
                run_rs_total += rs_time or 0

                records.append({
                    "projeto": "ASAHIRO", "run": run_id,
                    "instance": inst, "n": n, "m": m, "d": d,
                    "fs_size": fs_size, "fs_time": fs_time,
                    "rs_size": rs_size, "rs_time": rs_time,
                    "known": known,
                    "fs_ratio": round(known / fs_size, 4) if known and fs_size else None,
                    "rs_ratio": round(known / rs_size, 4) if known and rs_size else None,
                })

        print(f"    FS total={run_fs_total:.2f}s  RS total={run_rs_total:.2f}s")

    return records


# ══════════════════════════════════════════════════════════════════════════════
# PROJETO 2: TSP com Prazos
# ══════════════════════════════════════════════════════════════════════════════

def _tsp_worker(dist_list, deadlines, result_q):
    import numpy as _np, time as _t, sys as _sys
    _sys.path.insert(0, str(TSP_DIR))
    from tsp_with_deadlines import TSPWithDeadlines
    try:
        d = _np.array(dist_list)
        solver = TSPWithDeadlines(d, deadlines, start_vertex=0)
        t0 = _t.time()
        tour, cost, feasible = solver.solve()
        result_q.put({"feasible": bool(feasible), "cost": float(cost) if feasible else None,
                      "runtime": _t.time() - t0})
    except Exception as exc:
        result_q.put({"feasible": False, "cost": None, "runtime": 0.0, "error": str(exc)})


def run_tsp_instance(dist, deadlines, timeout=TSP_TIMEOUT_S):
    q = mp.Queue(maxsize=1)
    p = mp.Process(target=_tsp_worker, args=(dist.tolist(), deadlines, q))
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.terminate(); p.join()
        return {"feasible": False, "cost": None, "runtime": float(timeout), "timed_out": True}
    return q.get_nowait() if not q.empty() else {"feasible": False, "cost": None, "runtime": 0.0}


def run_tsp():
    print("\n" + "═"*60)
    print("  TSP with Deadlines  (k ∈ {3,5,7,10,11})")
    print("═"*60)
    insts_dir = TSP_DIR / "instancias"
    records = []
    cache = {}
    for stem, n_exp in sorted(TSP_INSTANCES.items(), key=lambda x: x[1]):
        fpath = insts_dir / f"{stem}.tsp"
        if not fpath.exists():
            continue
        try:
            dist, meta = load_tsplib(str(fpath))
            cache[stem] = (dist, len(dist))
        except Exception:
            pass

    for run_id in range(1, N_RUNS + 1):
        print(f"\n  [Run {run_id}/{N_RUNS}]")
        for stem in sorted(cache.keys(), key=lambda s: cache[s][1]):
            dist, n = cache[stem]
            for k in TSP_K_VALUES:
                if (stem, k) not in TSP_KNOWN_OK:
                    continue
                deadlines = generate_feasible_deadlines(dist, k=k, tightness=TIGHTNESS, seed=SEED)
                res = run_tsp_instance(dist, deadlines, timeout=TSP_TIMEOUT_S)
                timed_out = res.get("timed_out", False)
                cost = res.get("cost")
                optimal = TSP_OPTIMAL.get(stem)
                cost_ratio = round(cost / optimal, 4) if cost and optimal else None
                records.append({
                    "projeto": "TSP", "run": run_id,
                    "instance": stem, "n": n, "k": k,
                    "perms": math.factorial(k),
                    "feasible": res.get("feasible", False),
                    "cost": cost,
                    "runtime": res.get("runtime", 0.0),
                    "timed_out": timed_out,
                    "optimal": optimal,
                    "cost_ratio": cost_ratio,
                })
                flag = " TLE" if timed_out else ""
                print(f"    {stem:<12} k={k:<3} t={res['runtime']:.3f}s{flag}")
    return records


# ══════════════════════════════════════════════════════════════════════════════
# PROJETO 3: MCT – Clique Máxima (C++)
# ══════════════════════════════════════════════════════════════════════════════

def get_mct_binary(n: int) -> Path:
    if   n <= 256:  return MCT_DIR / "mct-256"
    elif n <= 384:  return MCT_DIR / "mct-384"
    elif n <= 512:  return MCT_DIR / "mct-512"
    elif n <= 1024: return MCT_DIR / "mct-1024"
    elif n <= 2048: return MCT_DIR / "mct-2048"
    else:           return MCT_DIR / "mct"


def get_mct_fast_instances(max_time_s: float = 10.0):
    ref = TCC_DIR / "mct_results.csv"
    fast = []
    with open(ref) as fh:
        for row in csv.DictReader(fh):
            if row["status"] == "ok" and float(row["time_ms"]) / 1000 < max_time_s:
                fast.append(row["filename"])
    return fast


def run_mct_instance(binary: Path, fpath: Path, n: int, timeout_s: int):
    prefix = f"/tmp/mct_bench100x_{os.getpid()}"
    try:
        subprocess.run(
            [str(binary), str(fpath), prefix, str(timeout_s)],
            capture_output=True, text=True,
            timeout=timeout_s + 15,
            cwd=str(MCT_DIR),
        )
    except subprocess.TimeoutExpired:
        return {"status": "TLE", "clique_size": None, "nodes_visited": None,
                "time_ms": timeout_s * 1000.0}
    except Exception:
        return {"status": "error", "clique_size": None, "nodes_visited": None, "time_ms": 0.0}

    csv_path = Path(prefix + ".csv")
    if csv_path.exists():
        with open(csv_path) as fh:
            rows = list(csv.DictReader(fh))
        csv_path.unlink(missing_ok=True)
        if rows:
            r = rows[0]
            return {
                "status": r.get("status", "error"),
                "clique_size": int(r["clique_size"]) if r.get("clique_size") else None,
                "nodes_visited": int(r["nodes_visited"]) if r.get("nodes_visited") else None,
                "time_ms": float(r["time_ms"]) if r.get("time_ms") else 0.0,
            }
    return {"status": "error", "clique_size": None, "nodes_visited": None, "time_ms": 0.0}


def run_mct():
    print("\n" + "═"*60)
    print("  MCT: Maximum Clique  (C++, binários otimizados)")
    print("═"*60)
    fast_names = set(get_mct_fast_instances(max_time_s=10.0))
    insts_dir = MCT_DIR / "mcq_clique" / "test_instances"
    files = sorted(f for f in insts_dir.glob("*.clq") if f.name in fast_names)
    print(f"  Instâncias selecionadas: {len(files)} (< 10s na execução de referência)")

    def get_n(fpath):
        with open(fpath) as fh:
            for line in fh:
                if line.startswith("p "):
                    return int(line.split()[2])
        return 9999

    inst_n = {f: get_n(f) for f in files}
    records = []

    for run_id in range(1, N_RUNS + 1):
        print(f"\n  [Run {run_id}/{N_RUNS}]  ({len(files)} instances)")
        run_t = 0.0
        for fpath in files:
            n = inst_n[fpath]
            binary = get_mct_binary(n)
            res = run_mct_instance(binary, fpath, n, MCT_TIMEOUT_S)
            known = MCT_KNOWN.get(fpath.stem)
            cs = res["clique_size"]
            records.append({
                "projeto": "MCT", "run": run_id,
                "instance": fpath.stem, "n": n,
                "status": res["status"],
                "clique_size": cs,
                "nodes_visited": res["nodes_visited"],
                "time_ms": res["time_ms"],
                "time_s": res["time_ms"] / 1000.0 if res["time_ms"] else None,
                "known": known,
                "ratio": round(cs / known, 4) if known and cs else None,
            })
            run_t += res["time_ms"] / 1000.0
        print(f"    Tempo total da run: {run_t:.2f}s")
    return records


# ══════════════════════════════════════════════════════════════════════════════
# AGREGAÇÃO
# ══════════════════════════════════════════════════════════════════════════════

def aggregate_asahiro(records):
    result = {}
    for algo, time_col, size_col, ratio_col in [
            ("FindStar",   "fs_time", "fs_size", "fs_ratio"),
            ("ReFindStar", "rs_time", "rs_size", "rs_ratio")]:
        for d in D_VALUES:
            subset = [r for r in records if r["d"] == d]
            times  = [r[time_col]  for r in subset if r[time_col]  is not None]
            sizes  = [r[size_col]  for r in subset if r[size_col]  is not None]
            ratios = [r[ratio_col] for r in subset if r[ratio_col] is not None]
            result[(algo, d)] = {
                "time":       stats(times),
                "size":       stats(sizes),
                "ratio":      stats(ratios),
                "times_raw":  times,
                "sizes_raw":  sizes,
                "ratios_raw": ratios,
            }
    return result


def aggregate_tsp(records):
    result = {}
    for k in TSP_K_VALUES:
        subset = [r for r in records if r["k"] == k and not r.get("timed_out")]
        times  = [r["runtime"] for r in subset]
        costs  = [r["cost"]    for r in subset if r["cost"] is not None]
        ratios = [r["cost_ratio"] for r in subset if r.get("cost_ratio") is not None]
        result[k] = {
            "time":       stats(times),
            "cost":       stats(costs),
            "ratio":      stats(ratios),
            "times_raw":  times,
            "costs_raw":  costs,
            "ratios_raw": ratios,
            "n_runs":     len(subset),
            "feasible":   sum(1 for r in subset if r["feasible"]),
        }
    return result


def aggregate_mct(records):
    by_inst = defaultdict(list)
    for r in records:
        if r["status"] == "ok":
            by_inst[r["instance"]].append(r)
    result = {}
    for inst, rows in by_inst.items():
        times   = [r["time_s"]      for r in rows if r["time_s"]      is not None]
        cliques = [r["clique_size"] for r in rows if r["clique_size"]]
        nodes   = [r["nodes_visited"] for r in rows if r["nodes_visited"]]
        ratios  = [r["ratio"]       for r in rows if r["ratio"] is not None]
        result[inst] = {
            "n":          rows[0]["n"],
            "known":      rows[0]["known"],
            "time":       stats(times),
            "clique":     stats(cliques),
            "nodes":      stats(nodes),
            "ratio":      stats(ratios),
            "times_raw":  times,
            "cliques_raw": cliques,
            "nodes_raw":  nodes,
            "ratios_raw": ratios,
        }
    return result


# ══════════════════════════════════════════════════════════════════════════════
# AUXILIARES DE CONVERGÊNCIA
# ══════════════════════════════════════════════════════════════════════════════

def _per_run_means(records, value_key, filter_fn=None):
    """Retorna lista da média de value_key para cada run_id em ordem."""
    by_run = defaultdict(list)
    for r in records:
        if filter_fn and not filter_fn(r):
            continue
        v = r.get(value_key)
        if v is not None:
            by_run[r["run"]].append(float(v))
    run_ids = sorted(by_run.keys())
    return [np.mean(by_run[rid]) for rid in run_ids]


def _cumulative_stats(per_run_means):
    """Média acumulada e IC de 95% dado uma lista de médias por execução."""
    n = len(per_run_means)
    runs = np.arange(1, n + 1)
    cum_mean = np.zeros(n)
    lo = np.zeros(n)
    hi = np.zeros(n)
    for i in range(1, n + 1):
        arr = np.array(per_run_means[:i])
        cum_mean[i-1] = arr.mean()
        if i > 1:
            se = arr.std(ddof=1) / np.sqrt(i)
            # usa 1.96 para IC de 95% (suficientemente preciso para n>30)
            t_val = 1.96 if i > 30 else __import__("scipy.stats", fromlist=["t"]).t.ppf(0.975, df=i-1)
            lo[i-1] = cum_mean[i-1] - t_val * se
            hi[i-1] = cum_mean[i-1] + t_val * se
        else:
            lo[i-1] = hi[i-1] = cum_mean[i-1]
    return runs, cum_mean, lo, hi


def _running_cv(per_run_means):
    """Coeficiente de variação da amostra acumulada."""
    n = len(per_run_means)
    runs = np.arange(1, n + 1)
    cv = np.zeros(n)
    for i in range(2, n + 1):
        arr = np.array(per_run_means[:i])
        m = arr.mean()
        cv[i-1] = arr.std(ddof=1) / m if m > 0 else 0
    return runs, cv


# ══════════════════════════════════════════════════════════════════════════════
# GRÁFICOS ASAHIRO
# ══════════════════════════════════════════════════════════════════════════════

def _save_fig(fig, path, dpi=150):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  → Plot saved: {path}")


def plot_asahiro_01_runtime_boxplot(records, agg, specs, out_dir):
    """
    Box plots de tempo de execução por valor de d, FindStar vs ReFindStar lado a lado.
    Por quê: comparação central das duas variantes do algoritmo nos três
    parâmetros de d-club. 100 execuções produzem boxes precisos e confiáveis.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), sharey=False)
    fig.suptitle("ASAHIRO – Runtime Distribution: FindStar vs ReFindStar\n"
                 + _fig_subtitle(specs),
                 fontsize=11, fontweight="bold")

    for ax, d in zip(axes, D_VALUES):
        data_fs = agg[("FindStar",   d)]["times_raw"]
        data_rs = agg[("ReFindStar", d)]["times_raw"]
        bp = ax.boxplot([data_fs, data_rs], patch_artist=True, notch=False,
                        widths=0.5, showfliers=True,
                        flierprops=dict(marker=".", markersize=2, alpha=0.3))
        bp["boxes"][0].set_facecolor(COLORS["FindStar"])
        bp["boxes"][1].set_facecolor(COLORS["ReFindStar"])
        for med in bp["medians"]:
            med.set_color("white"); med.set_linewidth(2.5)
        ax.set_title(f"d = {d}", fontsize=12, fontweight="bold")
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["FindStar", "ReFindStar"], fontsize=10)
        ax.set_ylabel("Runtime (s)", fontsize=9)
        ax.grid(axis="y", alpha=0.3)

        for i, (alg, data) in enumerate([("FS", data_fs), ("RS", data_rs)], 1):
            if data:
                m, med = np.mean(data), np.median(data)
                ylim = ax.get_ylim()
                ax.text(i, ylim[1] * 0.97, f"μ={m:.4f}\nmd={med:.4f}",
                        ha="center", va="top", fontsize=7.5,
                        color=COLORS["FindStar" if alg == "FS" else "ReFindStar"])

    handles = [plt.Rectangle((0,0),1,1, color=COLORS["FindStar"], label="FindStar"),
               plt.Rectangle((0,0),1,1, color=COLORS["ReFindStar"], label="ReFindStar")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=9, frameon=True)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    _save_fig(fig, out_dir / f"{PREFIX}_asahiro_01_runtime_boxplot.png")


def plot_asahiro_02_runtime_violin(records, agg, specs, out_dir):
    """
    Violin plots de tempo de execução por valor de d para cada algoritmo.
    Por quê: com 100 execuções a forma da distribuição é bem estimada; violins revelam
    multimodalidade e caudas pesadas que os box plots comprimem nos whiskers.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), sharey=False)
    fig.suptitle("ASAHIRO – Runtime Distribution Shape (Violin)\n"
                 + _fig_subtitle(specs),
                 fontsize=11, fontweight="bold")

    for ax, d in zip(axes, D_VALUES):
        data_fs = [t for t in agg[("FindStar",   d)]["times_raw"] if t > 0]
        data_rs = [t for t in agg[("ReFindStar", d)]["times_raw"] if t > 0]
        if data_fs and data_rs:
            parts = ax.violinplot([data_fs, data_rs], positions=[1, 2],
                                  showmeans=True, showmedians=True,
                                  widths=0.7)
            for pc, color in zip(parts["bodies"], [COLORS["FindStar"], COLORS["ReFindStar"]]):
                pc.set_facecolor(color)
                pc.set_alpha(0.65)
            parts["cmeans"].set_color("black")
            parts["cmedians"].set_color("white")
            parts["cmins"].set_color("gray")
            parts["cmaxes"].set_color("gray")
            for whisker in ["cbars"]:
                parts[whisker].set_color("gray")

        ax.set_title(f"d = {d}", fontsize=12, fontweight="bold")
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["FindStar", "ReFindStar"], fontsize=10)
        ax.set_ylabel("Runtime (s)", fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    handles = [plt.Rectangle((0,0),1,1, color=COLORS["FindStar"],   alpha=0.65, label="FindStar"),
               plt.Rectangle((0,0),1,1, color=COLORS["ReFindStar"], alpha=0.65, label="ReFindStar")]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=9, frameon=True)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    _save_fig(fig, out_dir / f"{PREFIX}_asahiro_02_runtime_violin.png")


def plot_asahiro_03_solution_size(records, agg, specs, out_dir):
    """
    Tamanho médio do d-club (± dp) por algoritmo e valor de d.
    Por quê: mostra como o d-club cresce com d e se FindStar e ReFindStar
    retornam a mesma qualidade de solução ou divergem.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle("ASAHIRO – Solution Size (d-Club Cardinality)\n"
                 + _fig_subtitle(specs),
                 fontsize=11, fontweight="bold")

    x = np.arange(len(D_VALUES))
    w = 0.35

    # (a) Barra agrupada de tamanho médio
    ax = axes[0]
    means_fs = [agg[("FindStar",   d)]["size"]["mean"] for d in D_VALUES]
    stds_fs  = [agg[("FindStar",   d)]["size"]["std"]  for d in D_VALUES]
    means_rs = [agg[("ReFindStar", d)]["size"]["mean"] for d in D_VALUES]
    stds_rs  = [agg[("ReFindStar", d)]["size"]["std"]  for d in D_VALUES]
    ax.bar(x - w/2, means_fs, w, yerr=stds_fs, capsize=5,
           color=COLORS["FindStar"],   label="FindStar",   alpha=0.85)
    ax.bar(x + w/2, means_rs, w, yerr=stds_rs, capsize=5,
           color=COLORS["ReFindStar"], label="ReFindStar", alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels([f"d={d}" for d in D_VALUES])
    ax.set_ylabel("Mean d-club size"); ax.set_title("Mean d-Club Size per Algorithm")
    ax.legend(); ax.grid(axis="y", alpha=0.3)

    # (b) Violin de tamanho por d (agrupado para ambos os algoritmos)
    ax = axes[1]
    all_data = []
    labels = []
    for d in D_VALUES:
        all_data.append(agg[("FindStar",   d)]["sizes_raw"])
        all_data.append(agg[("ReFindStar", d)]["sizes_raw"])
        labels += [f"FS d={d}", f"RS d={d}"]
    bp = ax.boxplot(all_data, labels=labels, patch_artist=True,
                    showfliers=False, widths=0.6)
    colors_seq = []
    for d in D_VALUES:
        colors_seq += [COLORS["FindStar"], COLORS["ReFindStar"]]
    for box, c in zip(bp["boxes"], colors_seq):
        box.set_facecolor(c); box.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("white"); med.set_linewidth(2)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_ylabel("d-Club size"); ax.set_title("Size Distribution by Algorithm & d")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    _save_fig(fig, out_dir / f"{PREFIX}_asahiro_03_solution_size.png")


def plot_asahiro_04_approx_ratio(records, agg, specs, out_dir):
    """
    Distribuição da razão (max-1-clique / tamanho d-club) por d.
    Por quê: a razão é um indicador indireto de qualidade — valores pequenos significam que o d-club
    é muito maior que o clique máximo conhecido (esperado para d grande); desvio do
    limite teórico destaca instâncias onde o algoritmo tem desempenho inferior.
    Nota: razão < 1 sempre vale para d ≥ 2, pois todo clique é um d-club.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), sharey=False)
    fig.suptitle("ASAHIRO – Ratio (max-1-clique / d-club size) per d-Value\n"
                 + _fig_subtitle(specs),
                 fontsize=11, fontweight="bold")

    for ax, d in zip(axes, D_VALUES):
        r_fs = agg[("FindStar",   d)]["ratios_raw"]
        r_rs = agg[("ReFindStar", d)]["ratios_raw"]
        if r_fs:
            ax.hist(r_fs, bins=30, alpha=0.55, color=COLORS["FindStar"],
                    label=f"FS  μ={np.mean(r_fs):.3f}", density=True)
        if r_rs:
            ax.hist(r_rs, bins=30, alpha=0.55, color=COLORS["ReFindStar"],
                    label=f"RS  μ={np.mean(r_rs):.3f}", density=True)
        ax.set_title(f"d = {d}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Ratio (clique_opt / d-club)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.tight_layout()
    _save_fig(fig, out_dir / f"{PREFIX}_asahiro_04_approx_ratio.png")


def plot_asahiro_05_time_vs_n(records, agg, specs, out_dir):
    """
    Dispersão de tempo de execução vs tamanho do grafo (n) para cada valor de d.
    Por quê: ilustra diretamente a complexidade temporal empírica dos algoritmos
    e mostra onde o limite teórico n^{1/2} se torna perceptível.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), sharey=False)
    fig.suptitle("ASAHIRO – Runtime vs Graph Size (n) per d-Value\n"
                 + _fig_subtitle(specs),
                 fontsize=11, fontweight="bold")

    for ax, d in zip(axes, D_VALUES):
        # Agrega por (instância, d): média sobre as execuções
        inst_data = defaultdict(lambda: {"n": None, "fs": [], "rs": []})
        for r in records:
            if r["d"] != d:
                continue
            inst_data[r["instance"]]["n"] = r["n"]
            if r["fs_time"] is not None:
                inst_data[r["instance"]]["fs"].append(r["fs_time"])
            if r["rs_time"] is not None:
                inst_data[r["instance"]]["rs"].append(r["rs_time"])

        ns_fs, ts_fs, ns_rs, ts_rs = [], [], [], []
        for v in inst_data.values():
            if v["n"] and v["fs"]:
                ns_fs.append(v["n"]); ts_fs.append(np.mean(v["fs"]))
            if v["n"] and v["rs"]:
                ns_rs.append(v["n"]); ts_rs.append(np.mean(v["rs"]))

        ax.scatter(ns_fs, ts_fs, s=14, alpha=0.65, color=COLORS["FindStar"],
                   label="FindStar")
        ax.scatter(ns_rs, ts_rs, s=14, alpha=0.65, color=COLORS["ReFindStar"],
                   label="ReFindStar", marker="^")

        # Tendência de lei de potência para cada
        for ns, ts, color in [(ns_fs, ts_fs, COLORS["FindStar"]),
                               (ns_rs, ts_rs, COLORS["ReFindStar"])]:
            valid = [(n, t) for n, t in zip(ns, ts) if t > 1e-9]
            if len(valid) > 5:
                xv = np.log([v[0] for v in valid])
                yv = np.log([v[1] for v in valid])
                coef = np.polyfit(xv, yv, 1)
                xs = np.linspace(min(ns), max(ns), 200)
                ax.plot(xs, np.exp(coef[1]) * xs**coef[0], "--",
                        color=color, linewidth=1.3, alpha=0.6,
                        label=f"trend n^{coef[0]:.2f}")

        ax.set_title(f"d = {d}", fontsize=12, fontweight="bold")
        ax.set_xlabel("n (vertices)"); ax.set_ylabel("Mean runtime (s)")
        ax.legend(fontsize=7); ax.grid(alpha=0.3)

    fig.tight_layout()
    _save_fig(fig, out_dir / f"{PREFIX}_asahiro_05_time_vs_n.png")


def plot_asahiro_06_speedup(records, agg, specs, out_dir):
    """
    Speedup do FindStar sobre o ReFindStar por instância (dispersão + distribuição).
    Por quê: a garantia teórica do ReFindStar é n^{1/2} para todo d, enquanto
    FindStar é n^{1-1/d}. Na prática o ReFindStar frequentemente é mais lento devido à
    exploração de vizinhança maior. Speedup = fs_time / rs_time revela onde cada
    variante é mais rápida e por quanto.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle("ASAHIRO – Speedup: ReFindStar / FindStar\n(ratio > 1 means FindStar is faster)\n"
                 + _fig_subtitle(specs),
                 fontsize=11, fontweight="bold")

    # Calcula média por (instância, d) e speedup = mean_rs / mean_fs
    speedups_by_d = {d: [] for d in D_VALUES}
    for inst in sorted({r["instance"] for r in records}):
        for d in D_VALUES:
            fs_times = [r["fs_time"] for r in records
                        if r["instance"] == inst and r["d"] == d and r["fs_time"] is not None]
            rs_times = [r["rs_time"] for r in records
                        if r["instance"] == inst and r["d"] == d and r["rs_time"] is not None]
            if fs_times and rs_times:
                mfs, mrs = np.mean(fs_times), np.mean(rs_times)
                if mfs > 1e-9:
                    speedups_by_d[d].append(mrs / mfs)

    # (a) Box plot de speedup por d
    ax = axes[0]
    bp = ax.boxplot([speedups_by_d[d] for d in D_VALUES],
                    labels=[f"d={d}" for d in D_VALUES],
                    patch_artist=True, widths=0.5, showfliers=True,
                    flierprops=dict(marker=".", markersize=2, alpha=0.3))
    for box, d in zip(bp["boxes"], D_VALUES):
        box.set_facecolor(D_COLORS[d]); box.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("white"); med.set_linewidth(2)
    ax.axhline(1.0, color="red", linestyle="--", linewidth=1.5, label="Equal speed")
    ax.set_ylabel("Speedup (RS_time / FS_time)")
    ax.set_title("Speedup Distribution by d")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    # (b) Dispersão: tempo médio FS vs tempo médio RS (log-log)
    ax = axes[1]
    all_fs = [t for d in D_VALUES for t in agg[("FindStar", d)]["times_raw"] if t > 0]
    all_rs = [t for d in D_VALUES for t in agg[("ReFindStar", d)]["times_raw"] if t > 0]
    # Usa médias por instância
    for d, color in D_COLORS.items():
        xs, ys = [], []
        for inst in sorted({r["instance"] for r in records}):
            fs_t = [r["fs_time"] for r in records
                    if r["instance"] == inst and r["d"] == d and r["fs_time"] is not None]
            rs_t = [r["rs_time"] for r in records
                    if r["instance"] == inst and r["d"] == d and r["rs_time"] is not None]
            if fs_t and rs_t:
                xs.append(np.mean(fs_t)); ys.append(np.mean(rs_t))
        ax.scatter(xs, ys, s=18, alpha=0.6, color=color, label=f"d={d}")
    lims = [1e-6, max(max(all_fs, default=1), max(all_rs, default=1)) * 1.2]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Equal speed")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("FindStar mean runtime (s)")
    ax.set_ylabel("ReFindStar mean runtime (s)")
    ax.set_title("FindStar vs ReFindStar per Instance (log-log)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.tight_layout()
    _save_fig(fig, out_dir / f"{PREFIX}_asahiro_06_speedup.png")


def plot_asahiro_07_convergence(records, specs, out_dir):
    """
    Média acumulada ± IC de 95% do tempo de execução em 100 execuções para cada combinação (algo, d).
    Por quê: valida quantas execuções são necessárias para uma estimativa estável. Se o IC
    estreita e a curva achata cedo, menos execuções bastariam; se permanece
    largo, 100 execuções são justificadas.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("ASAHIRO – Convergence of Mean Runtime over 100 Runs\n"
                 + _fig_subtitle(specs),
                 fontsize=11, fontweight="bold")

    for ax, algo, time_col in [
            (axes[0], "FindStar",   "fs_time"),
            (axes[1], "ReFindStar", "rs_time")]:
        ax.set_title(f"{algo} – Running Mean Runtime", fontsize=11, fontweight="bold")
        for d, color in D_COLORS.items():
            per_run = _per_run_means(
                records,
                time_col,
                filter_fn=lambda r, _d=d: r["d"] == _d and r.get(time_col) is not None
            )
            if not per_run:
                continue
            runs, cum_mean, lo, hi = _cumulative_stats(per_run)
            ax.plot(runs, cum_mean, color=color, linewidth=2, label=f"d={d}")
            ax.fill_between(runs, lo, hi, color=color, alpha=0.2)
        ax.set_xlabel("Number of runs")
        ax.set_ylabel("Cumulative mean runtime (s)")
        ax.legend(fontsize=9); ax.grid(alpha=0.3)

    fig.tight_layout()
    _save_fig(fig, out_dir / f"{PREFIX}_asahiro_07_convergence.png")


# ══════════════════════════════════════════════════════════════════════════════
# GRÁFICOS TSP
# ══════════════════════════════════════════════════════════════════════════════

def plot_tsp_01_runtime_boxplot(records, agg, specs, out_dir):
    """
    Box plots de tempo de execução por valor de k (escala log).
    Por quê: k controla diretamente a complexidade fatorial — mostrar a distribuição
    revela como a variância cresce com k, não apenas a média.
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.suptitle("TSP with Deadlines – Runtime Distribution per k\n"
                 + _fig_subtitle(specs),
                 fontsize=11, fontweight="bold")

    valid_k = [k for k in TSP_K_VALUES if agg[k]["time"]["n"] > 0]
    data = [agg[k]["times_raw"] for k in valid_k]
    bp = ax.boxplot(data, labels=[f"k={k}\n({math.factorial(k):,} perms)" for k in valid_k],
                    patch_artist=True, widths=0.5, showfliers=True,
                    flierprops=dict(marker=".", markersize=2.5, alpha=0.4))
    for box, k in zip(bp["boxes"], valid_k):
        box.set_facecolor(K_COLORS.get(k, "#888")); box.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("white"); med.set_linewidth(2.5)

    ax.set_yscale("log")
    ax.set_ylabel("Runtime (s) — log scale")
    ax.set_title("Runtime Distribution by k")
    ax.grid(axis="y", alpha=0.3)

    for i, k in enumerate(valid_k, 1):
        s = agg[k]["time"]
        ax.text(i, s["max"] * 1.05,
                f"μ={s['mean']:.3f}\nmd={s['median']:.3f}",
                ha="center", fontsize=7.5)

    fig.tight_layout()
    _save_fig(fig, out_dir / f"{PREFIX}_tsp_01_runtime_boxplot.png")


def plot_tsp_02_runtime_violin(records, agg, specs, out_dir):
    """
    Violin plots de tempo de execução por k.
    Por quê: 100 execuções revelam se a distribuição do tempo é unimodal ou tem
    clusters induzidos por instância; útil para entender a estabilidade do algoritmo.
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.suptitle("TSP with Deadlines – Runtime Distribution Shape (Violin)\n"
                 + _fig_subtitle(specs),
                 fontsize=11, fontweight="bold")

    valid_k = [k for k in TSP_K_VALUES if agg[k]["time"]["n"] > 0]
    data = [agg[k]["times_raw"] for k in valid_k]
    positions = list(range(1, len(valid_k) + 1))

    parts = ax.violinplot(data, positions=positions,
                          showmeans=True, showmedians=True, widths=0.7)
    for i, (pc, k) in enumerate(zip(parts["bodies"], valid_k)):
        pc.set_facecolor(K_COLORS.get(k, "#888")); pc.set_alpha(0.65)
    parts["cmeans"].set_color("black")
    parts["cmedians"].set_color("white")

    ax.set_yscale("log")
    ax.set_xticks(positions)
    ax.set_xticklabels([f"k={k}\n({math.factorial(k):,} perms)" for k in valid_k])
    ax.set_ylabel("Runtime (s) — log scale")
    ax.set_title("Runtime Violin by k")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, out_dir / f"{PREFIX}_tsp_02_runtime_violin.png")


def plot_tsp_03_scalability(records, agg, specs, out_dir):
    """
    Tempo de execução vs tamanho da instância (n) para cada valor de k.
    Por quê: isola como o algoritmo escala com o tamanho da instância independentemente
    do termo fatorial induzido por k — uma curva plana em k=3 vs íngreme em k=7 indica onde
    está realmente o gargalo.
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.suptitle("TSP with Deadlines – Scalability: Runtime vs n\n"
                 + _fig_subtitle(specs),
                 fontsize=11, fontweight="bold")

    insts = sorted({r["instance"] for r in records})
    for k in TSP_K_VALUES:
        xs, ys = [], []
        for inst in insts:
            ns   = [r["n"] for r in records if r["instance"] == inst]
            ts   = [r["runtime"] for r in records
                    if r["instance"] == inst and r["k"] == k and not r.get("timed_out")]
            if ns and ts:
                xs.append(ns[0]); ys.append(np.mean(ts))
        if xs:
            xs_s = [x for _, x in sorted(zip(xs, xs))]
            ys_s = [y for _, y in sorted(zip(xs, ys))]
            ax.plot(xs_s, ys_s, "o-",
                    color=K_COLORS.get(k, "#888"),
                    label=f"k={k} ({math.factorial(k):,} perms)",
                    linewidth=2, markersize=7, alpha=0.85)

    ax.set_yscale("log")
    ax.set_xlabel("n (cities)")
    ax.set_ylabel("Mean runtime (s) — log scale")
    ax.set_title("Scalability by k")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, out_dir / f"{PREFIX}_tsp_03_scalability.png")


def plot_tsp_04_cost_quality(records, agg, specs, out_dir):
    """
    Razão de custo do tour (custo encontrado / custo ótimo TSP conhecido) por instância e k.
    Por quê: a restrição de prazo força desvios, então custo encontrado > ótimo.
    Este gráfico quantifica essa sobrecarga: razão próxima de 1,0 significa que os prazos
    penalizam pouco a rota; valores maiores revelam altos custos de desvio.
    Nota: a comparação é contra o ótimo TSP SEM restrições — um limite inferior justo,
    pois adicionar prazos só pode aumentar o custo.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    fig.suptitle("TSP with Deadlines – Solution Cost vs Unconstrained TSP Optimum\n"
                 + _fig_subtitle(specs),
                 fontsize=11, fontweight="bold")

    # (a) Box plots da razão de custo por k
    ax = axes[0]
    valid_k = [k for k in TSP_K_VALUES if agg[k]["ratio"]["n"] > 0]
    data = [agg[k]["ratios_raw"] for k in valid_k]
    if any(data):
        bp = ax.boxplot(data, labels=[f"k={k}" for k in valid_k],
                        patch_artist=True, widths=0.5, showfliers=True,
                        flierprops=dict(marker=".", markersize=2.5, alpha=0.4))
        for box, k in zip(bp["boxes"], valid_k):
            box.set_facecolor(K_COLORS.get(k, "#888")); box.set_alpha(0.75)
        for med in bp["medians"]:
            med.set_color("white"); med.set_linewidth(2.5)
    ax.axhline(1.0, color="red", linestyle="--", linewidth=1.5, label="Optimal (no deadlines)")
    ax.set_ylabel("Cost / TSP Optimal")
    ax.set_title("Tour Cost Ratio by k")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    # (b) Razão de custo médio por instância para k=3 e k=7
    ax = axes[1]
    insts_with_opt = sorted({r["instance"] for r in records if r.get("optimal")})
    for k, color, marker in [(3, K_COLORS[3], "o"), (5, K_COLORS[5], "s"), (7, K_COLORS[7], "^")]:
        xs, ys = [], []
        for inst in insts_with_opt:
            ratios = [r["cost_ratio"] for r in records
                      if r["instance"] == inst and r["k"] == k and r.get("cost_ratio")]
            ns = [r["n"] for r in records if r["instance"] == inst]
            if ratios and ns:
                xs.append(ns[0]); ys.append(np.mean(ratios))
        if xs:
            ax.scatter(xs, ys, s=60, color=color, marker=marker,
                       label=f"k={k}", alpha=0.85, zorder=3)
            for x, y, inst in zip(xs, ys, insts_with_opt):
                pass  # omite rótulos para clareza
    ax.axhline(1.0, color="red", linestyle="--", linewidth=1.5, label="Optimal")
    ax.set_xlabel("n (cities)"); ax.set_ylabel("Cost / TSP Optimal")
    ax.set_title("Cost Ratio vs Instance Size")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.tight_layout()
    _save_fig(fig, out_dir / f"{PREFIX}_tsp_04_cost_quality.png")


def plot_tsp_05_factorial_growth(records, agg, specs, out_dir):
    """
    Tempo médio de execução vs k! em escala log-log.
    Por quê: a complexidade do algoritmo é O(n · k!) para o TSP com restrição de prazo
    resolvido por enumeração de permutações. Um ajuste linear log-log confirma a
    taxa de crescimento teórica e mostra quão bem a implementação a segue.
    """
    fig, ax = plt.subplots(figsize=(9, 7))
    fig.suptitle("TSP with Deadlines – Runtime Growth vs k!\n"
                 + _fig_subtitle(specs),
                 fontsize=11, fontweight="bold")

    valid_k = [k for k in TSP_K_VALUES if agg[k]["time"]["n"] > 0]
    perms  = [math.factorial(k) for k in valid_k]
    means  = [agg[k]["time"]["mean"]   for k in valid_k]
    stds   = [agg[k]["time"]["std"]    for k in valid_k]

    ax.errorbar(perms, means, yerr=stds, fmt="o-",
                color=COLORS["TSP"], capsize=6, linewidth=2,
                markersize=8, label="Mean ± std")

    for k, p, m in zip(valid_k, perms, means):
        ax.annotate(f"k={k}", (p, m),
                    textcoords="offset points", xytext=(6, 4), fontsize=9)

    # Ajuste de lei de potência
    lp = np.log(perms); lm = np.log(means)
    coef = np.polyfit(lp, lm, 1)
    xfit = np.logspace(np.log10(min(perms)), np.log10(max(perms)), 200)
    ax.plot(xfit, np.exp(coef[1]) * xfit**coef[0], "r--", linewidth=1.5,
            label=f"Fit: t ∝ (k!)^{coef[0]:.2f}")

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("k! (number of permutations)")
    ax.set_ylabel("Mean runtime (s)")
    ax.set_title("Runtime Growth with Permutation Count")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, out_dir / f"{PREFIX}_tsp_05_factorial_growth.png")


def plot_tsp_06_convergence(records, specs, out_dir):
    """
    Média acumulada ± IC de 95% do tempo de execução em 100 execuções para cada k.
    Por quê: revela se 100 execuções são suficientes para estimativas estáveis em cada k.
    Instâncias com k alto são mais ruidosas, então seu IC pode permanecer largo na execução 100.
    """
    fig, ax = plt.subplots(figsize=(11, 7))
    fig.suptitle("TSP with Deadlines – Convergence of Mean Runtime over 100 Runs\n"
                 + _fig_subtitle(specs),
                 fontsize=11, fontweight="bold")

    for k, color in K_COLORS.items():
        per_run = _per_run_means(
            records, "runtime",
            filter_fn=lambda r, _k=k: r["k"] == _k and not r.get("timed_out")
        )
        if not per_run:
            continue
        runs, cum_mean, lo, hi = _cumulative_stats(per_run)
        ax.plot(runs, cum_mean, color=color, linewidth=2,
                label=f"k={k} ({math.factorial(k):,} perms)")
        ax.fill_between(runs, lo, hi, color=color, alpha=0.18)

    ax.set_xlabel("Number of runs")
    ax.set_ylabel("Cumulative mean runtime (s)")
    ax.set_yscale("log")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, out_dir / f"{PREFIX}_tsp_06_convergence.png")


# ══════════════════════════════════════════════════════════════════════════════
# GRÁFICOS MCT
# ══════════════════════════════════════════════════════════════════════════════

def plot_mct_01_time_vs_n(records, agg, specs, out_dir):
    """
    Dispersão de tempo médio de execução vs n com linha de tendência de lei de potência e barras de erro.
    Por quê: a complexidade do algoritmo MCT é super-polinomial no pior caso;
    a inclinação empírica sobre as instâncias DIMACS caracteriza seu comportamento
    prático de escalabilidade.
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    fig.suptitle("MCT – Mean Runtime vs Graph Size (n)\n"
                 + _fig_subtitle(specs),
                 fontsize=11, fontweight="bold")

    inst_list = sorted(agg.keys(), key=lambda i: agg[i]["n"])
    ns      = [agg[i]["n"]            for i in inst_list]
    tmeans  = [agg[i]["time"]["mean"] for i in inst_list]
    tstds   = [agg[i]["time"]["std"]  for i in inst_list]

    ax.errorbar(ns, tmeans, yerr=tstds, fmt="o",
                color=COLORS["MCT"], capsize=3, alpha=0.75, markersize=6,
                label="Mean ± std")

    # Anota algumas instâncias grandes
    for inst, n, t in zip(inst_list, ns, tmeans):
        if t > np.median(tmeans) * 3:
            ax.annotate(inst, (n, t), textcoords="offset points",
                        xytext=(4, 4), fontsize=6.5, alpha=0.8)

    # Ajuste de lei de potência
    valid = [(n, t) for n, t in zip(ns, tmeans) if t and t > 0]
    if len(valid) > 3:
        xv = np.log([v[0] for v in valid])
        yv = np.log([v[1] for v in valid])
        coef = np.polyfit(xv, yv, 1)
        xs_fit = np.linspace(min(ns), max(ns), 200)
        ax.plot(xs_fit, np.exp(coef[1]) * xs_fit**coef[0], "r--",
                linewidth=1.5, label=f"Trend: t ∝ n^{coef[0]:.2f}")

    ax.set_xlabel("n (vertices)")
    ax.set_ylabel("Mean runtime (s)")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, out_dir / f"{PREFIX}_mct_01_time_vs_n.png")


def plot_mct_02_histogram(records, agg, specs, out_dir):
    """
    Histograma de todas as medições de tempo de execução agrupadas em 100 execuções.
    Por quê: revela a forma global da distribuição de tempo — se é
    log-normal, de cauda pesada ou bimodal — o que informa como reportar
    o desempenho representativo (média vs mediana).
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle("MCT – Runtime Distribution (all instances, 100 runs)\n"
                 + _fig_subtitle(specs),
                 fontsize=11, fontweight="bold")

    inst_list = sorted(agg.keys())
    all_times = [t for i in inst_list for t in agg[i]["times_raw"] if t]

    ax = axes[0]
    ax.hist(all_times, bins=40, color=COLORS["MCT"], alpha=0.75, edgecolor="white")
    ax.axvline(np.mean(all_times), color="red",    linewidth=2,
               label=f"Mean = {np.mean(all_times):.4f} s")
    ax.axvline(np.median(all_times), color="orange", linewidth=2, linestyle="--",
               label=f"Median = {np.median(all_times):.4f} s")
    ax.set_xlabel("Runtime (s)"); ax.set_ylabel("Count")
    ax.set_title("Linear Scale")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1]
    pos_times = [t for t in all_times if t > 0]
    ax.hist(np.log10(pos_times), bins=40, color=COLORS["MCT"], alpha=0.75, edgecolor="white")
    ax.axvline(np.log10(np.mean(all_times)), color="red", linewidth=2,
               label=f"Mean")
    ax.axvline(np.log10(np.median(pos_times)), color="orange", linewidth=2, linestyle="--",
               label=f"Median")
    ax.set_xlabel("log₁₀(Runtime / s)"); ax.set_ylabel("Count")
    ax.set_title("Log₁₀ Scale (reveals shape of tail)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    fig.tight_layout()
    _save_fig(fig, out_dir / f"{PREFIX}_mct_02_histogram.png")


def plot_mct_03_quality_scatter(records, agg, specs, out_dir):
    """
    Dispersão do tamanho de clique encontrado vs tamanho de clique melhor conhecido.
    Pontos na diagonal = ótimo. Pontos abaixo = sub-ótimo.
    Por quê: visualiza diretamente a qualidade da solução; se MCT encontra o ótimo em cada
    instância testada, todos os pontos estão sobre y = x, confirmando comportamento exato.
    """
    fig, ax = plt.subplots(figsize=(9, 8))
    fig.suptitle("MCT – Solution Quality: Found Clique vs Best Known (DIMACS)\n"
                 + _fig_subtitle(specs),
                 fontsize=11, fontweight="bold")

    xs_known, ys_found, labels = [], [], []
    for inst, v in agg.items():
        k = v["known"]
        c = v["clique"]["mean"] if v["clique"]["n"] > 0 else None
        if k and c:
            xs_known.append(k)
            ys_found.append(c)
            labels.append(inst)

    if xs_known:
        ax.scatter(xs_known, ys_found, color=COLORS["MCT"],
                   alpha=0.75, s=40, zorder=3)
        for xi, yi, lab in zip(xs_known, ys_found, labels):
            if abs(xi - yi) > 0.5:
                ax.annotate(lab, (xi, yi), textcoords="offset points",
                            xytext=(4, 3), fontsize=6.5, alpha=0.8)
        lim = max(max(xs_known), max(ys_found)) * 1.05
        ax.plot([0, lim], [0, lim], "r--", linewidth=1.5,
                label="Optimal (found = known)")
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)

    ax.set_xlabel("Best known clique size (DIMACS)")
    ax.set_ylabel("MCT found clique size (mean over 100 runs)")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, out_dir / f"{PREFIX}_mct_03_quality_scatter.png")


def plot_mct_04_approx_ratio(records, agg, specs, out_dir):
    """
    Razão de aproximação (encontrado / melhor conhecido) por instância, ordenada crescentemente.
    Por quê: identifica rapidamente quais instâncias MCT resolve otimamente (razão = 1)
    vs aquelas onde fica aquém, guiando análise adicional de casos difíceis.
    """
    fig, ax = plt.subplots(figsize=(12, 7))
    fig.suptitle("MCT – Approximation Ratio per Instance (found / best known)\n"
                 + _fig_subtitle(specs),
                 fontsize=11, fontweight="bold")

    inst_ratios = [(inst, agg[inst]["ratio"]["mean"])
                   for inst in agg if agg[inst]["ratio"]["n"] > 0]
    inst_ratios.sort(key=lambda x: x[1])
    labels = [x[0] for x in inst_ratios]
    ratios = [x[1] for x in inst_ratios]
    stds   = [agg[l]["ratio"]["std"] for l in labels]

    colors = [COLORS["MCT"] if r >= 1.0 else "#ef4444" for r in ratios]
    ax.barh(range(len(ratios)), ratios, xerr=stds,
            color=colors, alpha=0.75, capsize=3)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([l[:22] for l in labels], fontsize=7)
    ax.axvline(1.0, color="red", linestyle="--", linewidth=1.5, label="Optimal")
    ax.set_xlabel("Ratio (found / best known)")
    ax.set_title("Solution Quality per Instance")
    ax.legend(fontsize=9); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, out_dir / f"{PREFIX}_mct_04_approx_ratio.png")


def plot_mct_05_variability(records, agg, specs, out_dir):
    """
    Coeficiente de variação (CV = dp/média) do tempo de execução por instância.
    Por quê: um branch-and-bound determinístico em C++ deve ser perfeitamente reproduzível
    (CV ≈ 0). CV não-nulo expõe ruído de escalonamento do SO, efeitos de cache e
    throttling térmico — o nível de ruído define o número mínimo de execuções
    necessárias para medições confiáveis.
    """
    fig, ax = plt.subplots(figsize=(12, 7))
    fig.suptitle("MCT – Runtime Coefficient of Variation per Instance\n"
                 "(smaller = more stable / deterministic)\n"
                 + _fig_subtitle(specs),
                 fontsize=11, fontweight="bold")

    inst_list = sorted(agg.keys(), key=lambda i: agg[i]["time"]["cv"] or 0)
    cvs    = [agg[i]["time"]["cv"] or 0 for i in inst_list]
    tmeans = [agg[i]["time"]["mean"]    for i in inst_list]

    colors = [COLORS["MCT"] if cv < 0.05 else
              "#f59e0b"   if cv < 0.10 else
              "#ef4444"   for cv in cvs]
    ax.barh(range(len(cvs)), cvs, color=colors, alpha=0.75)
    ax.set_yticks(range(len(inst_list)))
    ax.set_yticklabels([i[:22] for i in inst_list], fontsize=7)
    ax.axvline(0.05, color="#f59e0b", linestyle="--", linewidth=1, label="CV = 5%")
    ax.axvline(0.10, color="#ef4444", linestyle="--", linewidth=1, label="CV = 10%")
    ax.set_xlabel("Coefficient of Variation (std / mean)")
    ax.set_title("Runtime Stability (lower = more deterministic)")
    ax.legend(fontsize=9); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, out_dir / f"{PREFIX}_mct_05_variability.png")


def plot_mct_06_nodes_vs_time(records, agg, specs, out_dir):
    """
    Dispersão de nós visitados vs tempo de execução e nós visitados vs tamanho da instância (n).
    Por quê: o número de nós na árvore de busca branch-and-bound determina o tempo de execução.
    Comparar as duas dispersões revela se a poda do algoritmo é
    eficaz (nós ∝ n vs nós ∝ t deve ser idealmente linear se a poda funciona).
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("MCT – Search Tree Nodes vs Runtime and Instance Size\n"
                 + _fig_subtitle(specs),
                 fontsize=11, fontweight="bold")

    inst_list = sorted(agg.keys())
    ns      = [agg[i]["n"]            for i in inst_list]
    nodes_m = [agg[i]["nodes"]["mean"] for i in inst_list
               if agg[i]["nodes"]["n"] > 0]
    times_m = [agg[i]["time"]["mean"]  for i in inst_list
               if agg[i]["nodes"]["n"] > 0]
    ns_v    = [agg[i]["n"] for i in inst_list if agg[i]["nodes"]["n"] > 0]

    ax = axes[0]
    ax.scatter(times_m, nodes_m, color=COLORS["MCT"], alpha=0.7, s=30)
    if len(times_m) > 3:
        coef = np.polyfit(np.log(times_m), np.log(nodes_m), 1)
        xs = np.linspace(min(times_m), max(times_m), 200)
        ax.plot(xs, np.exp(coef[1]) * xs**coef[0], "r--", linewidth=1.5,
                label=f"Trend (slope={coef[0]:.2f})")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Mean runtime (s)"); ax.set_ylabel("Mean nodes visited")
    ax.set_title("Nodes Visited vs Runtime (log-log)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = axes[1]
    ax.scatter(ns_v, nodes_m, color=COLORS["MCT"], alpha=0.7, s=30)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("n (vertices)"); ax.set_ylabel("Mean nodes visited")
    ax.set_title("Nodes Visited vs Instance Size (log-log)")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    _save_fig(fig, out_dir / f"{PREFIX}_mct_06_nodes_vs_time.png")


def plot_mct_07_convergence(records, agg, specs, out_dir):
    """
    Média acumulada ± IC de 95% do tempo de execução em 100 execuções para instâncias selecionadas.
    Por quê: para um algoritmo C++ determinístico, a convergência deve ser rápida
    (baixa variância → IC colapsa rapidamente). Convergência lenta indicaria
    ruído significativo a nível de sistema, exigindo ainda mais execuções.
    """
    fig, ax = plt.subplots(figsize=(11, 7))
    fig.suptitle("MCT – Convergence of Mean Runtime over 100 Runs\n"
                 + _fig_subtitle(specs),
                 fontsize=11, fontweight="bold")

    # Seleciona as 10 instâncias mais lentas para visibilidade
    inst_list = sorted(agg.keys(), key=lambda i: -(agg[i]["time"]["mean"] or 0))[:10]
    cmap = plt.cm.get_cmap("tab10", len(inst_list))

    for idx, inst in enumerate(inst_list):
        per_run = _per_run_means(
            records, "time_s",
            filter_fn=lambda r, _i=inst: r["instance"] == _i and r["status"] == "ok"
        )
        if len(per_run) < 5:
            continue
        runs, cum_mean, lo, hi = _cumulative_stats(per_run)
        color = cmap(idx)
        ax.plot(runs, cum_mean, color=color, linewidth=1.8,
                label=f"{inst} (n={agg[inst]['n']})")
        ax.fill_between(runs, lo, hi, color=color, alpha=0.15)

    ax.set_xlabel("Number of runs")
    ax.set_ylabel("Cumulative mean runtime (s)")
    ax.legend(fontsize=7.5, ncol=2); ax.grid(alpha=0.3)
    fig.tight_layout()
    _save_fig(fig, out_dir / f"{PREFIX}_mct_07_convergence.png")


# ══════════════════════════════════════════════════════════════════════════════
# GRÁFICO RESUMO
# ══════════════════════════════════════════════════════════════════════════════

def plot_summary(recs_a, recs_t, recs_m, agg_a, agg_t, agg_m, specs, out_dir):
    """
    Tabela de estatísticas consolidada comparando os três projetos.
    """
    fig = plt.figure(figsize=(20, 14))
    fig.suptitle(
        f"Benchmark Summary – {N_RUNS} Runs per Project\n"
        "ASAHIRO (Max d-Club)  ·  TSP with Deadlines  ·  MCT (Max Clique)\n"
        + _fig_subtitle(specs),
        fontsize=12, fontweight="bold", y=0.99)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.55, wspace=0.4)

    # ── ASAHIRO: tempo médio por (algo, d) ────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(D_VALUES)); w = 0.35
    ax.bar(x - w/2,
           [agg_a[("FindStar",   d)]["time"]["mean"] for d in D_VALUES],
           w, color=COLORS["FindStar"],   label="FindStar",   alpha=0.85)
    ax.bar(x + w/2,
           [agg_a[("ReFindStar", d)]["time"]["mean"] for d in D_VALUES],
           w, color=COLORS["ReFindStar"], label="ReFindStar", alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels([f"d={d}" for d in D_VALUES])
    ax.set_ylabel("Mean runtime (s)")
    ax.set_title("ASAHIRO – Mean Runtime"); ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # ── TSP: tempo médio por k ─────────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 1])
    valid_k = [k for k in TSP_K_VALUES if agg_t[k]["time"]["n"] > 0]
    ax.bar([f"k={k}" for k in valid_k],
           [agg_t[k]["time"]["mean"] for k in valid_k],
           color=COLORS["TSP"], alpha=0.85)
    ax.set_ylabel("Mean runtime (s)")
    ax.set_title("TSP – Mean Runtime by k")
    ax.set_yscale("log"); ax.grid(axis="y", alpha=0.3)

    # ── MCT: top-15 instâncias por tempo médio ────────────────────────────────
    ax = fig.add_subplot(gs[0, 2])
    top = sorted(agg_m.keys(), key=lambda i: -(agg_m[i]["time"]["mean"] or 0))[:15]
    ax.barh(range(len(top)), [agg_m[i]["time"]["mean"] for i in top],
            color=COLORS["MCT"], alpha=0.85)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([i[:20] for i in top], fontsize=7)
    ax.set_xlabel("Mean runtime (s)")
    ax.set_title("MCT – Top 15 Slowest"); ax.grid(axis="x", alpha=0.3)

    # ── Tabela de estatísticas ─────────────────────────────────────────────────
    ax_tab = fig.add_subplot(gs[1, :])
    ax_tab.axis("off")
    header = ["Project", "Config", "Mean (s)", "Median (s)", "Std", "Min (s)",
              "Max (s)", "Q1 (s)", "Q3 (s)", "CV"]
    rows = [header]

    for d in D_VALUES:
        for alg in ["FindStar", "ReFindStar"]:
            s = agg_a[(alg, d)]["time"]
            if s["n"] == 0: continue
            rows.append(["ASAHIRO", f"{alg} d={d}",
                         f"{s['mean']:.5f}", f"{s['median']:.5f}", f"{s['std']:.5f}",
                         f"{s['min']:.5f}", f"{s['max']:.5f}",
                         f"{s['q1']:.5f}", f"{s['q3']:.5f}", f"{s['cv']:.4f}"])

    for k in valid_k:
        s = agg_t[k]["time"]
        if s["n"] == 0: continue
        rows.append(["TSP", f"k={k}  ({math.factorial(k):,} perms)",
                     f"{s['mean']:.4f}", f"{s['median']:.4f}", f"{s['std']:.4f}",
                     f"{s['min']:.4f}", f"{s['max']:.4f}",
                     f"{s['q1']:.4f}", f"{s['q3']:.4f}", f"{s['cv']:.4f}"])

    all_mct_times = [t for i in agg_m for t in agg_m[i]["times_raw"] if t is not None]
    if all_mct_times:
        s = stats(all_mct_times)
        rows.append(["MCT", f"All instances ({len(agg_m)} inst.)",
                     f"{s['mean']:.5f}", f"{s['median']:.5f}", f"{s['std']:.5f}",
                     f"{s['min']:.5f}", f"{s['max']:.5f}",
                     f"{s['q1']:.5f}", f"{s['q3']:.5f}", f"{s['cv']:.4f}"])

    table = ax_tab.table(cellText=rows[1:], colLabels=rows[0],
                         loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1.0, 1.45)
    row_colors = {"ASAHIRO": "#dbeafe", "TSP": "#dcfce7", "MCT": "#f3e8ff"}
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#1e3a5f")
            cell.set_text_props(color="white", fontweight="bold")
        elif row <= len(rows) - 1:
            proj = rows[row][0]
            cell.set_facecolor(row_colors.get(proj, "white"))

    fig.savefig(out_dir / f"{PREFIX}_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → Plot saved: {out_dir / f'{PREFIX}_summary.png'}")


# ══════════════════════════════════════════════════════════════════════════════
# TABELA NO TERMINAL
# ══════════════════════════════════════════════════════════════════════════════

def print_stats_table(label, agg_dict):
    print(f"\n{'─'*70}")
    print(f"  {label}")
    print(f"{'─'*70}")
    print(f"  {'Config':<22} {'Mean':>9} {'Median':>9} {'Std':>9} "
          f"{'Min':>9} {'Max':>9}  CV")
    for key, val in sorted(agg_dict.items(), key=lambda x: str(x[0])):
        s = val["time"]
        if s["n"] == 0:
            continue
        label_k = (f"d={key[1]} {key[0]}" if isinstance(key, tuple)
                   else f"k={key}" if isinstance(key, int) else str(key))
        print(f"  {label_k:<22} {s['mean']:>9.5f} {s['median']:>9.5f} "
              f"{s['std']:>9.5f} {s['min']:>9.5f} {s['max']:>9.5f}  {s['cv']:.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# PRINCIPAL
# ══════════════════════════════════════════════════════════════════════════════

def main():
    mp.set_start_method("spawn", force=True)

    print("=" * 60)
    print(f"  BENCHMARK {N_RUNS}×  — TCC")
    print(f"  {N_RUNS} runs × 3 projects")
    print("=" * 60)

    out_dir = TCC_DIR
    t_start = time.time()

    # ── Especificações da máquina ─────────────────────────────────────────────
    specs = collect_machine_specs()
    save_machine_specs(specs, out_dir / f"{PREFIX}_machine_specs.json")
    print(f"\n  Machine: {specs_subtitle(specs)}")

    # ── Executa benchmarks (salva CSV imediatamente após cada projeto) ────────
    print("\n[1/3] Running ASAHIRO …")
    recs_a = run_asahiro()
    save_csv(recs_a, out_dir / f"{PREFIX}_asahiro.csv")
    agg_a = aggregate_asahiro(recs_a)
    print_stats_table("ASAHIRO – Runtime by (Algo, d)", agg_a)

    print("\n[2/3] Running TSP …")
    recs_t = run_tsp()
    save_csv(recs_t, out_dir / f"{PREFIX}_tsp.csv")
    agg_t = aggregate_tsp(recs_t)
    print_stats_table("TSP – Runtime by k", agg_t)

    print("\n[3/3] Running MCT …")
    recs_m = run_mct()
    save_csv(recs_m, out_dir / f"{PREFIX}_mct.csv")
    agg_m = aggregate_mct(recs_m)

    print(f"\n{'─'*70}")
    print("  MCT – Top-10 instances by mean runtime")
    print(f"{'─'*70}")
    for inst, val in sorted(agg_m.items(),
                            key=lambda x: -(x[1]["time"]["mean"] or 0))[:10]:
        s = val["time"]
        print(f"  {inst:<22} n={val['n']:>5}  "
              f"mean={s['mean']:.5f}s  cv={s['cv']:.4f}")

    # ── Gera todos os gráficos ────────────────────────────────────────────────
    print("\n" + "═"*60)
    print("  Generating plots …")
    print("═"*60)

    # ASAHIRO (7 gráficos)
    print("\n  — ASAHIRO —")
    plot_asahiro_01_runtime_boxplot(recs_a, agg_a, specs, out_dir)
    plot_asahiro_02_runtime_violin(recs_a, agg_a, specs, out_dir)
    plot_asahiro_03_solution_size(recs_a, agg_a, specs, out_dir)
    plot_asahiro_04_approx_ratio(recs_a, agg_a, specs, out_dir)
    plot_asahiro_05_time_vs_n(recs_a, agg_a, specs, out_dir)
    plot_asahiro_06_speedup(recs_a, agg_a, specs, out_dir)
    plot_asahiro_07_convergence(recs_a, specs, out_dir)

    # TSP (6 gráficos)
    print("\n  — TSP —")
    plot_tsp_01_runtime_boxplot(recs_t, agg_t, specs, out_dir)
    plot_tsp_02_runtime_violin(recs_t, agg_t, specs, out_dir)
    plot_tsp_03_scalability(recs_t, agg_t, specs, out_dir)
    plot_tsp_04_cost_quality(recs_t, agg_t, specs, out_dir)
    plot_tsp_05_factorial_growth(recs_t, agg_t, specs, out_dir)
    plot_tsp_06_convergence(recs_t, specs, out_dir)

    # MCT (7 gráficos)
    print("\n  — MCT —")
    plot_mct_01_time_vs_n(recs_m, agg_m, specs, out_dir)
    plot_mct_02_histogram(recs_m, agg_m, specs, out_dir)
    plot_mct_03_quality_scatter(recs_m, agg_m, specs, out_dir)
    plot_mct_04_approx_ratio(recs_m, agg_m, specs, out_dir)
    plot_mct_05_variability(recs_m, agg_m, specs, out_dir)
    plot_mct_06_nodes_vs_time(recs_m, agg_m, specs, out_dir)
    plot_mct_07_convergence(recs_m, specs, out_dir)

    # Resumo
    print("\n  — Resumo —")
    plot_summary(recs_a, recs_t, recs_m, agg_a, agg_t, agg_m, specs, out_dir)

    elapsed = time.time() - t_start
    print(f"\n{'═'*60}")
    print(f"  Completed in {elapsed/60:.1f} min ({elapsed:.0f} s)")
    print(f"  Output directory: {out_dir}")
    print(f"  CSVs:   {PREFIX}_asahiro.csv, {PREFIX}_tsp.csv, {PREFIX}_mct.csv")
    print(f"  Specs:  {PREFIX}_machine_specs.json")
    print(f"  Plots:  {PREFIX}_asahiro_0[1-7]_*.png")
    print(f"          {PREFIX}_tsp_0[1-6]_*.png")
    print(f"          {PREFIX}_mct_0[1-7]_*.png")
    print(f"          {PREFIX}_summary.png")
    print("═"*60)


if __name__ == "__main__":
    main()
