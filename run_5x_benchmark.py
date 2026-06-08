#!/usr/bin/env python3
"""
5-run benchmark: ASAHIRO (Max d-Club) + TSP with Deadlines + MCT (Max Clique)
Gera análise estatística (média, mediana, desvio padrão, quartis) e gráficos.
"""

import os, sys, csv, time, json, math, subprocess, signal
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import multiprocessing as mp
from collections import defaultdict

# ── Caminhos ──────────────────────────────────────────────────────────────────
TCC_DIR    = Path(__file__).parent
ASAHIRO_DIR = TCC_DIR / "ASAHIRO"
TSP_DIR    = TCC_DIR / "TSP"
MCT_DIR    = TCC_DIR / "MCT_CPP"

sys.path.insert(0, str(ASAHIRO_DIR))
sys.path.insert(0, str(TSP_DIR))

from star import findstar, refindstar, parse_dimacs, DIMACS_KNOWN
from star import _arm_timeout, _disarm_timeout
# _TimeoutError é private – reimportamos via nome de módulo
import star as _star_mod
_TimeoutError = _star_mod._TimeoutError

from tsp_with_deadlines import TSPWithDeadlines
from run_experiments import (load_tsplib, generate_feasible_deadlines,
                              INSTANCES as TSP_INSTANCES, MAX_N_FOR_K,
                              TIGHTNESS, SEED, run_with_timeout)

# ── Constantes ────────────────────────────────────────────────────────────────
N_RUNS          = 5
D_VALUES        = [2, 3, 4]
TSP_K_VALUES    = [3, 5, 7, 10, 11]
ASAHIRO_TIMEOUT = 300     # s por chamada
MCT_TIMEOUT_S   = 30      # s por instância
TSP_TIMEOUT_S   = 300     # s por combinação (usa valor original)

# Combinações TSP que completaram no run de referência (sem TLE / sem erro)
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

# ── Utilitários ───────────────────────────────────────────────────────────────

def stats(values):
    """Estatísticas descritivas de uma lista de floats."""
    arr = np.array([v for v in values if v is not None and not np.isnan(v)], dtype=float)
    if len(arr) == 0:
        return dict(n=0, mean=np.nan, median=np.nan, std=np.nan,
                    min=np.nan, max=np.nan, q1=np.nan, q3=np.nan, cv=np.nan)
    return dict(
        n=len(arr), mean=float(np.mean(arr)), median=float(np.median(arr)),
        std=float(np.std(arr)), min=float(np.min(arr)), max=float(np.max(arr)),
        q1=float(np.percentile(arr, 25)), q3=float(np.percentile(arr, 75)),
        cv=float(np.std(arr) / np.mean(arr)) if np.mean(arr) > 0 else 0.0,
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

# ── ═══════════════════════════════════════════════════════════════════════════
# PROJETO 1: ASAHIRO – Max d-Club (FindStar e ReFindStar)
# ═══════════════════════════════════════════════════════════════════════════════

def run_asahiro():
    print("\n" + "═"*60)
    print("  ASAHIRO: Max d-Club  (FindStar & ReFindStar)")
    print("═"*60)
    insts_dir = ASAHIRO_DIR / "instancias"
    files = sorted(list(insts_dir.glob("*.clq")) + list(insts_dir.glob("*.col")))
    records = []
    for run_id in range(1, N_RUNS + 1):
        print(f"\n  [Run {run_id}/{N_RUNS}]  ({len(files)} instâncias × {len(D_VALUES)} valores de d)")
        for fpath in files:
            inst = fpath.stem
            try:
                n, adj = parse_dimacs(str(fpath))
            except Exception:
                continue
            m = sum(len(adj[v]) for v in adj) // 2
            known = DIMACS_KNOWN.get(inst)

            for d in D_VALUES:
                # FindStar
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

                # ReFindStar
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

                records.append({
                    "projeto": "ASAHIRO", "run": run_id,
                    "instance": inst, "n": n, "m": m, "d": d,
                    "fs_size": fs_size, "fs_time": fs_time,
                    "rs_size": rs_size, "rs_time": rs_time,
                    "known": known,
                    "fs_ratio": round(known / fs_size, 4) if known and fs_size else None,
                    "rs_ratio": round(known / rs_size, 4) if known and rs_size else None,
                })

        total_fs = sum(r["fs_time"] for r in records if r["run"] == run_id and r["fs_time"])
        total_rs = sum(r["rs_time"] for r in records if r["run"] == run_id and r["rs_time"])
        print(f"    FS total={total_fs:.2f}s  RS total={total_rs:.2f}s")

    return records


# ── ═══════════════════════════════════════════════════════════════════════════
# PROJETO 2: TSP with Deadlines
# ═══════════════════════════════════════════════════════════════════════════════

def _tsp_worker(dist_list, deadlines, result_q):
    """Worker para timeout via processo separado."""
    import numpy as _np, time as _t, sys as _sys, os as _os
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
    # Pré-carrega distâncias (evita re-parse em cada run)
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
                records.append({
                    "projeto": "TSP", "run": run_id,
                    "instance": stem, "n": n, "k": k,
                    "perms": math.factorial(k),
                    "feasible": res.get("feasible", False),
                    "cost": res.get("cost"),
                    "runtime": res.get("runtime", 0.0),
                    "timed_out": timed_out,
                })
                flag = " TLE" if timed_out else ""
                print(f"    {stem:<12} k={k:<3} t={res['runtime']:.3f}s{flag}")
    return records


# ── ═══════════════════════════════════════════════════════════════════════════
# PROJETO 3: MCT – Maximum Clique (C++)
# ═══════════════════════════════════════════════════════════════════════════════

def get_mct_binary(n: int) -> Path:
    if   n <= 256:  return MCT_DIR / "mct-256"
    elif n <= 384:  return MCT_DIR / "mct-384"
    elif n <= 512:  return MCT_DIR / "mct-512"
    elif n <= 1024: return MCT_DIR / "mct-1024"
    elif n <= 2048: return MCT_DIR / "mct-2048"
    else:           return MCT_DIR / "mct"


def get_mct_fast_instances(max_time_s: float = 10.0):
    """Retorna lista de filenames (sem path) de instâncias que completaram < max_time_s."""
    ref = TCC_DIR / "mct_results.csv"
    fast = []
    with open(ref) as fh:
        for row in csv.DictReader(fh):
            if row["status"] == "ok" and float(row["time_ms"]) / 1000 < max_time_s:
                fast.append(row["filename"])
    return fast


def run_mct_instance(binary: Path, fpath: Path, n: int, timeout_s: int):
    prefix = f"/tmp/mct_bench5x_{os.getpid()}"
    try:
        subprocess.run(
            [str(binary), str(fpath), prefix, str(timeout_s)],
            capture_output=True, text=True,
            timeout=timeout_s + 15,
            cwd=str(MCT_DIR),
        )
    except subprocess.TimeoutExpired:
        return {"status": "TLE", "clique_size": None, "nodes_visited": None, "time_ms": timeout_s * 1000.0}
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

    # Obtém n para cada instância (parse rápido da linha 'p')
    def get_n(fpath):
        with open(fpath) as fh:
            for line in fh:
                if line.startswith("p "):
                    return int(line.split()[2])
        return 9999

    inst_n = {f: get_n(f) for f in files}
    records = []

    for run_id in range(1, N_RUNS + 1):
        print(f"\n  [Run {run_id}/{N_RUNS}]  ({len(files)} instâncias)")
        run_t = 0.0
        for fpath in files:
            n = inst_n[fpath]
            binary = get_mct_binary(n)
            res = run_mct_instance(binary, fpath, n, MCT_TIMEOUT_S)
            known = DIMACS_KNOWN.get(fpath.stem)
            records.append({
                "projeto": "MCT", "run": run_id,
                "instance": fpath.stem, "n": n,
                "status": res["status"],
                "clique_size": res["clique_size"],
                "nodes_visited": res["nodes_visited"],
                "time_ms": res["time_ms"],
                "time_s": res["time_ms"] / 1000.0 if res["time_ms"] else None,
                "known": known,
                "ratio": round(res["clique_size"] / known, 4) if known and res["clique_size"] else None,
            })
            run_t += res["time_ms"] / 1000.0
        print(f"    Tempo total da run: {run_t:.2f}s")
    return records


# ── ═══════════════════════════════════════════════════════════════════════════
# ESTATÍSTICAS AGREGADAS
# ═══════════════════════════════════════════════════════════════════════════════

def aggregate_asahiro(records):
    """Por (d, algoritmo): distribuição de runtimes e tamanhos."""
    result = {}
    for algo, time_col, size_col in [("FindStar","fs_time","fs_size"),
                                      ("ReFindStar","rs_time","rs_size")]:
        for d in D_VALUES:
            subset = [r for r in records if r["d"] == d]
            times = [r[time_col] for r in subset if r[time_col] is not None]
            sizes = [r[size_col] for r in subset if r[size_col] is not None]
            ratios = [r["fs_ratio" if algo == "FindStar" else "rs_ratio"]
                      for r in subset
                      if r["fs_ratio" if algo == "FindStar" else "rs_ratio"] is not None]
            result[(algo, d)] = {
                "time": stats(times),
                "size": stats(sizes),
                "ratio": stats(ratios),
                "times_raw": times,
                "sizes_raw": sizes,
            }
    return result


def aggregate_tsp(records):
    """Por k: runtimes e custos."""
    result = {}
    for k in TSP_K_VALUES:
        subset = [r for r in records if r["k"] == k and not r.get("timed_out")]
        times  = [r["runtime"] for r in subset]
        costs  = [r["cost"] for r in subset if r["cost"] is not None]
        result[k] = {
            "time": stats(times),
            "cost": stats(costs),
            "times_raw": times,
            "costs_raw": costs,
            "n_runs": len(subset),
            "feasible": sum(1 for r in subset if r["feasible"]),
        }
    return result


def aggregate_mct(records):
    """Por instância: runtimes e tamanhos de clique."""
    by_inst = defaultdict(list)
    for r in records:
        if r["status"] == "ok":
            by_inst[r["instance"]].append(r)

    result = {}
    for inst, rows in by_inst.items():
        times  = [r["time_s"] for r in rows if r["time_s"] is not None]
        cliques = [r["clique_size"] for r in rows if r["clique_size"]]
        result[inst] = {
            "n": rows[0]["n"], "known": rows[0]["known"],
            "time": stats(times), "clique": stats(cliques),
            "times_raw": times, "cliques_raw": cliques,
        }
    return result


# ── ═══════════════════════════════════════════════════════════════════════════
# GRÁFICOS
# ═══════════════════════════════════════════════════════════════════════════════

COLORS = {
    "FindStar":   "#2563eb",
    "ReFindStar": "#dc2626",
    "TSP":        "#16a34a",
    "MCT":        "#9333ea",
}
D_COLORS = {2: "#f59e0b", 3: "#3b82f6", 4: "#10b981"}


def _bp_style(bp, color):
    for element in ["boxes", "whiskers", "caps", "fliers"]:
        for patch in bp[element]:
            patch.set_color(color)
    for med in bp["medians"]:
        med.set_color("white")
        med.set_linewidth(2)


def plot_asahiro(records, agg, output_path):
    fig = plt.figure(figsize=(18, 14))
    fig.suptitle("ASAHIRO – Análise Estatística: Max d-Club\n"
                 f"(5 execuções × {len(set(r['instance'] for r in records))//len(D_VALUES)} instâncias × {len(D_VALUES)} valores de d)",
                 fontsize=13, fontweight="bold", y=0.98)
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.38)

    # ── Linha 1: Box plots de tempo (FindStar vs ReFindStar) por d ────────────
    for col, d in enumerate(D_VALUES):
        ax = fig.add_subplot(gs[0, col])
        data_fs = agg[("FindStar",   d)]["times_raw"]
        data_rs = agg[("ReFindStar", d)]["times_raw"]
        bp = ax.boxplot([data_fs, data_rs], patch_artist=True, notch=False,
                        widths=0.5, showfliers=False)
        bp["boxes"][0].set_facecolor(COLORS["FindStar"])
        bp["boxes"][1].set_facecolor(COLORS["ReFindStar"])
        for med in bp["medians"]:
            med.set_color("white"); med.set_linewidth(2.5)
        ax.set_title(f"Tempo – d={d}", fontsize=11, fontweight="bold")
        ax.set_xticks([1, 2]); ax.set_xticklabels(["FindStar", "ReFindStar"], fontsize=9)
        ax.set_ylabel("Tempo (s)", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        # Anotar média e mediana
        for i, (alg, data) in enumerate([("FS", data_fs), ("RS", data_rs)], 1):
            if data:
                m, med = np.mean(data), np.median(data)
                ax.text(i, ax.get_ylim()[1] * 0.95, f"μ={m:.3f}\nmd={med:.3f}",
                        ha="center", va="top", fontsize=7.5,
                        color=COLORS["FindStar" if alg=="FS" else "ReFindStar"])

    # ── Linha 2: Tamanho médio d-club por d (barras agrupadas) ───────────────
    ax2 = fig.add_subplot(gs[1, :2])
    x     = np.arange(len(D_VALUES))
    w     = 0.35
    means_fs = [agg[("FindStar",   d)]["size"]["mean"] for d in D_VALUES]
    std_fs   = [agg[("FindStar",   d)]["size"]["std"]  for d in D_VALUES]
    means_rs = [agg[("ReFindStar", d)]["size"]["mean"] for d in D_VALUES]
    std_rs   = [agg[("ReFindStar", d)]["size"]["std"]  for d in D_VALUES]
    ax2.bar(x - w/2, means_fs, w, yerr=std_fs, capsize=4,
            color=COLORS["FindStar"],   label="FindStar",   alpha=0.85)
    ax2.bar(x + w/2, means_rs, w, yerr=std_rs, capsize=4,
            color=COLORS["ReFindStar"], label="ReFindStar", alpha=0.85)
    ax2.set_xticks(x); ax2.set_xticklabels([f"d={d}" for d in D_VALUES])
    ax2.set_ylabel("Tamanho médio d-club"); ax2.set_title("Tamanho Médio do d-Club por Algoritmo")
    ax2.legend(); ax2.grid(axis="y", alpha=0.3)

    # ── Linha 2, col 3: Razão de aproximação (d=2) ───────────────────────────
    ax3 = fig.add_subplot(gs[1, 2])
    ratios_fs = [r["fs_ratio"] for r in records if r["d"] == 2 and r["fs_ratio"] is not None]
    ratios_rs = [r["rs_ratio"] for r in records if r["d"] == 2 and r["rs_ratio"] is not None]
    ax3.hist(ratios_fs, bins=20, alpha=0.6, color=COLORS["FindStar"],   label="FindStar")
    ax3.hist(ratios_rs, bins=20, alpha=0.6, color=COLORS["ReFindStar"], label="ReFindStar")
    ax3.set_xlabel("Razão clique_ótimo / d-club"); ax3.set_ylabel("Frequência")
    ax3.set_title("Distribuição da Razão de Apx. (d=2)")
    ax3.legend(fontsize=8); ax3.grid(alpha=0.3)

    # ── Linha 3: Tempo vs n (scatter) ─────────────────────────────────────────
    for col, d in enumerate(D_VALUES):
        ax = fig.add_subplot(gs[2, col])
        seen = {}
        for r in records:
            if r["d"] != d:
                continue
            key = (r["instance"], r["run"])
            if key not in seen:
                seen[key] = r
        ns_fs = [r["n"] for r in seen.values() if r["fs_time"] is not None]
        ts_fs = [r["fs_time"] for r in seen.values() if r["fs_time"] is not None]
        ns_rs = [r["n"] for r in seen.values() if r["rs_time"] is not None]
        ts_rs = [r["rs_time"] for r in seen.values() if r["rs_time"] is not None]
        ax.scatter(ns_fs, ts_fs, s=12, alpha=0.5, color=COLORS["FindStar"],
                   label="FindStar")
        ax.scatter(ns_rs, ts_rs, s=12, alpha=0.5, color=COLORS["ReFindStar"],
                   label="ReFindStar", marker="^")
        ax.set_xlabel("n (vértices)"); ax.set_ylabel("Tempo (s)")
        ax.set_title(f"Tempo vs n  (d={d})"); ax.legend(fontsize=7)
        ax.grid(alpha=0.3)

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → Gráfico salvo: {output_path}")


def plot_tsp(records, agg, output_path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("TSP with Deadlines – Análise Estatística\n"
                 f"(5 execuções × instâncias TSPLIB, k ∈ {{3,5,7,10,11}})",
                 fontsize=13, fontweight="bold")

    # ── [0,0]: Runtime médio por k (escala log) com barras de erro ────────────
    ax = axes[0, 0]
    valid_k = [k for k in TSP_K_VALUES if agg[k]["time"]["n"] > 0]
    means = [agg[k]["time"]["mean"]   for k in valid_k]
    stds  = [agg[k]["time"]["std"]    for k in valid_k]
    meds  = [agg[k]["time"]["median"] for k in valid_k]
    perms = [math.factorial(k) for k in valid_k]
    ax.errorbar(valid_k, means, yerr=stds, fmt="o-", color=COLORS["TSP"],
                capsize=5, label="Média ± dp", linewidth=2)
    ax.plot(valid_k, meds, "s--", color="#166534", label="Mediana", linewidth=1.5)
    ax.set_yscale("log"); ax.set_xlabel("k"); ax.set_ylabel("Tempo (s) — escala log")
    ax.set_title("Tempo de Execução por k"); ax.legend(); ax.grid(alpha=0.3)

    # ── [0,1]: Box plot por k ─────────────────────────────────────────────────
    ax = axes[0, 1]
    data_by_k = [agg[k]["times_raw"] for k in valid_k]
    bp = ax.boxplot(data_by_k, labels=[f"k={k}" for k in valid_k],
                    patch_artist=True, widths=0.5)
    for box in bp["boxes"]:
        box.set_facecolor(COLORS["TSP"])
        box.set_alpha(0.7)
    for med in bp["medians"]:
        med.set_color("white"); med.set_linewidth(2.5)
    ax.set_yscale("log"); ax.set_ylabel("Tempo (s) — escala log")
    ax.set_title("Distribuição do Tempo por k"); ax.grid(axis="y", alpha=0.3)

    # ── [1,0]: Custo do tour por k (boxplot) ─────────────────────────────────
    ax = axes[1, 0]
    data_cost = [agg[k]["costs_raw"] for k in valid_k if agg[k]["costs_raw"]]
    labels_cost = [f"k={k}" for k in valid_k if agg[k]["costs_raw"]]
    if data_cost:
        bp = ax.boxplot(data_cost, labels=labels_cost, patch_artist=True, widths=0.5)
        for box in bp["boxes"]:
            box.set_facecolor("#16a34a"); box.set_alpha(0.7)
        for med in bp["medians"]:
            med.set_color("white"); med.set_linewidth(2.5)
    ax.set_ylabel("Custo do Tour"); ax.set_title("Custo do Tour por k")
    ax.grid(axis="y", alpha=0.3)

    # ── [1,1]: Runtime por instância (k=3 vs k=7, scatter) ───────────────────
    ax = axes[1, 1]
    insts = sorted({r["instance"] for r in records})
    for k, marker, label in [(3, "o", "k=3"), (5, "s", "k=5"), (7, "^", "k=7")]:
        xs, ys = [], []
        for inst in insts:
            ns = [r["n"] for r in records if r["instance"] == inst]
            ts = [r["runtime"] for r in records if r["instance"] == inst and r["k"] == k
                  and not r.get("timed_out")]
            if ns and ts:
                xs.append(ns[0])
                ys.append(np.mean(ts))
        ax.scatter(xs, ys, s=40, marker=marker, label=label, alpha=0.8)
    ax.set_xlabel("n (vértices)"); ax.set_ylabel("Tempo médio (s)")
    ax.set_title("Escalabilidade: Tempo vs n por k"); ax.legend(); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → Gráfico salvo: {output_path}")


def plot_mct(records, agg, output_path):
    if not agg:
        print("  [MCT] Sem dados para plotar.")
        return
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("MCT – Maximum Clique: Análise Estatística\n"
                 f"(5 execuções × {len(agg)} instâncias resolvidas ≤ 10s)",
                 fontsize=13, fontweight="bold")

    inst_list = sorted(agg.keys(), key=lambda i: agg[i]["n"])
    ns   = [agg[i]["n"] for i in inst_list]
    tmeans = [agg[i]["time"]["mean"] for i in inst_list]
    tstds  = [agg[i]["time"]["std"]  for i in inst_list]
    cmeans = [agg[i]["clique"]["mean"] for i in inst_list]

    # ── [0,0]: Tempo vs n (scatter com barras de erro) ────────────────────────
    ax = axes[0, 0]
    ax.errorbar(ns, tmeans, yerr=tstds, fmt="o", color=COLORS["MCT"],
                capsize=3, alpha=0.7, markersize=5)
    ax.set_xlabel("n (vértices)"); ax.set_ylabel("Tempo médio (s)")
    ax.set_title("Tempo de Execução vs Tamanho (n)"); ax.grid(alpha=0.3)
    # Linha de tendência
    try:
        valid = [(n, t) for n, t in zip(ns, tmeans) if t and t > 0]
        if len(valid) > 3:
            xv = np.log([v[0] for v in valid])
            yv = np.log([v[1] for v in valid])
            coef = np.polyfit(xv, yv, 1)
            xs_fit = np.linspace(min(ns), max(ns), 100)
            ax.plot(xs_fit, np.exp(coef[1]) * xs_fit ** coef[0],
                    "r--", linewidth=1.5, alpha=0.7,
                    label=f"Tendência n^{coef[0]:.2f}")
            ax.legend(fontsize=8)
    except Exception:
        pass

    # ── [0,1]: Histograma de runtimes ────────────────────────────────────────
    ax = axes[0, 1]
    all_times = [t for i in inst_list for t in agg[i]["times_raw"] if t]
    if all_times:
        ax.hist(all_times, bins=25, color=COLORS["MCT"], alpha=0.7, edgecolor="white")
        ax.axvline(np.mean(all_times), color="red", linewidth=2,
                   label=f"Média={np.mean(all_times):.3f}s")
        ax.axvline(np.median(all_times), color="orange", linewidth=2, linestyle="--",
                   label=f"Mediana={np.median(all_times):.3f}s")
    ax.set_xlabel("Tempo (s)"); ax.set_ylabel("Frequência")
    ax.set_title("Distribuição dos Tempos (todas instâncias)"); ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # ── [1,0]: Clique ótimo vs encontrado ────────────────────────────────────
    ax = axes[1, 0]
    xs_known, ys_found = [], []
    for i in inst_list:
        k = agg[i]["known"]
        c = agg[i]["clique"]["mean"]
        if k and c:
            xs_known.append(k)
            ys_found.append(c)
    if xs_known:
        ax.scatter(xs_known, ys_found, color=COLORS["MCT"], alpha=0.75, s=30)
        lim = max(max(xs_known), max(ys_found)) * 1.05
        ax.plot([0, lim], [0, lim], "r--", linewidth=1.5, label="Ótimo = Encontrado")
        ax.set_xlabel("Clique máximo ótimo (referência DIMACS)")
        ax.set_ylabel("Clique encontrado (MCT)")
        ax.set_title("Qualidade da Solução: Ótimo vs Encontrado")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # ── [1,1]: Coeficiente de variação do tempo por instância ────────────────
    ax = axes[1, 1]
    cvs = [agg[i]["time"]["cv"] for i in inst_list if agg[i]["time"]["cv"] is not None]
    inst_labels = [i for i in inst_list if agg[i]["time"]["cv"] is not None]
    if cvs:
        ax.barh(range(len(cvs)), cvs, color=COLORS["MCT"], alpha=0.7)
        ax.set_yticks(range(len(cvs)))
        ax.set_yticklabels([l[:18] for l in inst_labels], fontsize=6)
        ax.set_xlabel("Coef. de Variação (dp/média)")
        ax.set_title("Variabilidade do Tempo por Instância\n(menor = mais estável)")
        ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → Gráfico salvo: {output_path}")


def plot_summary(agg_a, agg_t, agg_m, output_path):
    """Gráfico comparativo geral com tabela de estatísticas."""
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle("Resumo Estatístico – 5 Execuções por Projeto\n"
                 "ASAHIRO (Max d-Club)  ·  TSP with Deadlines  ·  MCT (Max Clique)",
                 fontsize=14, fontweight="bold", y=0.99)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.4)

    # ── ASAHIRO: média do tempo por algoritmo e d ────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(len(D_VALUES))
    w = 0.35
    ax.bar(x - w/2,
           [agg_a[("FindStar",   d)]["time"]["mean"] for d in D_VALUES],
           w, color=COLORS["FindStar"],   label="FindStar", alpha=0.85)
    ax.bar(x + w/2,
           [agg_a[("ReFindStar", d)]["time"]["mean"] for d in D_VALUES],
           w, color=COLORS["ReFindStar"], label="ReFindStar", alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels([f"d={d}" for d in D_VALUES])
    ax.set_ylabel("Tempo médio (s)"); ax.set_title("ASAHIRO – Tempo Médio")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    # ── TSP: média do tempo por k ─────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 1])
    valid_k = [k for k in TSP_K_VALUES if agg_t[k]["time"]["n"] > 0]
    ax.bar([f"k={k}" for k in valid_k],
           [agg_t[k]["time"]["mean"] for k in valid_k],
           color=COLORS["TSP"], alpha=0.85)
    ax.set_ylabel("Tempo médio (s)"); ax.set_title("TSP – Tempo Médio por k")
    ax.set_yscale("log"); ax.grid(axis="y", alpha=0.3)

    # ── MCT: top instâncias por tempo médio ──────────────────────────────────
    ax = fig.add_subplot(gs[0, 2])
    inst_list = sorted(agg_m.keys(), key=lambda i: agg_m[i]["time"]["mean"], reverse=True)[:15]
    tmeans = [agg_m[i]["time"]["mean"] for i in inst_list]
    ax.barh(range(len(inst_list)), tmeans, color=COLORS["MCT"], alpha=0.85)
    ax.set_yticks(range(len(inst_list)))
    ax.set_yticklabels([i[:20] for i in inst_list], fontsize=7)
    ax.set_xlabel("Tempo médio (s)"); ax.set_title("MCT – 15 Instâncias Mais Lentas")
    ax.grid(axis="x", alpha=0.3)

    # ── Tabela estatística consolidada ───────────────────────────────────────
    ax_tab = fig.add_subplot(gs[1, :])
    ax_tab.axis("off")
    rows = [["Projeto", "Algoritmo/Config", "Média (s)", "Mediana (s)",
             "Desvio Padrão", "Mín (s)", "Máx (s)", "Q1 (s)", "Q3 (s)", "CV"]]

    for d in D_VALUES:
        for alg in ["FindStar", "ReFindStar"]:
            s = agg_a[(alg, d)]["time"]
            rows.append([f"ASAHIRO", f"{alg} d={d}",
                         f"{s['mean']:.4f}", f"{s['median']:.4f}",
                         f"{s['std']:.4f}", f"{s['min']:.4f}", f"{s['max']:.4f}",
                         f"{s['q1']:.4f}", f"{s['q3']:.4f}", f"{s['cv']:.3f}"])

    for k in valid_k:
        s = agg_t[k]["time"]
        rows.append([f"TSP", f"k={k}  ({math.factorial(k):,} perms)",
                     f"{s['mean']:.3f}", f"{s['median']:.3f}",
                     f"{s['std']:.3f}", f"{s['min']:.3f}", f"{s['max']:.3f}",
                     f"{s['q1']:.3f}", f"{s['q3']:.3f}", f"{s['cv']:.3f}"])

    all_mct_times = [t for i in agg_m for t in agg_m[i]["times_raw"] if t is not None]
    if all_mct_times:
        s = stats(all_mct_times)
        rows.append([f"MCT", f"Todas instâncias ({len(agg_m)} inst.)",
                     f"{s['mean']:.4f}", f"{s['median']:.4f}",
                     f"{s['std']:.4f}", f"{s['min']:.4f}", f"{s['max']:.4f}",
                     f"{s['q1']:.4f}", f"{s['q3']:.4f}", f"{s['cv']:.3f}"])

    col_widths = [0.08, 0.16, 0.08, 0.09, 0.10, 0.08, 0.08, 0.08, 0.08, 0.07]
    table = ax_tab.table(cellText=rows[1:], colLabels=rows[0],
                         loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1.0, 1.4)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#1e3a5f")
            cell.set_text_props(color="white", fontweight="bold")
        elif rows[row][0] == "ASAHIRO":
            cell.set_facecolor("#dbeafe")
        elif rows[row][0] == "TSP":
            cell.set_facecolor("#dcfce7")
        elif rows[row][0] == "MCT":
            cell.set_facecolor("#f3e8ff")

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  → Gráfico salvo: {output_path}")


# ── ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def print_stats_table(label, agg_dict):
    print(f"\n{'─'*70}")
    print(f"  {label}")
    print(f"{'─'*70}")
    print(f"  {'Config':<22} {'Média':>9} {'Mediana':>9} {'Std':>9} "
          f"{'Mín':>9} {'Máx':>9}  CV")
    for key, val in sorted(agg_dict.items(), key=lambda x: str(x[0])):
        s = val["time"]
        if s["n"] == 0:
            continue
        label_k = (f"d={key[1]} {key[0]}" if isinstance(key, tuple)
                   else f"k={key}" if isinstance(key, int) else str(key))
        print(f"  {label_k:<22} {s['mean']:>9.4f} {s['median']:>9.4f} {s['std']:>9.4f} "
              f"{s['min']:>9.4f} {s['max']:>9.4f}  {s['cv']:.3f}")


def main():
    mp.set_start_method("spawn", force=True)

    print("=" * 60)
    print(f"  BENCHMARK 5× — TCC")
    print(f"  {N_RUNS} execuções × 3 projetos")
    print("=" * 60)

    t_start = time.time()

    # ── Executar projetos ─────────────────────────────────────────────────────
    recs_a = run_asahiro()
    recs_t = run_tsp()
    recs_m = run_mct()

    # ── Salvar CSVs brutos ────────────────────────────────────────────────────
    save_csv(recs_a, TCC_DIR / "bench5x_asahiro.csv")
    save_csv(recs_t, TCC_DIR / "bench5x_tsp.csv")
    save_csv(recs_m, TCC_DIR / "bench5x_mct.csv")

    # ── Agregar estatísticas ──────────────────────────────────────────────────
    agg_a = aggregate_asahiro(recs_a)
    agg_t = aggregate_tsp(recs_t)
    agg_m = aggregate_mct(recs_m)

    # ── Exibir tabelas no terminal ────────────────────────────────────────────
    print_stats_table("ASAHIRO – Tempo por (Algoritmo, d)", agg_a)
    print_stats_table("TSP – Tempo por k", agg_t)

    print(f"\n{'─'*70}")
    print("  MCT – Tempo por Instância (resumo top-10 por média)")
    print(f"{'─'*70}")
    top10 = sorted(agg_m.items(), key=lambda x: x[1]["time"]["mean"], reverse=True)[:10]
    print(f"  {'Instância':<22} {'n':>6} {'Média(s)':>9} {'Mediana(s)':>11} "
          f"{'Std':>8} {'Mín':>8} {'Máx':>8}")
    for inst, val in top10:
        s = val["time"]
        print(f"  {inst:<22} {val['n']:>6} {s['mean']:>9.4f} {s['median']:>11.4f} "
              f"{s['std']:>8.4f} {s['min']:>8.4f} {s['max']:>8.4f}")

    # ── Gerar gráficos ────────────────────────────────────────────────────────
    print("\n" + "═"*60)
    print("  Gerando gráficos...")
    print("═"*60)
    plot_asahiro(recs_a, agg_a, TCC_DIR / "bench5x_asahiro.png")
    plot_tsp(recs_t,    agg_t,  TCC_DIR / "bench5x_tsp.png")
    plot_mct(recs_m,    agg_m,  TCC_DIR / "bench5x_mct.png")
    plot_summary(agg_a, agg_t, agg_m, TCC_DIR / "bench5x_summary.png")

    elapsed = time.time() - t_start
    print(f"\n{'═'*60}")
    print(f"  Concluído em {elapsed/60:.1f} min ({elapsed:.0f}s)")
    print(f"  Arquivos gerados em: {TCC_DIR}")
    print("═"*60)


if __name__ == "__main__":
    main()
