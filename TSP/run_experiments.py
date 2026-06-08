import sys
import os
import time
import math
import json
import multiprocessing as mp
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from tsp_with_deadlines import TSPWithDeadlines

def _geo_dist(lat1, lon1, lat2, lon2) -> int:
    """Distância geográfica conforme definida na especificação TSPLIB 95."""
    PI = 3.141592
    RRR = 6378.388
    import math as _m
    q1 = _m.cos(lon1 - lon2)
    q2 = _m.cos(lat1 - lat2)
    q3 = _m.cos(lat1 + lat2)
    return int(RRR * _m.acos(0.5 * ((1 + q1) * q2 - (1 - q1) * q3)) + 1.0)


def _to_geo_rad(x):
    """Converte coordenada GEO do TSPLIB (graus.minutos) para radianos."""
    PI = 3.141592
    deg = int(x)
    minutes = x - deg
    return PI * (deg + 5.0 * minutes / 3.0) / 180.0


def load_tsplib(filepath: str) -> Tuple[np.ndarray, dict]:
    """
    Carrega um arquivo TSPLIB .tsp e retorna (distance_matrix, metadata).
    Formatos suportados: EUC_2D, CEIL_2D, MAN_2D, GEO, ATT,
                         EXPLICIT/FULL_MATRIX, EXPLICIT/UPPER_ROW,
                         EXPLICIT/LOWER_DIAG_ROW.
    """
    with open(filepath) as f:
        lines = f.read().splitlines()

    meta: dict = {}
    coords: list = []
    weights_raw: list = []
    reading_coords = False
    reading_weights = False

    for line in lines:
        line = line.strip()
        if not line or line == "EOF":
            reading_coords = reading_weights = False
            continue

        if ":" in line and not reading_coords and not reading_weights:
            key, _, val = line.partition(":")
            key = key.strip().upper().replace(" ", "").replace("_", "")
            val = val.strip()
            if key == "DIMENSION":
                meta["dimension"] = int(val)
            elif key == "EDGEWEIGHTTYPE":
                meta["edge_weight_type"] = val.upper()
            elif key == "EDGEWEIGHTFORMAT":
                meta["edge_weight_format"] = val.strip().upper()
            elif key == "NAME":
                meta["name"] = val
            continue

        if line.startswith("NODE_COORD_SECTION"):
            reading_coords = True
            reading_weights = False
            continue
        if line.startswith("EDGE_WEIGHT_SECTION"):
            reading_weights = True
            reading_coords = False
            continue
        if line.startswith("DISPLAY_DATA_SECTION") or line.startswith("TOUR_SECTION"):
            reading_coords = reading_weights = False
            continue

        if reading_coords:
            parts = line.split()
            if len(parts) >= 3:
                coords.append((float(parts[1]), float(parts[2])))
        elif reading_weights:
            weights_raw.extend(int(x) for x in line.split())

    n = meta.get("dimension", 0)
    if n == 0:
        raise ValueError(f"DIMENSION not found in {filepath}")

    ewt = meta.get("edge_weight_type", "EUC_2D")
    ewf = meta.get("edge_weight_format", "")
    d = np.zeros((n, n), dtype=float)

    if ewt == "EXPLICIT":
        if ewf == "FULL_MATRIX":
            if len(weights_raw) < n * n:
                raise ValueError(f"FULL_MATRIX expects {n*n} values, got {len(weights_raw)}")
            for i in range(n):
                for j in range(n):
                    d[i][j] = weights_raw[i * n + j]
        elif ewf == "UPPER_ROW":
            idx = 0
            for i in range(n - 1):
                for j in range(i + 1, n):
                    v = weights_raw[idx]; idx += 1
                    d[i][j] = d[j][i] = v
        elif ewf in ("LOWER_DIAG_ROW", "LOWER_DIAG"):
            idx = 0
            for i in range(n):
                for j in range(i + 1):
                    v = weights_raw[idx]; idx += 1
                    d[i][j] = d[j][i] = v
        elif ewf in ("UPPER_DIAG_ROW", "UPPER_DIAG"):
            idx = 0
            for i in range(n):
                for j in range(i, n):
                    v = weights_raw[idx]; idx += 1
                    d[i][j] = d[j][i] = v
        else:
            raise ValueError(f"Unsupported EDGE_WEIGHT_FORMAT: {ewf}")

    elif coords:
        if ewt == "GEO":
            lats = [_to_geo_rad(c[0]) for c in coords]
            lons = [_to_geo_rad(c[1]) for c in coords]
            for i in range(n):
                for j in range(n):
                    if i != j:
                        d[i][j] = _geo_dist(lats[i], lons[i], lats[j], lons[j])
        elif ewt == "ATT":
            arr = np.array(coords)
            for i in range(n):
                for j in range(n):
                    if i != j:
                        rij = math.sqrt(((arr[i, 0] - arr[j, 0]) ** 2 +
                                          (arr[i, 1] - arr[j, 1]) ** 2) / 10.0)
                        tij = round(rij)
                        d[i][j] = tij + 1 if tij < rij else tij
        elif ewt == "CEIL_2D":
            arr = np.array(coords)
            for i in range(n):
                for j in range(n):
                    if i != j:
                        d[i][j] = math.ceil(np.linalg.norm(arr[i] - arr[j]))
        else:  # EUC_2D, MAN_2D, padrão
            arr = np.array(coords)
            for i in range(n):
                for j in range(n):
                    if i != j:
                        d[i][j] = np.linalg.norm(arr[i] - arr[j])
    else:
        raise ValueError(f"Cannot compute distances: no coords and non-EXPLICIT type ({ewt})")

    return d, meta


# ── Gerador de prazos ──────────────────────────────────────────────────────────

def generate_feasible_deadlines(distances: np.ndarray, k: int,
                                 tightness: float = 1.8, seed: int = 42) -> Dict[int, float]:
    """
    Seleciona k vértices aleatórios não-iniciais e atribui prazos com base no
    tempo acumulado de viagem direta a partir do vértice 0, multiplicado por tightness.
    """
    n = len(distances)
    rng = np.random.default_rng(seed)
    verts = sorted(rng.choice(range(1, n), size=min(k, n - 1), replace=False).tolist())

    current = 0
    cumulative = 0.0
    deadlines: Dict[int, float] = {}
    for v in verts:
        cumulative += distances[current][v]
        deadlines[v] = cumulative * tightness
        current = v
    return deadlines


# ── Catálogo de instâncias ─────────────────────────────────────────────────────

INSTANCES = {
    "burma14":   14,
    "bayg29":    29,
    "bays29":    29,
    "dantzig42": 42,
    "att48":     48,
    "eil51":     51,
    "berlin52":  52,
    "brazil58":  58,
    "eil76":     76,
    "bier127":  127,
    "ch130":    130,
}

MAX_N_FOR_K = {3: 200, 5: 100, 7: 55, 10: 30, 11: 30}

TIMEOUT_SEC = 300
TIGHTNESS = 1.8
SEED = 42


# ── Worker de subprocesso (necessário para timeout forçado via encerramento de processo) ────

def _solve_worker(dist_list: list, deadlines: Dict[int, float],
                  result_q: mp.Queue) -> None:
    """Executa em processo filho; coloca resultado em result_q ao terminar."""
    import numpy as np
    import time, sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from tsp_with_deadlines import TSPWithDeadlines

    try:
        d = np.array(dist_list)
        solver = TSPWithDeadlines(d, deadlines, start_vertex=0)
        t0 = time.time()
        tour, cost, feasible = solver.solve()
        result_q.put({
            "feasible": feasible,
            "cost": float(cost) if feasible else None,
            "runtime": time.time() - t0,
        })
    except Exception as exc:
        result_q.put({"feasible": False, "cost": None, "runtime": 0.0,
                      "error": str(exc)})


def run_with_timeout(distances: np.ndarray, deadlines: Dict[int, float],
                     timeout: float = TIMEOUT_SEC) -> dict:
    """encerra após `timeout` segundos."""
    result_q: mp.Queue = mp.Queue(maxsize=1)
    proc = mp.Process(target=_solve_worker,
                      args=(distances.tolist(), deadlines, result_q))
    proc.start()
    proc.join(timeout=timeout)

    if proc.is_alive():
        proc.terminate()
        proc.join()
        return {"feasible": False, "cost": None, "runtime": timeout, "timed_out": True}

    if not result_q.empty():
        return result_q.get_nowait()
    return {"feasible": False, "cost": None, "runtime": 0.0,
            "error": "Worker exited without result"}


# ── Loop principal de experimentos ────────────────────────────────────────────

def run_all(instancias_dir: str) -> List[dict]:
    instancias_dir = Path(instancias_dir)
    k_values = [3, 5, 7, 10, 11]
    results = []

    print(f"{'Instance':<14} {'n':>4}  {'k':>3}  {'Perms':>12}  "
          f"{'Feasible':>9}  {'Cost':>14}  {'Time(s)':>9}  Notes")
    print("-" * 85)

    for stem, n_expected in sorted(INSTANCES.items(), key=lambda x: x[1]):
        tsp_path = instancias_dir / f"{stem}.tsp"
        if not tsp_path.exists():
            continue

        try:
            distances, metadata = load_tsplib(str(tsp_path))
            n = len(distances)
        except Exception as exc:
            print(f"  [SKIP] {stem}: {exc}")
            continue

        for k in k_values:
            if n > MAX_N_FOR_K[k] or k >= n - 1:
                continue

            deadlines = generate_feasible_deadlines(distances, k=k,
                                                    tightness=TIGHTNESS, seed=SEED)
            perms = math.factorial(k)
            res = run_with_timeout(distances, deadlines, timeout=TIMEOUT_SEC)

            notes = ("TLE" if res.get("timed_out") else
                     f"ERR:{res.get('error','')[:25]}" if res.get("error") else "")
            cost_str = f"{res['cost']:.2f}" if res.get("cost") is not None else "—"
            feasible_str = "yes" if res.get("feasible") else "no"

            print(f"{stem:<14} {n:>4}  {k:>3}  {perms:>12,}  "
                  f"{feasible_str:>9}  {cost_str:>14}  {res['runtime']:>9.3f}  {notes}")

            results.append({"instance": stem, "n": n, "k": k, "perms": perms, **res,
                             "notes": notes})

    return results


def print_summary(results: List[dict]):
    print("\n" + "=" * 70)
    print("SUMMARY BY k")
    print("=" * 70)

    for k in sorted({r["k"] for r in results}):
        subset = [r for r in results if r["k"] == k]
        n_feasible = sum(1 for r in subset if r.get("feasible"))
        n_tle      = sum(1 for r in subset if r.get("timed_out"))
        n_err      = sum(1 for r in subset if r.get("error"))
        runtimes   = [r["runtime"] for r in subset
                      if not r.get("timed_out") and not r.get("error")]
        costs      = [r["cost"] for r in subset
                      if r.get("feasible") and r["cost"] is not None]

        print(f"\n  k = {k}  ({math.factorial(k):,} permutations)")
        print(f"    Instances tested : {len(subset)}")
        print(f"    Feasible         : {n_feasible}/{len(subset)}")
        if n_tle:
            print(f"    Timeouts (>{TIMEOUT_SEC}s) : {n_tle}")
        if n_err:
            print(f"    Errors           : {n_err}")
        if runtimes:
            print(f"    Runtime (s)      : min={min(runtimes):.3f}  "
                  f"mean={sum(runtimes)/len(runtimes):.3f}  max={max(runtimes):.3f}")
        if costs:
            print(f"    Tour cost        : min={min(costs):.2f}  "
                  f"mean={sum(costs)/len(costs):.2f}  max={max(costs):.2f}")

    print("\n" + "=" * 70)
    print("RUNTIME SCALING (mean seconds across feasible, non-TLE runs per k)")
    print("=" * 70)
    print(f"  {'k':>4}  {'k! perms':>14}  {'Mean time (s)':>14}  Instances")
    for k in sorted({r["k"] for r in results}):
        subset = [r for r in results
                  if r["k"] == k and r.get("feasible") and not r.get("timed_out")]
        if subset:
            mean_t = sum(r["runtime"] for r in subset) / len(subset)
            names = ", ".join(r["instance"] for r in subset)
            print(f"  {k:>4}  {math.factorial(k):>14,}  {mean_t:>14.3f}  {names}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)

    instancias_dir = Path(__file__).parent / "instancias"
    if not instancias_dir.exists():
        print(f"ERROR: instancias/ directory not found at {instancias_dir}")
        sys.exit(1)

    print("=" * 85)
    print("TSP with Deadlines — Experiment: k ∈ {3, 5, 7, 10, 11}")
    print(f"Tightness={TIGHTNESS}  Seed={SEED}  Timeout={TIMEOUT_SEC}s per run")
    print("=" * 85 + "\n")

    results = run_all(str(instancias_dir))
    print_summary(results)

    out = Path(__file__).parent / "experiment_results.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nRaw results saved to: {out}")
