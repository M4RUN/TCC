"""
Benchmark para algoritmos de aproximação de Max d-Club.

Implementa (Asahiro et al. 2018, Algorithmica 80:1834-1856):
  - FindStar / ByFindStar  (Seções 3.1 & 3.3): razão n^{1-1/d}; ótimo n^{1/2} para d=2.
  - ReFindStar_d           (Seção 3.2)        : razão n^{1/2}; ótimo para TODOS d >= 2.
"""

import os
import csv
import time
import signal
import argparse
from collections import defaultdict, deque

TIMEOUT_SECS = 300

_popcount = int.bit_count if hasattr(int, "bit_count") else lambda x: bin(x).count("1")

# ---------------------------------------------------------------------------
# Tamanhos máximos de clique DIMACS conhecidos (d=1), usados como limite superior de referência.
# ---------------------------------------------------------------------------
DIMACS_KNOWN = {
    "brock200_1":  21, "brock200_2":  12, "brock200_3":  15, "brock200_4":  17,
    "brock400_1":  27, "brock400_2":  29, "brock400_3":  31, "brock400_4":  33,
    "brock800_1":  23, "brock800_2":  24, "brock800_3":  25, "brock800_4":  26,
    "C125.9":      34, "C250.9":      44, "C500.9":      57, "C1000.9":     68,
    "C2000.9":     80, "C4000.5":     18,
    "DSJC125.1":   34, "DSJC500.5":   13,
    "gen200_p0.9_44": 44, "gen200_p0.9_55": 55,
    "gen400_p0.9_55": 55, "gen400_p0.9_65": 65, "gen400_p0.9_75": 75,
    "hamming6-2":  32, "hamming6-4":   4, "hamming8-2": 128, "hamming8-4":  16,
    "hamming10-2": 512, "hamming10-4":  40,
    "johnson8-2-4": 4,  "johnson8-4-4": 14, "johnson16-2-4": 8,
    "johnson32-2-4": 16,
    "keller4":     11, "keller5":     27, "keller6":     59,
    "MANN_a9":     16, "MANN_a27":   126, "MANN_a45":   345,
    "p_hat300-1":   8, "p_hat300-2":  25, "p_hat300-3":  36,
    "p_hat500-1":   9, "p_hat500-2":  36, "p_hat500-3":  50,
    "p_hat700-1":  11, "p_hat700-2":  44, "p_hat700-3":  62,
    "p_hat1000-1": 10, "p_hat1000-2": 46, "p_hat1000-3": 68,
    "p_hat1500-1": 12, "p_hat1500-2": 65, "p_hat1500-3": 94,
    "san200_0.7_1": 30, "san200_0.7_2": 18, "san200_0.9_1": 70,
    "san200_0.9_2": 60, "san200_0.9_3": 44,
    "san400_0.5_1": 13, "san400_0.7_1": 40, "san400_0.7_2": 30,
    "san400_0.7_3": 22, "san400_0.9_1": 100,
    "san1000":     15,
    "sanr200_0.7": 18, "sanr200_0.9": 42,
    "sanr400_0.5": 13, "sanr400_0.7": 21,
}


# ---------------------------------------------------------------------------
# Auxiliares de timeout (somente POSIX; Windows executará sem timeout forçado).
# ---------------------------------------------------------------------------

class _TimeoutError(Exception):
    pass


def _alarm_handler(*_):
    raise _TimeoutError()


def _arm_timeout(secs):
    if hasattr(signal, "SIGALRM"):
        signal.signal(signal.SIGALRM, _alarm_handler)
        signal.alarm(secs)


def _disarm_timeout():
    if hasattr(signal, "SIGALRM"):
        signal.alarm(0)


# ---------------------------------------------------------------------------
# Entrada/Saída de Grafo
# ---------------------------------------------------------------------------

def parse_dimacs(filepath):
    """Analisa arquivo DIMACS .clq / .col. Retorna (n, adj) com IDs de vértice baseados em 1."""
    adj = defaultdict(set)
    n = 0
    with open(filepath) as fh:
        for line in fh:
            c = line[0] if line else "c"
            if c == "c" or c == "\n":
                continue
            if c == "p":
                parts = line.split()
                n = int(parts[2])
                for v in range(1, n + 1):
                    adj[v]  
            elif c == "e":
                parts = line.split()
                u, v = int(parts[1]), int(parts[2])
                if u != v:
                    adj[u].add(v)
                    adj[v].add(u)
    return n, adj


def bfs_ball(adj, src, max_depth):
    """Retorna lista de vértices (incluindo src) dentro de max_depth saltos a partir de src."""
    if max_depth == 0:
        return [src]
    dist = {src: 0}
    q = deque([src])
    while q:
        u = q.popleft()
        d = dist[u]
        if d == max_depth:
            continue
        for v in adj[u]:
            if v not in dist:
                dist[v] = d + 1
                q.append(v)
    return list(dist)


# ---------------------------------------------------------------------------
# Algoritmo 1 – FindStar / ByFindStar  (Seções 3.1 e 3.3)
#
#   Seção 3.1 (d=2): encontra vértice v com grau máximo, retorna N_G[v].
#   Seção 3.3 (todo d): aplica FindStar ao G^{floor(d/2)}, i.e., encontra vértice v
#     maximizando |N^{floor(d/2)}_G[v]|, retorna essa bola BFS.
#
#   A saída é um d-club:
#     - Todo vértice u em um caminho mais curto da raiz r até qualquer membro de bola w está
#       dentro de floor(d/2) saltos de r (vem antes de w), logo também está na bola.
#     - Portanto o caminho r->...->u e u->...->r->...->w fica dentro da bola,
#       dando dist_{G[S]}(u, w) <= 2*floor(d/2) <= d  (Lema 8).
#
#   Razão de aproximação: n^{1/2}+O(1) para d=2; n^{1-1/d}+... para d>=3 (Teo 1,3,4).
# ---------------------------------------------------------------------------

def findstar(adj, d):
    """
    ByFindStar_d (Seção 3.3), que se reduz ao FindStar (Seção 3.1) para d=2.

    Para d=2: profundidade BFS 1 = apenas a vizinhança fechada de 1 salto do vértice de grau máximo.
    Para d>2: bola de profundidade BFS floor(d/2) a partir do vértice que maximiza o tamanho da bola.

    Tempo: O(n+m) para d=2; O(n*(n+m)) em geral.
    """
    half = d // 2
    best = []
    n = len(adj)
    for r in adj:
        ball = bfs_ball(adj, r, half)
        if len(ball) > len(best):
            best = ball
            if len(best) == n:  
                break
    return best


def refindstar(adj, d):
    """
    ReFindStar_d: aproximação ótima n^{1/2} para Max d-Club (Seção 3.2).
    """
    vertices = list(adj.keys())
    n_v = len(vertices)
    half = d // 2

    best = []

    # Raízes pretas: bola BFS máxima de profundidade floor(d/2) 
    for r in vertices:
        ball = bfs_ball(adj, r, half)
        if len(ball) > len(best):
            best = ball
            if len(best) == n_v:
                return best   # whole graph is a d-club already

    # Para d par o raio das raízes brancas (d/2 - 1) é estritamente menor,
    # então nenhuma raiz branca pode superar a melhor raiz preta encontrada acima.
    if d % 2 == 0:
        return best

    # d ímpar: raio para raízes brancas é igual a `half`.
    # Pré-computa representação em bitmask da bola BFS de cada vértice.
    # Índice de vértice i: bit i na máscara representa vertices[i].
    vid = {v: i for i, v in enumerate(vertices)}

    masks = [0] * n_v
    for r in vertices:
        mask = 0
        for v in bfs_ball(adj, r, half):
            mask |= 1 << vid[v]
        masks[vid[r]] = mask

    best_count = len(best)

    for u in vertices:
        mu = masks[vid[u]]
        for v in adj[u]:
            if u < v:
                union_mask = mu | masks[vid[v]]
                count = _popcount(union_mask)
                if count > best_count:
                    best_count = count
                    best = [vertices[i] for i in range(n_v) if (union_mask >> i) & 1]
                    if best_count == n_v:
                        return best

    return best


# ---------------------------------------------------------------------------
# Executor de benchmark
# ---------------------------------------------------------------------------

def run_benchmark(folder, d_values, output_csv):
    exts = {".clq", ".col", ".txt", ".graph"}
    files = []
    for fname in sorted(os.listdir(folder)):
        fpath = os.path.join(folder, fname)
        if not os.path.isfile(fpath):
            continue
        _, ext = os.path.splitext(fname)
        if ext.lower() in exts:
            files.append(fpath)
            continue
        # Aceita arquivos DIMACS sem extensão
        try:
            with open(fpath) as fh:
                first = fh.readline()
            if first and first[0] in ("c", "p"):
                files.append(fpath)
        except Exception:
            pass

    if not files:
        print(f"[WARN] No instance files found in '{folder}'.")
        return

    fieldnames = [
        "instance", "n", "m", "d",
        "findstar_size", "findstar_time_s",
        "refindstar_size", "refindstar_time_s",
        "known_max_clique",
        "findstar_ratio_vs_known", "refindstar_ratio_vs_known",
    ]

    rows = []

    for fpath in files:
        inst = os.path.splitext(os.path.basename(fpath))[0]
        print(f"\n{'='*60}\n  {inst}")
        try:
            n, adj = parse_dimacs(fpath)
        except Exception as exc:
            print(f"  [ERROR] parse failed: {exc}")
            continue

        m = sum(len(adj[v]) for v in adj) // 2
        print(f"  n={n}  m={m}")
        known = DIMACS_KNOWN.get(inst)

        for d in d_values:
            print(f"  d={d}", end="  ", flush=True)

            fs_size = fs_time = "TLE"
            try:
                _arm_timeout(TIMEOUT_SECS)
                t0 = time.perf_counter()
                fs_sol = findstar(adj, d)
                fs_time = round(time.perf_counter() - t0, 6)
                fs_size = len(fs_sol)
                _disarm_timeout()
            except _TimeoutError:
                _disarm_timeout()
                print(f"FindStar TLE  ", end="", flush=True)

            rs_size = rs_time = "TLE"
            try:
                _arm_timeout(TIMEOUT_SECS)
                t0 = time.perf_counter()
                rs_sol = refindstar(adj, d)
                rs_time = round(time.perf_counter() - t0, 6)
                rs_size = len(rs_sol)
                _disarm_timeout()
            except _TimeoutError:
                _disarm_timeout()
                print(f"ReFindStar TLE", end="", flush=True)

            def ratio(sol_size):
                if sol_size == "TLE" or sol_size == 0 or not known:
                    return "N/A"
                return round(known / sol_size, 4)

            rows.append({
                "instance": inst, "n": n, "m": m, "d": d,
                "findstar_size": fs_size, "findstar_time_s": fs_time,
                "refindstar_size": rs_size, "refindstar_time_s": rs_time,
                "known_max_clique": known if known else "N/A",
                "findstar_ratio_vs_known": ratio(fs_size),
                "refindstar_ratio_vs_known": ratio(rs_size),
            })

            print(f"FS={fs_size}/{fs_time}s  RS={rs_size}/{rs_time}s"
                  + (f"  known={known}" if known else ""))

        # Salva após cada instância para que resultados parciais sobrevivam a uma falha
        with open(output_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

    print(f"\n{'='*60}\nDone. Results: {output_csv}")


# ---------------------------------------------------------------------------
# Ponto de entrada
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Benchmark FindStar and ReFindStar_d on DIMACS instances."
    )
    parser.add_argument("--d", nargs="+", type=int, default=[2, 3, 4],
                        help="d values to test (default: 2 3 4)")
    parser.add_argument("--folder", type=str, default="instancias",
                        help="Folder with DIMACS files (default: instancias)")
    parser.add_argument("--output", type=str, default="benchmark_results.csv",
                        help="Output CSV (default: benchmark_results.csv)")
    args = parser.parse_args()

    print("=" * 60)
    print("  Max d-Club Benchmark  (Asahiro et al. 2018)")
    print(f"  folder={args.folder}  d={args.d}  timeout={TIMEOUT_SECS}s")
    print("=" * 60)

    run_benchmark(args.folder, args.d, args.output)


if __name__ == "__main__":
    main()
