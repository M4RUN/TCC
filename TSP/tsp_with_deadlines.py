"""
Implementação do Algoritmo de 2,5-Aproximação para TSP com Prazos
Baseado em: "The Parameterized Approximability of TSP with Deadlines"
por Böckenhauer, Hromkovič, Kneis e Kupke (2007)

Algoritmo 1 do artigo:
- Tempo de execução: k! · poly(|G|) onde k é o número de prazos
- Razão de aproximação: 2,5 para TSP métrico
- Funciona tentando todas as permutações dos vértices com prazo
"""

import itertools
import numpy as np
from typing import List, Tuple, Dict
import networkx as nx


class TSPWithDeadlines:
    def __init__(self, distance_matrix: np.ndarray,
                 deadlines: Dict[int, float],
                 start_vertex: int = 0):
        """
        Inicializa instância do TSP com Prazos.

        Args:
            distance_matrix: Matriz simétrica n×n de distâncias (deve satisfazer a desigualdade triangular)
            deadlines: Dicionário mapeando índices de vértices para seus tempos de prazo
            start_vertex: Vértice inicial (padrão 0)
        """
        self.n = len(distance_matrix)
        self.distances = distance_matrix
        self.deadlines = deadlines
        self.start = start_vertex
        self.deadline_vertices = list(deadlines.keys())
        self.k = len(self.deadline_vertices)

        self._verify_metric()

    def _verify_metric(self):
        """Verifica se a matriz de distâncias satisfaz a desigualdade triangular."""
        d = self.distances
        # Verificação vetorizada: d[i,j] <= d[i,k] + d[k,j] para todos i,j,k.
        # Eixos de broadcasting: (i, j, k).
        if np.any(d[:, :, np.newaxis] > d[:, np.newaxis, :] + d.T[np.newaxis, :, :] + 1e-9):
            for i in range(self.n):
                for j in range(self.n):
                    for k in range(self.n):
                        if d[i][j] > d[i][k] + d[k][j] + 1e-9:
                            raise ValueError(
                                f"Triangle inequality violated: d({i},{j})={d[i][j]} > "
                                f"d({i},{k})+d({k},{j})={d[i][k]}+{d[k][j]}"
                            )

    def compute_mst(self, vertices: List[int]) -> Tuple[List[Tuple[int, int]], float]:
        """Calcula a Árvore Geradora Mínima para um subconjunto de vértices."""
        G = nx.Graph()
        for i in vertices:
            for j in vertices:
                if i < j:
                    G.add_edge(i, j, weight=self.distances[i][j])

        mst = nx.minimum_spanning_tree(G)
        edges = list(mst.edges())
        weight = sum(self.distances[u][v] for u, v in edges)

        return edges, weight

    def find_odd_degree_vertices(self, edges: List[Tuple[int, int]],
                                  vertices: List[int]) -> List[int]:
        """Encontra vértices com grau ímpar no conjunto de arestas."""
        degree = {v: 0 for v in vertices}
        for u, v in edges:
            degree[u] += 1
            degree[v] += 1

        return [v for v in vertices if degree[v] % 2 == 1]

    def minimum_weight_perfect_matching(self, vertices: List[int]) -> List[Tuple[int, int]]:
        """Encontra o emparelhamento perfeito de peso mínimo nos vértices dados."""
        if len(vertices) % 2 != 0:
            raise ValueError("Perfect matching requires even number of vertices")

        G = nx.Graph()
        for i in vertices:
            for j in vertices:
                if i < j:
                    G.add_edge(i, j, weight=self.distances[i][j])

        matching = nx.min_weight_matching(G)
        return list(matching)

    def eulerian_path_to_hamiltonian(self, multigraph_edges: List[Tuple[int, int]],
                                     start: int) -> Tuple[List[int], float]:
        """Converte um multigrafo Euleriano em um circuito Hamiltoniano via atalhos."""
        G = nx.MultiGraph()
        for u, v in multigraph_edges:
            G.add_edge(u, v)

        if not nx.is_eulerian(G):
            raise ValueError("Graph is not Eulerian")

        eulerian_circuit = list(nx.eulerian_circuit(G, source=start))

        tour = [start]
        visited = {start}
        for u, v in eulerian_circuit:
            if v not in visited:
                tour.append(v)
                visited.add(v)
        tour.append(start)

        cost = sum(self.distances[tour[i]][tour[i + 1]] for i in range(len(tour) - 1))
        return tour, cost

    def christofides_algorithm(self, vertices: List[int],
                               start: int) -> Tuple[List[int], float]:
        """Executa o algoritmo de Christofides em um subconjunto de vértices, retornando um circuito Hamiltoniano."""
        if len(vertices) == 1:
            return [start, start], 0

        mst_edges, _ = self.compute_mst(vertices)
        odd_vertices = self.find_odd_degree_vertices(mst_edges, vertices)
        matching = self.minimum_weight_perfect_matching(odd_vertices) if odd_vertices else []
        multigraph_edges = mst_edges + matching

        return self.eulerian_path_to_hamiltonian(multigraph_edges, start)

    def _christofides_path(self, start: int, end: int,
                           interior: List[int]) -> Tuple[List[int], float]:
        """
        Christofides adaptado para produzir um CAMINHO Hamiltoniano de start até end
        passando por todos os vértices em interior.

        Um CAMINHO Euleriano (ao invés de circuito) requer exatamente dois vértices de grau ímpar.
        Isso é alcançado tomando a diferença simétrica dos vértices de grau ímpar da AGM
        com {start, end}:
          to_match = odd_vertices_in_MST △ {start, end}
        Após adicionar um emparelhamento perfeito em to_match, apenas start e end têm grau ímpar,
        então nx.eulerian_path gera um caminho de start até end.
        """
        if not interior:
            return [start, end], self.distances[start][end]
        if len(interior) == 1:
            v = interior[0]
            return [start, v, end], self.distances[start][v] + self.distances[v][end]

        all_verts = list(dict.fromkeys([start] + interior + [end]))

        mst_edges, _ = self.compute_mst(all_verts)
        odd_set = set(self.find_odd_degree_vertices(mst_edges, all_verts))

        # Alterna start e end para que se tornem os únicos vértices de grau ímpar.
        # A diferença simétrica de dois conjuntos de tamanho par também tem tamanho par,
        # então to_match sempre tem cardinalidade par — emparelhamento perfeito está bem definido.
        to_match = list(odd_set.symmetric_difference({start, end}))
        matching = self.minimum_weight_perfect_matching(to_match) if to_match else []

        G = nx.MultiGraph()
        for u, v in mst_edges + matching:
            G.add_edge(u, v)
        for v in all_verts:
            if v not in G:
                G.add_node(v)

        # source=start é válido porque start tem grau ímpar após a etapa de emparelhamento.
        eulerian_edges = list(nx.eulerian_path(G, source=start))

        # Atalho para caminho Hamiltoniano; sempre reserva end para a última posição.
        path = [start]
        visited = {start}
        for u, v in eulerian_edges:
            if v not in visited and v != end:
                path.append(v)
                visited.add(v)
        path.append(end)

        cost = sum(self.distances[path[i]][path[i + 1]] for i in range(len(path) - 1))
        return path, cost

    def check_deadline_feasibility(self, tour: List[int]) -> bool:
        """Verifica se um tour satisfaz todos os prazos."""
        current_time = 0.0
        for i in range(len(tour) - 1):
            current_time += self.distances[tour[i]][tour[i + 1]]
            if tour[i + 1] in self.deadlines and current_time > self.deadlines[tour[i + 1]]:
                return False
        return True

    def _check_direct_feasibility(self, deadline_tour: List[int]) -> bool:
        """
        Verificação de poda: se viajar diretamente entre vértices consecutivos com prazo
        (ignorando vértices sem prazo) já viola um prazo, esta ordenação
        é inviável. Inserir vértices extras só pode aumentar os tempos de viagem.

        deadline_tour: [start, d1, ..., dk] (aberto — start não repetido no final)
        """
        current_time = 0.0
        for i in range(len(deadline_tour) - 1):
            current_time += self.distances[deadline_tour[i]][deadline_tour[i + 1]]
            v = deadline_tour[i + 1]
            if v in self.deadlines and current_time > self.deadlines[v]:
                return False
        return True

    def insert_non_deadline_vertices(self, deadline_tour: List[int]) -> Tuple[List[int], float]:
        """
        Constrói o tour completo seguindo a estrutura de 2,5-aproximação do artigo:
          1. Visita vértices com prazo na ordem dada via viagem direta.
          2. Após o último vértice com prazo, executa um caminho de Christofides por TODOS
             os vértices sem prazo de volta ao start.

        Colocar vértices sem prazo apenas no último segmento garante que os tempos de chegada
        nos vértices com prazo sejam iguais aos tempos de viagem direta já verificados por
        _check_direct_feasibility — então a viabilidade de prazo é sempre preservada.

        A razão de 2,5 segue de:
          custo(caminho direto com prazo) ≤ OPT
          custo(caminho Christofides sem prazo) ≤ 1,5 × OPT
          total ≤ 2,5 × OPT

        deadline_tour: [start, d1, ..., dk] (aberto — start não repetido no final)
        Retorna: tour fechado completo e seu custo total.
        """
        all_vertices = set(range(self.n))
        deadline_set = set(self.deadline_vertices)
        non_deadline = list(all_vertices - deadline_set - {self.start})

        closed_tour = deadline_tour + [self.start]
        deadline_cost = sum(
            self.distances[closed_tour[i]][closed_tour[i + 1]]
            for i in range(len(closed_tour) - 1)
        )

        if not non_deadline:
            return list(closed_tour), deadline_cost

        # Substitui a aresta direta último-prazo → start por um caminho de Christofides que
        # visita todos os vértices sem prazo no retorno.
        last_dl = deadline_tour[-1]
        deadline_cost -= self.distances[last_dl][self.start]

        path, path_cost = self._christofides_path(last_dl, self.start, non_deadline)

        # deadline_tour já termina com last_dl; path começa com last_dl, então pula path[0].
        complete_tour = list(deadline_tour) + path[1:]
        return complete_tour, deadline_cost + path_cost

    def solve(self) -> Tuple[List[int], float, bool]:
        """
        Resolve TSP com Prazos usando o Algoritmo 1 (2,5-aproximação).

        Para cada uma das k! permutações dos vértices com prazo:
          1. Poda: se a viagem direta entre vértices consecutivos com prazo já
             viola um prazo, pula esta ordenação.
          2. Constrói o tour completo inserindo vértices sem prazo nos segmentos
             usando caminhos de Christofides (insert_non_deadline_vertices).
          3. Verifica se todos os prazos são cumpridos no tour completo.
          4. Rastreia o tour viável de custo mínimo encontrado.

        Retorna:
            (best_tour, best_cost, feasible)
        """
        if self.k == 0:
            all_vertices = list(range(self.n))
            tour, cost = self.christofides_algorithm(all_vertices, self.start)
            return tour, cost, True

        best_tour = None
        best_cost = float('inf')
        found_feasible = False

        for perm in itertools.permutations(self.deadline_vertices):
            deadline_tour = [self.start] + list(perm)

            if not self._check_direct_feasibility(deadline_tour):
                continue

            complete_tour, cost = self.insert_non_deadline_vertices(deadline_tour)

            if not self.check_deadline_feasibility(complete_tour):
                continue

            if cost < best_cost:
                best_cost = cost
                best_tour = complete_tour
                found_feasible = True

        if not found_feasible:
            print("Warning: No feasible solution found!")
            return None, float('inf'), False

        return best_tour, best_cost, True


def example_usage():
    """Exemplo demonstrando o algoritmo em uma instância pequena."""
    n = 6

    np.random.seed(42)
    coords = np.random.rand(n, 2) * 10

    distances = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            distances[i][j] = np.linalg.norm(coords[i] - coords[j])

    deadlines = {
        1: 15.0,
        2: 25.0,
        3: 35.0
    }

    print("TSP with Deadlines - Example")
    print("=" * 50)
    print(f"Number of vertices: {n}")
    print(f"Number of deadline vertices: {len(deadlines)}")
    print(f"Deadlines: {deadlines}")
    print()

    solver = TSPWithDeadlines(distances, deadlines, start_vertex=0)
    tour, cost, feasible = solver.solve()

    if feasible:
        print("Feasible solution found!")
        print(f"Tour: {' -> '.join(map(str, tour))}")
        print(f"Total cost: {cost:.2f}")
        print()

        print("Deadline verification:")
        current_time = 0
        for i in range(len(tour) - 1):
            current_time += distances[tour[i]][tour[i + 1]]
            if tour[i + 1] in deadlines:
                status = "OK" if current_time <= deadlines[tour[i + 1]] else "VIOLATED"
                print(f"  {status} Vertex {tour[i + 1]}: arrived at {current_time:.2f}, "
                      f"deadline {deadlines[tour[i + 1]]:.2f}")
    else:
        print("No feasible solution exists for the given deadlines.")

    print()
    import math
    print(f"Algorithm complexity: {len(deadlines)}! x poly(n) = "
          f"{math.factorial(len(deadlines))} x poly({n})")


if __name__ == "__main__":
    example_usage()
