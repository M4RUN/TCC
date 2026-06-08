# TCC — Algoritmos de Aproximação para Problemas Combinatórios

Implementações desenvolvidas para o Trabalho de Conclusão de Curso, cobrindo três problemas de otimização combinatória com garantias de aproximação teóricas.

---

## Estrutura do repositório

```
.
├── ASAHIRO/           # Algoritmos de aproximação para Max d-Club
├── TSP/               # TSP com Prazos (DlTSP) — 2,5-aproximação
├── MCT_CPP/           # Clique Máximo (MCT e MCQ) em C++
├── run_5x_benchmark.py
└── run_100x_benchmark.py
```

---

## Módulos

### ASAHIRO — Max d-Club

Implementa os algoritmos de Asahiro et al. (2018) para o problema **Max d-Club**:

- **FindStar / ByFindStar** — razão n^{1−1/d}; ótimo para d = 2
- **ReFindStar_d** — razão n^{1/2} para todo d ≥ 2

> Asahiro, Y., Miyano, E., & Samizo, K. (2018). *Approximating Maximum Diameter-Bounded Subgraph.* Algorithmica, 80, 1834–1856.

**Execução:**
```bash
python ASAHIRO/star.py [instância.clq] [opções]
```

---

### TSP — TSP com Prazos (DlTSP)

Implementa o algoritmo de Böckenhauer et al. (2007) para o **DlTSP** (TSP with Deadlines):

- **Razão de aproximação:** 2,5
- **Complexidade:** O(k! × poly(n)), parametrizado pelo número k de vértices com prazo

> Böckenhauer, H.-J., Hromkovič, J., Kneis, J., & Kupke, J. (2007). *The Parameterized Approximability of TSP with Deadlines.* Theory of Computing Systems, 41(3), 431–444.

**Execução:**
```bash
python TSP/tsp_cli.py [opções]
python TSP/run_experiments.py
```

**Dependências:**
```bash
pip install numpy networkx
```

---

### MCT_CPP — Clique Máximo em C++

#### MCT

Solver exato de clique máximo com **branch-and-bound** e limite de tempo configurável.

#### MCQ

Implementa o algoritmo **MCQ** de Tomita et al. (2010):
- **Bit-paralelismo** com `std::bitset`
- **Poda por coloração** (upper bound guloso)
- Aceita instâncias no formato **DIMACS** (`.clq` / `.col`)

> Tomita, E. et al. (2010). *A Much Faster Algorithm for Finding a Maximum Clique.* WALCOM 2010, LNCS 5942, 209–220.

**Build:**
```bash
cd MCT_CPP
make            # compila MCT

cd MCT_CPP/mcq_clique
make            # compila MCQ (MAX_N padrão = 4096)
```

**Execução:**
```bash
./MCT_CPP/mct [instância.clq]
./MCT_CPP/mcq_clique/mcq [instância.clq | pasta/]
```

---

## Benchmarks

| Script | Descrição |
|--------|-----------|
| `run_5x_benchmark.py` | Executa 5 repetições nos três algoritmos |
| `run_100x_benchmark.py` | Executa 100 repetições com análise estatística completa |

```bash
python run_5x_benchmark.py
python run_100x_benchmark.py
```

---

## Requisitos

| Componente | Requisito |
|------------|-----------|
| Python | ≥ 3.10 |
| numpy | ≥ 1.20 |
| networkx | ≥ 2.5 |
| C++ | C++17, GCC/Clang com `-O3 -march=native` |
