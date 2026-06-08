#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <vector>

namespace fs = std::filesystem;

#ifndef MAX_N
#define MAX_N 4096
#endif

static constexpr int WORDS = (MAX_N + 63) / 64;
using Word = uint64_t;

struct BitSet {
    Word data[WORDS];
    BitSet() { clear(); }
    void clear() { std::memset(data, 0, sizeof(data)); }
    void set(int i)   { data[i >> 6] |=  (Word(1) << (i & 63)); }
    void reset(int i) { data[i >> 6] &= ~(Word(1) << (i & 63)); }
    bool test(int i) const { return (data[i >> 6] >> (i & 63)) & 1; }
    bool any() const {
        for (int i = 0; i < WORDS; ++i) if (data[i]) return true;
        return false;
    }
    size_t count() const {
        size_t res = 0;
        for (int i = 0; i < WORDS; ++i) res += __builtin_popcountll(data[i]);
        return res;
    }
    BitSet& operator&=(const BitSet& o) {
        for (int i = 0; i < WORDS; ++i) data[i] &= o.data[i];
        return *this;
    }
    BitSet operator&(const BitSet& o) const {
        BitSet r;
        for (int i = 0; i < WORDS; ++i) r.data[i] = data[i] & o.data[i];
        return r;
    }
};

struct Graph {
    int n = 0;
    int m = 0;
    std::vector<BitSet> adj;
    std::vector<int> degree;
    void init(int _n) {
        n = _n;
        adj.assign(n, BitSet());
        degree.assign(n, 0);
    }
    void add_edge(int u, int v) {
        if (u == v) return;
        if (!adj[u].test(v)) {
            adj[u].set(v);
            adj[v].set(u);
            ++degree[u];
            ++degree[v];
            ++m;
        }
    }
};

static std::vector<int> seeded_greedy(const Graph& g) {
    std::vector<int> best;
    for (int seed = 0; seed < g.n; ++seed) {
        BitSet cand = g.adj[seed];
        std::vector<int> clique = {seed};

        while (true) {
            int best_v = -1, best_deg = -1;
            for (int i = 0; i < WORDS; ++i) {
                Word w = cand.data[i];
                while (w) {
                    int v = (i << 6) + __builtin_ctzll(w);
                    // Popcount inline de (adj[v] & cand) sem um BitSet temporário.
                    int d = 0;
                    for (int wi = 0; wi < WORDS; ++wi)
                        d += __builtin_popcountll(g.adj[v].data[wi] & cand.data[wi]);
                    if (d > best_deg) { best_deg = d; best_v = v; }
                    w &= w - 1;
                }
            }
            if (best_v == -1) break;
            clique.push_back(best_v);
            cand &= g.adj[best_v];
        }
        if (clique.size() > best.size()) best = std::move(clique);
    }
    return best;
}

class MCT {
    const Graph& g;
    std::vector<int> best;
    std::vector<int> order;
    std::vector<BitSet> adjR;
    long long nodes;
    int num_classes;

    static constexpr int Th1 = 25;

    static inline bool s_timed_out = false;
    static inline std::chrono::time_point<std::chrono::high_resolution_clock> s_deadline{};

    // Os três arrays são estáticos para não expandir a pilha de chamadas com
    // a profundidade de recursão.  class_bits substitui o antigo color_class[MAX_N][MAX_N]
    // (64 MB) por bitsets por classe (2 MB total), tornando cada verificação de conflito
    // um único AND bit a bit em vez de uma varredura escalar O(|classe|).
    // Invariante: class_bits[0..g.n-1] são todos zero na entrada de cada chamada de coloração.
    // Cada chamada limpa exatamente as classes que preencheu antes de retornar.
    static inline int    class_size[MAX_N];  // number of vertices per class
    static inline BitSet class_bits[MAX_N];  // member bitset per class
    static inline int    my_col[MAX_N];      // color map passed to child expand()

    // Índice do bit definido mais baixo; comportamento indefinido em bitset vazio.
    static int first_bit(const BitSet& bs) {
        for (int i = 0; i < WORDS; ++i)
            if (bs.data[i]) return (i << 6) + __builtin_ctzll(bs.data[i]);
        return -1;
    }

    // Verdadeiro se (a & b) != 0, palavra por palavra com saída antecipada (sem BitSet temporário).
    static bool any_and(const BitSet& a, const BitSet& b) {
        for (int i = 0; i < WORDS; ++i)
            if (a.data[i] & b.data[i]) return true;
        return false;
    }

    // Conta bits em (a & b), parando quando count > 1.
    // No retorno, `first` contém o índice do bit definido mais baixo se count == 1.
    static int count_and_capped(const BitSet& a, const BitSet& b, int& first) {
        int cnt = 0;
        first = -1;
        for (int i = 0; i < WORDS; ++i) {
            Word w = a.data[i] & b.data[i];
            if (!w) continue;
            if (cnt == 0) first = (i << 6) + __builtin_ctzll(w);
            cnt += __builtin_popcountll(w);
            if (cnt > 1) return cnt;
        }
        return cnt;
    }

    // Coloração gulosa com reparo Re-NUMBER (NUMBER_SORT do artigo).
    // Cada vértice é colocado na classe de menor índice com a qual não conflita.
    // Se nenhuma classe servir, o reparo tenta mover o único vértice conflitante
    // em alguma classe para outra classe (ou uma nova), liberando uma vaga.
    //
    // Todas as verificações de conflito usam AND de bitset: O(n/64) em vez de O(|classe|).
    // A pertinência de classe é mantida em class_bits; sem necessidade de array color_class.
    void number_sort_repair(const BitSet& P,
                            std::vector<int>& order_out,
                            std::vector<int>& color_out) {
        num_classes = 0;
        std::memset(class_size, 0, sizeof(class_size[0]) * g.n);

        BitSet remaining = P;
        while (remaining.any()) {
            int v = first_bit(remaining);
            remaining.reset(v);

            // Encontra a primeira classe sem conflito para v
            int c = 0;
            while (c < num_classes && any_and(adjR[v], class_bits[c])) ++c;

            if (c < num_classes) {
                class_bits[c].set(v);
                ++class_size[c];
            } else {
                // Reparo Re-NUMBER: encontra uma classe com exatamente um conflito
                bool repaired = false;
                for (int i = 0; i < num_classes && !repaired; ++i) {
                    int w;
                    if (count_and_capped(adjR[v], class_bits[i], w) != 1) continue;
                    // Tenta realocar w para outra classe existente
                    for (int j = 0; j < num_classes && !repaired; ++j) {
                        if (j == i || any_and(adjR[w], class_bits[j])) continue;
                        class_bits[i].reset(w); --class_size[i];
                        class_bits[j].set(w);   ++class_size[j];
                        class_bits[i].set(v);   ++class_size[i];
                        repaired = true;
                    }
                    if (!repaired) {
                        // Abre nova classe para w; coloca v na classe i
                        class_bits[i].reset(w); --class_size[i];
                        class_bits[num_classes].set(w);
                        class_size[num_classes] = 1;
                        class_bits[i].set(v);   ++class_size[i];
                        ++num_classes;
                        repaired = true;
                    }
                }
                if (!repaired) {
                    class_bits[num_classes].set(v);
                    class_size[num_classes] = 1;
                    ++num_classes;
                }
            }
        }

        // Emite vértices ordenados por cor; restaura o invariante de class_bits
        // resetando apenas os bits que definimos (evita memset de 512 bytes por classe).
        order_out.clear(); color_out.clear();
        for (int c = 0; c < num_classes; ++c) {
            BitSet cb = class_bits[c];
            while (cb.any()) {
                int v = first_bit(cb); cb.reset(v);
                class_bits[c].reset(v);
                order_out.push_back(v);
                color_out.push_back(c + 1);
            }
        }
    }

    // Coloração leve para |P| < Th1.  Vértices cuja cor pai é
    //Noth herdam essa cor sem verificação nova; os demais são coloridos
    // novamente com guloso + reparo Re-NUMBER.
    //
    void number_rl(const BitSet& P, const int* parent_col, int Noth,
                   std::vector<int>& order_out, std::vector<int>& color_out) {
        num_classes = 0;
        std::memset(class_size, 0, sizeof(class_size[0]) * g.n);

        // Passo 1: herda vértices com cor pai <= Noth
        BitSet remaining = P;
        while (remaining.any()) {
            int v = first_bit(remaining);
            remaining.reset(v);
            int c = parent_col[v];
            if (c > 0 && c <= Noth) {
                int idx = c - 1;
                if (idx >= num_classes) num_classes = idx + 1;
                class_bits[idx].set(v);
                ++class_size[idx];
            }
        }

        // Compactação: fecha lacunas deixadas por índices de cor herdados não contíguos
        {
            int nc = 0;
            for (int i = 0; i < num_classes; ++i) {
                if (class_size[i] == 0) continue;
                if (nc != i) {
                    class_bits[nc] = class_bits[i];
                    class_bits[i].clear();
                    class_size[nc] = class_size[i];
                    class_size[i]  = 0;
                }
                ++nc;
            }
            num_classes = nc;
        }

        // Passo 2: colore vértices restantes (cor pai > Noth ou 0)
        remaining = P;
        while (remaining.any()) {
            int v = first_bit(remaining);
            remaining.reset(v);
            if (parent_col[v] > 0 && parent_col[v] <= Noth) continue;

            int chosen = -1;
            for (int i = 0; i < num_classes; ++i) {
                if (!any_and(adjR[v], class_bits[i])) { chosen = i; break; }
            }

            if (chosen >= 0) {
                class_bits[chosen].set(v);
                ++class_size[chosen];
            } else {
                bool repaired = false;
                for (int i = 0; i < num_classes && !repaired; ++i) {
                    int w;
                    if (count_and_capped(adjR[v], class_bits[i], w) != 1) continue;
                    for (int j = 0; j < num_classes && !repaired; ++j) {
                        if (j == i || any_and(adjR[w], class_bits[j])) continue;
                        class_bits[i].reset(w); --class_size[i];
                        class_bits[j].set(w);   ++class_size[j];
                        class_bits[i].set(v);   ++class_size[i];
                        repaired = true;
                    }
                    if (!repaired) {
                        class_bits[i].reset(w); --class_size[i];
                        class_bits[num_classes].set(w);
                        class_size[num_classes] = 1;
                        class_bits[i].set(v);   ++class_size[i];
                        ++num_classes;
                        repaired = true;
                    }
                }
                if (!repaired) {
                    class_bits[num_classes].set(v);
                    class_size[num_classes] = 1;
                    ++num_classes;
                }
            }
        }

        // Emite vértices ordenados por cor; restaura o invariante de class_bits
        // resetando apenas os bits que definimos (evita memset de 512 bytes por classe).
        order_out.clear(); color_out.clear();
        for (int c = 0; c < num_classes; ++c) {
            BitSet cb = class_bits[c];
            while (cb.any()) {
                int v = first_bit(cb); cb.reset(v);
                class_bits[c].reset(v);
                order_out.push_back(v);
                color_out.push_back(c + 1);
            }
        }
    }

    void expand(std::vector<int>& Q, BitSet P, const int* parent_col) {
        ++nodes;
        if (s_timed_out) return;
        // Verifica timeout de relógio a cada 256 nós. Fino o suficiente para capturar
        // instâncias difíceis como MANN_a81 onde cada nó é custoso (~15 ms),
        // mas barato o suficiente para não penalizar instâncias rápidas (< 0,1% de sobrecarga).
        if ((nodes & 0xFF) == 0 &&
            std::chrono::high_resolution_clock::now() >= s_deadline) {
            s_timed_out = true;
            return;
        }
        if (Q.size() + P.count() <= best.size()) return;
        if (!P.any()) {
            if (Q.size() > best.size()) {
                best = Q;
                for (int& v : best) v = order[v];
            }
            return;
        }

        int Psize = (int)P.count();
        int Noth  = (int)best.size() - (int)Q.size() + 1;
        std::vector<int> order_vec, color_vec;
        order_vec.reserve(Psize);
        color_vec.reserve(Psize);

        if (Psize >= Th1)
            number_sort_repair(P, order_vec, color_vec);
        else
            number_rl(P, parent_col, Noth, order_vec, color_vec);

        // my_col é estático. Antes de cada chamada filha preenchemos order_vec[k]→cor
        // para todo k, então todo vértice que o filho pode ler em seu P tem um valor
        // fresco. Sem necessidade de memset O(n) — o loop de preenchimento abaixo já cobre
        // todo o P pai em cada iteração.
        int deficit = (int)best.size() - (int)Q.size();
        for (int i = (int)order_vec.size() - 1; i >= 0; --i) {
            if (s_timed_out) return;
            int v   = order_vec[i];
            int col = color_vec[i];
            if (col <= deficit) break;
            for (size_t k = 0; k < order_vec.size(); ++k)
                my_col[order_vec[k]] = color_vec[k];
            Q.push_back(v);
            BitSet newP = P;
            newP &= adjR[v];
            expand(Q, newP, my_col);
            Q.pop_back();
            P.reset(v);
            deficit = (int)best.size() - (int)Q.size();
        }
    }

public:
    static void set_time_limit_ms(double ms) {
        s_timed_out = false;
        s_deadline  = std::chrono::high_resolution_clock::now() +
                      std::chrono::microseconds(static_cast<long long>(ms * 1000.0));
    }
    static bool was_timed_out() { return s_timed_out; }

    explicit MCT(const Graph& g_) : g(g_), nodes(0) {}

    void solve() {
        int n = g.n;
        if (n == 0) return;

        best = seeded_greedy(g);

        std::vector<int> perm(n);
        std::iota(perm.begin(), perm.end(), 0);
        std::sort(perm.begin(), perm.end(),
                  [&](int a, int b) { return g.degree[a] > g.degree[b]; });
        order = perm;

        adjR.assign(n, BitSet());
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                if (g.adj[perm[i]].test(perm[j]))
                    adjR[i].set(j);

        std::vector<int> Q;
        Q.reserve(n);
        BitSet P;
        for (int i = 0; i < n; ++i) P.set(i);
        // my_col (estático) serve como parent_col da raiz — todos zeros significa sem
        // herança no nível raiz
        std::memset(my_col, 0, sizeof(int) * n);
        nodes = 0;
        expand(Q, P, my_col);
    }

    const std::vector<int>& get_clique() const { return best; }
    long long get_nodes() const { return nodes; }
};

bool parse_dimacs(const std::string& path, Graph& g) {
    std::ifstream f(path);
    if (!f) return false;
    std::string line;
    bool initialized = false;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == 'c') continue;
        if (line[0] == 'p') {
            std::stringstream ss(line);
            std::string t1, t2; int nv, me;
            ss >> t1 >> t2 >> nv >> me;
            if (nv > MAX_N) {
                std::cerr << "[Erro] Grafo muito grande (" << nv << " > MAX_N=" << MAX_N << ")\n";
                return false;
            }
            g.init(nv);
            initialized = true;
        } else if (line[0] == 'e') {
            if (!initialized) continue;
            std::stringstream ss(line);
            char e; int u, v;
            ss >> e >> u >> v;
            g.add_edge(u-1, v-1);
        }
    }
    return initialized;
}

struct Result {
    std::string filename;
    int  n = 0, m = 0;
    int  clique_size = 0;
    long long nodes = 0;
    double time_ms = 0.0;
    std::vector<int> clique_vertices;
    bool ok = true;
    bool timed_out = false;
    std::string error;
};

static double g_time_limit_ms = 3600.0 * 1000.0; 

Result process_file(const std::string& filepath) {
    Result r;
    r.filename = fs::path(filepath).filename().string();
    Graph g;
    std::cout << "Processando: " << r.filename << " ... " << std::flush;
    if (!parse_dimacs(filepath, g)) {
        r.ok = false; r.error = "ERRO (parse ou MAX_N)";
        std::cout << r.error << "\n";
        return r;
    }
    r.n = g.n; r.m = g.m;
    MCT::set_time_limit_ms(g_time_limit_ms);
    MCT solver(g);
    auto t0 = std::chrono::high_resolution_clock::now();
    solver.solve();
    auto t1 = std::chrono::high_resolution_clock::now();
    r.time_ms    = std::chrono::duration<double, std::milli>(t1 - t0).count();
    r.timed_out  = MCT::was_timed_out();
    r.clique_size     = (int)solver.get_clique().size();
    r.clique_vertices = solver.get_clique();
    r.nodes           = solver.get_nodes();
    if (r.timed_out)
        std::cout << "TLE omega>=" << r.clique_size
                  << " nos=" << r.nodes
                  << " tempo=" << std::fixed << std::setprecision(2) << r.time_ms << " ms\n";
    else
        std::cout << "OK  omega=" << r.clique_size
                  << " nos=" << r.nodes
                  << " tempo=" << std::fixed << std::setprecision(2) << r.time_ms << " ms\n";
    return r;
}

void write_csv(const std::vector<Result>& results, const std::string& out_path) {
    std::ofstream f(out_path);
    if (!f) { std::cerr << "Nao foi possivel escrever CSV: " << out_path << "\n"; return; }
    f << "filename,n,m,status,clique_size,nodes_visited,time_ms,clique_vertices\n";
    for (const auto& r : results) {
        std::string status = r.ok ? (r.timed_out ? "TLE" : "ok") : "ERROR";
        f << r.filename << ","
          << r.n << ","
          << r.m << ","
          << status << ","
          << (r.ok ? std::to_string(r.clique_size) : "0") << ","
          << (r.ok ? std::to_string(r.nodes)       : "0") << ","
          << (r.ok ? std::to_string(r.time_ms)     : "0") << ",\"";
        if (r.ok) {
            for (int i = 0; i < (int)r.clique_vertices.size(); ++i) {
                if (i) f << " ";
                f << (r.clique_vertices[i] + 1);
            }
        } else {
            f << r.error;
        }
        f << "\"\n";
    }
    std::cout << "Resultados escritos em: " << out_path << "\n";
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Uso: " << argv[0]
                  << " <arquivo.clq | diretorio/> [prefixo_saida] [timeout_seg]\n";
        return 1;
    }
    std::string path    = argv[1];
    std::string out_pfx = (argc >= 3) ? argv[2] : "mct_results";
    if (argc >= 4) {
        double tl_sec = std::atof(argv[3]);
        if (tl_sec > 0.0) g_time_limit_ms = tl_sec * 1000.0;
    }

    std::vector<std::string> files;
    if (fs::is_directory(path)) {
        for (const auto& e : fs::directory_iterator(path)) {
            if (!e.is_regular_file()) continue;
            auto ext  = e.path().extension().string();
            auto stem = e.path().filename().string();
            if ((ext == ".clq" || ext == ".col" || ext == ".graph") &&
                stem.rfind("._", 0) != 0)
                files.push_back(e.path().string());
        }
        std::sort(files.begin(), files.end());
    } else {
        files.push_back(path);
    }

    if (files.empty()) {
        std::cerr << "Nenhum arquivo .clq/.col encontrado em: " << path << "\n";
        return 1;
    }

    std::cout << "MCT Maximum Clique Solver\n";
    std::cout << "Baseado em: Tomita et al. (2010) - A Much Faster Algorithm\n";
    std::cout << "MAX_N = " << MAX_N << "  |  Timeout = "
              << std::fixed << std::setprecision(0) << (g_time_limit_ms / 1000.0) << " s\n\n";
    std::cout << "Instancias encontradas: " << files.size() << "\n\n";

    std::vector<Result> results;
    for (const auto& fp : files)
        results.push_back(process_file(fp));

    long long total_nodes = 0; double total_time = 0;
    int n_ok = 0, n_tle = 0, n_err = 0;
    for (const auto& r : results) {
        if (!r.ok) { ++n_err; continue; }
        total_nodes += r.nodes; total_time += r.time_ms;
        if (r.timed_out) ++n_tle; else ++n_ok;
    }

    std::cout << "\n--- Resumo ---\n";
    std::cout << "Resolvidas (ok):  " << n_ok  << " / " << results.size() << "\n";
    std::cout << "Timeout (TLE):    " << n_tle << " / " << results.size() << "\n";
    if (n_err) std::cout << "Erros (parse):    " << n_err << "\n";
    std::cout << "Total de nos visitados: " << total_nodes << "\n";
    std::cout << "Tempo total: " << std::fixed << std::setprecision(3) << total_time << " ms\n\n";

    write_csv(results, out_pfx + ".csv");
    return 0;
}
