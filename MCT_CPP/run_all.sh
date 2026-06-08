#!/bin/bash
# Envia cada instância para o menor binário MCT válido, então mescla resultados.
# Uso: ./run_all.sh <diretorio_instancias> <prefixo_saida> [timeout_seg]
INSTANCES_DIR=${1:-.}
OUTPUT=${2:-mct_results}
TIMEOUT=${3:-60}

echo "filename,n,m,status,clique_size,nodes_visited,time_ms,clique_vertices" > "${OUTPUT}.csv"

for f in $(find "$INSTANCES_DIR" -maxdepth 1 \( -name "*.clq" -o -name "*.col" \) \
           ! -name "._*" | sort); do
    n=$(grep -m1 '^p ' "$f" | awk '{print $3}')
    [[ "$n" =~ ^[0-9]+$ ]] || n=99999

    if   (( n <= 256 ));  then bin="./mct-256"
    elif (( n <= 384 ));  then bin="./mct-384"
    elif (( n <= 512 ));  then bin="./mct-512"
    elif (( n <= 1024 )); then bin="./mct-1024"
    elif (( n <= 2048 )); then bin="./mct-2048"
    else                       bin="./mct"
    fi

    $bin "$f" /tmp/mct_dispatch "$TIMEOUT"
    [ -f /tmp/mct_dispatch.csv ] && tail -n +2 /tmp/mct_dispatch.csv >> "${OUTPUT}.csv"
done
echo "--- Done. Written: ${OUTPUT}.csv"
