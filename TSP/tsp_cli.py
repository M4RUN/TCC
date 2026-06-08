#!/usr/bin/env python3
"""
Interface de linha de comando para o algoritmo TSP com Prazos.

Exemplos de uso:
    # Executar em um arquivo JSON com prazos embutidos
    python tsp_cli.py run dataset.json

    # Executar em coordenadas CSV com prazos gerados automaticamente
    python tsp_cli.py run coords.csv --generate-deadlines --k 3

    # Executar em arquivo TSPLIB com prazos personalizados
    python tsp_cli.py run instance.tsp --deadlines "1:10.0,2:20.0,3:30.0"

    # Executar experimentos em lote
    python tsp_cli.py batch datasets/*.json --output results.json

    # Criar conjuntos de dados de exemplo
    python tsp_cli.py create-samples --output-dir ./samples
"""

import argparse
import sys
from pathlib import Path
import json
from typing import List, Dict
from dataset_runner import (
    TSPDatasetLoader, 
    TSPDatasetRunner, 
    DeadlineGenerator
)


def parse_deadlines(deadline_str: str) -> Dict[int, float]:
    """
    Analisa string de prazos no formato "vértice:tempo,vértice:tempo,..."

    Exemplo: "1:10.0,2:20.0,3:30.0" -> {1: 10.0, 2: 20.0, 3: 30.0}
    """
    deadlines = {}
    for pair in deadline_str.split(','):
        vertex, time = pair.split(':')
        deadlines[int(vertex)] = float(time)
    return deadlines


def cmd_run(args):
    """Executa o algoritmo em um único arquivo de conjunto de dados."""
    runner = TSPDatasetRunner(verbose=not args.quiet)

    # Analisa prazos se fornecidos
    deadlines = None
    if args.deadlines:
        deadlines = parse_deadlines(args.deadlines)

    # Executa algoritmo
    result = runner.run_from_file(
        args.input,
        deadlines=deadlines,
        generate_deadlines=args.generate_deadlines,
        k=args.k,
        tightness=args.tightness,
        seed=args.seed
    )

    # Salva resultados se saída especificada
    if args.output:
        runner.save_results(args.output)
    
    return result


def cmd_batch(args):
    """Executa o algoritmo em múltiplos arquivos de conjunto de dados."""
    runner = TSPDatasetRunner(verbose=not args.quiet)

    # Obtém lista de arquivos
    filepaths = []
    for pattern in args.inputs:
        path = Path(pattern)
        if path.is_file():
            filepaths.append(str(path))
        elif '*' in pattern or '?' in pattern:
            # Padrão glob
            from glob import glob
            filepaths.extend(glob(pattern))
        else:
            print(f"Warning: {pattern} not found")

    if not filepaths:
        print("Error: No input files found")
        return None

    # Executa em lote
    results = runner.run_batch(
        filepaths,
        generate_deadlines=args.generate_deadlines,
        k=args.k,
        tightness=args.tightness,
        seed=args.seed
    )

    # Imprime resumo
    runner.print_summary()

    # Salva resultados
    if args.output:
        runner.save_results(args.output)
    
    return results


def cmd_create_samples(args):
    """Cria conjuntos de dados de exemplo."""
    import os
    import numpy as np
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Creating sample datasets in {output_dir}...")
    
    # Exemplo 1: Instância JSON pequena
    sample1 = {
        "name": "small_6_vertices",
        "dimension": 6,
        "distances": [
            [0, 2.5, 3.2, 4.1, 3.8, 2.9],
            [2.5, 0, 1.8, 3.5, 4.2, 3.1],
            [3.2, 1.8, 0, 2.4, 3.6, 4.3],
            [4.1, 3.5, 2.4, 0, 1.9, 3.7],
            [3.8, 4.2, 3.6, 1.9, 0, 2.2],
            [2.9, 3.1, 4.3, 3.7, 2.2, 0]
        ],
        "deadlines": {"1": 8.0, "3": 16.0},
        "start_vertex": 0
    }
    
    with open(output_dir / 'small_instance.json', 'w') as f:
        json.dump(sample1, f, indent=2)
    print("✓ Created small_instance.json")
    
    # Exemplo 2: Instância JSON média
    np.random.seed(42)
    n = 10
    coords = np.random.rand(n, 2) * 20
    distances = [[float(np.linalg.norm(coords[i] - coords[j])) 
                  for j in range(n)] for i in range(n)]
    
    sample2 = {
        "name": "medium_10_vertices",
        "dimension": n,
        "distances": distances,
        "deadlines": {"1": 15.0, "3": 30.0, "5": 45.0},
        "start_vertex": 0
    }
    
    with open(output_dir / 'medium_instance.json', 'w') as f:
        json.dump(sample2, f, indent=2)
    print("✓ Created medium_instance.json")
    
    # Exemplo 3: Coordenadas CSV
    csv_coords = "id,x,y\n"
    for i in range(8):
        angle = 2 * np.pi * i / 8
        x = 5 + 4 * np.cos(angle)
        y = 5 + 4 * np.sin(angle)
        csv_coords += f"{i},{x:.2f},{y:.2f}\n"
    
    with open(output_dir / 'circular_coords.csv', 'w') as f:
        f.write(csv_coords)
    print("✓ Created circular_coords.csv")
    
    # Exemplo 4: Formato estilo TSPLIB
    tsplib_content = """NAME: sample_tsp
TYPE: TSP
COMMENT: Sample TSPLIB instance
DIMENSION: 5
EDGE_WEIGHT_TYPE: EUC_2D
NODE_COORD_SECTION
1 0.0 0.0
2 3.0 4.0
3 6.0 0.0
4 6.0 6.0
5 0.0 6.0
EOF
"""
    
    with open(output_dir / 'sample.tsp', 'w') as f:
        f.write(tsplib_content)
    print("✓ Created sample.tsp")
    
    # Exemplo 5: CSV de matriz de distâncias
    matrix_csv = """0,2.0,3.0,4.0,3.5
2.0,0,2.5,3.0,4.0
3.0,2.5,0,2.0,3.5
4.0,3.0,2.0,0,2.5
3.5,4.0,3.5,2.5,0
"""
    
    with open(output_dir / 'distance_matrix.csv', 'w') as f:
        f.write(matrix_csv)
    print("✓ Created distance_matrix.csv")
    
    print(f"\nCreated {5} sample datasets in {output_dir}")
    
    # Cria um README
    readme = """# Sample Datasets for TSP with Deadlines

This directory contains sample datasets in various formats:

1. **small_instance.json** - Small 6-vertex instance with deadlines (JSON format)
2. **medium_instance.json** - Medium 10-vertex instance with deadlines (JSON format)
3. **circular_coords.csv** - 8 vertices arranged in a circle (CSV coordinates)
4. **sample.tsp** - TSPLIB format instance
5. **distance_matrix.csv** - Distance matrix in CSV format

## Usage Examples

Run on JSON with built-in deadlines:
```bash
python tsp_cli.py run small_instance.json
```

Run on CSV coordinates with generated deadlines:
```bash
python tsp_cli.py run circular_coords.csv --generate-deadlines --k 3
```

Run on TSPLIB file with custom deadlines:
```bash
python tsp_cli.py run sample.tsp --deadlines "1:10.0,2:20.0"
```

Run batch on all JSON files:
```bash
python tsp_cli.py batch *.json --output results.json
```
"""
    
    with open(output_dir / 'README.md', 'w') as f:
        f.write(readme)
    print("✓ Created README.md")


def cmd_info(args):
    """Exibe informações sobre um arquivo de conjunto de dados."""
    try:
        data = TSPDatasetLoader.load_dataset(args.input)
        
        print(f"\n{'='*70}")
        print(f"Dataset Information: {args.input}")
        print(f"{'='*70}")
        print(f"Format: {data['format']}")
        print(f"Number of vertices: {data['metadata'].get('dimension', len(data['distances']))}")
        
        if data.get('deadlines'):
            print(f"Number of deadlines: {len(data['deadlines'])}")
            print(f"Deadlines: {data['deadlines']}")
        else:
            print("No deadlines specified")
        
        print(f"Start vertex: {data['start_vertex']}")
        
        if data.get('coords') is not None:
            print(f"Has coordinates: Yes")
        else:
            print(f"Has coordinates: No (distance matrix only)")
        
        # Metadados adicionais
        if 'name' in data['metadata']:
            print(f"Instance name: {data['metadata']['name']}")
        
        print()
        
    except Exception as e:
        print(f"Error reading dataset: {e}")


def main():
    parser = argparse.ArgumentParser(
        description='TSP with Deadlines - Command-line Interface',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run on a single file
  %(prog)s run instance.json
  
  # Generate deadlines automatically
  %(prog)s run coords.csv --generate-deadlines --k 3
  
  # Specify custom deadlines
  %(prog)s run data.tsp --deadlines "1:10.0,2:20.0,3:30.0"
  
  # Run on multiple files
  %(prog)s batch datasets/*.json --output results.json
  
  # Create sample datasets
  %(prog)s create-samples --output-dir ./samples
  
  # Show dataset information
  %(prog)s info instance.json
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Run command
    run_parser = subparsers.add_parser('run', help='Run on a single dataset')
    run_parser.add_argument('input', help='Input dataset file')
    run_parser.add_argument('--deadlines', help='Deadlines in format "vertex:time,vertex:time,..."')
    run_parser.add_argument('--generate-deadlines', action='store_true',
                           help='Auto-generate random deadlines')
    run_parser.add_argument('--k', type=int, default=3,
                           help='Number of deadline vertices to generate (default: 3)')
    run_parser.add_argument('--tightness', type=float, default=1.5,
                           help='Deadline tightness factor (default: 1.5)')
    run_parser.add_argument('--seed', type=int, help='Random seed for reproducibility')
    run_parser.add_argument('--output', '-o', help='Output file for results (JSON)')
    run_parser.add_argument('--quiet', '-q', action='store_true', help='Suppress verbose output')
    
    # Batch command
    batch_parser = subparsers.add_parser('batch', help='Run on multiple datasets')
    batch_parser.add_argument('inputs', nargs='+', help='Input dataset files (supports wildcards)')
    batch_parser.add_argument('--generate-deadlines', action='store_true',
                             help='Auto-generate random deadlines')
    batch_parser.add_argument('--k', type=int, default=3,
                             help='Number of deadline vertices to generate (default: 3)')
    batch_parser.add_argument('--tightness', type=float, default=1.5,
                             help='Deadline tightness factor (default: 1.5)')
    batch_parser.add_argument('--seed', type=int, help='Random seed for reproducibility')
    batch_parser.add_argument('--output', '-o', required=True,
                             help='Output file for results (JSON)')
    batch_parser.add_argument('--quiet', '-q', action='store_true', help='Suppress verbose output')
    
    # Create samples command
    samples_parser = subparsers.add_parser('create-samples',
                                          help='Create sample datasets')
    samples_parser.add_argument('--output-dir', default='./sample_datasets',
                               help='Output directory (default: ./sample_datasets)')
    
    # Info command
    info_parser = subparsers.add_parser('info', help='Display dataset information')
    info_parser.add_argument('input', help='Input dataset file')
    
    args = parser.parse_args()
    
    if args.command == 'run':
        cmd_run(args)
    elif args.command == 'batch':
        cmd_batch(args)
    elif args.command == 'create-samples':
        cmd_create_samples(args)
    elif args.command == 'info':
        cmd_info(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == '__main__':
    main()
