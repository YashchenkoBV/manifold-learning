# Manifold learning project

## Overview

This project provides a toolkit for embedding genomic sequences into Euclidean, spherical, or hyperbolic spaces (using classical MDS methods, similar methods for another types of spaces and Maximum Variance Unfolding), as well as a pipeline for processing FASTA-formatted genomic sequences to compute pairwise distances, generate embeddings, and visualize results for the following manual analysis.

## Features

**Embedding Methods**:
The three following scripts are based on the similar mathematics - more detailed information can be found in the documentation.

  * Euclidean (MDS) embedding (`src/mds+/embedding/euclidean_embedding.py`)
  * Spherical embedding (`src/mds+/embedding/spherical_embedding.py`)
  * Hyperbolic embedding (`src/mds+/embedding/hyperbolic_embedding.py`)

MVU logic differs from the described above methods - it is based on solving the problem of semidefinite programming.

  * Maximum Variance Unfolding (also for Euclidean space) embedding (`src/mvu/mvu_embedding.py`)

**Pipeline**:
  * Distance computation (`src/mds+/pipeline/precalculate_distances.py`)
  * Demo and sequence iteration (`src/mds+/pipeline/demo_distances.py`)
  * Main entry point (`src/mds+/pipeline/entry_point.py`)
    
**Benchmarks**: Evaluate embedding and reduction performance with scripts in `benchmarks/`.

**Utilities**: Dataset loaders and initial dimensionality reduction helpers (`src/utils/datasets.py`, `src/utils/dimension_reduction_initial.py`).

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/nup-csai/manifold-learning.git
   cd manifold-learning
   ```
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Pipeline

Process a gzipped FASTA file, compute distances (Levenshtein or Hamming), embed sequences (in the chosen type of space, performed by calling the corresponding one of *_embedding.py scripts), and visualize (only for the case with dimansionaly equal to three):

```bash
python src/pipeline/entry_point.py S_seq.fa.gz \
  -n 100 \
  -o results/sample \
  --distance levenshtein \
  --embedding hyperbolic \
  --dim 3
```

* `fasta_file`: Path to `.fa.gz` FASTA file.
* `-n`, `--num-sequences`: Number of sequences to process (default: all).
* `-o`, `--output`: Prefix for output files and figures.
* `--distance`: Distance metric (`levenshtein` | `hamming`).
* `--embedding`: Embedding model (`euclidean` | `spherical` | `hyperbolic`).
* `--dim`: Target embedding dimensionality.
* `--no-visualization`: Disable plotting of results.
* `--precalc`: Path to a precomputed distance matrix CSV.

### Benchmarks

Run the benchmarking suite to evaluate performance of the corresponding scripts:

```bash
python benchmarks/dimension_reduction_benchmark.py
python benchmarks/hyperbolic_reduction_benchmark.py
python benchmarks/pipeline_benchmark.py
python benchmarks/resource_benchmark.py
```

## Project Structure

```
.
├── benchmarks/                  # Benchmark scripts
│   ├── dimension_reduction_benchmark.py
│   ├── hyperbolic_reduction_benchmark.py
│   ├── mvu_benchmark.py
│   ├── pipeline_benchmark.py
│   └── resource_benchmark.py
├── src/                         # Source code
│   ├── mds+/                    
│   │   ├── embedding/           # Classical MDS methods and similar methods for another spaces
│   │   │   ├── euclidean_embedding.py
│   │   │   ├── spherical_embedding.py
│   │   │   └── hyperbolic_embedding.py
│   │   └── evaluation/          # Embedding evaluation scripts
│   │   |   ├── euclidean_evaluation.py
│   │   |   ├── spherical_evaluation.py
│   │   |   └── hyperbolic_evaluation.py
│   |   └── pipeline/                # Genomic sequence processing pipeline
│   │   |   ├── demo_distances.py    # Helper for computing distances
│   │   |   ├── entry_point.py       # CLI entry point for the pipeline
│   │   |   └── precalculate_distances.py  # Precompute pairwise distances (can be launched separately to preprocess data for the following pipeline application)
│   |   └── comparison_generation_embedding.py  # Helper for comparison plots
│   |   └── hyperbolic_reduction.py
│   ├── mvu/                     
│   │   ├── dimension_reduction.py  # Script for guessing dimensionality of the space
│   │   └── mvu_embedding.py        # MVU embedding script
│   └── utils/                   
│       ├── datasets.py             # Helper functions for embedding
│       └── dimension_reduction_initial.py
├── README.md
├── documentation.pdf  # Mathematics and benchmarks results                
└── requirements.txt       
```

## Documentation

Documentation can be found in the corresponding file (documentation.pdf). It describes the mathematics of the project, as well as the results of benchmarks.

## Acknowledgements

We would like to thank Eugene Stepanov for setting the project objectives and Kirill Krinkin for supervising the project.
