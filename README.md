# Densest k-Subgraph SDP experiments

This repository is a small experimental implementation of the semidefinite
programming relaxation and recovery procedure from:

> Yash Khanna and Anand Louis, [*Planted Models for the Densest k-Subgraph Problem*](https://arxiv.org/pdf/2004.13978), FSTTCS 2020.

It currently generates a planted dense-subgraph instance, solves the paper's basic
Densest k-Subgraph SDP with CVXOPT, recovers a set of `k` vertices using the
paper's Algorithm 1 rounding step, reports recovery accuracy, and displays the
result as an adjacency-matrix heatmap.

## Requirements

The project uses your global Python environment. Install the dependencies once:

```powershell
python -m pip install networkx numpy cvxopt matplotlib
```

## Run an experiment

```powershell
python main.py
```

The program prompts for these parameters; press Enter to accept a default.

| Parameter | Meaning | Default |
| --- | --- | ---: |
| `n` | Number of graph vertices | 40 |
| `k` | Size of the planted subgraph and recovered set | 8 |
| `p` | Erdos-Renyi background-edge probability | 0.05 |
| `q` | Planted-subgraph edge probability | 0.8 |
| `eta` | Algorithm 1 error parameter | 0.05 |
| `seed` | Random seed for reproducibility | 0 |

For the non-regular rounding used by this experiment, choose `0 < eta < 1/3`.

After solving, the terminal reports the SDP objective, the number of vertices
recovered from the planted clique, recovery accuracy, and whether recovery was
exact. The heatmap is saved to `output/recovery_heatmap.png`.

## What the heatmap shows

The adjacency matrix is reordered into four groups:

1. True positives: planted and recovered vertices.
2. False positives: recovered but not planted vertices.
3. False negatives: planted but not recovered vertices.
4. True negatives: all remaining vertices.

The green outline encloses the recovered set, so false positives and false
negatives are visible directly against the graph structure.

## Project layout

| File | Purpose |
| --- | --- |
| `generate.py` | Generates a random graph with a uniformly chosen planted dense subgraph. |
| `solver.py` | Builds and solves an equivalent reduced form of SDP 1.11 using CVXOPT. |
| `algorithm.py` | Implements Algorithm 1's thresholding, padding, and greedy pruning. |
| `visualize.py` | Draws the post-recovery adjacency-matrix heatmap. |
| `main.py` | Runs the full interactive experiment. |

## Practical limits

This is a direct SDP implementation, not a large-scale solver. Start with
`n = 30-50`; `n = 100` can take substantial time and memory. The original
paper considers much larger graphs, for which this direct CVXOPT formulation is
not suitable.

## Notes

- Setting `q = 1` produces a planted clique. Smaller values create a random
  planted subgraph of the requested density; this is not a complete
  implementation of every semi-random model in the paper.
- `eta` is supplied manually because the paper derives it from model-specific
  parameters that a generic planted-clique instance does not provide.
- The code assumes a simple undirected graph with non-negative edge weights.

## Use of AI Tools

OpenAI Codex was used extensively during the development of this project, including for implementation, debugging, refactoring, and documentation. The author reviewed and validated the generated code, made design and implementation decisions, and is responsible for the final contents of the repository.