# QAOA–Tiling Haplotype Phasing

A qubit-economical, read-centric **QAOA–tiling pipeline** for Minimum-Error-Correction
(MEC) haplotype phasing, benchmarked against **WhatsHap** (exact) and **HapCUT2**
(heuristic) on synthetic long reads under an ideal statevector simulator.

This repository contains the pipeline, the benchmarking harness, and the scripts that
reproduce every figure in the paper.

---

## Repository layout

```
.
├── benchmark_analysis.py        # main benchmarking entry point (run from repo root)
└── src/
    ├── synthetic_data_generator.py   # synthetic diploid reads + ground-truth VCF/BAM
    ├── data_ingestion.py             # fragment-matrix construction from BAM/VCF
    ├── conflict_graph.py             # read-conflict graph + heavy-edge contraction
    ├── tiling_engine.py              # base-pair-uniform windowing / anchoring
    ├── mec_qubo.py                   # Max-Cut → QUBO/Ising mapper
    ├── qaoa_solver.py                # depth-p QAOA + TQA initialization
    ├── metrics.py                    # SER, normalized Hamming, completeness
    ├── whatshap_runner.py            # WhatsHap baseline wrapper
    └── quantum_extrapolation.py      # extrapolated pure-QPU scaling figure
```

> All modules import as `from src....`, so **run every command from the repository
> root** so that the `src` package is importable.

---

## Requirements

### Python
Python 3.10+ recommended. Install the Python dependencies:

```bash
pip install numpy pandas matplotlib seaborn networkx pysam tqdm \
            qiskit qiskit-aer qiskit-algorithms qiskit-ibm-runtime
```

### External baselines
The benchmark compares against two external phasers:

- **WhatsHap** — invoked through `conda run`. `src/whatshap_runner.py` expects it in a
  conda environment named **`qtmbio`**:
  ```bash
  conda create -n qtmbio -c bioconda -c conda-forge whatshap
  ```
  (If you use a different env name, edit `CONDA_ENV` at the top of
  `src/whatshap_runner.py`.)

- **HapCUT2** — cloned and compiled, then pointed to via `--hapcut2_dir`. The harness
  calls `<hapcut2_dir>/build/extractHAIRS` and `<hapcut2_dir>/build/HAPCUT2`:
  ```bash
  git clone https://github.com/vibansal/HapCUT2.git
  cd HapCUT2 && make            # produces build/extractHAIRS and build/HAPCUT2
  ```

---

## Quick start

Generate a single synthetic dataset (optional — the benchmark does this automatically):

```bash
python -m src.synthetic_data_generator \
    --num-variants 50 --coverage 8 --error-rate 0.01 --seed 0 --out-dir benchmark_data
```

Run the full benchmark suite (coverage sweep + convergence traces + head-to-head):

```bash
python benchmark_analysis.py \
    --qubit_counts 15 \
    --num_seeds 10 \
    --num_of_variant_sites 50 \
    --hapcut2_dir ./HapCUT2 \
    --out_dir benchmark_results
```

A single invocation runs, in order:
`plot_coverage_and_errors` → `plot_convergence_trace` → `plot_convergence_trace2` →
`plot_accuracy_and_time_comparison`, saving all plots to `--out_dir`.

---

## Reproducing the paper figures

The paper runs the **identical grid under two qubit ceilings**, averaged over 10 seeds.

**15-qubit campaign** (primary):
```bash
python benchmark_analysis.py --qubit_counts 15 --num_seeds 10 \
    --num_of_variant_sites 50 --hapcut2_dir ./HapCUT2 --out_dir results_q15
```

**10-qubit campaign:**
```bash
python benchmark_analysis.py --qubit_counts 10 --num_seeds 10 \
    --num_of_variant_sites 50 --hapcut2_dir ./HapCUT2 --out_dir results_q10
```

**Spatial-scaling figure** (extrapolated pure-QPU active time, Figure 6):
```bash
python -m src.quantum_extrapolation
```

### Output files (written to `--out_dir`)
| File | Paper figure |
|------|--------------|
| `coverage_error_plot.png` / `coverage_error_plot_hapcut2.png` | Fig. 3 / Fig. 4 |
| `convergence_trace.png`   | Fig. 1 (single-seed, illustrative) |
| `convergence_trace2.png`  | Fig. 2 (seed-averaged, normalized quality) |
| `pipeline_vs_whatshap_vs_hapcut2.png` | Fig. 5 (head-to-head) |
| `runtime_vs_variants_q10.png` (from `quantum_extrapolation`) | Fig. 6 |

---

## Command-line reference (`benchmark_analysis.py`)

| Flag | Default | Meaning |
|------|---------|---------|
| `--qubit_counts` | `15` | Max logical qubits per window (the ceiling; use `10` or `15`) |
| `--num_seeds` | `5` | Random seeds averaged per point (**use `10` for the paper**) |
| `--num_of_variant_sites` | `50` | Number of SNPs to simulate |
| `--qaoa_circuit_depth` | `2` | QAOA depth *p* |
| `--max_iter` | `100` | Classical optimizer (COBYLA) max iterations |
| `--shots` | `1024` | Measurement shots |
| `--backend` | `fake_brisbane` | Fake/real hardware backend name |
| `--api_token` | `None` | IBM Quantum token (only needed for real-hardware/noisy runs) |
| `--hapcut2_dir` | `./HapCUT2` | Path to the compiled HapCUT2 directory |
| `--out_dir` | `benchmark_results` | Output directory for plots |

Data-model constants (read length ≈ 12 kb, 8 SNPs/read, 1500 bp spacing, reference
≥ 5× read length) are defined at the top of `src/synthetic_data_generator.py`.

---

## Notes

- **Head-to-head coverage.** The head-to-head figure (Fig. 5) is generated at a fixed
  coverage per ceiling (4× for the 10-qubit campaign, 8× for the 15-qubit campaign). If
  your local `plot_accuracy_and_time_comparison` derives this coverage automatically,
  set it explicitly to reproduce the published operating points.
- **Runtime numbers are simulation cost.** QAOA wall-clock times reported by the harness
  are the cost of classical *statevector simulation*, not quantum-hardware execution.
  Pure-QPU active time is a separate projection produced by `src/quantum_extrapolation.py`.
- **Determinism.** Each configuration regenerates its instance per seed; results are
  aggregated across `--num_seeds` seeds.
