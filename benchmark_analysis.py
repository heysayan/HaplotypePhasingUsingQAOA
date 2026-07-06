"""Comprehensive Benchmark & Analysis Suite for QAOA MEC Pipeline vs WhatsHap & HapCUT2."""

import os
import json
import time
import argparse
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple
from tqdm import tqdm

# Internal Pipeline Imports
from src.synthetic_data_generator import run_generator, READ_LENGTH, D_BAR, SEED
from src.data_ingestion import DataIngestion
from src.tiling_engine import TilingEngine
from src.whatshap_runner import run_whatshap_phase, parse_whatshap_phased_vcf
from src.metrics import compute_all_metrics
from src.qaoa_solver import QAOASolver
from src.mec_qubo import MECQuboMapper
from src.conflict_graph import ConflictGraph

sns.set_theme(style="whitegrid")
plt.rcParams.update({'font.size': 12})


def parse_args():
    parser = argparse.ArgumentParser(description="QAOA Phasing Pipeline Benchmarking Suite")
    parser.add_argument("--qubit_counts", type=int, default=15, help="Max qubits per window")
    parser.add_argument("--max_iter", type=int, default=100, help="Optimizer max iterations")
    parser.add_argument("--shots", type=int, default=1024, help="Quantum measurement shots")
    parser.add_argument("--qaoa_circuit_depth", type=int, default=2, help="QAOA p parameter")
    parser.add_argument("--num_of_variant_sites", type=int, default=50, help="Number of SNPs to simulate")
    parser.add_argument("--backend", type=str, default="fake_brisbane", help="Hardware backend name")
    parser.add_argument("--api_token", type=str, default=None, help="IBM Quantum Token")
    parser.add_argument("--out_dir", type=str, default="benchmark_results", help="Directory for plots")
    parser.add_argument("--hapcut2_dir", type=str, default="./HapCUT2", help="Path to the HapCUT2 installation directory")
    parser.add_argument("--num_seeds", type=int, default=5, help="Number of random seeds to average each benchmark point over")
    return parser.parse_args()


def derive_params(max_qubits: int, coverage: int, read_length: int = READ_LENGTH,
                  snps_per_read: int = 8, snps_per_window: int = 6,
                  snps_per_overlap: int = 2, margin_sigma: float = 2.0) -> dict:
    """Anchor geometry to MAX_QUBITS."""
    R = read_length
    Q_safe = max(2, int(np.floor(max_qubits - margin_sigma * np.sqrt(max_qubits))))
    d_bar  = R // snps_per_read
    n_win  = min(snps_per_window, snps_per_read)           
    W_bp   = n_win * d_bar
    overlap_bp = snps_per_overlap * d_bar                  
    mu_max = max(1, int(np.floor(Q_safe * R / (W_bp + R))))
    mu     = min(coverage, mu_max)
    return {"Q_safe": Q_safe, "d_bar": d_bar, "n_win": n_win, "mu_max": mu_max,
            "coverage": mu, "W_bp": W_bp, "overlap_bp": overlap_bp}


def get_meta_str(num_snps: int, coverage: int = None) -> str:
    ref_len = max(5 * READ_LENGTH, num_snps * D_BAR + 2 * READ_LENGTH)
    base_str = f"Dataset: {num_snps} SNPs | ~{ref_len/1000:.1f} kb Ref"
    if coverage is not None:
        reads = int((ref_len * coverage) / READ_LENGTH)
        return f"{base_str} | ~{reads} Reads ({coverage}x)"
    else:
        reads_min = int((ref_len * 2) / READ_LENGTH)
        reads_max = int((ref_len * 15) / READ_LENGTH)
        return f"{base_str} | ~{reads_min}-{reads_max} Reads"


def load_synchronized_truth(truth_json_path: str, ingestion: DataIngestion) -> Dict[int, int]:
    with open(truth_json_path, 'r') as f:
        truth_data = json.load(f)["variants"]
    truth_dict = {}
    for snp_idx, variant in enumerate(ingestion.snps):
        for v_truth in truth_data:
            if (v_truth["pos"] - 1) == variant.pos:
                truth_dict[snp_idx] = 0 if v_truth["gt_h1"] == 0 else 1
                break
    return truth_dict


# ---------------------------------------------------------
# EXTERNAL SOLVER RUNNERS
# ---------------------------------------------------------

def run_hapcut2_phase(vcf_path: str, bam_path: str, ref_path, hapcut2_dir: str, out_prefix: str):
    """Wrapper to execute HapCUT2 based on its README."""
    extract_hairs = os.path.join(hapcut2_dir, "build", "extractHAIRS")
    hapcut2 = os.path.join(hapcut2_dir, "build", "HAPCUT2")
    frag_file = out_prefix + ".fragments"

    # Step 1: extractHAIRS
    cmd1 = [extract_hairs, "--bam", bam_path, "--VCF", vcf_path, "--out", frag_file, "--pacbio","1","--indels","1","--ref",ref_path]
    res1 = subprocess.run(cmd1, capture_output=True, text=True)
    if res1.returncode != 0:
        return False, f"extractHAIRS Failed:\n{res1.stderr}"

    # Step 2: HAPCUT2
    cmd2 = [hapcut2, "--fragments", frag_file, "--VCF", vcf_path, "--output", out_prefix]
    res2 = subprocess.run(cmd2, capture_output=True, text=True)
    if res2.returncode != 0:
        return False, f"HAPCUT2 Failed:\n{res2.stderr}"

    # Combine logs so we can debug silent failures
    full_log = (
        f"--- extractHAIRS STDOUT ---\n{res1.stdout}\n"
        f"--- extractHAIRS STDERR ---\n{res1.stderr}\n"
        f"--- HAPCUT2 STDOUT ---\n{res2.stdout}\n"
        f"--- HAPCUT2 STDERR ---\n{res2.stderr}\n"
    )

    return True, full_log


# ---------------------------------------------------------
# EXPERIMENT WRAPPERS
# ---------------------------------------------------------

def run_pipeline_experiment(args, coverage: int, error_rate: float, solver_type: str = 'ideal', seed: int = SEED) -> Tuple[Dict, float]:
    P = derive_params(args.qubit_counts, coverage)
    paths = run_generator(num_variants=args.num_of_variant_sites,
                          coverage=coverage, error_rate=error_rate, seed=seed,out_dir=args.out_dir)

    ingestion = DataIngestion()
    ingestion.load_vcf(paths['vcf'])
    fragments = ingestion.load_bam(paths['bam'])
    truth_dict = load_synchronized_truth(paths['truth'], ingestion)

    use_noise = (solver_type == 'aer')
    opt = "SPSA" if use_noise else "COBYLA"
    engine = TilingEngine(
        window_bp=P["W_bp"], overlap_bp=P["overlap_bp"],
        qaoa_p=args.qaoa_circuit_depth, optimizer=opt,
        maxiter=args.max_iter, shots=args.shots, use_quantum=True,
        max_qubits=args.qubit_counts,
        noise_backend=args.backend if use_noise else None,
        ibm_token=args.api_token if use_noise else None,
    )
    t0 = time.perf_counter()
    predicted_haplotype = engine.run(ingestion.snps, fragments)
    wall_time = time.perf_counter() - t0

    metrics = compute_all_metrics(predicted_haplotype, truth_dict)
    metrics['max_pre_contraction_nodes'] = engine.max_nodes_seen
    common = set(predicted_haplotype) & set(truth_dict)
    metrics['completeness'] = len(common) / max(len(truth_dict), 1)
    return metrics, wall_time


def run_whatshap_experiment(args, coverage: int, error_rate: float,seed: int = SEED) -> Tuple[Dict, float]:
    paths = run_generator(num_variants=args.num_of_variant_sites,
                          coverage=coverage, error_rate=error_rate, seed=seed, out_dir=args.out_dir)
    ingestion = DataIngestion()
    ingestion.load_vcf(paths['vcf'])
    truth_dict = load_synchronized_truth(paths['truth'], ingestion)
    out_vcf = os.path.join(args.out_dir, "whatshap_phased.vcf")
    
    t0 = time.perf_counter()
    success, _, stderr = run_whatshap_phase(paths['vcf'], paths['bam'], paths['ref'], out_vcf)
    wall_time = time.perf_counter() - t0
    
    if not success:
        return {"switch_error_rate": np.nan, "hamming_distance": np.nan, "completeness":np.nan}, wall_time
        
    try:
        predicted_haplotype = parse_whatshap_phased_vcf(out_vcf)
        metrics = compute_all_metrics(predicted_haplotype, truth_dict)
        common = set(predicted_haplotype) & set(truth_dict)
        metrics['completeness'] = len(common) / max(len(truth_dict), 1)
    except RuntimeError:
        metrics = {"switch_error_rate": np.nan, "hamming_distance": np.nan,"completeness":np.nan}
        
    return metrics, wall_time





def run_hapcut2_experiment(args, coverage: int, error_rate: float,seed: int = SEED) -> Tuple[Dict, float]:
    paths = run_generator(num_variants=args.num_of_variant_sites,
                          coverage=coverage, error_rate=error_rate,seed=seed, out_dir=args.out_dir)
    ingestion = DataIngestion()
    ingestion.load_vcf(paths['vcf'])
    truth_dict = load_synchronized_truth(paths['truth'], ingestion)
    
    out_prefix = os.path.join(args.out_dir, "hapcut2_phased")
    
    t0 = time.perf_counter()
    success, logs = run_hapcut2_phase(paths['vcf'], paths['bam'],paths['ref'], args.hapcut2_dir, out_prefix)
    wall_time = time.perf_counter() - t0
    
    if not success:
        print(f"\n[!] HapCUT2 Hard Failure:\n{logs}")
        return {"switch_error_rate": np.nan, "hamming_distance": np.nan, "completeness":np.nan}, wall_time
        
    try:
        # Handle HapCUT2's unpredictable case-sensitivity (.vcf vs .VCF)
        phased_vcf_lower = out_prefix + ".phased.vcf"
        phased_vcf_upper = out_prefix + ".phased.VCF"
        
        if os.path.exists(phased_vcf_upper):
            phased_vcf = phased_vcf_upper
        elif os.path.exists(phased_vcf_lower):
            phased_vcf = phased_vcf_lower
        else:
            print(f"\n[!] SILENT FAILURE AT {coverage}x COVERAGE: HapCUT2 returned 0 but did not create the VCF.")
            print(f"Logs:\n{logs}\n")
            return {"switch_error_rate": np.nan, "hamming_distance": np.nan,"completeness":np.nan}, wall_time

        predicted_haplotype = parse_whatshap_phased_vcf(phased_vcf)
        metrics = compute_all_metrics(predicted_haplotype, truth_dict)
        common = set(predicted_haplotype) & set(truth_dict)
        metrics['completeness'] = len(common) / max(len(truth_dict), 1)
    except RuntimeError as e:
        print(f"  [!] HapCUT2 parsing error: {e}")
        metrics = {"switch_error_rate": np.nan, "hamming_distance": np.nan, "completeness":np.nan}
        
    return metrics, wall_time
# ---------------------------------------------------------
# PLOTTING FUNCTIONS
# ---------------------------------------------------------

def plot_coverage_and_errors(args):
    """Unified Plotting: Runs QAOA once, compares to both WhatsHap and HapCUT2 in separate plots."""
    print("\n--- Running Coverage vs Error Rate Benchmark (QAOA vs Classical Solvers) ---")

    coverages = [2, 4, 6, 8, 10, 15] 
    error_rates = [0.01, 0.05]
    seeds = list(range(args.num_seeds))
    results = []

    total_runs = len(coverages) * len(error_rates) * len(seeds)
    with tqdm(total=total_runs, desc="Benchmarking", unit="config") as pbar:
        for cov in coverages:
            for err in error_rates:
                for seed in seeds:
                    pbar.set_postfix({"Cov": f"{cov}x", "Err": f"{err}", "Seed": f"{seed}"})
                    
                    # 1. Run QAOA Pipeline (ONCE per configuration)
                    qaoa_m, _ = run_pipeline_experiment(args, cov, err, 'ideal', seed)
                    results.append({'System': 'QAOA Pipeline', 'Coverage': cov, 'Error Rate': err, 'Seed': seed,
                                    'SER': qaoa_m['switch_error_rate'], 'Hamming': qaoa_m['hamming_distance'],'Completeness': qaoa_m['completeness'],
                                    'MaxNodes': qaoa_m['max_pre_contraction_nodes']})
                    
                    # 2. Run WhatsHap
                    wh_m, _ = run_whatshap_experiment(args, cov, err, seed)
                    results.append({'System': 'WhatsHap', 'Coverage': cov, 'Error Rate': err, 'Seed': seed,
                                    'SER': wh_m['switch_error_rate'], 'Hamming': wh_m['hamming_distance'],'Completeness': wh_m['completeness'],
                                    'MaxNodes': np.nan})
                    
                    # 3. Run HapCUT2
                    hc_m, _ = run_hapcut2_experiment(args, cov, err, seed)
                    results.append({'System': 'HapCUT2', 'Coverage': cov, 'Error Rate': err, 'Seed': seed,
                                    'SER': hc_m['switch_error_rate'], 'Hamming': hc_m['hamming_distance'], 'Completeness': hc_m['completeness'],
                                    'MaxNodes': np.nan})
                    
                    pbar.update(1)

    master_df = pd.DataFrame(results)

    # --- Plot 1: QAOA vs WhatsHap ---
    df_whatshap = master_df[master_df['System'].isin(['QAOA Pipeline', 'WhatsHap'])]
    _generate_coverage_plot(df=df_whatshap, args=args, filename="coverage_error_plot.png",
                            title_prefix="QAOA Pipeline vs WhatsHap Performance vs Coverage")

    # --- Plot 2: QAOA vs HapCUT2 ---
    df_hapcut2 = master_df[master_df['System'].isin(['QAOA Pipeline', 'HapCUT2'])]
    _generate_coverage_plot(df=df_hapcut2, args=args, filename="coverage_error_plot_hapcut2.png",
                            title_prefix="QAOA Pipeline vs HapCUT2 Performance vs Coverage")


def _generate_coverage_plot(df: pd.DataFrame, args, filename: str, title_prefix: str):
    """Helper method to generate the 2x3 coverage plots consistently."""
    fig, axes = plt.subplots(2, 3, figsize=(24, 12))
    #plt.subplots_adjust(wspace=0.4, hspace=0.5)  # Increase spacing
    meta_str = get_meta_str(args.num_of_variant_sites)
    fig.suptitle(f"{title_prefix}\n({meta_str})", fontsize=16)

    systems = df['System'].unique()

    for i, sysname in enumerate(systems):
        data = df[df['System'] == sysname]
        sns.lineplot(data=data, x='Coverage', y='SER', hue='Error Rate', marker='o',
                     ax=axes[i, 0], palette=['#ff6b6b', '#c0392b'], errorbar = ('ci', 95))
        axes[i, 0].set_title(f"{sysname} - Switch Error Rate")
        axes[i, 0].set_ylabel("SER")
        axes[i, 0].set_xticks(df['Coverage'].unique())
        #axes[i, 0].set_ylim(bottom=-0.25)
        
        sns.lineplot(data=data, x='Coverage', y='Hamming', hue='Error Rate', marker='s',
                     ax=axes[i, 1], palette=['#4facf7', '#093a7a'], errorbar = 'sd')
        axes[i, 1].set_title(f"{sysname} - Hamming Distance")
        axes[i, 1].set_ylabel("Hamming Dist (Normalized)")
        axes[i, 1].set_xticks(df['Coverage'].unique())
        axes[i, 1].set_ylim(bottom=0)

        sns.lineplot(data=data, x='Coverage', y='Completeness', hue='Error Rate', marker='s',
                     ax=axes[i, 2], palette=['#4facf7', '#093a7a'], errorbar = ('ci',95))
        axes[i, 2].set_title(f"{sysname} - Completeness")
        axes[i, 2].set_ylabel("Completeness")
        axes[i, 2].set_xticks(df['Coverage'].unique())
        #axes[i, 2].set_ylim(bottom=-0.5)
        #axes[i, 2].set_ylim(top=1.0)
        

    # Annotate QAOA row with max pre-contraction node count
    qaoa_df = df[df['System'] == 'QAOA Pipeline']
    nodes_by_cov = qaoa_df.groupby('Coverage')['MaxNodes'].max()
    ceiling = args.qubit_counts

    for ax, ycol in [(axes[0, 0], 'SER'), (axes[0, 1], 'Hamming'), (axes[0, 2], 'Completeness')]:
        # Give headroom so labels sit inside the axes, then place labels at a fixed
        # fraction below the top instead of at the (possibly off-screen) data point.
        y0, y1 = ax.get_ylim()
        span = y1 - y0
        ax.set_ylim(y0, y1 + 0.15 * span)          # 15% headroom for the label row
        y_label = ax.get_ylim()[1] - 0.06 * (ax.get_ylim()[1] - y0)

        for cov in sorted(df['Coverage'].unique()):
            m = int(nodes_by_cov.get(cov, 0))
            if m == 0:
                continue
            breached = m > ceiling
            ax.annotate(f"{m}n" + (" \u26a0" if breached else ""),
                        xy=(cov, y_label),
                        ha='center', va='top', fontsize=9,
                        fontweight='bold' if breached else 'normal',
                        color='#c0392b' if breached else 'gray',
                        clip_on=False)

    axes[0, 0].text(0.02, 0.98,
                    f"label = max nodes pre-contraction; \u26a0 = > {ceiling}-qubit ceiling",
                    transform=axes[0, 0].transAxes, fontsize=8, va='top', color='gray')

    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, filename), dpi=300)
    plt.close()


def plot_accuracy_and_time_comparison(args):
    print("\n--- Running Tri-Pipeline Head-to-Head (QAOA vs WhatsHap vs HapCUT2) ---")
    #cov = derive_params(args.qubit_counts, 10)["coverage"]
    cov = 8
    err = 0.01
    seeds = list(range(args.num_seeds))
    acc_rows, time_rows = [], []

    with tqdm(total=len(seeds) * 3, desc="Head-to-Head Execution", unit="run") as pbar:
        for sd in seeds:
            q_metrics, q_time = run_pipeline_experiment(args, cov, err, 'ideal', seed=sd)
            pbar.update(1)
            w_metrics, w_time = run_whatshap_experiment(args, cov, err, seed=sd)
            pbar.update(1)
            h_metrics, h_time = run_hapcut2_experiment(args, cov, err, seed=sd)
            pbar.update(1)

            for name, m, t in [('QAOA Tiling', q_metrics, q_time),
                               ('WhatsHap',    w_metrics, w_time),
                               ('HapCUT2',     h_metrics, h_time)]:
                acc_rows.append({'Pipeline': name, 'Metric': 'SER',     'Score': m['switch_error_rate'], 'Seed': sd})
                acc_rows.append({'Pipeline': name, 'Metric': 'Hamming', 'Score': m['hamming_distance'],  'Seed': sd})
                time_rows.append({'Pipeline': name, 'Time (s)': t, 'Seed': sd})

    df_acc = pd.DataFrame(acc_rows)
    df_time = pd.DataFrame(time_rows)
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    meta_str = get_meta_str(args.num_of_variant_sites, coverage=cov)
    fig.suptitle(f"Tri-Pipeline Head-to-Head Comparison\n({meta_str})", fontsize=16)
    
    # 3-Way Accuracy Barplot
    ax0 = sns.barplot(data=df_acc, x='Metric', y='Score', hue='Pipeline', ax=axes[0], palette='Set2')
    axes[0].set_title("Accuracy Comparison")
    axes[0].set_ylabel("Error Score (Lower is Better)")

    for container in ax0.containers:
        ax0.bar_label(container, fmt='%.3f', padding=3)
    
    
    # 3-Way Timing Barplot
    ax1 = sns.barplot(data=df_time, x='Pipeline', y='Time (s)', hue='Pipeline', ax=axes[1], palette='Set2', legend=False)
    axes[1].set_title("Wall-Clock Time Comparison")
    axes[1].set_ylabel("Seconds")

    for container in ax1.containers:
        ax1.bar_label(container, fmt='%.2f', padding=3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "pipeline_vs_whatshap_vs_hapcut2.png"), dpi=300)
    plt.close()


def plot_convergence_trace(args):
    print("\n--- Running Convergence Trace Benchmark ---")
    from qiskit_algorithms.optimizers import COBYLA

    #cov = derive_params(args.qubit_counts, 10)["coverage"]
    cov = 8            
    paths = run_generator(num_variants=10, coverage=cov, error_rate=0.01, out_dir=args.out_dir)

    ingestion = DataIngestion(); ingestion.load_vcf(paths['vcf'])
    fragments = ingestion.load_bam(paths['bam'])

    cg = ConflictGraph(); cg.build(fragments)
    if cg.graph.number_of_nodes() > args.qubit_counts:               
        cg.reduce_graph(args.qubit_counts)
    mapper = MECQuboMapper(cg)
    solver_base = QAOASolver(mapper, p=args.qaoa_circuit_depth, optimizer="COBYLA",
                             maxiter=args.max_iter, warm_start=None)

    def get_trace(solver_instance, init_params, label):
        trace = []
        observable = solver_instance._get_hamiltonian_observable()
        from qiskit.circuit import ParameterVector
        from qiskit.primitives import StatevectorEstimator
        gamma_params = ParameterVector('gamma', solver_instance.p)
        beta_params  = ParameterVector('beta', solver_instance.p)
        qc = solver_instance._build_qaoa_circuit(gamma_params, beta_params, measure=False)
        estimator = StatevectorEstimator()

        eval_pbar = tqdm(desc=f"Optimizing {label}", leave=False)

        def evaluate(params):
            pd = {gamma_params[i]: params[i] for i in range(solver_instance.p)}
            pd.update({beta_params[i]: params[solver_instance.p + i] for i in range(solver_instance.p)})
            val = float(estimator.run([(qc.assign_parameters(pd), observable)]).result()[0].data.evs)
            trace.append(val)
            eval_pbar.update(1)
            eval_pbar.set_postfix({"Energy": f"{val:.4f}"})
            return val

        bounds = [(0.0, 2*np.pi)] * solver_instance.p + [(0.0, np.pi)] * solver_instance.p
        COBYLA(maxiter=args.max_iter).minimize(fun=evaluate, x0=init_params, bounds=bounds)
        eval_pbar.close()
        return trace

    random_params = np.random.uniform(0, np.pi, solver_base.p * 2)
    J, _, _ = mapper.get_ising_hamiltonian()
    j_scale = np.mean([abs(c) for c in J.values()]) if J else 1.0
    steps = (np.arange(1, solver_base.p + 1) - 0.5) / solver_base.p
    tqa_params = np.concatenate([steps * 0.75 / max(j_scale, 1e-9), (1.0 - steps) * 0.75])

    trace_random = get_trace(solver_base, random_params, "Random Init")
    trace_tqa    = get_trace(solver_base, tqa_params,   "TQA Init")

    plt.figure(figsize=(10, 6))
    plt.plot(trace_random, label='Random Initialization', color='blue', alpha=0.7)
    plt.plot(trace_tqa,    label='TQA Initialization (Our MVP)', color='orange', alpha=0.9)
    plt.title(f"QAOA Convergence: TQA vs Random (COBYLA, exact statevector)\n({get_meta_str(10, coverage=cov)})")
    plt.xlabel("COBYLA Objective Evaluations")
    plt.ylabel("Expected Energy (Negative Max-Cut)")
    plt.legend()
    plt.savefig(os.path.join(args.out_dir, "convergence_trace.png"), dpi=300)
    plt.close()


def plot_convergence_trace2(args):
    print("\n--- Running Convergence Trace Benchmark (averaged over seeds) ---")
    from qiskit_algorithms.optimizers import COBYLA
    from qiskit.circuit import ParameterVector
    from qiskit.primitives import StatevectorEstimator

    seeds = list(range(args.num_seeds))
    trace_coverage = 8            # fixed, non-degenerate coverage (avoids the cov=1 edgeless-graph crash)
    p = args.qaoa_circuit_depth

    def energy_bounds(mapper, max_exact=20):
        """Exact min/max Ising energy -> lets us normalize different instances onto one scale."""
        J, h, offset = mapper.get_ising_hamiltonian()
        n = mapper.num_qubits
        if n == 0 or n > max_exact:
            return None
        idx = np.arange(2 ** n)
        spins = 1 - 2 * ((idx[:, None] >> np.arange(n)[None, :]) & 1)   # {0,1}->{+1,-1}
        E = np.full(2 ** n, offset, dtype=float)
        for i in range(n):
            if h.get(i, 0.0):
                E += h[i] * spins[:, i]
        for (i, j), Jij in J.items():
            E += Jij * spins[:, i] * spins[:, j]
        return float(E.min()), float(E.max())

    def get_trace(solver, init_params):
        trace = []
        observable = solver._get_hamiltonian_observable()
        gamma_params = ParameterVector('gamma', solver.p)
        beta_params = ParameterVector('beta', solver.p)
        qc = solver._build_qaoa_circuit(gamma_params, beta_params, measure=False)
        present = set(qc.parameters)          # guard: cost layer omits gamma if the graph has no edges
        estimator = StatevectorEstimator()

        def evaluate(params):
            pd = {gamma_params[i]: params[i] for i in range(solver.p)}
            pd.update({beta_params[i]: params[solver.p + i] for i in range(solver.p)})
            pd = {k: v for k, v in pd.items() if k in present}
            val = float(estimator.run([(qc.assign_parameters(pd), observable)]).result()[0].data.evs)
            trace.append(val)
            return val

        bounds = [(0.0, 2 * np.pi)] * solver.p + [(0.0, np.pi)] * solver.p
        COBYLA(maxiter=args.max_iter).minimize(fun=evaluate, x0=init_params, bounds=bounds)
        return trace

    # ---- collect one (best-so-far, normalized) quality curve per (init, seed) ----
    curves = []   # list of (label, seed, quality_array)
    for sd in tqdm(seeds, desc="Convergence seeds", unit="seed"):
        paths = run_generator(num_variants=10, coverage=trace_coverage,
                              error_rate=0.01, seed=sd, out_dir=args.out_dir)
        ingestion = DataIngestion(); ingestion.load_vcf(paths['vcf'])
        fragments = ingestion.load_bam(paths['bam'])
        cg = ConflictGraph(); cg.build(fragments)
        if cg.graph.number_of_nodes() > args.qubit_counts:
            cg.reduce_graph(args.qubit_counts)
        mapper = MECQuboMapper(cg)
        if mapper.num_qubits < 2 or mapper.graph.number_of_edges() == 0:
            print(f"  [skip seed {sd}] degenerate instance "
                  f"(nodes={mapper.num_qubits}, edges={mapper.graph.number_of_edges()})")
            continue
        solver = QAOASolver(mapper, p=p, optimizer="COBYLA", maxiter=args.max_iter, warm_start=None)

        rng = np.random.default_rng(sd)
        random_params = rng.uniform(0, np.pi, 2 * p)
        J, _, _ = mapper.get_ising_hamiltonian()
        j_scale = np.mean([abs(c) for c in J.values()]) if J else 1.0
        steps = (np.arange(1, p + 1) - 0.5) / p
        tqa_params = np.concatenate([steps * 0.75 / max(j_scale, 1e-9), (1.0 - steps) * 0.75])

        raw = {}
        for label, init in [("Random Init", random_params), ("TQA Init (Ours)", tqa_params)]:
            t = get_trace(solver, init)
            if t:
                raw[label] = np.minimum.accumulate(t)   # best-so-far energy (monotone)

        if not raw:
            continue
        # one shared normalizer per seed so the two inits are directly comparable
        eb = energy_bounds(mapper)
        if eb is not None:
            lo, hi = eb
        else:  # instance too large to brute-force: normalize by this seed's observed span
            allvals = np.concatenate(list(raw.values()))
            lo, hi = float(allvals.min()), float(allvals.max())
        denom = (hi - lo) if hi > lo else 1.0
        for label, best in raw.items():
            quality = (hi - best) / denom            # 1 = exact ground state, 0 = worst
            curves.append((label, sd, quality))

    if not curves:
        print("[!] No non-degenerate instances to plot.")
        return

    # ---- align lengths (forward-fill the converged value) and build long-form df ----
    L = max(len(q) for _, _, q in curves)
    rows = []
    for label, sd, q in curves:
        if len(q) < L:
            q = np.concatenate([q, np.full(L - len(q), q[-1])])
        rows.extend({"Initialization": label, "Evaluation": ev, "Seed": sd, "Quality": float(q[ev])}
                    for ev in range(L))
    df = pd.DataFrame(rows)

    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df, x="Evaluation", y="Quality", hue="Initialization",
                 palette={"Random Init": "#4c72b0", "TQA Init (Ours)": "#dd8452"}, errorbar="sd")
    plt.title("QAOA Convergence: TQA vs Random (COBYLA, exact statevector)\n"
              f"Normalized solution quality, mean \u00b1 SD over {df['Seed'].nunique()} seeds "
              f"({get_meta_str(10, coverage=trace_coverage)})")
    plt.xlabel("COBYLA Objective Evaluations")
    plt.ylabel("Normalized Solution Quality (1 = exact ground state)")
    plt.ylim(0, 1.02)
    plt.legend(title="Initialization")
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "convergence_trace2.png"), dpi=300)
    plt.close()

def plot_ideal_vs_noisy(args):
    print("\n--- Running Hardware Noise Degradation Benchmark ---")
    cov = derive_params(args.qubit_counts, 10)["coverage"]
    err = 0.01
    
    with tqdm(total=2, desc="Simulating Hardware", unit="run") as pbar:
        metrics_ideal, _ = run_pipeline_experiment(args, cov, err, 'ideal')
        pbar.update(1)
        metrics_aer, _ = run_pipeline_experiment(args, cov, err, 'aer')
        pbar.update(1)
    
    df = pd.DataFrame([
        {'Solver': 'Ideal (Statevector)', 'Metric': 'SER', 'Value': metrics_ideal['switch_error_rate']},
        {'Solver': 'Ideal (Statevector)', 'Metric': 'Hamming', 'Value': metrics_ideal['hamming_distance']},
        {'Solver': 'Aer Hardware (Brisbane)', 'Metric': 'SER', 'Value': metrics_aer['switch_error_rate']},
        {'Solver': 'Aer Hardware (Brisbane)', 'Metric': 'Hamming', 'Value': metrics_aer['hamming_distance']},
    ])
    
    plt.figure(figsize=(8, 6))
    ax = sns.barplot(data=df, x='Metric', y='Value', hue='Solver', palette='viridis')
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', padding=3)
        
    meta_str = get_meta_str(args.num_of_variant_sites, coverage=cov)
    plt.title(f"Ideal vs Hardware Noise\n({meta_str})")
    plt.ylabel("Error Rate")
    plt.savefig(os.path.join(args.out_dir, "ideal_vs_noisy.png"), dpi=300)
    plt.close()


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    
    print(f"Starting Benchmark Suite with config: {vars(args)}")
    
    #plot_coverage_and_errors(args)
    plot_convergence_trace(args)
    plot_convergence_trace2(args)
    plot_accuracy_and_time_comparison(args)
    #plot_ideal_vs_noisy(args)
    
    print(f"\nBenchmarking complete. All plots saved to ./{args.out_dir}/")