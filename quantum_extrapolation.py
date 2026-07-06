import numpy as np
import os
import matplotlib.pyplot as plt
from tqdm import tqdm

from qiskit import QuantumCircuit, transpile
from qiskit.converters import circuit_to_dag
from qiskit.dagcircuit import DAGOpNode  

from qiskit_ibm_runtime.fake_provider import FakeBrisbane

from src.synthetic_data_generator import run_generator, READ_LENGTH, D_BAR
from src.whatshap_runner import run_whatshap_phase
from src.data_ingestion import DataIngestion
from src.tiling_engine import TilingEngine
from src.conflict_graph import ConflictGraph
from src.mec_qubo import MECQuboMapper

# =====================================================================
# HARDWARE TIMING CONSTANTS & CITATIONS
# =====================================================================
CX_GATE_TIME_NS    = 450.0     # ~450 ns (Median ECR gate time for IBM Eagle processors)
RZ_GATE_TIME_NS    = 35.5      # 35.5 ns (Standard virtual Z / physical SX gate duration)
MEASURE_TIME_NS    = 700.0     # ~700 ns (Median readout duration for resonator collapse)
RESET_TIME_NS      = 1000.0    # 1.0 µs (Active unconditional reset duration)
READOUT_ERROR_OVERHEAD = 1.2   # ~20% overhead for Twirled Readout Error Extinction (TREX)

print("[INFO] Loading Hardware Topology...")
try:
    BACKEND = FakeBrisbane()
    HARDWARE_MAX_QUBITS = BACKEND.num_qubits
    print(f"[INFO] Hardware loaded successfully. Max physical qubits: {HARDWARE_MAX_QUBITS}")
except Exception as e:
    print(f"[WARNING] Could not load FakeBrisbane: {e}")
    BACKEND = None
    HARDWARE_MAX_QUBITS = 127 # Fallback to Eagle topology size


def derive_params(max_qubits: int, coverage: int, read_length: int=READ_LENGTH, snps_per_read: int=8, snps_per_window: int=6, snps_per_overlap: int=2, margin_sigma: float=2.0) -> dict:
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


def estimate_quantum_time_seconds(
    num_qubits: int,
    edges: list,
    p: int = 1,
    shots: int = 512,
    optimizer_iterations: int = 100,
) -> float:
    if num_qubits < 2 or not edges:
        return 0.0

    qc = QuantumCircuit(num_qubits)
    qc.h(range(num_qubits))
    
    for _ in range(p):
        for qi, qj, w in edges:
            qc.cx(qi, qj)
            qc.rz(1.0, qj)
            qc.cx(qi, qj)
        for i in range(num_qubits):
            qc.rx(1.0, i)
            
    qc.measure_all()

    if BACKEND is not None:
        qc_transpiled = transpile(qc, BACKEND, optimization_level=3)
    else:
        qc_transpiled = transpile(qc, optimization_level=3)

    dag = circuit_to_dag(qc_transpiled)
    longest_path = dag.longest_path()
    
    t_circuit_ns = 0.0
    for node in longest_path:
        if isinstance(node, DAGOpNode):
            name = node.op.name
            if name in ['cx', 'ecr', 'cz']:
                t_circuit_ns += CX_GATE_TIME_NS
            elif name in ['measure']:
                t_circuit_ns += MEASURE_TIME_NS
            elif name in ['barrier', 'delay']:
                pass
            else:
                t_circuit_ns += RZ_GATE_TIME_NS
                
    t_circuit_ns += RESET_TIME_NS

    shots_adj = shots * READOUT_ERROR_OVERHEAD
    t_per_call_s = (t_circuit_ns * shots_adj) / 1e9
    t_optimize_s = t_per_call_s * optimizer_iterations

    return t_optimize_s


def run_scaling_experiment(
    variant_counts = [10, 20, 30, 40, 50, 60, 80, 100, 150, 200, 250, 300, 400, 500],
    coverage = 30,
    error_rate = 0.01,
    seed = 42,
    out_dir = "scaling_results",
) -> list:
    results = []
    os.makedirs(out_dir, exist_ok=True)
    
    P = derive_params(HARDWARE_MAX_QUBITS, coverage)
    capped_coverage = P["coverage"]
    
    with tqdm(total=len(variant_counts), desc="Scaling Extrapolation", unit="dataset") as pbar:
        for n_variants in variant_counts:
            gen_out = run_generator(num_variants=n_variants, coverage=capped_coverage,
                                    error_rate=error_rate, seed=seed, out_dir=out_dir)

            wh_vcf = os.path.join(out_dir, f"wh_{n_variants}.vcf")
            wh_ok, wh_time, _ = run_whatshap_phase(
                gen_out["vcf"], gen_out["bam"], gen_out["ref"], wh_vcf
            )

            ingestion = DataIngestion()
            ingestion.load_vcf(gen_out["vcf"])
            ingestion.load_bam(gen_out["bam"])

            engine = TilingEngine(
                window_bp=P["W_bp"],
                overlap_bp=P["overlap_bp"],
                use_quantum=False, 
                max_qubits=HARDWARE_MAX_QUBITS
            )
            
            total_q_time = 0.0
            windows = engine.generate_windows_bp(ingestion.snps)
            
            for ws, we in windows:
                wfrags, _ = engine._get_window_fragments(ingestion.fragments, ws, we)
                if wfrags:
                    cg = ConflictGraph()
                    cg.build(wfrags)
                    
                    if cg.graph.number_of_nodes() > HARDWARE_MAX_QUBITS:
                        cg.reduce_graph(HARDWARE_MAX_QUBITS)
                    
                    mapper = MECQuboMapper(cg)
                    edges = mapper.get_cost_operator_edges()
                    num_q = mapper.num_qubits
                    
                    window_time = estimate_quantum_time_seconds(
                        num_qubits=num_q,
                        edges=edges,
                        p=1,
                        shots=512,
                        optimizer_iterations=100
                    )
                    total_q_time += window_time
            
            results.append({
                "n_variants": n_variants,
                "whatshap_time_s": wh_time if wh_ok else None,
                "quantum_extrapolated_time_s": total_q_time,
            })
            
            tqdm.write(f"[INFO] SNPs={n_variants:3d} | WH={wh_time:6.2f}s | QAOA_{HARDWARE_MAX_QUBITS}Q={total_q_time:7.1f}s")
            pbar.set_postfix({"SNPs": n_variants, "QPU(s)": f"{total_q_time:.1f}"})
            pbar.update(1)

    return results


def get_scaling_meta_str(n_vals: list, coverage: int) -> str:
    P = derive_params(HARDWARE_MAX_QUBITS, coverage)
    capped_coverage = P["coverage"]
    
    min_snps, max_snps = min(n_vals), max(n_vals)
    min_ref = max(5 * READ_LENGTH, int(min_snps * D_BAR) + 2 * READ_LENGTH)
    max_ref = max(5 * READ_LENGTH, int(max_snps * D_BAR) + 2 * READ_LENGTH)
    
    min_reads = int((min_ref * capped_coverage) / READ_LENGTH)
    max_reads = int((max_ref * capped_coverage) / READ_LENGTH)
    
    return f"Coverage: {capped_coverage}x | Synthetic Ref: ~{min_ref/1000:.1f} kb to ~{max_ref/1000:.1f} kb | Total Reads: ~{min_reads} to ~{max_reads}"


def plot_scaling_curves(results: list, coverage: int = 30, out_path: str = "scaling_results/runtime_vs_variants.png"):
    valid = [r for r in results if r["whatshap_time_s"] is not None]
    n_vals   = [r["n_variants"]              for r in valid]
    wh_times = [r["whatshap_time_s"]         for r in valid]
    q_times  = [r["quantum_extrapolated_time_s"] for r in valid]

    fig, ax = plt.subplots(figsize=(12, 7))

    meta_str = get_scaling_meta_str(n_vals, coverage)
    fig.suptitle(f"Scalability: {HARDWARE_MAX_QUBITS}-Qubit QAOA vs WhatsHap\n({meta_str})", fontsize=15, fontweight="bold")

    ax.plot(n_vals, wh_times, "o-", color="#2196F3", linewidth=2.5, markersize=8,
            label="WhatsHap (actual local wall-clock)")
    ax.plot(n_vals, q_times,  "s--", color="#4CAF50", linewidth=2.5, markersize=8,
            label=f"QAOA {HARDWARE_MAX_QUBITS}-Qubit Tiling Engine (extrapolated)")

    ax.set_xlabel("Number of Variant Sites (SNPs + Indels)", fontsize=13)
    ax.set_ylabel("Pure Execution Time (seconds)", fontsize=13)
    ax.legend(fontsize=11, loc="upper left")
    ax.grid(True, alpha=0.3, which="both")

    ax.text(0.02, 0.02,
            f"Quantum Hardware Constants:\n"
            f"1. Processor Limit: {HARDWARE_MAX_QUBITS} physical qubits.\n"
            f"2. Method: DAG Critical Path transpiled over native IBM coupling map (p=1, 512 shots, 100 SPSA iter).\n"
            f"Note: Quantum time reflects strictly pure QPU active time.",
            transform=ax.transAxes, fontsize=9, color="gray",
            verticalalignment="bottom", bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\n[INFO] Scaling plot saved to {out_path}")


if __name__ == "__main__":
    results = run_scaling_experiment(coverage=30)
    plot_scaling_curves(results, coverage=30)