"""Metrics Module.

Computes phasing quality metrics: Switch Error Rate (SER),
Hamming Distance, and Qubit Efficiency.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def switch_error_rate(
    predicted: Dict[int, int],
    truth: Dict[int, int],
) -> Tuple[float, int, int]:
    """Compute the Switch Error Rate (SER).

    A switch error occurs when the phase relationship between consecutive
    heterozygous SNPs changes relative to the ground truth.

    SER = (number of switch errors) / (number of possible switches)

    Args:
        predicted: Predicted haplotype (SNP index -> allele 0/1).
        truth: Ground truth haplotype (SNP index -> allele 0/1).

    Returns:
        Tuple of (SER, num_switch_errors, num_possible_switches).
    """
    # Get common SNP positions, sorted
    common = sorted(set(predicted.keys()) & set(truth.keys()))

    if len(common) < 2:
        return 0.0, 0, 0

    switch_errors = 0
    n_switches = len(common) - 1

    for i in range(n_switches):
        snp_a = common[i]
        snp_b = common[i + 1]

        # Phase relationship in prediction
        pred_phase = predicted[snp_a] ^ predicted[snp_b]  # XOR
        # Phase relationship in truth
        truth_phase = truth[snp_a] ^ truth[snp_b]

        if pred_phase != truth_phase:
            switch_errors += 1

    ser = switch_errors / n_switches if n_switches > 0 else 0.0
    return ser, switch_errors, n_switches


def hamming_distance(
    predicted: Dict[int, int],
    truth: Dict[int, int],
) -> Tuple[float, int, int]:
    """Compute the normalized Hamming distance between haplotypes.

    Since haplotypes can be globally flipped, we compute distance for
    both orientations and return the minimum.

    Args:
        predicted: Predicted haplotype.
        truth: Ground truth haplotype.

    Returns:
        Tuple of (normalized_distance, min_mismatches, total_compared).
    """
    # common = sorted(set(predicted.keys()) & set(truth.keys()))

    # if not common:
    #     return 0.0, 0, 0

    # # Count mismatches in both orientations
    # mismatches_same = sum(1 for s in common if predicted[s] != truth[s])
    # mismatches_flip = sum(1 for s in common if predicted[s] == truth[s])

    # min_mismatches = min(mismatches_same, mismatches_flip)
    # total = len(common)
    # distance = min_mismatches / total if total > 0 else 0.0

    # return distance, min_mismatches, total
    common = sorted(set(predicted.keys()) & set(truth.keys()))
    if not common:
        return 0.0, 0, 0

    mismatches_direct = 0
    mismatches_inverted = 0
    total = len(common)

    for pos in common:
        p_val = predicted[pos]
        t_val = truth[pos]

        if p_val != t_val:
            mismatches_direct += 1
        if p_val != (1 - t_val):
            mismatches_inverted += 1

    # Select the true minimum error orientation
    if mismatches_direct <= mismatches_inverted:
        return mismatches_direct / total, mismatches_direct, total
    else:
        return mismatches_inverted / total, mismatches_inverted, total


def qubit_efficiency(
    num_snps: int,
    num_qubits_used: int,
    num_fragments: int,
) -> Dict[str, float]:
    """Compute qubit efficiency metrics.

    Args:
        num_snps: Number of SNPs phased.
        num_qubits_used: Total qubits used across all windows.
        num_fragments: Number of read fragments.

    Returns:
        Dictionary with efficiency metrics.
    """
    return {
        "snps_per_qubit": num_snps / max(num_qubits_used, 1),
        "compression_ratio": num_fragments / max(num_qubits_used, 1),
        "total_qubits": num_qubits_used,
        "total_snps": num_snps,
        "total_fragments": num_fragments,
    }


def compute_all_metrics(
    predicted: Dict[int, int],
    truth: Dict[int, int],
    num_qubits: int = 0,
    num_fragments: int = 0,
) -> Dict[str, float]:
    """Compute all phasing quality metrics.

    Args:
        predicted: Predicted haplotype.
        truth: Ground truth haplotype.
        num_qubits: Total qubits used.
        num_fragments: Number of fragments.

    Returns:
        Dictionary with all metrics.
    """
    ser, sw_errors, sw_possible = switch_error_rate(predicted, truth)
    ham_dist, ham_mismatches, ham_total = hamming_distance(predicted, truth)
    qe = qubit_efficiency(len(predicted), num_qubits, num_fragments)

    return {
        "switch_error_rate": ser,
        "switch_errors": sw_errors,
        "switch_possible": sw_possible,
        "hamming_distance": ham_dist,
        "hamming_mismatches": ham_mismatches,
        "hamming_total": ham_total,
        **qe,
    }
