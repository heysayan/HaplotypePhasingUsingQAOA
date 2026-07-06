"""Tiling Engine Module.

Implements a Sliding Window framework for processing large genomic regions
that exceed qubit capacity. Now supports dynamic BP-Uniform windowing and node bookkeeping.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from .conflict_graph import ConflictGraph
from .data_ingestion import DataIngestion, Fragment, SNPPosition
from .mec_qubo import MECQuboMapper
from .qaoa_solver import ClassicalSolver, QAOASolver

logger = logging.getLogger(__name__)

@dataclass
class WindowResult:
    window_id: int
    snp_start: int
    snp_end: int
    haplotype: Dict[int, int]
    partition: Dict[int, int]
    cut_value: float
    num_qubits: int
    pre_contraction_nodes: int = 0       # NEW: Tracks nodes before reduction

class TilingEngine:
    def __init__(
        self,
        window_size: int = 20,
        overlap: int = 5,
        qaoa_p: int = 2,
        optimizer: str = "COBYLA",
        maxiter: int = 200,
        shots: int = 512,
        use_quantum: bool = True,
        max_qubits: int = 15,
        noise_backend: Optional[str] = None,
        ibm_token: Optional[str] = None,
        window_bp: Optional[int] = None,        
        overlap_bp: Optional[int] = None,
        min_overlap_snps: int = 2,
    ) -> None:
        self.window_size = window_size
        self.overlap = overlap
        self.qaoa_p = qaoa_p
        self.optimizer = optimizer
        self.maxiter = maxiter
        self.shots = shots
        self.use_quantum = use_quantum
        self.max_qubits = max_qubits
        self.max_qubits_used = 0
        self.max_nodes_seen = 0          # NEW: max component size BEFORE reduce_graph (per run)
        self.noise_backend = noise_backend
        self.ibm_token = ibm_token
        self.window_bp = window_bp
        self.overlap_bp = overlap_bp if overlap_bp is not None else (window_bp // 4 if window_bp else None)
        self.min_overlap_snps = min_overlap_snps   # new arg, default 2


    def generate_windows(self, num_snps: int) -> List[Tuple[int, int]]:
        # intended for uniform SNP distribution based windows
        if self.overlap >= self.window_size:
            raise ValueError("Overlap must be strictly less than window_size.")
        windows = []
        step = self.window_size - self.overlap
        start = 0
        while start < num_snps:
            end = min(start + self.window_size, num_snps)
            windows.append((start, end))
            if end >= num_snps:
                break
            start += step
        return windows

    # def generate_windows_bp(self, snps: List[SNPPosition]) -> List[Tuple[int, int]]:
    #     # intended for uniform BP based windows
    #     if not snps:
    #         return []
    #     positions = [s.pos for s in snps]
    #     last = positions[-1]
    #     step = max(1, self.window_bp - self.overlap_bp)
    #     windows, start_bp = [], positions[0]
    #     while start_bp <= last:
    #         end_bp = start_bp + self.window_bp
    #         snp_start = next((i for i, p in enumerate(positions) if p >= start_bp), None)
    #         if snp_start is None:
    #             break
    #         snp_end = next((i for i, p in enumerate(positions) if p >= end_bp), len(positions))
    #         if snp_end > snp_start:
    #             windows.append((snp_start, snp_end))
    #         if end_bp > last:
    #             break
    #         start_bp += step
    #     return windows


    def generate_windows_bp(self, snps: List[SNPPosition]) -> List[Tuple[int, int]]:
        if not snps:
            return []
        positions = [s.pos for s in snps]
        n = len(positions)
        last = positions[-1]
        step = max(1, self.window_bp - self.overlap_bp)
        windows: List[Tuple[int, int]] = []
        start_bp = positions[0]
        while start_bp <= last:
            end_bp = start_bp + self.window_bp
            snp_start = next((i for i, p in enumerate(positions) if p >= start_bp), None)
            if snp_start is None:
                break
            snp_end = next((i for i, p in enumerate(positions) if p >= end_bp), n)
            if windows:
                prev_start, prev_end = windows[-1]
                # GUARANTEE >= min_overlap_snps shared SNPs with the previous window
                if snp_start > prev_end - self.min_overlap_snps:
                    snp_start = max(prev_start + 1, prev_end - self.min_overlap_snps)
                snp_start = min(snp_start, n - 1)
                snp_end = max(snp_end, snp_start + 1)
                if snp_end <= prev_end:            # window must extend rightward
                    if end_bp > last:
                        break
                    start_bp += step
                    continue
            if snp_end > snp_start:
                windows.append((snp_start, snp_end))
            if end_bp > last:
                break
            start_bp += step
        return windows

    def _get_window_fragments(self, fragments: List[Fragment], snp_start: int, snp_end: int) -> Tuple[List[Fragment], Dict[int, int]]:
        window_frags = []
        index_map: Dict[int, int] = {}
        for orig_idx, frag in enumerate(fragments):
            window_alleles = {}
            window_qualities = {}
            for snp_idx, allele in frag.alleles.items():
                if snp_start <= snp_idx < snp_end:
                    window_alleles[snp_idx] = allele
                    window_qualities[snp_idx] = frag.qualities.get(snp_idx, 30.0)

            if window_alleles:
                wf = Fragment(name=frag.name, alleles=window_alleles, qualities=window_qualities)
                index_map[orig_idx] = len(window_frags)
                window_frags.append(wf)
        return window_frags, index_map

    def _solve_subgraph(self, mapper, sub_cg) -> Tuple[str, float, Dict[int, int]]:
        if self.use_quantum and mapper.num_qubits >= 2:
            try:
                if self.noise_backend:
                    if self.ibm_token:
                        from .qaoa_solver import RuntimeQAOASolver
                        solver = RuntimeQAOASolver(
                            qubo_mapper=mapper, backend_name=self.noise_backend,
                            api_token=self.ibm_token, p=self.qaoa_p, shots=self.shots,
                            warm_start=None, maxiter=self.maxiter, optimizer=self.optimizer,
                        )
                    else:
                        from .qaoa_solver import AerHardwareQAOASolver
                        solver = AerHardwareQAOASolver(
                            qubo_mapper=mapper, backend_name=self.noise_backend, ibm_token=self.ibm_token,
                            p=self.qaoa_p, shots=self.shots, warm_start=None,
                            maxiter=self.maxiter, optimizer=self.optimizer,
                        )
                else:
                    solver = QAOASolver(
                        qubo_mapper=mapper, p=self.qaoa_p, optimizer=self.optimizer,
                        maxiter=self.maxiter, shots=self.shots, warm_start=None,
                    )
                return solver.solve()
            except Exception as e:
                logger.warning("QAOA failed on component, classical fallback: %s", e)
                return ClassicalSolver.solve_maxcut_greedy(mapper)
        return ClassicalSolver.solve_maxcut_greedy(mapper)

    def phase_window(self, window_id: int, fragments: List[Fragment], snp_start: int, snp_end: int) -> WindowResult:
        if not fragments:
            return WindowResult(
                window_id=window_id, snp_start=snp_start, snp_end=snp_end,
                haplotype={}, partition={}, cut_value=0.0, num_qubits=0,
                pre_contraction_nodes=0
            )

        cg_full = ConflictGraph()
        cg_full.build(fragments)

        global_partition: Dict[int, int] = {}
        total_cut = 0.0
        total_qubits = 0
        window_pre_nodes = 0

        for comp_nodes in nx.connected_components(cg_full.graph):
            sub_cg = ConflictGraph()
            sub_cg.graph = cg_full.graph.subgraph(comp_nodes).copy()

            pre_nodes = sub_cg.graph.number_of_nodes()        # BEFORE contraction
            window_pre_nodes = max(window_pre_nodes, pre_nodes)
            self.max_nodes_seen = max(self.max_nodes_seen, pre_nodes)

            if pre_nodes > self.max_qubits:
                sub_cg.reduce_graph(self.max_qubits)          # the gap-destroying step

            self.max_qubits_used = max(self.max_qubits_used, sub_cg.graph.number_of_nodes())
            mapper = MECQuboMapper(sub_cg)

            _, cut_value, partition = self._solve_subgraph(mapper, sub_cg)
            global_partition.update(partition)
            total_cut += cut_value
            total_qubits += mapper.num_qubits

        haplotype = self._derive_haplotype(fragments, global_partition, snp_start, snp_end)

        return WindowResult(
            window_id=window_id, snp_start=snp_start, snp_end=snp_end,
            haplotype=haplotype, partition=global_partition,
            cut_value=total_cut, num_qubits=total_qubits,
            pre_contraction_nodes=window_pre_nodes,
        )

    def _derive_haplotype(self, fragments: List[Fragment], partition: Dict[int, int], snp_start: int, snp_end: int) -> Dict[int, int]:
        votes: Dict[int, Dict[int, float]] = {}
        for frag_idx, frag in enumerate(fragments):
            hap = partition.get(frag_idx, 0)
            for snp_idx, allele in frag.alleles.items():
                if allele < 0:
                    continue
                if snp_start <= snp_idx < snp_end:
                    if snp_idx not in votes:
                        votes[snp_idx] = {}
                    q = frag.qualities.get(snp_idx, 30.0)
                    effective_allele = allele if hap == 0 else (1 - allele)
                    votes[snp_idx][effective_allele] = votes[snp_idx].get(effective_allele, 0.0) + q

        haplotype: Dict[int, int] = {}
        for snp_idx in range(snp_start, snp_end):
            if snp_idx in votes and votes[snp_idx]:
                haplotype[snp_idx] = max(votes[snp_idx], key=votes[snp_idx].get)
            else:
                haplotype[snp_idx] = 0
        return haplotype

    def stitch_windows_consensus(self, results: List[WindowResult]) -> Dict[int, int]:
        if not results: return {}
        flip_flags: List[bool] = [False] * len(results)
        
        for i in range(1, len(results)):
            prev = results[i - 1]
            curr = results[i]
            overlap_start = curr.snp_start
            overlap_end = min(prev.snp_end, curr.snp_end)

            if overlap_start >= overlap_end: continue

            agree, disagree = 0, 0
            for snp_idx in range(overlap_start, overlap_end):
                prev_allele = prev.haplotype.get(snp_idx)
                curr_allele = curr.haplotype.get(snp_idx)
                if prev_allele is None or curr_allele is None: continue

                if flip_flags[i - 1]:
                    prev_allele = 1 - prev_allele

                if prev_allele == curr_allele: agree += 1
                else: disagree += 1

            flip_flags[i] = disagree > agree

        snp_votes: Dict[int, Dict[int, float]] = {}
        for idx, wr in enumerate(results):
            density = abs(wr.cut_value) / max(wr.num_qubits, 1)
            confidence = max(density, 0.1)

            for snp_idx, allele in wr.haplotype.items():
                if flip_flags[idx]:
                    if allele in (0, 1):
                        allele = 1 - allele

                if snp_idx not in snp_votes:
                    snp_votes[snp_idx] = {}
                snp_votes[snp_idx][allele] = snp_votes[snp_idx].get(allele, 0.0) + confidence

        global_haplotype: Dict[int, int] = {}
        for snp_idx in sorted(snp_votes.keys()):
            votes = snp_votes[snp_idx]
            global_haplotype[snp_idx] = max(votes, key=votes.get) if votes else 0

        return global_haplotype


    def stitch_windows_viterbi(self, results: List[WindowResult]) -> Dict[int, int]:
        if not results:
            return {}
        n = len(results)
        conf = [max(abs(w.cut_value) / max(w.num_qubits, 1), 0.1) for w in results]
        INERTIA = 1e-6  # break exact ties toward orientation continuity (no relative flip)

        V = [{0: 0.0, 1: 0.0} for _ in range(n)]
        ptr = [{0: 0, 1: 0} for _ in range(n)]

        for i in range(1, n):
            prev, curr = results[i - 1], results[i]
            overlap_start = curr.snp_start
            overlap_end = min(prev.snp_end, curr.snp_end)
            agree = disagree = 0
            if overlap_start < overlap_end:
                for snp_idx in range(overlap_start, overlap_end):
                    pa = prev.haplotype.get(snp_idx)
                    ca = curr.haplotype.get(snp_idx)
                    if pa is None or ca is None:
                        continue
                    if pa == ca:
                        agree += 1
                    else:
                        disagree += 1

            w = min(conf[i - 1], conf[i])        # weight this junction by its confidence
            ag_w, dis_w = agree * w, disagree * w

            # To state 0 (curr unflipped): 00 = no relative flip (+inertia), 10 = relative flip
            t00 = V[i - 1][0] + ag_w + INERTIA
            t10 = V[i - 1][1] + dis_w
            V[i][0], ptr[i][0] = (t00, 0) if t00 >= t10 else (t10, 1)

            # To state 1 (curr flipped): 11 = no relative flip (+inertia), 01 = relative flip
            t11 = V[i - 1][1] + ag_w + INERTIA
            t01 = V[i - 1][0] + dis_w
            V[i][1], ptr[i][1] = (t11, 1) if t11 >= t01 else (t01, 0)

        flip_flags = [False] * n
        best_last_state = 0 if V[n - 1][0] >= V[n - 1][1] else 1
        flip_flags[n - 1] = bool(best_last_state)
        curr_state = best_last_state
        for i in range(n - 1, 0, -1):
            curr_state = ptr[i][curr_state]
            flip_flags[i - 1] = bool(curr_state)

        # aggregation unchanged (confidence-weighted vote)
        snp_votes: Dict[int, Dict[int, float]] = {}
        for idx, wr in enumerate(results):
            confidence = conf[idx]
            for snp_idx, allele in wr.haplotype.items():
                if flip_flags[idx] and allele in (0, 1):
                    allele = 1 - allele
                snp_votes.setdefault(snp_idx, {})
                snp_votes[snp_idx][allele] = snp_votes[snp_idx].get(allele, 0.0) + confidence

        return {s: max(v, key=v.get) for s, v in sorted(snp_votes.items()) if v}


    def run(self, snps: List[SNPPosition], fragments: List[Fragment]) -> Dict[int, int]:
        num_snps = len(snps)
        
        if self.window_bp:
            windows = self.generate_windows_bp(snps)
            logger.info("Generated %d BP-Uniform Windows", len(windows))
        else:
            windows = self.generate_windows(num_snps)
            logger.info("Generated %d SNP-Uniform Windows", len(windows))

        results: List[WindowResult] = []
        for wid, (start, end) in enumerate(windows):
            window_frags, _ = self._get_window_fragments(fragments, start, end)
            result = self.phase_window(wid, window_frags, start, end)
            results.append(result)

        #global_haplotype = self.stitch_windows_consensus(results)
        global_haplotype = self.stitch_windows_viterbi(results)
        return global_haplotype