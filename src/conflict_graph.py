"""Conflict Graph Construction Module.

Implements HapCUT2-style conflict graph construction where nodes represent
reads/fragments and edges connect reads with conflicting alleles at the
same SNP position, weighted by Phred quality scores.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from .data_ingestion import Fragment, ALLELE_MISSING, ALLELE_SPAN_DEL

logger = logging.getLogger(__name__)


def phred_to_error_prob(q: float) -> float:
    """Convert Phred quality score to error probability.

    P(error) = 10^(-Q/10)
    """
    return 10.0 ** (-q / 10.0)


def phred_to_log_likelihood(q: float) -> float:
    """Convert Phred quality to log-likelihood weight.

    Weight = log10(1 - P_error) - log10(P_error) ≈ Q/10 for high Q.
    This represents the confidence that the allele call is correct.
    """
    p_err = phred_to_error_prob(q)
    p_err = max(p_err, 1e-10)  # Avoid log(0)
    p_correct = 1.0 - p_err
    return np.log10(p_correct) - np.log10(p_err)


class ConflictGraph:
    """HapCUT2-style Conflict Graph for MEC problem formulation.

    Nodes represent read fragments. Edges connect reads that overlap at
    one or more SNP positions, weighted by the sum of Phred-based
    log-likelihood weights at conflicting vs agreeing positions.

    The MEC problem reduces to a weighted Max-Cut on this graph.
    """

    def __init__(self) -> None:
        self.graph: nx.Graph = nx.Graph()
        self._fragment_map: Dict[int, Fragment] = {}
        self.merged_map: Dict[int, tuple[int, int]] = {} # BUG FIX:Maps the merged node to the tuple where 0th index is node into which merged and 1th index is 0 if agreeing reads else 1

    def build(self, fragments: List[Fragment],
              allele_matrix: Optional[np.ndarray] = None,
              quality_matrix: Optional[np.ndarray] = None) -> nx.Graph:
        """Build the conflict graph from fragments.

        For every pair of fragments sharing at least one SNP, compute:
          - agree_weight: sum of phred weights at positions where alleles agree
          - conflict_weight: sum of phred weights where alleles disagree

        Edge weight = conflict_weight - agree_weight
        (Positive edge weight means reads are more likely from different haplotypes)

        For Max-Cut formulation, we want to partition nodes so that edges
        with positive weight are cut.

        Args:
            fragments: List of Fragment objects.
            allele_matrix: Optional pre-built allele matrix.
            quality_matrix: Optional pre-built quality matrix.

        Returns:
            NetworkX graph with weighted edges.
        """
        self.graph = nx.Graph()
        self._fragment_map = {}

        # Add nodes
        for i, frag in enumerate(fragments):
            self.graph.add_node(i, name=frag.name)
            self._fragment_map[i] = frag

        # Build SNP -> fragment index
        snp_to_frags: Dict[int, List[int]] = {}
        for i, frag in enumerate(fragments):
            for snp_idx in frag.alleles:
                snp_to_frags.setdefault(snp_idx, []).append(i)

        # For each SNP, compare all pairs of fragments
        edge_weights: Dict[Tuple[int, int], float] = {}

        for snp_idx, frag_indices in snp_to_frags.items():
            for ii in range(len(frag_indices)):
                for jj in range(ii + 1, len(frag_indices)):
                    fi = frag_indices[ii]
                    fj = frag_indices[jj]

                    key = (min(fi, fj), max(fi, fj))

                    allele_i = fragments[fi].alleles[snp_idx]
                    allele_j = fragments[fj].alleles[snp_idx]

                    qi = fragments[fi].qualities.get(snp_idx, 30.0)
                    qj = fragments[fj].qualities.get(snp_idx, 30.0)

                    # Combined weight based on both quality scores
                    # Note: Additive log-likelihood assumes independent error probabilities, 
                    # which is a standard and robust approximation for MEC Hamiltonians.
                    w = phred_to_log_likelihood(qi) + phred_to_log_likelihood(qj)

                    if allele_i == ALLELE_SPAN_DEL or allele_j == ALLELE_SPAN_DEL:
                        # The fragment physically bridges the variant, but provides no sequence evidence.
                        # It is mathematically neutral. Do not adjust the edge weight.
                        continue
                    elif allele_i < 0 or allele_j < 0:
                        # Safety catch-all for any other negative sentinels.
                        continue
                    elif allele_i != allele_j:
                        # Conflicting alleles: evidence for different haplotypes (Positive weight for Max-Cut)
                        edge_weights[key] = edge_weights.get(key, 0.0) + w
                    else:
                        # Agreeing alleles: evidence for same haplotype (Negative weight for Max-Cut)
                        edge_weights[key] = edge_weights.get(key, 0.0) - w

        # Add edges (only if weight is nonzero)
        for (fi, fj), weight in edge_weights.items():
            if abs(weight) > 1e-10:
                self.graph.add_edge(fi, fj, weight=weight)

        logger.info(
            "Built conflict graph: %d nodes, %d edges",
            self.graph.number_of_nodes(),
            self.graph.number_of_edges(),
        )
        return self.graph

    def get_subgraph(self, node_indices: List[int]) -> nx.Graph:
        """Extract a subgraph for a subset of fragment indices."""
        return self.graph.subgraph(node_indices).copy()



    def reduce_graph(self, max_nodes: int) -> None:
        """Reduce graph size via classical graph contraction.
        
        Merges high-confidence (high absolute weight) edges to reduce graph size 
        safely while preserving the essential conflict structure.
        """
        g = self.graph

        while g.number_of_nodes() > max_nodes and g.number_of_edges() > 0:
            # BUG FIX: Contract the edge with the LARGEST absolute weight (Highest Certainty)
            max_edge = max(
                g.edges(data=True),
                key=lambda e: abs(e[2].get("weight", 0.0)),
            )
            u, v, data = max_edge
            w = data.get("weight", 0.0)

            # Contract v into u
            self.merged_map[v] = (u, 0) if w < 0 else (u, 1)
            self._contract_edge(g, u, v, w)

        logger.info(
            "Reduced graph to %d nodes, %d edges",
            g.number_of_nodes(),
            g.number_of_edges(),
        )

    def greedy_maxcut(self, graph: Optional[nx.Graph] = None) -> Dict[int, int]:
        """Classical greedy Max-Cut heuristic for warm-starting QAOA.

        Iteratively assigns each node to the partition that maximizes
        the cut weight.

        Args:
            graph: Graph to solve (defaults to self.graph).

        Returns:
            Dictionary mapping node -> partition (0 or 1).
        """
        g = graph if graph is not None else self.graph
        partition: Dict[int, int] = {}
        nodes = list(g.nodes())

        if not nodes:
            return partition

        # Start with first node in partition 0
        partition[nodes[0]] = 0

        for node in nodes[1:]:
            # Calculate benefit of placing in partition 0 vs 1
            benefit_0 = 0.0  # Cut value if placed in partition 0
            benefit_1 = 0.0  # Cut value if placed in partition 1

            for neighbor in g.neighbors(node):
                if neighbor not in partition:
                    continue
                w = g[node][neighbor].get("weight", 1.0)
                if partition[neighbor] == 0:
                    benefit_1 += w  # Cut if node is in 1
                else:
                    benefit_0 += w  # Cut if node is in 0

            partition[node] = 1 if benefit_1 >= benefit_0 else 0

        return partition



    def reduce_graph_adaptive(
        self,
        percentile: float = 75.0, # BUG FIX: Default to high percentile
        max_nodes: Optional[int] = None,
    ) -> None:
        """Reduce graph adaptively.
        
        Contracts edges whose absolute weight falls ABOVE a high confidence 
        percentile (e.g., top 25% highest certainty edges).
        """
        g = self.graph

        if g.number_of_edges() == 0:
            return g

        weights = [abs(d.get("weight", 0.0)) for _, _, d in g.edges(data=True)]
        threshold = float(np.percentile(weights, percentile))

        # Phase 1: Merge high-confidence edges ABOVE the threshold
        merged = True
        while merged and g.number_of_edges() > 0:
            merged = False
            candidates = [
                (u, v, d) for u, v, d in g.edges(data=True)
                if abs(d.get("weight", 0.0)) >= threshold # BUG FIX: greater than or equal to
            ]
            if not candidates:
                break

            # Merge the MOST informative candidate
            max_edge = max(candidates, key=lambda e: abs(e[2].get("weight", 0.0)))
            u, v, data = max_edge
            w = data.get("weight", 0.0)

            self.merged_map[v] = (u, 0) if w < 0 else (u, 1)
            self._contract_edge(g, u, v, w)
            merged = True

        # Phase 2: If max_nodes specified, continue reduction on remaining highest edges
        if max_nodes is not None:
            while g.number_of_nodes() > max_nodes and g.number_of_edges() > 0:
                max_edge = max(
                    g.edges(data=True),
                    key=lambda e: abs(e[2].get("weight", 0.0)),
                )
                u, v, data = max_edge
                w = data.get("weight", 0.0)
                self.merged_map[v] = (u, 0) if w < 0 else (u, 1)
                self._contract_edge(g, u, v, w)

        logger.info(
            "Adaptive Reduction (percentile=%.0f): reduced to %d nodes, %d edges",
            percentile, g.number_of_nodes(), g.number_of_edges(),
        )

    @staticmethod
    def _contract_edge(g: nx.Graph, u: int, v: int, w: float) -> None:
        """Contract edge (u,v) by merging v into u.

        Args:
            g: Graph to modify in-place.
            u: Node to keep.
            v: Node to merge into u.
            w: Edge weight between u and v.
        """
        for neighbor in list(g.neighbors(v)):
            if neighbor == u:
                continue
            existing_w = g[u][neighbor]["weight"] if g.has_edge(u, neighbor) else 0.0
            merge_w = g[v][neighbor]["weight"]

            if w < 0:
                new_w = existing_w + merge_w
            else:
                new_w = existing_w - merge_w

            if abs(new_w) > 1e-10:
                g.add_edge(u, neighbor, weight=new_w)
            elif g.has_edge(u, neighbor):
                g.remove_edge(u, neighbor)

        g.remove_node(v)
