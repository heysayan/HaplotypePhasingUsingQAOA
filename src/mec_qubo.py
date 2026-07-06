# OLD CODE

"""MEC to QUBO Mapping Module.

Formulates the Minimum Error Correction (MEC) problem as a Max-Res-Cut
Hamiltonian (QUBO) suitable for QAOA optimization.
"""
from __future__ import annotations
from src.conflict_graph import ConflictGraph

import logging
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

logger = logging.getLogger(__name__)


class MECQuboMapper:
    """Maps the MEC problem to a QUBO formulation via Max-Cut.

    The conflict graph has edge weights w_ij where:
      - Positive weight: reads i,j likely from different haplotypes
      - Negative weight: reads i,j likely from same haplotype

    The Max-Cut objective (to maximize):
      C = sum_{(i,j) in E} w_ij * (1 - z_i * z_j) / 2

    where z_i in {+1, -1} encodes haplotype assignment.

    In QUBO form with x_i in {0, 1} (z_i = 1 - 2*x_i):
      C = sum_{(i,j)} w_ij * (x_i + x_j - 2*x_i*x_j) + const

    The Ising Hamiltonian (to minimize the negative):
      H = -sum_{(i,j)} w_ij * (1 - Z_i * Z_j) / 2
        = sum_{(i,j)} w_ij * Z_i * Z_j / 2  + const
    """

    def __init__(self, conflict_graph: ConflictGraph) -> None:
        self._conflict_graph = conflict_graph
        self.graph = conflict_graph.graph
        self._node_list: List[int] = sorted(conflict_graph.graph.nodes())
        self._node_to_qubit: Dict[int, int] = {
            node: i for i, node in enumerate(self._node_list)
        }
        self.num_qubits = len(self._node_list)

    @property
    def node_list(self) -> List[int]:
        return self._node_list

    @property
    def node_to_qubit(self) -> Dict[int, int]:
        return self._node_to_qubit

    def get_ising_hamiltonian(self) -> Tuple[Dict[Tuple[int, int], float], Dict[int, float], float]:
        """Compute the Ising Hamiltonian coefficients.

        H = offset + sum_i h_i * Z_i + sum_{i<j} J_ij * Z_i * Z_j

        For Max-Cut, we want to MAXIMIZE:
          C = sum w_ij (1 - Z_i Z_j) / 2

        So we MINIMIZE:
          H = -C = sum w_ij (Z_i Z_j - 1) / 2
            = sum_{ij} (w_ij/2) Z_i Z_j - sum_{ij} w_ij/2

        Returns:
            (J, h, offset) where:
              J: dict of coupling terms {(qubit_i, qubit_j): coefficient}
              h: dict of local field terms {qubit_i: coefficient}
              offset: constant energy offset
        """
        J: Dict[Tuple[int, int], float] = {}
        h: Dict[int, float] = {i: 0.0 for i in range(self.num_qubits)}
        offset = 0.0

        for u, v, data in self.graph.edges(data=True):
            w = data.get("weight", 1.0)
            qi = self._node_to_qubit[u]
            qj = self._node_to_qubit[v]
            key = (min(qi, qj), max(qi, qj))

            # J_ij = w/2 (we minimize, so ground state = max cut)
            J[key] = J.get(key, 0.0) + w / 2.0
            offset -= w / 2.0

        return J, h, offset

    def get_qubo_matrix(self) -> np.ndarray:
        """Compute the QUBO matrix Q.

        For Max-Cut in QUBO form (maximize):
          C = sum_{(i,j)} w_ij (x_i + x_j - 2 x_i x_j)

        To convert to minimization (QUBO standard):
          min x^T Q x  where Q_ij encodes the problem.

        Returns:
            QUBO matrix of shape (num_qubits, num_qubits).
        """
        n = self.num_qubits
        Q = np.zeros((n, n))

        for u, v, data in self.graph.edges(data=True):
            w = data.get("weight", 1.0)
            qi = self._node_to_qubit[u]
            qj = self._node_to_qubit[v]

            # Enforce strictly upper-triangular structure
            min_q, max_q = min(qi, qj), max(qi, qj)

            # Negate for minimization (we want to maximize the cut)
            Q[min_q, min_q] -= w
            Q[max_q, max_q] -= w
            Q[min_q, max_q] += 2 * w

        return Q

    def get_cost_operator_edges(self) -> List[Tuple[int, int, float]]:
        """Get edge list in qubit-space for building QAOA cost circuits.

        Returns:
            List of (qubit_i, qubit_j, weight) tuples.
        """
        edges = []
        for u, v, data in self.graph.edges(data=True):
            w = data.get("weight", 1.0)
            qi = self._node_to_qubit[u]
            qj = self._node_to_qubit[v]
            edges.append((qi, qj, w))
        return edges

    def evaluate_cut(self, bitstring: str) -> float:
        """Evaluate the Max-Cut value for a given bitstring.

        Args:
            bitstring: Binary string of length num_qubits.

        Returns:
            Weighted cut value. For the MEC problem, a higher value
            indicates a better partition. Positive-weight edges in the
            cut contribute positively (conflicting reads correctly
            separated), while negative-weight edges contribute
            negatively (agreeing reads incorrectly separated).
        """
        cut_value = 0.0
        for u, v, data in self.graph.edges(data=True):
            w = data.get("weight", 1.0)
            qi = self._node_to_qubit[u]
            qj = self._node_to_qubit[v]
            if bitstring[qi] != bitstring[qj]:
                cut_value += w
        return cut_value

    def bitstring_to_partition(self, bitstring: str) -> Dict[int, int]:
        """Convert a bitstring to a node partition.

        Args:
            bitstring: Binary string of length num_qubits.

        Returns:
            Dictionary mapping node_id -> haplotype (0 or 1).
        """
        cg = self._conflict_graph
# 1. Decode the surviving super-nodes from the QAOA bitstring
        partition = {
            node: int(bitstring[qubit])
            for node, qubit in self._node_to_qubit.items()
        }
        
        # 2. Iterate through ONLY the nodes that were merged away
        for node in cg.merged_map.keys():
            if node not in partition:
                stack = [node]
                
                # Trace back up the chain until we hit a node that has a known phase
                while cg.merged_map[node][0] not in partition:
                    node = cg.merged_map[node][0]
                    stack.append(node)
                
                # Unwind the stack, applying phase flips algebraically 
                while len(stack) != 0:
                    node = stack.pop()
                    parent = cg.merged_map[node][0]
                    phase_flip = cg.merged_map[node][1]
                    
                    # 0 = same phase, 1 = opposite phase
                    partition[node] = partition[parent] if phase_flip == 0 else 1 - partition[parent]
                    
        return partition



# NEW CODE:

# """MEC to QUBO Mapping Module.

# Formulates the Minimum Error Correction (MEC) problem as a Max-Res-Cut
# Hamiltonian (QUBO) suitable for QAOA optimization.
# """
# from __future__ import annotations
# from src.conflict_graph import ConflictGraph

# import logging
# from typing import Dict, List, Optional, Tuple

# import networkx as nx
# import numpy as np

# logger = logging.getLogger(__name__)


# class MECQuboMapper:
#     """Maps the MEC problem to a QUBO formulation via Max-Cut."""

#     def __init__(self, conflict_graph: ConflictGraph) -> None:
#         self._conflict_graph = conflict_graph
#         self.graph = conflict_graph.graph
#         self._node_list: List[int] = sorted(conflict_graph.graph.nodes())
#         self._node_to_qubit: Dict[int, int] = {
#             node: i for i, node in enumerate(self._node_list)
#         }
#         self.num_qubits = len(self._node_list)

#     @property
#     def node_list(self) -> List[int]:
#         return self._node_list

#     @property
#     def node_to_qubit(self) -> Dict[int, int]:
#         return self._node_to_qubit

#     def get_ising_hamiltonian(self) -> Tuple[Dict[Tuple[int, int], float], Dict[int, float], float]:
#         J: Dict[Tuple[int, int], float] = {}
#         h: Dict[int, float] = {i: 0.0 for i in range(self.num_qubits)}
#         offset = 0.0

#         for u, v, data in self.graph.edges(data=True):
#             w = data.get("weight", 1.0)
#             qi = self._node_to_qubit[u]
#             qj = self._node_to_qubit[v]
#             key = (min(qi, qj), max(qi, qj))

#             J[key] = J.get(key, 0.0) + w / 2.0
#             offset -= w / 2.0

#         return J, h, offset

#     def get_qubo_matrix(self) -> np.ndarray:
#         n = self.num_qubits
#         Q = np.zeros((n, n))

#         for u, v, data in self.graph.edges(data=True):
#             w = data.get("weight", 1.0)
#             qi = self._node_to_qubit[u]
#             qj = self._node_to_qubit[v]
#             min_q, max_q = min(qi, qj), max(qi, qj)
#             Q[min_q, min_q] -= w
#             Q[max_q, max_q] -= w
#             Q[min_q, max_q] += 2 * w

#         return Q

#     def get_cost_operator_edges(self) -> List[Tuple[int, int, float]]:
#         edges = []
#         for u, v, data in self.graph.edges(data=True):
#             w = data.get("weight", 1.0)
#             qi = self._node_to_qubit[u]
#             qj = self._node_to_qubit[v]
#             edges.append((qi, qj, w))
#         return edges

#     def evaluate_cut(self, bitstring: str) -> float:
#         cut_value = 0.0
#         for u, v, data in self.graph.edges(data=True):
#             w = data.get("weight", 1.0)
#             qi = self._node_to_qubit[u]
#             qj = self._node_to_qubit[v]
#             if bitstring[qi] != bitstring[qj]:
#                 cut_value += w
#         return cut_value

#     def bitstring_to_partition(self, bitstring: str) -> Dict[int, int]:
#         """Convert a bitstring to a node partition for the CURRENT mapped nodes."""
#         partition = {
#             node: int(bitstring[qubit])
#             for node, qubit in self._node_to_qubit.items()
#         }
#         # Note: Classical contraction unwinding is intentionally removed from here.
#         # It is now handled globally in tiling_engine.py after all components are merged.
#         return partition