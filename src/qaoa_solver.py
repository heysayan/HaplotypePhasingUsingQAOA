"""QAOA Solver Module.

Implements the Quantum Approximate Optimization Algorithm (QAOA) for
solving the Max-Cut formulation of the MEC problem, with warm-start
capability from classical greedy solutions.
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

try:
    from qiskit import QuantumCircuit
    from qiskit.primitives import StatevectorSampler
    from qiskit_algorithms.optimizers import COBYLA, SPSA
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit.circuit import ParameterVector
    from qiskit.quantum_info import Statevector
    from qiskit.primitives import StatevectorEstimator, BackendEstimatorV2, BackendSamplerV2
    from qiskit.quantum_info import SparsePauliOp
    HAS_QISKIT = True
except ImportError:
    print("qiskit not available")
    HAS_QISKIT = False

try:
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, depolarizing_error, thermal_relaxation_error
    HAS_AER = True
except ImportError:
    print("qiskit_aer not available")
    HAS_AER = False

try:
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2, Session, EstimatorV2
    from qiskit_ibm_runtime.fake_provider import FakeBrisbane, FakeSherbrooke
    HAS_RUNTIME = True
except ImportError:
    print("qiskit_ibm_runtime not available")
    HAS_RUNTIME = False

from .mec_qubo import MECQuboMapper

logger = logging.getLogger(__name__)

class QAOASolver:
    def __init__(
        self,
        qubo_mapper: MECQuboMapper,
        p: int = 2,
        optimizer: str = "COBYLA",
        maxiter: int = 200,
        shots: int = 1024,
        warm_start: Optional[Dict[int, int]] = None,
    ) -> None:
        if not HAS_QISKIT:
            raise ImportError("Qiskit is required for QAOA solver")
        self.mapper = qubo_mapper
        self.p = p
        self.optimizer_name = optimizer
        self.maxiter = maxiter
        self.shots = shots
        self.warm_start = warm_start
        self.num_qubits = qubo_mapper.num_qubits
        self._edges = qubo_mapper.get_cost_operator_edges()
        self.optimal_params: Optional[np.ndarray] = None
        self.optimal_value: float = float("-inf")
        self.optimal_bitstring: str = ""

    def _build_qaoa_circuit(self, gamma: np.ndarray, beta: np.ndarray, measure: bool = True) -> QuantumCircuit:
        n = self.num_qubits
        qc = QuantumCircuit(n)
        if self.warm_start is not None:
            ws_bitstring = self._partition_to_bitstring(self.warm_start)
            for i, bit in enumerate(ws_bitstring):
                if bit == "1":
                    qc.x(i)
            epsilon = 0.1
            for i in range(n):
                qc.ry(epsilon, i)
        else:
            qc.h(range(n))

        for layer in range(self.p):
            for qi, qj, w in self._edges:
                phi = gamma[layer] * w / 2.0
                qc.cx(qi, qj)
                qc.rz(2 * phi, qj)
                qc.cx(qi, qj)
            for i in range(n):
                qc.rx(2 * beta[layer], i)

        if measure:
            qc.measure_all()
        return qc

    def _partition_to_bitstring(self, partition: Dict[int, int]) -> str:
        bits = ["0"] * self.num_qubits
        for node, hap in partition.items():
            if node in self.mapper.node_to_qubit:
                qubit = self.mapper.node_to_qubit[node]
                bits[qubit] = str(hap)
        return "".join(bits)

    def _get_hamiltonian_observable(self) -> SparsePauliOp:
        J, h, offset = self.mapper.get_ising_hamiltonian()
        pauli_list = []
        n = self.num_qubits
        for (i, j), coeff in J.items():
            pauli_str = ['I'] * n
            pauli_str[n - 1 - i] = 'Z'
            pauli_str[n - 1 - j] = 'Z'
            pauli_list.append(("".join(pauli_str), coeff))
        for i, coeff in h.items():
            if abs(coeff) > 1e-10:
                pauli_str = ['I'] * n
                pauli_str[n - 1 - i] = 'Z'
                pauli_list.append(("".join(pauli_str), coeff))
        if abs(offset) > 1e-10:
            pauli_str = ['I'] * n
            pauli_list.append(("".join(pauli_str), offset))
        if not pauli_list:
            return SparsePauliOp.from_list([("I" * n, 0.0)])
        return SparsePauliOp.from_list(pauli_list)

    def solve(self) -> Tuple[str, float, Dict[int, int]]:
        if self.num_qubits == 0:
            return "", 0.0, {}
        if self.num_qubits == 1:
            return "0", 0.0, {self.mapper.node_list[0]: 0}

        observable = self._get_hamiltonian_observable()
        gamma_params = ParameterVector('gamma', self.p)
        beta_params = ParameterVector('beta', self.p)
        qc = self._build_qaoa_circuit(gamma_params, beta_params, measure=False)
        estimator = StatevectorEstimator()

        def evaluate(params: np.ndarray) -> float:
            param_dict = {}
            for i in range(self.p):
                param_dict[gamma_params[i]] = params[i]
                param_dict[beta_params[i]] = params[self.p + i]
            bound_qc = qc.assign_parameters(param_dict)
            job = estimator.run([(bound_qc, observable)])
            return float(job.result()[0].data.evs)

        # --- TQA (Trotterized Quantum Annealing) init for p layers ---
        J, _, _ = self.mapper.get_ising_hamiltonian()
        j_scale = np.mean([abs(c) for c in J.values()]) if J else 1.0
        dt = 0.75                                              
        steps = (np.arange(1, self.p + 1) - 0.5) / self.p      
        gamma_init = steps * dt / max(j_scale, 1e-9)           
        beta_init  = (1.0 - steps) * dt                        
        init_params = np.concatenate([gamma_init, beta_init])

        if self.optimizer_name == "SPSA":
            optimizer = SPSA(maxiter=self.maxiter)
        else:
            optimizer = COBYLA(maxiter=self.maxiter)

        bounds = [(0.0, 2 * np.pi)] * self.p + [(0.0, np.pi)] * self.p
        result = optimizer.minimize(fun=evaluate, x0=init_params, bounds=bounds)
        self.optimal_params = result.x

        final_param_dict = {}
        for i in range(self.p):
            final_param_dict[gamma_params[i]] = self.optimal_params[i]
            final_param_dict[beta_params[i]] = self.optimal_params[self.p + i]
            
        optimal_qc = qc.assign_parameters(final_param_dict)
        sv = Statevector(optimal_qc)
        probs = sv.probabilities_dict()

        best_bitstring = max(probs, key=probs.get)
        bs = best_bitstring[::-1]
        self.optimal_bitstring = bs
        self.optimal_value = self.mapper.evaluate_cut(bs)

        partition = self.mapper.bitstring_to_partition(bs)
        return bs, self.optimal_value, partition

class ClassicalSolver:
    @staticmethod
    def solve_maxcut_greedy(mapper: MECQuboMapper) -> Tuple[str, float, Dict[int, int]]:
        from .conflict_graph import ConflictGraph
        cg = ConflictGraph()
        cg.graph = mapper.graph
        partition = cg.greedy_maxcut()

        bits = ["0"] * mapper.num_qubits
        for node, hap in partition.items():
            if node in mapper.node_to_qubit:
                bits[mapper.node_to_qubit[node]] = str(hap)
        bitstring = "".join(bits)
        cut_value = mapper.evaluate_cut(bitstring)
        return bitstring, cut_value, mapper.bitstring_to_partition(bitstring)

class RuntimeQAOASolver:
    def __init__(
        self,
        qubo_mapper: MECQuboMapper,
        api_token: Optional[str] = None,
        backend_name: str = "ibm_brisbane",
        p: int = 2,
        optimizer: str = "COBYLA",
        maxiter: int = 200,
        shots: int = 1024,
        warm_start: Optional[Dict[int, int]] = None,
        resilience_level: int = 1,
    ) -> None:
        self.mapper = qubo_mapper
        self.api_token = api_token
        self.backend_name = backend_name
        self.p = p
        self.optimizer_name = optimizer
        self.maxiter = maxiter
        self.shots = shots
        self.warm_start = warm_start
        self.resilience_level = resilience_level
        self.num_qubits = qubo_mapper.num_qubits
        self._edges = qubo_mapper.get_cost_operator_edges()

    def _build_qaoa_circuit(self, gamma: np.ndarray, beta: np.ndarray, measure: bool = True) -> "QuantumCircuit":
        n = self.num_qubits
        qc = QuantumCircuit(n)
        if self.warm_start is not None:
            ws_bitstring = self._partition_to_bitstring(self.warm_start)
            for i, bit in enumerate(ws_bitstring):
                if bit == "1":
                    qc.x(i)
            epsilon = 0.1
            for i in range(n):
                qc.ry(epsilon, i)
        else:
            qc.h(range(n))

        for layer in range(self.p):
            for qi, qj, w in self._edges:
                phi = gamma[layer] * w / 2.0
                qc.cx(qi, qj)
                qc.rz(2 * phi, qj)
                qc.cx(qi, qj)
            for i in range(n):
                qc.rx(2 * beta[layer], i)
        if measure:
            qc.measure_all()
        return qc

    def _partition_to_bitstring(self, partition: Dict[int, int]) -> str:
        bits = ["0"] * self.num_qubits
        for node, hap in partition.items():
            if node in self.mapper.node_to_qubit:
                qubit = self.mapper.node_to_qubit[node]
                bits[qubit] = str(hap)
        return "".join(bits)

    def _get_hamiltonian_observable(self) -> SparsePauliOp:
        J, h, offset = self.mapper.get_ising_hamiltonian()
        pauli_list = []
        n = self.num_qubits
        for (i, j), coeff in J.items():
            pauli_str = ['I'] * n
            pauli_str[n - 1 - i] = 'Z'
            pauli_str[n - 1 - j] = 'Z'
            pauli_list.append(("".join(pauli_str), coeff))
        for i, coeff in h.items():
            if abs(coeff) > 1e-10:
                pauli_str = ['I'] * n
                pauli_str[n - 1 - i] = 'Z'
                pauli_list.append(("".join(pauli_str), coeff))
        if abs(offset) > 1e-10:
            pauli_str = ['I'] * n
            pauli_list.append(("".join(pauli_str), offset))
        if not pauli_list:
            return SparsePauliOp.from_list([("I" * n, 0.0)])
        return SparsePauliOp.from_list(pauli_list)

    def solve(self) -> Tuple[str, float, Dict[int, int]]:
        if self.num_qubits == 0:
            return "", 0.0, {}
        if self.num_qubits == 1:
            return "0", 0.0, {self.mapper.node_list[0]: 0}

        if self.api_token is not None and HAS_RUNTIME and HAS_QISKIT:
            return self._solve_runtime()
        else:
            return self._solve_local()

    def _solve_local(self) -> Tuple[str, float, Dict[int, int]]:
        if not HAS_QISKIT:
            return ClassicalSolver.solve_maxcut_greedy(self.mapper)
        solver = QAOASolver(
            qubo_mapper=self.mapper, p=self.p, optimizer=self.optimizer_name,
            maxiter=self.maxiter, shots=self.shots, warm_start=self.warm_start,
        )
        return solver.solve()

    def _solve_runtime(self) -> Tuple[str, float, Dict[int, int]]:
        service = QiskitRuntimeService(channel="ibm_quantum", token=self.api_token)
        backend = service.backend(self.backend_name)

        # --- TQA (Trotterized Quantum Annealing) init for p layers ---
        J, _, _ = self.mapper.get_ising_hamiltonian()
        j_scale = np.mean([abs(c) for c in J.values()]) if J else 1.0
        dt = 0.75                                              
        steps = (np.arange(1, self.p + 1) - 0.5) / self.p      
        gamma_init = steps * dt / max(j_scale, 1e-9)           
        beta_init  = (1.0 - steps) * dt                        
        init_params = np.concatenate([gamma_init, beta_init])

        gamma_params = ParameterVector('gamma', self.p)
        beta_params = ParameterVector('beta', self.p)

        qc_samp = self._build_qaoa_circuit(gamma_params, beta_params, measure=True)
        pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
        isa_qc_samp = pm.run(qc_samp)
        isa_qc_est = isa_qc_samp.remove_final_measurements(inplace=False)

        observable = self._get_hamiltonian_observable()
        if isa_qc_samp.layout is not None:
            isa_observable = observable.apply_layout(isa_qc_samp.layout)
        else:
            isa_observable = observable

        with Session(backend=backend) as session:
            estimator = EstimatorV2(mode=session)
            estimator.options.default_shots = self.shots
            estimator.options.resilience_level = 1
            
            # EXPLICITLY PIN TREX OPTIONS to prevent ZNE variance explosion
            try:
                estimator.options.resilience.measure_mitigation = True   
                estimator.options.twirling.enable_measure       = True   
                estimator.options.resilience.zne_mitigation     = False  
            except Exception as e:
                logger.warning(f"Could not pin detailed resilience options: {e}")

            def evaluate(params: np.ndarray) -> float:
                param_dict = {gamma_params[i]: params[i] for i in range(self.p)}
                param_dict.update({beta_params[i]: params[self.p + i] for i in range(self.p)})
                bound_qc = isa_qc_est.assign_parameters(param_dict)
                job = estimator.run([(bound_qc, isa_observable)])
                return float(job.result()[0].data.evs)

            optimizer = SPSA(maxiter=self.maxiter)
            bounds = [(0.0, 2 * np.pi)] * self.p + [(0.0, np.pi)] * self.p
            result = optimizer.minimize(fun=evaluate, x0=init_params, bounds=bounds)

            final_param_dict = {gamma_params[i]: result.x[i] for i in range(self.p)}
            final_param_dict.update({beta_params[i]: result.x[self.p + i] for i in range(self.p)})
            
            bound_samp_qc = isa_qc_samp.assign_parameters(final_param_dict)
            sampler = SamplerV2(mode=session)
            sampler.options.default_shots = self.shots
            sampler.options.resilience_level = 1
            
            job = sampler.run([(bound_samp_qc,)])
            counts = job.result()[0].data.meas.get_counts()

            best_bitstring = ""
            max_count = -1
            for bitstring, count in counts.items():
                if count > max_count:
                    max_count = count
                    best_bitstring = bitstring[::-1]

            self.optimal_bitstring = best_bitstring
            self.optimal_value = self.mapper.evaluate_cut(self.optimal_bitstring)

        partition = self.mapper.bitstring_to_partition(self.optimal_bitstring)
        return self.optimal_bitstring, self.optimal_value, partition

class AerHardwareQAOASolver:
    def __init__(
        self,
        qubo_mapper: MECQuboMapper,
        backend_name: str = "fake_brisbane",
        ibm_token: Optional[str] = None,
        p: int = 1,
        shots: int = 1024,
        warm_start: Optional[Dict[int, int]] = None,
        maxiter: int = 100,
        optimizer: str = "COBYLA",
    ) -> None:
        self.mapper = qubo_mapper
        self.backend_name = backend_name
        self.ibm_token = ibm_token
        self.p = p
        self.shots = shots
        self.warm_start = warm_start
        self.maxiter = maxiter
        self.optimizer_name = optimizer
        self.num_qubits = qubo_mapper.num_qubits
        self._edges = qubo_mapper.get_cost_operator_edges()

    def _get_backend(self):
        if self.ibm_token:
            service = QiskitRuntimeService(channel="ibm_quantum", token=self.ibm_token)
            return service.backend(self.backend_name)
        else:
            fake_map = {"fake_brisbane": FakeBrisbane, "fake_sherbrooke": FakeSherbrooke}
            cls = fake_map.get(self.backend_name, FakeBrisbane)
            return cls()

    def _build_qaoa_circuit(self, gamma: np.ndarray, beta: np.ndarray, measure: bool = True) -> "QuantumCircuit":
        n = self.num_qubits
        qc = QuantumCircuit(n)
        if self.warm_start is not None:
            bits = ["0"] * self.num_qubits
            for node, hap in self.warm_start.items():
                if node in self.mapper.node_to_qubit:
                    bits[self.mapper.node_to_qubit[node]] = str(hap)
            ws_bitstring = "".join(bits)
            for i, bit in enumerate(ws_bitstring):
                if bit == "1":
                    qc.x(i)
            epsilon = 0.1
            for i in range(n):
                qc.ry(epsilon, i)
        else:
            qc.h(range(n))

        for layer in range(self.p):
            for qi, qj, w in self._edges:
                phi = gamma[layer] * w / 2.0
                qc.cx(qi, qj)
                qc.rz(2 * phi, qj)
                qc.cx(qi, qj)
            for i in range(n):
                qc.rx(2 * beta[layer], i)

        if measure:    
            qc.measure_all()
        return qc

    def _get_hamiltonian_observable(self) -> SparsePauliOp:
        J, h, offset = self.mapper.get_ising_hamiltonian()
        pauli_list = []
        n = self.num_qubits
        for (i, j), coeff in J.items():
            pauli_str = ['I'] * n
            pauli_str[n - 1 - i] = 'Z'
            pauli_str[n - 1 - j] = 'Z'
            pauli_list.append(("".join(pauli_str), coeff))
        for i, coeff in h.items():
            if abs(coeff) > 1e-10:
                pauli_str = ['I'] * n
                pauli_str[n - 1 - i] = 'Z'
                pauli_list.append(("".join(pauli_str), coeff))
        if abs(offset) > 1e-10:
            pauli_str = ['I'] * n
            pauli_list.append(("".join(pauli_str), offset))
        if not pauli_list:
            return SparsePauliOp.from_list([("I" * n, 0.0)])
        return SparsePauliOp.from_list(pauli_list)

    def solve(self) -> Tuple[str, float, Dict[int, int]]:
        if self.num_qubits == 0:
            return "", 0.0, {}
        if self.num_qubits == 1:
            return "0", 0.0, {self.mapper.node_list[0]: 0}

        backend = self._get_backend()
        simulator = AerSimulator.from_backend(backend)

        gamma_params = ParameterVector('gamma', self.p)
        beta_params = ParameterVector('beta', self.p)

        qc_samp = self._build_qaoa_circuit(gamma_params, beta_params, measure=True)
        pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
        isa_qc_samp = pm.run(qc_samp)
        isa_qc_est = isa_qc_samp.remove_final_measurements(inplace=False)

        observable = self._get_hamiltonian_observable()
        if isa_qc_samp.layout is not None:
            isa_observable = observable.apply_layout(isa_qc_samp.layout)
        else:
            isa_observable = observable

        estimator = BackendEstimatorV2(backend=simulator)
        estimator.options.default_shots = self.shots

        def evaluate(params: np.ndarray) -> float:
            param_dict = {gamma_params[i]: params[i] for i in range(self.p)}
            param_dict.update({beta_params[i]: params[self.p + i] for i in range(self.p)})
            bound_qc = isa_qc_est.assign_parameters(param_dict)
            job = estimator.run([(bound_qc, isa_observable)])
            return float(job.result()[0].data.evs)

        # --- TQA (Trotterized Quantum Annealing) init for p layers ---
        J, _, _ = self.mapper.get_ising_hamiltonian()
        j_scale = np.mean([abs(c) for c in J.values()]) if J else 1.0
        dt = 0.75                                              
        steps = (np.arange(1, self.p + 1) - 0.5) / self.p      
        gamma_init = steps * dt / max(j_scale, 1e-9)           
        beta_init  = (1.0 - steps) * dt                        
        init_params = np.concatenate([gamma_init, beta_init])

        optimizer = SPSA(maxiter=self.maxiter)
        bounds = [(0.0, 2 * np.pi)] * self.p + [(0.0, np.pi)] * self.p
        result = optimizer.minimize(fun=evaluate, x0=init_params, bounds=bounds)

        final_param_dict = {gamma_params[i]: result.x[i] for i in range(self.p)}
        final_param_dict.update({beta_params[i]: result.x[self.p + i] for i in range(self.p)})
        
        bound_samp_qc = isa_qc_samp.assign_parameters(final_param_dict)
        sampler = BackendSamplerV2(backend=simulator)
        sampler.options.default_shots = self.shots
        job = sampler.run([(bound_samp_qc,)])
        
        counts = job.result()[0].data.meas.get_counts()

        best_bitstring = ""
        max_count = -1
        for bitstring, count in counts.items():
            if count > max_count:
                max_count = count
                best_bitstring = bitstring[::-1]

        self.optimal_bitstring = best_bitstring
        self.optimal_value = self.mapper.evaluate_cut(self.optimal_bitstring)
        partition = self.mapper.bitstring_to_partition(self.optimal_bitstring)

        return self.optimal_bitstring, self.optimal_value, partition