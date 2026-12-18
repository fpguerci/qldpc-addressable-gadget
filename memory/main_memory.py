"""Memory experiment on the La-cross code (k = 2), built from the modules of sc_ldpc_lib.

Experiment:
  1. state preparation: data qubits in |0...0> (all logical Z = +1), ancillas in |0>;
  2. d rounds of stabilizer measurement (d = distance of the La-cross); in round 0 only the Z detectors are
     deterministic, from round 1 every ancilla is compared with its previous measurement;
  3. readout: destructive measurement of all the data qubits in the Z basis, with the last Z detectors
     (Z stabilizers reconstructed from the data qubits);
  4. observable 0: the logical Z of the logical qubit q_l = 0, i.e. the parity of the measured data qubits in its
     support.
Noise: one-parameter circuit-level noise p (sc_ldpc_lib.noise.CircuitParameters.uniform); decoder: BP+OSD.

The module composes the protocol (memory_ldpc) from the building blocks of sc_ldpc_lib and runs the simulation (main).

Usage (from the repository root; --p_indices are indices 0..13 of sc_ldpc_lib.simulation.P_VALUES):
    python memory/main_memory.py --max_shots 1000000 --n 6 --p_indices 9 10 --file_num 1 --num_workers 28
"""
import os
import sys

import stim

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # makes sc_ldpc_lib importable

from sc_ldpc_lib.code_circuit import add_code, ldpc_code_final_measure, ldpc_qec_round
from sc_ldpc_lib.geometry import Geometry
from sc_ldpc_lib.measurement_record import MeasurementRecord
from sc_ldpc_lib.noise import CircuitParameters
from sc_ldpc_lib.simulation import bposd, collect, grid_tasks, parse_args, plot

K = 2                       # La-cross with k = 2: 4 logical qubits
MS_SCALING_MEMORY = 0.3     # min-sum scaling factor of BP+OSD: 0.3 for the memory, 0.2 for the gates


def memory_ldpc(n: int, k: int, p_err: float, q_l: int = 0) -> stim.Circuit:
    """Builds the memory circuit: preparation in Z, d rounds of correction, final measurement in Z.

    Args:
        n: size of the La-cross (5, 6, 8, 11 -> d = 3, 4, 5, 7).
        k: parameter of the La-cross (2).
        p_err: physical error probability of the circuit-level noise.
        q_l: logical qubit whose logical Z is the observable (0..k*k-1).

    Returns:
        The complete stim.Circuit, with detectors and observable 0 = logical Z of q_l.
    """
    geom = Geometry.from_matrix(n, k, q_l)           # La-cross: qubits, checks, logical Z of q_l
    errors = CircuitParameters.uniform(p_err)        # same p for two-qubit gates, measurements and resets
    rounds = geom.distance
    circuit, record = stim.Circuit(), MeasurementRecord()   # record: where each measurement is, for the detectors
    # 1. data qubits in |0...0>, ancillas in |0>
    add_code(geom, circuit, errors, record, basis="Z")
    circuit.append_operation("TICK", [])
    # 2. d rounds of stabilizer measurement (detector time coordinate = round number)
    for round in range(rounds):
        circuit = ldpc_qec_round(geom, circuit, errors, record, round)
        circuit.append_operation("TICK", [])
    # 3. destructive Z measurement of the data qubits and last Z detectors
    circuit = ldpc_code_final_measure(geom, circuit, errors, record, rounds, basis="Z")
    # 4. observable 0 = parity of the measured data qubits in the support of the logical Z
    circuit.append_operation("OBSERVABLE_INCLUDE", record.targets(circuit, geom, "data", geom.z_logical), 0)
    return circuit


def main():
    """Runs the memory simulation for the n and the p values chosen on the command line.

    Writes logs/data_d<d>/memory_d<d>_pidx<indices>_shots<S>_run<k>.csv (results; an existing CSV is resumed)
    and the corresponding .png (plot), relative to the folder the script is launched from.
    """
    args = parse_args("La-cross memory")
    d = Geometry.from_matrix(args.n, K, 0).distance          # only for the file names and the metadata
    p_string = "_".join(map(str, args.p_indices))
    name = f"logs/data_d{d}/memory_d{d}_pidx{p_string}_shots{args.max_shots}_run{args.file_num}"
    print(f"Memory: n={args.n} (d={d}), p indices={p_string}, shots={args.max_shots}")

    # one task (circuit + DEM) per chosen p; the metadata d and rounds are used by the plot
    tasks = grid_tasks(lambda p: memory_ldpc(args.n, K, p), args.p_indices, {"d": d, "rounds": d},
                       resume_csv=name + ".csv")
    samples = collect(tasks, args, bposd(MS_SCALING_MEMORY), name + ".csv")
    plot(samples, f"memory, n={args.n}", name + ".png")


if __name__ == "__main__":
    main()
