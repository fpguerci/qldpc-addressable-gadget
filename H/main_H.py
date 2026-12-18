"""H gate on a logical qubit of the La-cross code with the USC gadget (unrotated surface code), built from the
modules of sc_ldpc_lib.

Experiment (q_l = logical qubit the gate acts on; correlation labels F.1-F.4 as defined in sc_ldpc_lib/usc_gadget.py):
  1. state preparation: La-cross in |0...0> (logical Z = +1), USC in |+...+> (logical X = +1), ancillas in |0>;
  2. round 0 of correction on USC, then on the La-cross;
  3. transversal CNOT USC -> La-cross on the d copies of the logical X of q_l, then round 1 of both codes
     (detectors with the correlations F.4 on USC and F.1 on the La-cross);
  4. transversal CZ USC - La-cross on the d copies of the logical Z of q_l, destructive measurement of USC in the
     X basis (final USC detectors with F.3), round 2 of the La-cross (detectors with F.2);
  5. rounds of the La-cross alone up to d, then measurement of its data qubits in the X basis;
  6. observable 0: logical X of the La-cross (copy 0) times row 0 of USC measured in X.
The initial logical Z of the La-cross is turned into a logical X: after the two transversal gates the logical X of
the La-cross alone is random, while its product with the logical X of USC (row 0) is deterministic.
Noise: one-parameter circuit-level noise p; decoder: BP+OSD.

Two orders of the copies of the logicals on the rows of USC can be chosen with --order:
  - paper (default): exactly the circuit used for the data of the paper; verification/verify_H.py checks that its
    DEM is identical to the one of the paper source in paper_sources/.
  - optimized: the optimized gadget of sc_ldpc_lib/usc_gadget.py (order of the copies of the logicals that minimizes
    the links of the secondary qubits of USC). Same circuit distance, same or fewer two-qubit gates (up to about
    5% fewer error mechanisms): it was not used for the paper and its curves do not exactly reproduce those of the paper.

Usage (from the repository root; --p_indices are indices 0..13 of sc_ldpc_lib.simulation.P_VALUES):
    python H/main_H.py --max_shots 1000000 --n 6 --p_indices 9 10 --file_num 1 --q_l 0 --num_workers 28 --order paper
"""
import os
import sys

import stim

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # makes sc_ldpc_lib importable

from sc_ldpc_lib.code_circuit import add_code, ldpc_code_final_measure, ldpc_qec_round
from sc_ldpc_lib.geometry import Geometry
from sc_ldpc_lib.measurement_record import MeasurementRecord
from sc_ldpc_lib.noise import CircuitParameters
from sc_ldpc_lib.simulation import ORDER_OPTION, bposd, collect, grid_tasks, parse_args, plot
from sc_ldpc_lib.usc_gadget import (build_cnot, build_cz, cnot_usc_lpdc, cz_usc_lpdc, logical_copies, order_copies,
                                usc_geometry)

K = 2                       # La-cross with k = 2: 4 logical qubits
MS_SCALING_GATE = 0.2       # min-sum scaling factor of BP+OSD: 0.3 for the memory, 0.2 for the gates


def rotation_protocol(n: int, k: int, p_err: float, q_l: int = 0, order: str = "paper") -> stim.Circuit:
    """Builds the circuit of the H gate on the logical qubit q_l of the La-cross, with the USC gadget.

    Args:
        n: size of the La-cross (5, 6, 8, 11 -> d = 3, 4, 5, 7).
        k: parameter of the La-cross (2).
        p_err: physical error probability of the circuit-level noise.
        q_l: logical qubit the gate acts on (0..k*k-1).
        order: "paper" (default): order of the copies of the paper, exactly the circuit of the paper data;
            "optimized": optimized order (same circuit distance, same or fewer gates). See the module docstring and
            sc_ldpc_lib/usc_gadget.py.

    Returns:
        The complete stim.Circuit, with detectors and observable 0.

    Raises:
        ValueError: if order is not "optimized" or "paper".
    """
    if order not in ("optimized", "paper"):
        raise ValueError('order must be "optimized" or "paper"')
    ldpc = Geometry.from_matrix(n, k, q_l)
    x, z = logical_copies(ldpc, q_l)                # d disjoint copies of the logical X and Z of q_l
    if order == "optimized":
        x, z = order_copies(ldpc.h, x, z)           # row i of USC <-> copy i: order with fewer secondary links
    usc = usc_geometry(ldpc, y0=n)                  # surface code of the gadget, drawn above the La-cross
    cnot = build_cnot(ldpc, x)                      # transversal CNOT: links, correlations F.4 and F.1
    cz = build_cz(ldpc, z)                          # transversal CZ: links, correlations F.3 and F.2
    errors = CircuitParameters.uniform(p_err)       # same p for two-qubit gates, measurements and resets
    rounds = ldpc.distance

    # 1. La-cross in |0>, USC in |+>, all the ancillas in |0>
    circuit, record = stim.Circuit(), MeasurementRecord()  # record: where each measurement is, for the detectors
    add_code(ldpc, circuit, errors, record, basis="Z")
    add_code(usc, circuit, errors, record, basis="X")
    circuit.append_operation("TICK", [])

    # 2. round 0: USC has deterministic X detectors (prepared in |+>), the La-cross deterministic Z detectors
    circuit = ldpc_qec_round(usc, circuit, errors, record, 0)
    circuit.append_operation("TICK", [])
    circuit = ldpc_qec_round(ldpc, circuit, errors, record, 0)
    circuit.append_operation("TICK", [])

    # 3. transversal CNOT, then round 1 of both codes: the CNOT has mixed the stabilizers of the two codes, so the
    #    detectors of this round include the correlations F.4 (USC) and F.1 (La-cross)
    circuit = cnot_usc_lpdc(ldpc, usc, cnot, circuit, errors, record)
    circuit = ldpc_qec_round(usc, circuit, errors, record, 1)
    circuit.append_operation("TICK", [])
    circuit = ldpc_qec_round(ldpc, circuit, errors, record, 1)
    circuit.append_operation("TICK", [])

    # 4. transversal CZ, destructive measurement of USC in the X basis (F.3), round 2 of the La-cross (F.2)
    circuit = cz_usc_lpdc(ldpc, usc, cz, circuit, errors, record)
    circuit = ldpc_code_final_measure(usc, circuit, errors, record, 2, basis="X")
    circuit = ldpc_qec_round(ldpc, circuit, errors, record, 2)
    circuit.append_operation("TICK", [])

    # 5. rounds of the La-cross alone, then measurement of its data qubits in the X basis
    for round in range(3, rounds):
        circuit = ldpc_qec_round(ldpc, circuit, errors, record, round)
        circuit.append_operation("TICK", [])
    circuit = ldpc_code_final_measure(ldpc, circuit, errors, record, rounds, basis="X")

    # 6. observable 0 = row 0 of USC (a logical X of USC, measured at step 4) x copy 0 of the logical X of the
    #    La-cross: the USC factor is needed because the La-cross logical X alone is random
    usc_row0 = record.targets(circuit, usc, "data", range(usc.n))
    x_logical = record.targets(circuit, ldpc, "data", x[0])
    circuit.append_operation("OBSERVABLE_INCLUDE", usc_row0 + x_logical, 0)
    return circuit


def main():
    """Runs the H gate simulation for the n, the q_l and the p values chosen on the command line.

    Writes logs/data_d<d>/H_qL<q_l>_d<d>_pidx<indices>_shots<S>_run<k>.csv (results; an existing CSV is resumed)
    and the corresponding .png (plot), relative to the folder the script is launched from.
    """
    args = parse_args("H gate on the La-cross (USC gadget)",
                      {"--q_l": dict(type=int, default=0, help="logical qubit the gate acts on (0..3, default 0)"),
                       "--order": ORDER_OPTION})
    d = Geometry.from_matrix(args.n, K, args.q_l).distance
    p_string = "_".join(map(str, args.p_indices))
    suffix = "_optimized" if args.order == "optimized" else ""   # optimized runs go to their own files
    name = f"logs/data_d{d}/H_qL{args.q_l}{suffix}_d{d}_pidx{p_string}_shots{args.max_shots}_run{args.file_num}"
    print(f"H gate: n={args.n} (d={d}), q_l={args.q_l}, order {args.order}, p indices={p_string}, shots={args.max_shots}")

    # one task (circuit + DEM) per chosen p; the metadata d and rounds are used by the plot
    tasks = grid_tasks(lambda p: rotation_protocol(args.n, K, p, args.q_l, args.order), args.p_indices,
                       {"d": d, "rounds": d, "order": args.order}, resume_csv=name + ".csv")
    samples = collect(tasks, args, bposd(MS_SCALING_GATE), name + ".csv")
    plot(samples, f"H on q_l={args.q_l}, n={args.n}, order {args.order}", name + ".png")


if __name__ == "__main__":
    main()
