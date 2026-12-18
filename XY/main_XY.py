"""XY gate on two logical qubits of the La-cross code with the USC gadget (unrotated surface code), built from the
modules of sc_ldpc_lib.

Experiment (q_l1, q_l2 = the two logical qubits: Y rotation on q_l1, X rotation on q_l2; correlation labels F.1-F.4
as defined in sc_ldpc_lib/usc_gadget.py):
  1. state preparation: La-cross in |0...0>, USC in |+...+>, ancillas in |0>;
  2. round 0 of correction on USC, then on the La-cross;
  3. transversal CNOT USC -> La-cross on the copies of the logical X of q_l2, then round 1 of both codes
     (correlations F.4 and F.1 of this CNOT);
  4. transversal CNOT on the copies of the logical X of q_l1, then round 2 of both codes (correlations F.4 and F.1
     of this CNOT only: round 1 has already absorbed those of the first CNOT);
  5. transversal CZ on the copies of the logical Z of q_l1, destructive measurement of USC in the X basis (F.3),
     round 3 of the La-cross (F.2);
  6. rounds of the La-cross alone up to d (at least up to round 3), final measurement of the La-cross in the readout
     basis;
  7. observable 0:
       readout "X": row 0 of USC x logical X of q_l1 x logical X of q_l2;
       readout "Z": logical Z of q_l1 x logical Z of q_l2 (USC does not enter).
Noise: one-parameter circuit-level noise p; decoder: BP+OSD.

Two orders of the copies of the logicals on the rows of USC can be chosen with --order:
  - paper (default): exactly the circuit used for the data of the paper; verification/verify_XY.py checks that its
    DEM is identical to the one of the paper source in paper_sources/.
  - optimized: the optimized gadget of sc_ldpc_lib/usc_gadget.py (order of the copies of the logicals that minimizes
    the links of the secondary qubits of USC: X and Z copies of q_l1 paired, X copies of q_l2 ordered on their own).
    Same circuit distance, same or fewer two-qubit gates (up to about 5% fewer error mechanisms):
    it was not used for the paper and its curves do not exactly reproduce those of the paper.

Usage (from the repository root; --p_indices are indices 0..13 of sc_ldpc_lib.simulation.P_VALUES):
    python XY/main_XY.py --max_shots 1000000 --n 6 --p_indices 9 10 --file_num 1 --q_l1 1 --q_l2 2 --readout X --order paper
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
USC_ROUNDS = 4              # rounds 0..3 involve USC: the La-cross does at least 4 rounds even if d = 3


def multiqubit_rotation_protocol(n: int, k: int, p_err: float, q_l1: int, q_l2: int, readout: str = "X",
                                 order: str = "paper") -> stim.Circuit:
    """Builds the circuit of the XY gate (Y on q_l1, X on q_l2) on the La-cross, with the USC gadget.

    Args:
        n: size of the La-cross (5, 6, 8, 11 -> d = 3, 4, 5, 7).
        k: parameter of the La-cross (2).
        p_err: physical error probability of the circuit-level noise.
        q_l1: logical qubit with the Y rotation (receives a CNOT and a CZ).
        q_l2: logical qubit with the X rotation (receives a CNOT).
        readout: basis of the final measurement of the La-cross, "X" or "Z".
        order: "paper" (default): order of the copies of the paper, exactly the circuit of the paper data;
            "optimized": optimized order (same circuit distance, same or fewer gates). See the module docstring and
            sc_ldpc_lib/usc_gadget.py.

    Returns:
        The complete stim.Circuit, with detectors and observable 0.

    Raises:
        ValueError: if order is not "optimized" or "paper", or readout is not "X" or "Z".
    """
    if order not in ("optimized", "paper") or readout not in ("X", "Z"):
        raise ValueError('order must be "optimized" or "paper", readout "X" or "Z"')
    ldpc = Geometry.from_matrix(n, k, q_l1)
    x1, z1 = logical_copies(ldpc, q_l1)             # q_l1 receives CNOT and CZ: X and Z copies are needed
    x2, z2 = logical_copies(ldpc, q_l2)             # q_l2 receives only the CNOT (Z is needed only for readout Z)
    if order == "optimized":
        x1, z1 = order_copies(ldpc.h, x1, z1)       # X and Z copies of q_l1 paired and ordered together
        x2, _ = order_copies(ldpc.h, x2)            # X copies of q_l2 ordered on their own
    usc = usc_geometry(ldpc, y0=n)                  # surface code of the gadget, drawn above the La-cross
    cnot2 = build_cnot(ldpc, x2)                    # the three transversal gates, each with its own correlations
    cnot1 = build_cnot(ldpc, x1)
    cz1 = build_cz(ldpc, z1)
    errors = CircuitParameters.uniform(p_err)       # same p for two-qubit gates, measurements and resets
    rounds = ldpc.distance
    final_round = max(rounds, USC_ROUNDS)           # time coordinate of the final detectors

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

    # 3.-4. two CNOTs (q_l2 first), each followed by a round of both codes, whose detectors include the
    #       correlations F.4 (USC) and F.1 (La-cross) of the CNOT just applied
    for round, cnot in ((1, cnot2), (2, cnot1)):
        circuit = cnot_usc_lpdc(ldpc, usc, cnot, circuit, errors, record)
        circuit = ldpc_qec_round(usc, circuit, errors, record, round)
        circuit.append_operation("TICK", [])
        circuit = ldpc_qec_round(ldpc, circuit, errors, record, round)
        circuit.append_operation("TICK", [])

    # 5. CZ on q_l1, destructive measurement of USC in the X basis (F.3), round 3 of the La-cross (F.2)
    circuit = cz_usc_lpdc(ldpc, usc, cz1, circuit, errors, record)
    circuit = ldpc_code_final_measure(usc, circuit, errors, record, 3, basis="X")
    circuit = ldpc_qec_round(ldpc, circuit, errors, record, 3)
    circuit.append_operation("TICK", [])

    # 6. rounds of the La-cross alone, then final measurement in the readout basis
    for round in range(USC_ROUNDS, rounds):
        circuit = ldpc_qec_round(ldpc, circuit, errors, record, round)
        circuit.append_operation("TICK", [])
    circuit = ldpc_code_final_measure(ldpc, circuit, errors, record, final_round, basis=readout)

    # 7. observable 0. Readout X: row 0 of USC (a logical X of USC) x copies 0 of the logical X of q_l1 and q_l2;
    #    readout Z: copies 0 of the logical Z of q_l1 and q_l2
    ldpc_data = lambda copy: record.targets(circuit, ldpc, "data", copy)
    if readout == "X":
        usc_row0 = record.targets(circuit, usc, "data", range(usc.n))
        circuit.append_operation("OBSERVABLE_INCLUDE", usc_row0 + ldpc_data(x1[0]) + ldpc_data(x2[0]), 0)
    else:
        circuit.append_operation("OBSERVABLE_INCLUDE", ldpc_data(z1[0]) + ldpc_data(z2[0]), 0)
    return circuit


def main():
    """Runs the XY gate simulation for the n, the pair of logical qubits and the p values chosen on the command line.

    Writes logs/data_d<d>/XY_q<q_l1><q_l2>_<readout>_d<d>_pidx<indices>_shots<S>_run<k>.csv (results; an existing
    CSV is resumed) and the corresponding .png (plot), relative to the folder the script is launched from.
    """
    args = parse_args("XY gate on the La-cross (USC gadget)", {
        "--q_l1": dict(type=int, default=1, help="logical qubit with the Y rotation (default 1)"),
        "--q_l2": dict(type=int, default=2, help="logical qubit with the X rotation (default 2)"),
        "--readout": dict(choices=["X", "Z"], default="X", help="basis of the final measurement (default X)"),
        "--order": ORDER_OPTION})
    d = Geometry.from_matrix(args.n, K, args.q_l1).distance
    p_string = "_".join(map(str, args.p_indices))
    suffix = "_optimized" if args.order == "optimized" else ""   # optimized runs go to their own files
    name = (f"logs/data_d{d}/XY_q{args.q_l1}{args.q_l2}_{args.readout}{suffix}_d{d}_pidx{p_string}"
            f"_shots{args.max_shots}_run{args.file_num}")
    print(f"XY gate: n={args.n} (d={d}), q_l1={args.q_l1}, q_l2={args.q_l2}, readout {args.readout}, order {args.order}, "
          f"p indices={p_string}, shots={args.max_shots}")

    # one task (circuit + DEM) per chosen p; the metadata d and rounds are used by the plot
    tasks = grid_tasks(
        lambda p: multiqubit_rotation_protocol(args.n, K, p, args.q_l1, args.q_l2, args.readout, args.order),
        args.p_indices, {"d": d, "rounds": d, "order": args.order}, resume_csv=name + ".csv")
    samples = collect(tasks, args, bposd(MS_SCALING_GATE), name + ".csv")
    plot(samples, f"XY on q_l={args.q_l1},{args.q_l2}, readout {args.readout}, n={args.n}, order {args.order}", name + ".png")


if __name__ == "__main__":
    main()
