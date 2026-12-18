"""S gate on a logical qubit of the La-cross code by teleportation, with the USC gadget (unrotated surface code),
built from the modules of sc_ldpc_lib.

Experiment (q_l = logical qubit the gate acts on; correlation labels F.2, F.3 as defined in sc_ldpc_lib/usc_gadget.py):
  1. state preparation: La-cross in |+...+> (logical X = +1), USC in |+...+>, ancillas in |0>;
  2. round 0 on USC and La-cross (deterministic X detectors in both), then fold-transversal S gate on USC, which
     takes USC to |+i>;
  3. round 1 of both codes (USC: correlation of the fold, each X plaquette with the Z stabilizers of USC of round 0),
     then transversal CZ USC - La-cross on the copies of the logical Z of q_l: the S rotation is teleported from USC
     onto the La-cross;
  4. destructive measurement of USC in the X basis (F.3); round 2 of the La-cross (F.2);
  5. rounds of the La-cross alone up to d; fold-transversal S-dagger on the La-cross; final measurement in X;
  6. observable 0: row x of USC x copy x of the logical X of the La-cross (x = fold_x_index). It is deterministic
     because S followed by S-dagger brings the La-cross back to an eigenstate of logical X.
Noise: one-parameter circuit-level noise p; decoder: BP+OSD. The CZs of the S-dagger fold on the La-cross are
ideal: that fold only rotates the output state into the readout basis and is not part of the gate, so the logical
error rate measures the S gate alone (see sc_ldpc_lib/s_fold.py).
Works for n = 6, 8, 11: for n = 5 no copy of the logical X is compatible with the fold.

Two orders of the copies of the logicals on the rows of USC can be chosen with --order:
  - paper (default): exactly the circuit used for the data of the paper; verification/verify_S.py checks that its
    DEM is identical to the one of the paper source in paper_sources/.
  - optimized: the optimized gadget of sc_ldpc_lib/usc_gadget.py (order of the copies of the logicals that minimizes
    the links of the secondary qubits of USC, among the orders compatible with the fold); the correlation of the
    fold of USC comes from sc_ldpc_lib/s_fold.py. Same circuit distance, same or fewer two-qubit gates (up to
    about 5% fewer error mechanisms): it was not used for the paper and its curves do not exactly reproduce those of the paper.

Usage (from the repository root; --p_indices are indices 0..13 of sc_ldpc_lib.simulation.P_VALUES):
    python S/main_S.py --max_shots 1000000 --n 6 --p_indices 9 10 --file_num 1 --q_l 0 --num_workers 28 --order paper
"""
import os
import sys

import stim

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # makes sc_ldpc_lib importable

from sc_ldpc_lib.code_circuit import add_code, ldpc_code_final_measure, ldpc_qec_round
from sc_ldpc_lib.geometry import Geometry
from sc_ldpc_lib.measurement_record import MeasurementRecord
from sc_ldpc_lib.noise import CircuitParameters
from sc_ldpc_lib.s_fold import build_usc_fold, fold_sdag_lacross, fold_x_index, usc_internal_s_gate
from sc_ldpc_lib.simulation import ORDER_OPTION, bposd, collect, grid_tasks, parse_args, plot
from sc_ldpc_lib.usc_gadget import build_cz, cz_usc_lpdc, logical_copies, order_copies, usc_geometry

K = 2                       # La-cross with k = 2: 4 logical qubits
MS_SCALING_GATE = 0.2       # min-sum scaling factor of BP+OSD: 0.3 for the memory, 0.2 for the gates


def rotation_protocol(n: int, k: int, p_err: float, q_l: int = 0, order: str = "paper") -> stim.Circuit:
    """Builds the circuit of the S gate on the logical qubit q_l of the La-cross, with the USC gadget.

    Args:
        n: size of the La-cross (6, 8, 11 -> d = 4, 5, 7).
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
        # order with fewer secondary links, among those compatible with the fold: some row x of USC must hold the
        # copy that crosses the core in position d-1-x (see s_fold.fold_x_index)
        d = ldpc.distance
        x, z = order_copies(ldpc.h, x, z, constraint=lambda pos: any(pos[r] == d - 1 - r for r in range(d)))
    usc = usc_geometry(ldpc, y0=n + 1)              # USC drawn above the La-cross; the fold axis is y = x + y0
    cz = build_cz(ldpc, z)                          # transversal CZ: links, correlations F.3 and F.2
    fold = build_usc_fold(usc, y0=n + 1)            # fold-transversal S gate on USC and its correlation
    x_read = fold_x_index(ldpc, x, cz)              # copy of the logical X read at the end
    errors = CircuitParameters.uniform(p_err)       # same p for two-qubit gates, measurements and resets
    rounds = ldpc.distance

    # 1. La-cross and USC in |+>, all the ancillas in |0>
    circuit, record = stim.Circuit(), MeasurementRecord()  # record: where each measurement is, for the detectors
    add_code(ldpc, circuit, errors, record, basis="X")
    add_code(usc, circuit, errors, record, basis="X")
    circuit.append_operation("TICK", [])

    # 2. round 0 (deterministic X detectors in both codes), then the S fold on USC
    circuit = ldpc_qec_round(usc, circuit, errors, record, 0)
    circuit.append_operation("TICK", [])
    circuit = ldpc_qec_round(ldpc, circuit, errors, record, 0)
    circuit.append_operation("TICK", [])
    circuit = usc_internal_s_gate(usc, fold, circuit, errors, record)

    # 3. round 1: the fold maps each X plaquette of USC to X * Z, so its detector also contains the Z stabilizers of
    #    USC measured in round 0; then the transversal CZ
    circuit = ldpc_qec_round(usc, circuit, errors, record, 1)
    circuit.append_operation("TICK", [])
    circuit = ldpc_qec_round(ldpc, circuit, errors, record, 1)
    circuit.append_operation("TICK", [])
    circuit = cz_usc_lpdc(ldpc, usc, cz, circuit, errors, record)

    # 4. destructive measurement of USC in the X basis (F.3), round 2 of the La-cross (F.2)
    circuit = ldpc_code_final_measure(usc, circuit, errors, record, 2, basis="X")
    circuit = ldpc_qec_round(ldpc, circuit, errors, record, 2)
    circuit.append_operation("TICK", [])

    # 5. rounds of the La-cross alone, S-dagger fold, final measurement in X (the fold maps the X stabilizer (c, b)
    #    to X (c, b) * Z (b, c), so its final detector also contains the last measurement of Z (b, c))
    for round in range(3, rounds):
        circuit = ldpc_qec_round(ldpc, circuit, errors, record, round)
        circuit.append_operation("TICK", [])
    circuit = fold_sdag_lacross(ldpc, circuit, errors, record)
    circuit = ldpc_code_final_measure(ldpc, circuit, errors, record, rounds, basis="X")

    # 6. observable 0 = row x_read of USC (measured in X at step 4) x copy x_read of the logical X of the La-cross
    usc_row = record.targets(circuit, usc, "data", range(x_read * usc.n, (x_read + 1) * usc.n))
    x_logical = record.targets(circuit, ldpc, "data", x[x_read])
    circuit.append_operation("OBSERVABLE_INCLUDE", usc_row + x_logical, 0)
    return circuit


def main():
    """Runs the S gate simulation for the n, the q_l and the p values chosen on the command line.

    Writes logs/data_d<d>/S_qL<q_l>_d<d>_pidx<indices>_shots<S>_run<k>.csv (results; an existing CSV is resumed)
    and the corresponding .png (plot), relative to the folder the script is launched from.
    """
    args = parse_args("S gate on the La-cross (USC gadget)",
                      {"--q_l": dict(type=int, default=0, help="logical qubit the gate acts on (default 0)"),
                       "--order": ORDER_OPTION})
    d = Geometry.from_matrix(args.n, K, args.q_l).distance
    p_string = "_".join(map(str, args.p_indices))
    suffix = "_optimized" if args.order == "optimized" else ""   # optimized runs go to their own files
    name = f"logs/data_d{d}/S_qL{args.q_l}{suffix}_d{d}_pidx{p_string}_shots{args.max_shots}_run{args.file_num}"
    print(f"S gate: n={args.n} (d={d}), q_l={args.q_l}, order {args.order}, p indices={p_string}, shots={args.max_shots}")

    # one task (circuit + DEM) per chosen p; the metadata d and rounds are used by the plot
    tasks = grid_tasks(lambda p: rotation_protocol(args.n, K, p, args.q_l, args.order), args.p_indices,
                       {"d": d, "rounds": d, "order": args.order}, resume_csv=name + ".csv")
    samples = collect(tasks, args, bposd(MS_SCALING_GATE), name + ".csv")
    plot(samples, f"S on q_l={args.q_l}, n={args.n}, order {args.order}", name + ".png")


if __name__ == "__main__":
    main()
