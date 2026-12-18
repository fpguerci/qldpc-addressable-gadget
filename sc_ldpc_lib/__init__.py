"""sc_ldpc_lib: the LIBRARY of this repository - shared modules for the stim simulations of logical gates on the
La-cross code with the USC gadget. It contains no runnable script: it is imported by the protocol mains.

The La-cross code is a hypergraph-product qLDPC code; the logical gates (H, XY, S) are applied through an
auxiliary unrotated surface code ("USC" gadget) placed next to it in the same stim circuit. The protocols
themselves (memory/, H/, XY/, S/) live outside this package and assemble the pieces defined here.

The modules are organised in layers: each one imports only libraries and modules of the layers below it,
never those above (so there are no circular imports).

    layer 1  algebra_gf2.py         sums of rows modulo 2
             lacross.py             classical code H, hypergraph product, distance, logical operators (uses algebra_gf2)
    layer 2  geometry.py            qubits, coordinates and links of the La-cross code
             noise.py               gates, measurements and resets with their noise
             measurement_record.py  measurement record: positions per code, gate correlations
    layer 3  code_circuit.py        preparation, correction rounds, final measurement of the La-cross
             usc_gadget.py          USC gadget (optimized): copies of the logicals, transversal gates, correlations
             s_fold.py              S gate: fold on the USC and on the La-cross (uses usc_gadget)
    layer 4  (in the main of each protocol: puts the pieces together: memory/, H/, XY/, S/)
    layer 5  simulation.py          sinter tasks, decoder, data collection, plot
"""
