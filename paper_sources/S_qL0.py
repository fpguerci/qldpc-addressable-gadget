"""
Z-ROTATION PROTOCOL — protocollo S-gate fault-tolerant su codice qLDPC (HGP)
con Unrotated Surface Code (USC) come codice di trasporto.

File autosufficiente generato dalla fusione dei moduli del pacchetto
`rotation` (circuit_parameters, geometry, initialization, ldpc_qec, usc_qec,
transversal_cz, protocol).  Richiede il modulo `deps` come libreria
esterna nella stessa cartella.

Uso:
    from z_rotation_protocol import rotation_protocol
    circuit = rotation_protocol(n=11, k=2, p_err=1e-3, q_L=0)
"""

from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass
from collections import defaultdict
from functools import reduce
import operator
import itertools
import numpy as np
import galois
import stim

from deps import *
from deps import append_anti_basis_error, compute_code_distance





#====================================================================================================
# SEZIONE: circuit_parameters.py
#====================================================================================================

"""CircuitParameters: modello di errore (gate a 2 qubit, misura, reset)."""



# ══════════════════════════════════════════════════════════════════════════════
# 3. CIRCUIT PARAMETERS
# Modello di errore: depolarizzazione dopo gate a 2 qubit, bit-flip prima della
# misura e dopo il reset.  Tutti i parametri a 0 = circuito ideale.
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class CircuitParameters:
    after_gate_depolarization: float = 0
    before_measure_flip_probability: float = 0.1 * after_gate_depolarization
    after_reset_flip_probability: float = 0.1 * after_gate_depolarization

    # Two-qubit unitary CZ (con depolarizzazione opzionale)
    def append_CZ_depolarization(self, circuit: stim.Circuit, targets: List[int]) -> None:
        circuit.append_operation("CZ", targets)
        if self.after_gate_depolarization > 0:
            circuit.append_operation("DEPOLARIZE2", targets, self.after_gate_depolarization)

    # Two-qubit unitary CNOT (con depolarizzazione opzionale)
    def append_CNOT_depolarization(self, circuit: stim.Circuit, targets: List[int]) -> None:
        circuit.append_operation("CNOT", targets)
        if self.after_gate_depolarization > 0:
            circuit.append_operation("DEPOLARIZE2", targets, self.after_gate_depolarization)

    def append_measure_reset(self, circuit: stim.Circuit, targets: List[int], basis: str = "Z") -> None:
        append_anti_basis_error(circuit, targets, self.before_measure_flip_probability, basis)
        circuit.append_operation("MR" + basis, targets)
        append_anti_basis_error(circuit, targets, self.after_reset_flip_probability, basis)

    def append_measure(self, circuit: stim.Circuit, targets: List[int], basis: str = "Z") -> None:
        append_anti_basis_error(circuit, targets, self.before_measure_flip_probability, basis)
        circuit.append_operation("M" + basis, targets)

    def append_reset(self, circuit: stim.Circuit, targets: List[int], basis: str = "Z") -> None:
        circuit.append_operation("R" + basis, targets)
        append_anti_basis_error(circuit, targets, self.after_reset_flip_probability, basis)



#====================================================================================================
# SEZIONE: geometry.py
#====================================================================================================

"""Geometry: struttura topologica del codice qLDPC (HGP) e del suo codice di trasporto, l'Unrotated Surface Code (USC, anch'esso un HGP con k_usc=1)."""



# ══════════════════════════════════════════════════════════════════════════════
# 2. GEOMETRY
# Descrive la struttura topologica del codice qLDPC (HGP) e del codice ancilla
# Unrotated Surface Code (USC), inclusi qubit dati, ancilla di misura, link
# stabilizer, operatori logici e mapping per il gate CZ trasversale.
# ══════════════════════════════════════════════════════════════════════════════

class Geometry:

    def __init__(self):

        # ── qLDPC (HGP) ──────────────────────────────────────────────────────

        # Dizionario coordinata -> indice qubit data (0, n*n + r*r - 1)
        self.data_labels: Dict[Tuple[float, float], int] = {}
        # Dizionario coordinata -> indice qubit di misura (0, 2*n*r - 1)
        self.measure_labels: Dict[Tuple[float, float], int] = {}

        # Dizionario indice qubit data (0, n*n + r*r - 1) -> coordinata
        self.data_positions: Dict[int, Tuple[float, float]] = {}
        # Dizionario indice qubit di misura (0, 2*n*r - 1) -> coordinata
        self.measure_positions: Dict[int, Tuple[float, float]] = {}

        # Dizionario indice qubit di misura z (0, n*r - 1) -> coordinata
        self.measure_z_positions: Dict[int, Tuple[float, float]] = {}
        # Dizionario indice qubit di misura x (0, n*r - 1)-> coordinata
        self.measure_x_positions: Dict[int, Tuple[float, float]] = {}

        # Dizionario coordinata -> indice qubit di misura z (0, n*r -1)
        self.measure_z_labels: Dict[Tuple[float, float], int] = {}
        # Dizionario coordinata -> indice qubit di misura x (0, n*r -1)
        self.measure_x_labels: Dict[Tuple[float, float], int] = {}

        # Collegamenti tra qubit di misura x (0, n*r -1) e qubit di dati (0, n*n + r*r - 1)
        self.measure_x_links: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
        # Collegamenti tra qubit di misura z e qubit di dati (0, n*n + r*r - 1)
        self.measure_z_links: Dict[int, List[Tuple[int, str]]] = defaultdict(list)

        # Collegamenti di un data qubit a tutti gli stabilizers X che ci interagiscono
        self.data_x_links: Dict[int, List[int]] = defaultdict(list)
        # Collegamenti di un data qubit a tutti gli stabilizers Z che ci interagiscono
        self.data_z_links: Dict[int, List[int]] = defaultdict(list)

        # Parametri del codice
        self.n: int          # dimensione matrice H (n x n circolante)
        self.k: int          # parametro di shift di H
        self.r: int          # r = n - k
        self.h: np.ndarray   # matrice di parita` classica
        self.distance: int   # distanza del codice LDPC

        # Parametri di individualizzazione del qubit logico q_l
        self.q_1: int
        self.q_2: int

        # Forma delle soluzioni (kernel di H)
        self.kernel: List[np.ndarray] = []

        # Rappresentazioni disgiunte dell'operatore logico X
        self.x_logical_representations: List[List[int]] = []
        # Rappresentazioni disgiunte dell'operatore logico Z
        self.z_logical_representations: List[List[int]] = []

        # ── Unrotated Surface Code (USC) ──────────────────────────────────────
        # Costruito via hypergraph_product della matrice di controllo del
        # codice a ripetizione classica (k_usc=1): stessa costruzione della
        # LDPC (Sezione B) applicata con k_usc=1, che elimina ogni k-link.
        # A differenza del vecchio RSC (un'unica scacchiera d x d), USC ha
        # due sottoreticoli: principale (usc_n x usc_n) e secondario
        # (usc_r x usc_r).

        self.usc_data_labels: Dict[Tuple[float, float], int] = {}
        self.usc_measure_labels: Dict[Tuple[float, float], int] = {}

        self.usc_data_positions: Dict[int, Tuple[float, float]] = {}
        self.usc_measure_positions: Dict[int, Tuple[float, float]] = {}

        self.usc_measure_z_positions: Dict[int, Tuple[float, float]] = {}
        self.usc_measure_x_positions: Dict[int, Tuple[float, float]] = {}

        self.usc_measure_z_labels: Dict[Tuple[float, float], int] = {}
        self.usc_measure_x_labels: Dict[Tuple[float, float], int] = {}

        self.usc_measure_x_links: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
        self.usc_measure_z_links: Dict[int, List[Tuple[int, str]]] = defaultdict(list)

        self.usc_data_x_links: Dict[int, List[int]] = defaultdict(list)
        self.usc_data_z_links: Dict[int, List[int]] = defaultdict(list)

        # Dimensioni del reticolo USC (HGP con k_usc=1)
        self.usc_n: int
        self.usc_r: int
        self.usc_h: np.ndarray
        # Offset y dell'asse di fold (y = x + n_usc_fold)
        self.n_usc_fold: int = 0

        # ── Mapping gate trasversale USC <-> LDPC ─────────────────────────────
        # Solo CZ: questo protocollo teletrasporta solo Z-bar (nessun CNOT/
        # X-bar in gioco, a differenza di Y-rotation/XY-rotation).

        # Qubit data USC (riga) -> lista qubit data LDPC (rappresentazioni logiche Z) per il CZ
        self.cz_data_usc_to_ldpc: Dict[int, List[int]] = defaultdict(list)
        # Qubit data LDPC (rappr. logica Z) -> qubit data USC che lo controlla nel CZ
        self.cz_data_ldpc_to_usc: Dict[int, int] = {}

        # Coppie (control, target) dei data qubit nel gate S fold-transversal
        # (solo reticolo PRINCIPALE di USC: il fold agisce dove vive il
        # supporto dell'operatore logico, il secondario resta intatto).
        self.S_gate_control_target_pairs: List[Tuple[int, int]] = []
        # Data qubit singoli (diagonale) nel gate S fold-transversal
        self.S_gate_single: List[int] = []
        # Ancelle sulla diagonale (se esistono): ricevono S_DAG
        self.S_gate_ancilla_single: List[int] = []

        # Coppie di ancelle (X, Z) specchiate dalla riflessione anti-diagonale.
        # A differenza della vecchia scacchiera RSC (dove il mirror mappava
        # X->X e Z->Z), su USC la stessa riflessione mappa OGNI ancilla X
        # nella posizione di un'ancilla Z (auto-dualita` stelle/plaquette
        # dello unrotated surface code sotto trasposizione) -- quindi qui
        # le coppie sono sempre cross-tipo (x_ancilla, z_ancilla).
        self.S_gate_ancilla_pairs: List[Tuple[int, int]] = []

        # Placchetta X USC -> combinazione di Z-stab nativi USC che ne
        # riproduce il residuo Y/Z dopo il gate S interno (round post-S).
        self.s_gate_measure_x_to_z: Dict[int, List[int]] = defaultdict(list)

        # F.3-equivalente: placchetta X USC <-> combo Z-stab nativi LDPC,
        # chiusura finale (post gate-S-interno + CZ verso LDPC).
        self.cz_measure_x_usc_to_z_ldpc: Dict[int, List[int]] = defaultdict(list)
        # F.2-equivalente ("al contrario"): X-stab nativo LDPC <-> combo
        # Z-stab nativi USC, stessa chiusura finale.
        self.cz_measure_x_ldpc_to_z_usc: Dict[int, List[int]] = defaultdict(list)

    # --------------------------------------------------------------------------
    @classmethod
    def from_matrix(cls, n: int, k: int, q_l: int, layout: str = 'grid'):
        """
        Costruisce la geometria completa a partire dai parametri del codice HGP.

        Fasi:
          A. Calcolo distanza del codice
          B. Reticolo LDPC (dati + ancilla X/Z) e link stabilizer
          C. Operatori logici X-bar, Z-bar (rappresentazioni disgiunte)
          D. Reticolo USC (Unrotated Surface Code, HGP k_usc=1) (d = distanza LDPC)
          E. Mapping CZ trasversale USC <-> LDPC (+ fan-out secondario)
          F. Gate S fold-transversal (coppie + qubit singoli)
          G. Cross-correlazioni stabilizer per detector post-CZ
        """
        obj = cls()
        h = matrix_generator(n, k)
        obj.h = h
        r = n - k
        obj.r = r
        obj.n = n
        obj.k = k

        # ── A. Distanza del codice ───────────────────────────────────────────
        if (k % 2 == 0):
            s = int(n / (k**2 - 1))

            if (n % (k**2 - 1) == 0):
                obj.distance = int(s * (k**2 + 6 * k - 8) / 4)
            elif ((n - k) % (k**2 - 1) == 0):
                obj.distance = int(s * (k**2 + 6 * k - 8) / 4) + 1
            else:
                raise ValueError("n e k non garantiscono la stessa lunghezza degli operatori.")

        elif (k % 2 != 0):
            s = int(n / (k**2 - k + 1))

            if (n % (k**2 - k + 1) == 0):
                obj.distance = int(s * (k**2 + 4 * k - 5) / 4)
            elif ((n - k) % (k**2 - k + 1) == 0):
                obj.distance = int(s * (k**2 + 4 * k - 5) / 4) + 1
            else:
                raise ValueError("n e k non garantiscono la stessa lunghezza degli operatori.")

        # ── B. Reticolo LDPC ─────────────────────────────────────────────────

        # Reticolo principale (n x n)
        for i in range(n):
            for j in range(n):
                idx = i * n + j
                x = j
                y = n - 1 - i
                obj.data_positions[idx] = (x, y)
                obj.data_labels[(x, y)] = idx

        # Reticolo secondario (r x r)
        for i in range(r):
            for j in range(r):
                idx = n * n + i * r + j
                x = j + 0.5
                y = n - 1.5 - i
                obj.data_positions[idx] = (x, y)
                obj.data_labels[(x, y)] = idx

        # Qubit di misura.
        # I qubit di misura sono indicizzati secondo l'ordine delle righe della
        # matrice HGP: i primi n*r derivano dalle righe di H_x, i secondi n*r da H_z.

        # X stabilizers measure qubits
        for i in range(r):
            for j in range(n):
                idx = i * n + j
                x = j
                y = n - 1.5 - i
                obj.measure_positions[idx] = (x, y)
                obj.measure_x_positions[idx] = (x, y)
                obj.measure_labels[(x, y)] = idx
                obj.measure_x_labels[(x, y)] = idx

        # Z stabilizers measure qubits
        for i in range(n):
            for j in range(r):
                idx = n * r + i * r + j
                x = j + 0.5
                y = n - 1 - i
                obj.measure_positions[idx] = (x, y)
                obj.measure_z_positions[idx - n * r] = (x, y)
                obj.measure_labels[(x, y)] = idx
                obj.measure_z_labels[(x, y)] = idx

        Hq = hypergraph_product(h)
        # Hq[0] = Hx ,  Hq[1] = Hz

        # Links measure qubits - data qubits
        for i in range(n * r):
            for j in range(n * n + r * r):

                if (Hq[0][i, j] == 1):
                    dx = obj.data_positions[j][0] - obj.measure_x_positions[i][0]
                    dy = obj.data_positions[j][1] - obj.measure_x_positions[i][1]

                    if (dx == 0 and dy == 0.5): obj.measure_x_links[i].append((j, 'up'))
                    elif (dx == 0 and dy == -0.5): obj.measure_x_links[i].append((j, 'down'))
                    elif (dx == 0 and dy == -k + 0.5): obj.measure_x_links[i].append((j, 'k-down'))
                    elif (dx == 0.5 and dy == 0): obj.measure_x_links[i].append((j, 'right'))
                    elif (dx == -0.5 and dy == 0): obj.measure_x_links[i].append((j, 'left'))
                    elif (dx == -k + 0.5 and dy == 0): obj.measure_x_links[i].append((j, 'k-left'))

                if (Hq[1][i, j] == 1):
                    dx = obj.data_positions[j][0] - obj.measure_z_positions[i][0]
                    dy = obj.data_positions[j][1] - obj.measure_z_positions[i][1]

                    if (dx == 0 and dy == 0.5): obj.measure_z_links[i].append((j, 'up'))
                    elif (dx == 0 and dy == k - 0.5): obj.measure_z_links[i].append((j, 'k-up'))
                    elif (dx == 0 and dy == -0.5): obj.measure_z_links[i].append((j, 'down'))
                    elif (dx == 0.5 and dy == 0): obj.measure_z_links[i].append((j, 'right'))
                    elif (dx == k - 0.5 and dy == 0): obj.measure_z_links[i].append((j, 'k-right'))
                    elif (dx == -0.5 and dy == 0): obj.measure_z_links[i].append((j, 'left'))

                else:
                    continue

        # Linking data qubit con i loro diversi stabilizers
        for data in range(n * n + r * r):
            for measure in range(n * r):
                for tuple in obj.measure_x_links[measure]:
                    if (data == tuple[0]):
                        if (measure not in obj.data_x_links[data]):
                            obj.data_x_links[data].append(measure)

                for tuple in obj.measure_z_links[measure]:
                    for tuple in obj.measure_z_links[measure]:
                        if (data == tuple[0]):
                            if (measure not in obj.data_z_links[data]):
                                obj.data_z_links[data].append(measure)

        # ── C. Operatori logici X-bar e Z-bar ────────────────────────────────

        # Calcolo le rappresentazioni degli operatori logici X e Z del qubit logico q_l
        GF2 = galois.GF(2)
        H = GF2(h)
        ker = H.null_space()

        kernel_list = [np.array(ker[i]) for i in range(ker.shape[0])]
        obj.kernel = kernel_list

        # Parametri di individualizzazione del qubit logico (riga q_1, colonna q_2)
        q_1 = int(q_l / k)
        q_2 = q_l % k
        obj.q_1 = q_1
        obj.q_2 = q_2

        obj.x_logical_representations = X_disjoint_representations(H, logicalX_indices(ker[q_2], q_1))
        obj.z_logical_representations = Z_disjoint_representations(H, logicalZ_indices(ker[q_1], q_2))

        # ── D. Reticolo USC (Unrotated Surface Code, HGP con k_usc=1) ────────
        # Il surface code standard e` un caso particolare di codice HGP: la
        # matrice di controllo del codice a ripetizione classica (k_usc=1),
        # applicata via hypergraph_product a se stessa, da` esattamente lo
        # unrotated/Kitaev surface code (nessun k-link possibile per
        # costruzione, essendo k_usc=1). Stessa identica costruzione della
        # Sezione B (reticolo LDPC), qui applicata con n_usc = distanza LDPC,
        # k_usc = 1.
        usc_n = obj.distance
        k_usc = 1
        usc_r = usc_n - k_usc
        h_usc = matrix_generator(usc_n, k_usc)
        obj.usc_n = usc_n
        obj.usc_r = usc_r
        obj.usc_h = h_usc

        # Offset y: stesso gap verticale sopra LDPC gia` usato per il vecchio RSC.
        y_off_usc = 1

        # Reticolo principale USC (usc_n x usc_n)
        for i in range(usc_n):
            for j in range(usc_n):
                idx = i * usc_n + j
                x = j
                y = n + y_off_usc + (usc_n - 1 - i)
                obj.usc_data_positions[idx] = (x, y)
                obj.usc_data_labels[(x, y)] = idx

        # Reticolo secondario USC (usc_r x usc_r), sfalsato di mezzo passo
        for i in range(usc_r):
            for j in range(usc_r):
                idx = usc_n * usc_n + i * usc_r + j
                x = j + 0.5
                y = n + y_off_usc + (usc_n - 1.5 - i)
                obj.usc_data_positions[idx] = (x, y)
                obj.usc_data_labels[(x, y)] = idx

        # Qubit di misura X USC (usc_r x usc_n)
        for i in range(usc_r):
            for j in range(usc_n):
                idx = i * usc_n + j
                x = j
                y = n + y_off_usc + (usc_n - 1.5 - i)
                obj.usc_measure_positions[idx] = (x, y)
                obj.usc_measure_x_positions[idx] = (x, y)
                obj.usc_measure_labels[(x, y)] = idx
                obj.usc_measure_x_labels[(x, y)] = idx

        # Qubit di misura Z USC (usc_n x usc_r)
        for i in range(usc_n):
            for j in range(usc_r):
                idx = usc_n * usc_r + i * usc_r + j
                x = j + 0.5
                y = n + y_off_usc + (usc_n - 1 - i)
                obj.usc_measure_positions[idx] = (x, y)
                obj.usc_measure_z_positions[idx - usc_n * usc_r] = (x, y)
                obj.usc_measure_labels[(x, y)] = idx
                obj.usc_measure_z_labels[(x, y)] = idx - usc_n * usc_r

        Hq_usc = hypergraph_product(h_usc)
        # Hq_usc[0] = Hx_usc , Hq_usc[1] = Hz_usc

        # Link ancelle di misura <-> data qubit USC: solo up/down/left/right,
        # essendo k_usc=1 (nessun link k- possibile per costruzione) -- a
        # differenza del vecchio RSC, qui NON ci sono link diagonali
        # NE/NW/SE/SW: la topologia e` quella "a croce" standard dell'HGP.
        for i in range(usc_n * usc_r):
            for j in range(usc_n * usc_n + usc_r * usc_r):

                if (Hq_usc[0][i, j] == 1):
                    dx = obj.usc_data_positions[j][0] - obj.usc_measure_x_positions[i][0]
                    dy = obj.usc_data_positions[j][1] - obj.usc_measure_x_positions[i][1]

                    if (dx == 0 and dy == 0.5): obj.usc_measure_x_links[i].append((j, 'up'))
                    elif (dx == 0 and dy == -0.5): obj.usc_measure_x_links[i].append((j, 'down'))
                    elif (dx == 0.5 and dy == 0): obj.usc_measure_x_links[i].append((j, 'right'))
                    elif (dx == -0.5 and dy == 0): obj.usc_measure_x_links[i].append((j, 'left'))

                if (Hq_usc[1][i, j] == 1):
                    dx = obj.usc_data_positions[j][0] - obj.usc_measure_z_positions[i][0]
                    dy = obj.usc_data_positions[j][1] - obj.usc_measure_z_positions[i][1]

                    if (dx == 0 and dy == 0.5): obj.usc_measure_z_links[i].append((j, 'up'))
                    elif (dx == 0 and dy == -0.5): obj.usc_measure_z_links[i].append((j, 'down'))
                    elif (dx == 0.5 and dy == 0): obj.usc_measure_z_links[i].append((j, 'right'))
                    elif (dx == -0.5 and dy == 0): obj.usc_measure_z_links[i].append((j, 'left'))

        # Linking data qubit USC con i loro stabilizers (associazione inversa)
        for data in range(usc_n * usc_n + usc_r * usc_r):
            for measure in range(usc_n * usc_r):
                for x_link in obj.usc_measure_x_links[measure]:
                    if (data == x_link[0]):
                        if (measure not in obj.usc_data_x_links[data]):
                            obj.usc_data_x_links[data].append(measure)

                for z_link in obj.usc_measure_z_links[measure]:
                    if (data == z_link[0]):
                        if (measure not in obj.usc_data_z_links[data]):
                            obj.usc_data_z_links[data].append(measure)


        # ── E. Mapping CZ trasversale USC <-> LDPC ───────────────────────────
        # Ogni riga i del reticolo PRINCIPALE di USC viene associata alla
        # i-esima rappresentazione disgiunta di Z-bar (gate CZ) del codice
        # LDPC -- stessa identica logica di Sezione E.1 in Y-rotation/
        # XY-rotation. Solo CZ: la S-state e` generata direttamente su USC
        # (fold-trasversale, Sezione F) e trasferita al LDPC con un singolo
        # CZ (cz_usc_lpdc), senza alcun passaggio di gauge-fixing.
        if (obj.distance != len(obj.z_logical_representations)):
            raise ValueError("La distanza del codice LPDC non corrisponde al numero di rappresentazioni dell'operatore logico.")

        for i in range(obj.distance):
            for j in range(obj.distance):
                for l in range(int(len(obj.z_logical_representations[i]) / usc_n)):
                    obj.cz_data_usc_to_ldpc[i * usc_n + j].append(obj.z_logical_representations[i][j + usc_n * l])

        # Ad ogni qubit data LDPC associo il qubit USC che lo controlla nel CZ
        for repr in obj.z_logical_representations:
            for q in repr:
                for usc_q in range(usc_n * usc_n):
                    if (q in obj.cz_data_usc_to_ldpc[usc_q]):
                        obj.cz_data_ldpc_to_usc[q] = usc_q

        obj.cz_data_ldpc_to_usc = dict(sorted(obj.cz_data_ldpc_to_usc.items()))

        # ── F. Gate S fold-transversal (coppie CZ + qubit singoli) ───────────
        # Stessa riflessione anti-diagonale della vecchia costruzione RSC
        # (che qui coincide esattamente, essendo la formula coordinata di
        # USC "x=j, y=y_off_usc+n+usc_n-1-i" identica in forma a quella che
        # usava il RSC): asse  y = x + (n + y_off_usc). Mirror di (x, y):
        # (y - (n+y_off_usc), x + (n+y_off_usc)). Verificato numericamente che
        # la STESSA formula si applica correttamente anche al reticolo
        # SECONDARIO (coordinate semi-intere su entrambi gli assi, mappano
        # su altre posizioni secondarie): senza il secondario, il residuo
        # Y/Z di alcune placchette X non e` riproducibile da nessuna
        # combinazione di Z-stab nativi USC (trascinano sempre un bit
        # secondario spurio) -- il fold deve quindi coprire TUTTO il
        # reticolo dati (principale + secondario).
        n_eff = n + y_off_usc
        obj.n_usc_fold = n_eff

        for idx, (x, y) in obj.usc_data_positions.items():
            mirror = (y - n_eff, x + n_eff)
            if y > x + n_eff:
                # lato sopra l'asse -> controllo, accoppiato col suo specchio
                obj.S_gate_control_target_pairs.append((idx, obj.usc_data_labels[mirror]))
            elif y == x + n_eff:
                # punto fisso sull'asse -> gate S singolo
                obj.S_gate_single.append(idx)
            # y < x + n_eff: lato sotto l'asse -> e` gia` il target di una coppia, si salta

        # Ancelle sulla diagonale (se esistono) -> ricevono S_DAG. A
        # differenza del vecchio RSC, qui NON ci aspettiamo fixed point tra
        # le ancille: le coordinate X (x intero, y semi-intero) e Z (x
        # semi-intero, y intero) sono per costruzione disgiunte, quindi
        # un'ancilla non puo` mai coincidere col proprio specchio -- calcolato
        # comunque esplicitamente, non assunto.
        for q, (x, y) in obj.usc_measure_x_positions.items():
            if y == x + n_eff:
                obj.S_gate_ancilla_single.append(q)
        for q, (x, y) in obj.usc_measure_z_positions.items():
            if y == x + n_eff:
                obj.S_gate_ancilla_single.append(q)

        if obj.S_gate_ancilla_single:
            # Non dovrebbe mai accadere (coordinate X/Z disgiunte per
            # costruzione, vedi sopra) -- se succede per qualche (n, k) non
            # ancora visto, la lista mescolerebbe indici locali X e Z senza
            # modo di distinguerli: meglio fallire rumorosamente che applicare
            # silenziosamente S_DAG al qubit sbagliato.
            raise RuntimeError(
                "Punto fisso su ancilla X/Z rilevato per questo (n, k): "
                "S_gate_ancilla_single mescolerebbe indici locali X e Z "
                "ambigui (caso non gestito, mai osservato finora)."
            )

        # Coppie di ancelle (X, Z) specchiate dalla riflessione: la stessa
        # auto-dualita` stelle/plaquette dello unrotated surface code fa si`
        # che il mirror di un'ancilla X cada SEMPRE su una posizione di
        # ancilla Z (verificato numericamente per n=5,k=2: 0/6 ancille X
        # mappano su un'altra ancilla X). Ogni coppia riceve un CZ durante
        # l'S-gate, analogo a S_gate_x/z_ancilla_pairs del vecchio RSC ma
        # cross-tipo invece che stesso-tipo.
        seen_xz = set()
        for q, (x, y) in obj.usc_measure_x_positions.items():
            if q in seen_xz:
                continue
            mirror = (y - n_eff, x + n_eff)
            if mirror in obj.usc_measure_z_labels:
                m = obj.usc_measure_z_labels[mirror]
                obj.S_gate_ancilla_pairs.append((q, m))
                seen_xz.add(q)

        # ── G. Cross-correlazioni stabilizer per detector post-CZ ────────────
        # Da derivare dopo aver esaminato il gate S fold-trasversale su USC
        # (Sezione F sopra) e il round finale che applica il CZ verso LDPC:
        # serve capire esattamente cosa il detector confronta round-per-round
        # prima di poter scrivere la correlazione giusta (stessa disciplina
        # "marginale vs cumulativo" e "verifica, non assumere" gia` applicata
        # in Y-rotation/XY-rotation). Placeholder per ora.

        # Helper condiviso: risoluzione lineare su GF(2) (basi XOR, polinomiale),
        # stessa implementazione riusata da Y-rotation/XY-rotation.
        def solve_gf2_combo(stab_vectors: Dict[int, np.ndarray], vec_target: np.ndarray) -> List[int]:
            def to_int(vec: np.ndarray) -> int:
                v = 0
                for i, bit in enumerate(vec):
                    if bit:
                        v |= (1 << i)
                return v

            basis: Dict[int, Tuple[int, frozenset]] = {}

            def reduce_vec(vec_int: int, combo: frozenset):
                while vec_int:
                    lead = vec_int.bit_length() - 1
                    if lead in basis:
                        bvec, bcombo = basis[lead]
                        vec_int ^= bvec
                        combo = combo ^ bcombo
                    else:
                        return vec_int, combo, lead
                return vec_int, combo, None

            for key, vec in stab_vectors.items():
                vec_int = to_int(vec)
                reduced, combo, lead = reduce_vec(vec_int, frozenset({key}))
                if reduced != 0:
                    assert lead is not None  # reduced != 0 => reduce_vec returned via the "else" branch, where lead is always a real int
                    basis[lead] = (reduced, combo)

            target_int = to_int(vec_target)
            reduced, combo, _ = reduce_vec(target_int, frozenset())
            if reduced != 0:
                return []
            return sorted(combo)

        # G — Correlazione del gate S interno (round dopo il gate S) ─────────
        # Il CZ interno (Sezione F, tra le coppie data specchiate) insieme al
        # gate S fisico sui punti fissi mescolano X e Z ALL'INTERNO di USC
        # stesso. Le CZ e le S_DAG sulle ANCILLE (Sezione F) agiscono su
        # ancille appena resettate a |0> subito prima (dall'ultimo
        # usc_qec_round) -- CZ|00>=|00>, S_DAG|0>=|0>: logicamente inerti,
        # mantenute solo per rilevare errori fisici realistici sull'ancilla;
        # non contribuiscono al calcolo del tableau qui sotto, che riguarda
        # solo i DATA qubit (CZ sulle coppie + S sui punti fissi).
        Nd_usc_full = len(obj.usc_data_positions)

        s_gate_data_circuit = stim.Circuit()
        s_gate_data_circuit.append_operation("I", [Nd_usc_full - 1])
        for control, target in obj.S_gate_control_target_pairs:
            s_gate_data_circuit.append_operation("CZ", [control, target])
        for q in obj.S_gate_single:
            s_gate_data_circuit.append_operation("S", [q])
        s_gate_tableau = s_gate_data_circuit.to_tableau(ignore_noise=True)

        usc_zstab_vectors: Dict[int, np.ndarray] = {}
        for stab_z_usc, links in obj.usc_measure_z_links.items():
            vec = np.zeros(Nd_usc_full, dtype=int)
            for d, _ in links:
                vec[d] = 1
            usc_zstab_vectors[stab_z_usc] = vec

        for stab_x_usc, links in obj.usc_measure_x_links.items():
            data = [d for d, _ in links]
            ps = stim.PauliString(Nd_usc_full)
            for d in data:
                ps[d] = 'X'
            out = s_gate_tableau(ps)

            target = np.zeros(Nd_usc_full, dtype=int)
            for q in range(Nd_usc_full):
                if out[q] in (2, 3):   # Y o Z (stim: 1=X,2=Y,3=Z)
                    target[q] = 1

            combo = solve_gf2_combo(usc_zstab_vectors, target)
            obj.s_gate_measure_x_to_z[stab_x_usc] = combo

            full = np.zeros(Nd_usc_full, dtype=int)
            for kk in combo:
                full ^= usc_zstab_vectors[kk]
            if not np.array_equal(full, target):
                raise RuntimeError(
                    f"Gate S interno: la placchetta X USC {stab_x_usc} richiede "
                    "una combinazione di Z-stab nativi non riproducibile "
                    "(caso non gestito per questo (n, k))."
                )

        # ── G-secondario — Fan-out del CZ USC->LDPC sul reticolo SECONDARIO ──
        # La Sezione E ha popolato cz_data_usc_to_ldpc solo per il reticolo
        # PRINCIPALE di USC (indici 0..usc_n*usc_n-1): i qubit SECONDARI di
        # USC fanno comunque parte del supporto nativo delle placchette X di
        # USC (Sezione D), quindi senza un collegamento fisico verso LDPC la
        # loro misura resterebbe scorrelata da qualunque cosa succeda su
        # LDPC. Stessa identica logica di fan-out di Y-rotation (Sezione
        # E.2/E.3): per ogni placchetta X di USC, dopo il gate S interno
        # (Sezione F) + il CZ verso LDPC (solo principale per ora), il
        # residuo Y/Z sul PRINCIPALE di LDPC individua un'UNICA combinazione
        # di Z-stab nativi LDPC (rango pieno sul principale) — quella
        # combinazione richiede un preciso pattern sul reticolo SECONDARIO di
        # LDPC (effetto collaterale della propria definizione, non scelto da
        # noi), riprodotto collegando via CZ (fan-out: un qubit secondario
        # USC puo` avere piu` bersagli) i qubit secondari di USC coinvolti in
        # quella placchetta.
        Nd_ldpc = len(obj.data_positions)
        total_q = Nd_ldpc + Nd_usc_full

        def usc_global(local: int) -> int:
            return Nd_ldpc + local

        ldpc_zstab_vectors: Dict[int, np.ndarray] = {}
        for stab_z, links in obj.measure_z_links.items():
            vec = np.zeros(Nd_ldpc, dtype=int)
            for d, _ in links:
                vec[d] = 1
            ldpc_zstab_vectors[stab_z] = vec
        ldpc_zstab_princ = {k: v[:n * n] for k, v in ldpc_zstab_vectors.items()}

        # Tableau di "prima passata": gate S interno (gia` completo, principale
        # + secondario) seguito dal CZ verso LDPC (ancora solo principale).
        prep_circuit = stim.Circuit()
        prep_circuit.append_operation("I", [total_q - 1])
        for control, target in obj.S_gate_control_target_pairs:
            prep_circuit.append_operation("CZ", [usc_global(control), usc_global(target)])
        for q in obj.S_gate_single:
            prep_circuit.append_operation("S", [usc_global(q)])
        for usc_q_, ldpc_targets in obj.cz_data_usc_to_ldpc.items():
            for ldpc_q_ in ldpc_targets:
                prep_circuit.append_operation("CZ", [usc_global(usc_q_), ldpc_q_])
        prep_tableau = prep_circuit.to_tableau(ignore_noise=True)

        plaquette_secondary_usc: Dict[int, List[int]] = {}
        plaquette_req_secondary_z: Dict[int, np.ndarray] = {}
        for stab_x_usc, links in obj.usc_measure_x_links.items():
            data = [d for d, _ in links]
            plaquette_secondary_usc[stab_x_usc] = [d for d in data if d >= usc_n * usc_n]

            ps = stim.PauliString(total_q)
            for d in data:
                ps[usc_global(d)] = 'X'
            out = prep_tableau(ps)

            zprinc = np.zeros(n * n, dtype=int)
            for q in range(n * n):
                if out[q] in (2, 3):   # Y o Z (stim: 1=X,2=Y,3=Z)
                    zprinc[q] = 1

            combo = solve_gf2_combo(ldpc_zstab_princ, zprinc)

            full = np.zeros(Nd_ldpc, dtype=int)
            for kk in combo:
                full ^= ldpc_zstab_vectors[kk]
            plaquette_req_secondary_z[stab_x_usc] = full[n * n:]

        # Matrice di incidenza: quali placchette X di USC toccano quale qubit
        # secondario di USC (proprieta` nativa di USC, indipendente dal gate).
        usc_secondary_qubits = sorted({q for secs in plaquette_secondary_usc.values() for q in secs})
        plaquette_ids = sorted(plaquette_secondary_usc.keys())
        incidence: Dict[int, np.ndarray] = {
            u: np.array([1 if u in plaquette_secondary_usc[p] else 0 for p in plaquette_ids])
            for u in usc_secondary_qubits
        }

        # Per ciascun bit del reticolo secondario di LDPC, risolvo quali qubit
        # secondari di USC vanno collegati li` (via CZ, fan-out) perche' la
        # combinazione delle placchette coinvolte riproduca il pattern
        # richiesto — stesso helper GF(2), applicato bit per bit.
        for t in range(r * r):
            target_bit = np.array([plaquette_req_secondary_z[p][t] for p in plaquette_ids])
            if not target_bit.any():
                continue
            sol = solve_gf2_combo(incidence, target_bit)
            for u in sol:
                obj.cz_data_usc_to_ldpc[u].append(n * n + t)

        # ── G' — Correlazione della teletrasportazione finale (gate S interno
        # + CZ verso LDPC) ────────────────────────────────────────────────
        # Stessa logica di F.3/F.2 in Y-rotation: tableau cumulativo (gate S
        # interno su USC, poi CZ USC->LDPC coi mapping ormai definitivi),
        # propagazione di Heisenberg di ogni placchetta X USC (F.3) e di ogni
        # X-stab nativo LDPC (F.2, "al contrario"). Nd_ldpc/total_q/usc_global
        # e ldpc_zstab_vectors sono gia` stati definiti in G-secondario; il
        # tableau va pero` ricostruito da zero qui, perche' cz_data_usc_to_ldpc
        # e` appena stato completato col fan-out secondario (mai riusare un
        # tableau costruito prima di un fan-out).
        full_circuit = stim.Circuit()
        full_circuit.append_operation("I", [total_q - 1])
        for control, target in obj.S_gate_control_target_pairs:
            full_circuit.append_operation("CZ", [usc_global(control), usc_global(target)])
        for q in obj.S_gate_single:
            full_circuit.append_operation("S", [usc_global(q)])
        for usc_q, ldpc_targets in obj.cz_data_usc_to_ldpc.items():
            for ldpc_q in ldpc_targets:
                full_circuit.append_operation("CZ", [usc_global(usc_q), ldpc_q])
        full_tableau = full_circuit.to_tableau(ignore_noise=True)

        # F.3 — placchetta X USC -> combo Z-stab LDPC
        for stab_x_usc, links in obj.usc_measure_x_links.items():
            data = [d for d, _ in links]
            ps = stim.PauliString(total_q)
            for d in data:
                ps[usc_global(d)] = 'X'
            out = full_tableau(ps)

            target = np.zeros(Nd_ldpc, dtype=int)
            for q in range(Nd_ldpc):
                if out[q] in (2, 3):
                    target[q] = 1

            combo = solve_gf2_combo(ldpc_zstab_vectors, target)
            obj.cz_measure_x_usc_to_z_ldpc[stab_x_usc] = combo

            full = np.zeros(Nd_ldpc, dtype=int)
            for kk in combo:
                full ^= ldpc_zstab_vectors[kk]
            if not np.array_equal(full, target):
                raise RuntimeError(
                    f"F.3: la placchetta X USC {stab_x_usc} richiede una "
                    "combinazione di Z-stab LDPC non riproducibile (caso non "
                    "gestito per questo (n, k))."
                )

        # F.2 — X-stab nativo LDPC -> combo Z-stab USC (nessuna trasformazione
        # a monte: LDPC non e` mai target del gate S interno, e il CNOT non
        # esiste in questo protocollo -- solo il CZ finale agisce su LDPC).
        for stab_x, links in obj.measure_x_links.items():
            data = [d for d, _ in links]
            ps = stim.PauliString(total_q)
            for d in data:
                ps[d] = 'X'
            out = full_tableau(ps)

            target_usc = np.zeros(Nd_usc_full, dtype=int)
            for local in range(Nd_usc_full):
                if out[usc_global(local)] in (2, 3):
                    target_usc[local] = 1

            combo = solve_gf2_combo(usc_zstab_vectors, target_usc)
            obj.cz_measure_x_ldpc_to_z_usc[stab_x] = combo

            full = np.zeros(Nd_usc_full, dtype=int)
            for kk in combo:
                full ^= usc_zstab_vectors[kk]
            if not np.array_equal(full, target_usc):
                raise RuntimeError(
                    f"F.2: lo X-stab LDPC {stab_x} richiede una combinazione "
                    "di Z-stab USC non riproducibile (caso non gestito per "
                    "questo (n, k))."
                )

        return obj

    # ── Conversione indici locali -> indici globali stim ─────────────────────
    # Layout globale: [LDPC data | LDPC X anc | LDPC Z anc | USC data | USC X anc | USC Z anc]

    def index_measure_x_conversion(self, data_index: int) -> int:
        """Indice globale stim dell'ancilla X LDPC con indice locale data_index."""
        return data_index + len(self.data_positions)

    def index_measure_z_conversion(self, data_index: int) -> int:
        """Indice globale stim dell'ancilla Z LDPC con indice locale data_index."""
        return data_index + len(self.data_positions) + len(self.measure_x_positions)

    def index_usc_data_conversion(self, data_index: int) -> int:
        """Indice globale stim del qubit dati USC con indice locale data_index."""
        return data_index + len(self.data_positions) + len(self.measure_positions)

    def index_usc_measure_x_conversion(self, data_index: int) -> int:
        """Indice globale stim dell'ancilla X-stab USC con indice locale data_index."""
        return (data_index + len(self.data_positions) + len(self.measure_positions)
                + len(self.usc_data_positions))

    def index_usc_measure_z_conversion(self, data_index: int) -> int:
        """Indice globale stim dell'ancilla Z-stab USC con indice locale data_index."""
        return (data_index + len(self.data_positions) + len(self.measure_positions)
                + len(self.usc_data_positions) + len(self.usc_measure_x_positions))



#====================================================================================================
# SEZIONE: initialization.py
#====================================================================================================

"""code_generator: inizializzazione degli stati di LDPC e di USC."""



# ══════════════════════════════════════════════════════════════════════════════
# 4. CODE GENERATOR — INIZIALIZZAZIONE
# Stato iniziale:
#   - Qubit dati LDPC : |0>  (RZ)  (Z-memory: Z-stab LDPC deterministici a r0).
#     Il target del gate S va inizializzato in un autostato di Z_bar (non di
#     X_bar): S mappa X_bar -> Y_bar (ruotato, non misurabile con una singola
#     base) ma preserva Z_bar -> Z_bar esattamente, quindi Z_bar e` l'unico
#     osservabile che resta deterministico con un'unica misura finale.
#   - Qubit dati USC  : |+>  (RX)  (X-stab USC deterministici a r0). USC deve
#     restare in un autostato di X_bar prima del gate S interno, che lo
#     trasforma in |+i>_L = S|+>_L (stato ancilla per la CZ-teleportazione).
#   - Tutte le ancilla: |0>  (RZ; H applicato nella routine QEC se serve)
# ══════════════════════════════════════════════════════════════════════════════

def code_generator(geometry: Geometry, errors: CircuitParameters) -> stim.Circuit:
    circuit = stim.Circuit()

    # ── LDPC CODE ────────────────────────────────────────────────────────────

    # Disposizione dei qubit data
    for q, (x, y) in sorted(geometry.data_positions.items(), key=lambda item: (-item[1][1], item[1][0])):
        circuit.append_operation("QUBIT_COORDS", [q], [x, y])

    # Disposizione dei qubit misura x
    for q, (x, y) in sorted(geometry.measure_x_positions.items(), key=lambda item: (-item[1][1], item[1][0])):
        circuit.append_operation("QUBIT_COORDS", [geometry.index_measure_x_conversion(q)], [x, y])

    # Disposizione dei qubit misura z
    for q, (x, y) in sorted(geometry.measure_z_positions.items(), key=lambda item: (-item[1][1], item[1][0])):
        circuit.append_operation("QUBIT_COORDS", [geometry.index_measure_z_conversion(q)], [x, y])

    # Inizializzazione dei qubit data in |0>
    errors.append_reset(circuit, [q for q in geometry.data_positions.keys()], basis="X")  # |+>_L (S con S-dagger fold)
    # Inizializzazione dei qubit di misura X in |0>
    errors.append_reset(circuit, [geometry.index_measure_x_conversion(q) for q in geometry.measure_x_positions.keys()], basis="Z")
    # Inizializzazione dei qubit di misura Z in |0>
    errors.append_reset(circuit, [geometry.index_measure_z_conversion(q) for q in geometry.measure_z_positions.keys()], basis="Z")

    # ── USC CODE ───────────────────────────────────────────────────────────

    # Disposizione dei qubit data USC
    for q, (x, y) in sorted(geometry.usc_data_positions.items(), key=lambda item: (-item[1][1], item[1][0])):
        circuit.append_operation("QUBIT_COORDS", [geometry.index_usc_data_conversion(q)], [x, y])

    # Disposizione ancille X-stab USC
    for q, (x, y) in sorted(geometry.usc_measure_x_positions.items(), key=lambda item: (-item[1][1], item[1][0])):
        circuit.append_operation("QUBIT_COORDS", [geometry.index_usc_measure_x_conversion(q)], [x, y])
    # Disposizione ancille Z-stab USC
    for q, (x, y) in sorted(geometry.usc_measure_z_positions.items(), key=lambda item: (-item[1][1], item[1][0])):
        circuit.append_operation("QUBIT_COORDS", [geometry.index_usc_measure_z_conversion(q)], [x, y])

    # Inizializzazione dei qubit data USC in |+>
    errors.append_reset(circuit, [geometry.index_usc_data_conversion(q) for q in geometry.usc_data_positions.keys()], "X")

    # Ancille X-stab USC in |0>
    errors.append_reset(circuit, [geometry.index_usc_measure_x_conversion(q) for q in geometry.usc_measure_x_positions.keys()], basis="Z")
    # Ancille Z-stab USC in |0>
    errors.append_reset(circuit, [geometry.index_usc_measure_z_conversion(q) for q in geometry.usc_measure_z_positions.keys()], basis="Z")

    circuit.append_operation("TICK", [])

    return circuit



#====================================================================================================
# SEZIONE: ldpc_qec.py
#====================================================================================================

"""QEC del codice qLDPC: round di stabilizzatori e misura finale."""



# ══════════════════════════════════════════════════════════════════════════════
# 5. QEC LDPC
# Misura degli stabilizers del codice qLDPC e definizione dei detector.
# Ordine di misura per round: [NX_L stab X] poi [NZ_L stab Z].
# ══════════════════════════════════════════════════════════════════════════════

def ldpc_qec_round(geometry: Geometry, circuit: stim.Circuit, errors: CircuitParameters,
                   round: int, meas_per_inter_round: Optional[int] = None,
                   post_cz: bool = False) -> stim.Circuit:
    """
    Ciclo QEC LDPC.

    Parametri:
      round: indice del round.
      meas_per_inter_round: numero di misure fra il blocco LDPC corrente e il
        blocco USC del round precedente (tipicamente NXR+NZR = un round USC
        completo; 0 se non c'e` nulla in mezzo, es. round LDPC-only di memoria
        dopo la misura finale di USC).  Default: NXR+NZR.
      post_cz: se True, aggiunge la cross-correlation F.2 al detector X: un
        errore X su LDPC propaga (via il CZ trasversale) come Z su USC, quindi
        flippa SIA lo Z-stab USC pre-CZ SIA questo X-stab LDPC nativo
        (geometry.cz_measure_x_ldpc_to_z_usc).  Nessuna cross-correlation e`
        mai necessaria sul detector Z: il gate S interno di USC (Sezione F/G)
        e il CZ trasversale sono entrambi diagonali in base Z e non toccano
        mai il reticolo LDPC prima del CZ stesso, quindi il detector Z resta
        sempre un confronto puro round-corrente/round-precedente.
    """

    # ── Misuro Z-Stabilizers ──────────────────────────────────────────────────
    # I qubit di misura-Z sono i target dei CNOT e i dati sono i control.

    if (geometry.k > 1):
        # CNOT tra qubit misura-Z e qubit dati a k-UP
        for q in geometry.measure_z_links.keys():
            for link in geometry.measure_z_links[q]:
                if (link[1] == 'k-up'):
                    errors.append_CNOT_depolarization(circuit, [link[0], geometry.index_measure_z_conversion(q)])
        circuit.append_operation("TICK", [])

        # CNOT tra qubit di misura-Z e qubit dati a k-RIGHT
        for q in geometry.measure_z_links.keys():
            for link in geometry.measure_z_links[q]:
                if (link[1] == 'k-right'):
                    errors.append_CNOT_depolarization(circuit, [link[0], geometry.index_measure_z_conversion(q)])
        circuit.append_operation("TICK", [])

    # CNOT tra qubit di misura-Z e qubit dati DOWN
    for q in geometry.measure_z_links.keys():
        for link in geometry.measure_z_links[q]:
            if (link[1] == 'down'):
                errors.append_CNOT_depolarization(circuit, [link[0], geometry.index_measure_z_conversion(q)])
    circuit.append_operation("TICK", [])

    # CNOT tra qubit di misura-Z e qubit dati LEFT
    for q in geometry.measure_z_links.keys():
        for link in geometry.measure_z_links[q]:
            if (link[1] == 'left'):
                errors.append_CNOT_depolarization(circuit, [link[0], geometry.index_measure_z_conversion(q)])
    circuit.append_operation("TICK", [])

    # CNOT tra qubit di misura-Z e qubit dati UP
    for q in geometry.measure_z_links.keys():
        for link in geometry.measure_z_links[q]:
            if (link[1] == 'up'):
                errors.append_CNOT_depolarization(circuit, [link[0], geometry.index_measure_z_conversion(q)])
    circuit.append_operation("TICK", [])

    # CNOT tra qubit di misura-Z e qubit dati RIGHT
    for q in geometry.measure_z_links.keys():
        for link in geometry.measure_z_links[q]:
            if (link[1] == 'right'):
                errors.append_CNOT_depolarization(circuit, [link[0], geometry.index_measure_z_conversion(q)])
    circuit.append_operation("TICK", [])

    # ── Misuro X-Stabilizers ──────────────────────────────────────────────────
    # I qubit di misura-X sono i control e i dati sono i target.

    # Hadamard su tutti i qubit di misura-X
    for q in geometry.measure_x_positions.keys():
        circuit.append_operation("H", geometry.index_measure_x_conversion(q))
    circuit.append_operation("TICK", [])

    if (geometry.k > 1):
        # CNOT tra qubit misura-X e qubit dati k-DOWN
        for q in geometry.measure_x_links.keys():
            for link in geometry.measure_x_links[q]:
                if (link[1] == 'k-down'):
                    errors.append_CNOT_depolarization(circuit, [geometry.index_measure_x_conversion(q), link[0]])
        circuit.append_operation("TICK", [])

        # CNOT tra qubit misura-X e qubit dati k-LEFT
        for q in geometry.measure_x_links.keys():
            for link in geometry.measure_x_links[q]:
                if (link[1] == 'k-left'):
                    errors.append_CNOT_depolarization(circuit, [geometry.index_measure_x_conversion(q), link[0]])
        circuit.append_operation("TICK", [])

    # CNOT tra qubit misura-X e qubit dati UP
    for q in geometry.measure_x_links.keys():
        for link in geometry.measure_x_links[q]:
            if (link[1] == 'up'):
                errors.append_CNOT_depolarization(circuit, [geometry.index_measure_x_conversion(q), link[0]])
    circuit.append_operation("TICK", [])

    # CNOT tra qubit misura-X e qubit dati RIGHT
    for q in geometry.measure_x_links.keys():
        for link in geometry.measure_x_links[q]:
            if (link[1] == 'right'):
                errors.append_CNOT_depolarization(circuit, [geometry.index_measure_x_conversion(q), link[0]])
    circuit.append_operation("TICK", [])

    # CNOT tra qubit misura-X e qubit dati DOWN
    for q in geometry.measure_x_links.keys():
        for link in geometry.measure_x_links[q]:
            if (link[1] == 'down'):
                errors.append_CNOT_depolarization(circuit, [geometry.index_measure_x_conversion(q), link[0]])
    circuit.append_operation("TICK", [])

    # CNOT tra qubit misura-X e qubit dati LEFT
    for q in geometry.measure_x_links.keys():
        for link in geometry.measure_x_links[q]:
            if (link[1] == 'left'):
                errors.append_CNOT_depolarization(circuit, [geometry.index_measure_x_conversion(q), link[0]])
    circuit.append_operation("TICK", [])

    # Riapplico Hadamard su tutti i qubit di misura-X
    for q in geometry.measure_x_positions.keys():
        circuit.append_operation("H", geometry.index_measure_x_conversion(q))
    circuit.append_operation("TICK", [])

    # Misura degli stabilizers: prima X e poi Z
    errors.append_measure_reset(circuit, [geometry.index_measure_x_conversion(q) for q in geometry.measure_x_positions.keys()])
    errors.append_measure_reset(circuit, [geometry.index_measure_z_conversion(q) for q in geometry.measure_z_positions.keys()])

    # ── Detector ──────────────────────────────────────────────────────────────
    #
    # Conteggi delle misure:
    #   NX  = n. stabilizzatori X LDPC   NZ  = n. stabilizzatori Z LDPC
    #   NL  = NX + NZ  (ancilla LDPC per round)
    #   NXR = n. stab X USC              NZR = n. stab Z USC
    NX = len(geometry.measure_x_positions)
    NZ = len(geometry.measure_z_positions)
    NL = len(geometry.measure_positions)
    NXR = len(geometry.usc_measure_x_positions)
    NZR = len(geometry.usc_measure_z_positions)
    if meas_per_inter_round is None:
        meas_per_inter_round = NXR + NZR
    gap = meas_per_inter_round

    # ── Round 0 — init in |0>: SOLO Z-stab deterministici ─────────────────────
    if (round == 0):
        for q in geometry.measure_x_positions.keys():
            x, y = geometry.measure_x_positions[q]
            circuit.append_operation(
                "DETECTOR",
                [stim.target_rec(q - NL)],          # X stab, round 0 (ingresso |+>_L)
                [x, y, 0],
            )
        circuit.append_operation("TICK", [])

    # ── Round >= 1 — memoria: X + Z per-stab ──────────────────────────────────
    # Se post_cz=True: aggiungo la cross-correlation F.2 (Z-stab USC pre-CZ).
    else:
        for stab_x in geometry.measure_x_positions.keys():
            x, y = geometry.measure_x_positions[stab_x]
            corrente   = stim.target_rec(stab_x - NL)
            precedente = stim.target_rec(stab_x - 2 * NL - gap)
            targets = [corrente, precedente]
            if post_cz and stab_x in geometry.cz_measure_x_ldpc_to_z_usc:
                for stab_z_usc in geometry.cz_measure_x_ldpc_to_z_usc[stab_x]:
                    targets.append(stim.target_rec(stab_z_usc - 2 * NL - gap - NZR))
            circuit.append_operation("DETECTOR", targets, [x, y, round])

        for q in geometry.measure_z_positions.keys():
            x, y = geometry.measure_z_positions[q]
            corrente   = stim.target_rec(q - NZ)
            precedente = stim.target_rec(q - NL - gap - NZ)
            circuit.append_operation("DETECTOR", [corrente, precedente], [x, y, round])

    return circuit


def ldpc_code_final_measure(geometry: Geometry, circuit: stim.Circuit, errors: CircuitParameters, round: int) -> stim.Circuit:
    """
    Misura finale (distruttiva) dei qubit dati LDPC in base Z.

    Per ogni Z-stab LDPC: ricostruzione dal prodotto delle misure Z dei data
    nel suo supporto, confrontata con l'ancilla dell'ultimo round QEC.  Nessuna
    cross-correlation necessaria: sia il gate S interno di USC sia il CZ
    trasversale sono diagonali in base Z, quindi il reticolo LDPC non subisce
    mai contaminazione X/Y sul suo Z-stab durante l'intero protocollo.

    OBSERVABLE_INCLUDE(0) = rappresentazione 0 di Z_bar_LDPC, deterministica
    per costruzione: il gate S PRESERVA Z_bar (S Z S^dagger = Z), a differenza
    di X_bar (che S ruota in Y_bar, non misurabile con un'unica base di
    misura) -- non serve alcuna combinazione con la lettura di USC.
    """
    errors.append_measure(circuit, [q for q in geometry.data_positions.keys()], "Z")

    # Correggo nel caso limite in cui considero d=2 --> round = 2, nonostante devo fare almeno 3 round di QEC: (0,1,2)
    if (round == 2):
        round += 1

    Nd = len(geometry.data_positions)
    NZ = len(geometry.measure_z_positions)

    for q in geometry.measure_z_positions.keys():
        circuit.append_operation("DETECTOR",
                                 [stim.target_rec(link - Nd) for link, _ in geometry.measure_z_links[q]]
                                 + [stim.target_rec(q - NZ - Nd)],
                                 [geometry.measure_z_positions[q][0], geometry.measure_z_positions[q][1], round])

    circuit.append_operation("TICK", [])

    # OBSERVABLE_INCLUDE(0) = Z_bar_LDPC (rappresentazione 0)
    circuit.append_operation("OBSERVABLE_INCLUDE",
                 [stim.target_rec(q - Nd) for q in geometry.z_logical_representations[0]]
                             , 0)

    return circuit



#====================================================================================================
# SEZIONE: usc_qec.py
#====================================================================================================

"""QEC del codice USC (Unrotated Surface Code): round standard, gate S interno
fold-transversal, misura finale, CZ trasversale verso LDPC."""



# ══════════════════════════════════════════════════════════════════════════════
# 6. QEC USC (Unrotated Surface Code)
# usc_qec_round        : ciclo di QEC standard (misura X e Z ogni round)
# usc_internal_s_gate  : gate S fold-transversal, interno a USC (CZ + S/S_DAG)
# usc_code_final_measure : misura finale dei dati USC in base X
# Viene chiamato PRIMA di ldpc_qec_round nello stesso round.
# ══════════════════════════════════════════════════════════════════════════════

def usc_qec_round(geometry: Geometry, circuit: stim.Circuit, errors: CircuitParameters,
                   round: int, meas_per_inter_round: Optional[int] = None,
                   post_s_gate: bool = False) -> stim.Circuit:
    """
    Ciclo QEC USC (round 0 e 1, misura NON distruttiva di ancelle X e Z).
    Va chiamato PRIMA di ldpc_qec_round nello stesso round.

    Parametri:
      meas_per_inter_round: numero di misure fra questo round USC e il
        precedente round USC (tipicamente NX_L+NZ_L = un round LDPC completo).
        Default: NX_L+NZ_L.
      post_s_gate: se True, aggiunge la cross-correlation G al detector X: il
        gate S interno (CZ fold-trasversale + S sui punti fissi, Sezione F)
        mescola X e Z ALL'INTERNO di USC stesso, quindi un X-stab USC post-gate
        (round 1) va confrontato non solo con la sua stessa ancella al round 0,
        ma anche con la combinazione di Z-stab USC pre-gate (round 0) prevista
        da geometry.s_gate_measure_x_to_z. Nessuna cross e` mai necessaria sul
        detector Z: sia il CZ del fold sia il CZ trasversale verso LDPC sono
        diagonali in base Z, quindi lo Z-stab USC resta sempre un confronto
        puro round-corrente/round-precedente.
    """

    NXR = len(geometry.usc_measure_x_positions)
    NZR = len(geometry.usc_measure_z_positions)
    NX_L = len(geometry.measure_x_positions)
    NZ_L = len(geometry.measure_z_positions)
    NL = NX_L + NZ_L
    if meas_per_inter_round is None:
        meas_per_inter_round = NL
    gap = meas_per_inter_round

    # ── Estrazione Z-stab USC: CNOT(data -> ancilla_Z), 4 corner ──────────────
    for direction in ('down', 'left', 'up', 'right'):
        for q in geometry.usc_measure_z_positions.keys():
            for link in geometry.usc_measure_z_links[q]:
                if (link[1] == direction):
                    errors.append_CNOT_depolarization(circuit, [geometry.index_usc_data_conversion(link[0]), geometry.index_usc_measure_z_conversion(q)])
        circuit.append_operation("TICK", [])

    # ── Estrazione X-stab USC: H, CNOT(ancilla_X -> data) 4 corner, H ─────────
    for q in geometry.usc_measure_x_positions.keys():
        circuit.append_operation("H", geometry.index_usc_measure_x_conversion(q))
    circuit.append_operation("TICK", [])

    for direction in ('up', 'right', 'down', 'left'):
        for q in geometry.usc_measure_x_positions.keys():
            for link in geometry.usc_measure_x_links[q]:
                if (link[1] == direction):
                    errors.append_CNOT_depolarization(circuit, [geometry.index_usc_measure_x_conversion(q), geometry.index_usc_data_conversion(link[0])])
        circuit.append_operation("TICK", [])

    for q in geometry.usc_measure_x_positions.keys():
        circuit.append_operation("H", geometry.index_usc_measure_x_conversion(q))
    circuit.append_operation("TICK", [])

    # ── Misura delle ancelle USC (X poi Z) con reset ──────────────────────────
    errors.append_measure_reset(circuit, [geometry.index_usc_measure_x_conversion(q) for q in geometry.usc_measure_x_positions.keys()])
    errors.append_measure_reset(circuit, [geometry.index_usc_measure_z_conversion(q) for q in geometry.usc_measure_z_positions.keys()])

    # ── Detector ───────────────────────────────────────────────────────────────
    #
    # Round 0: USC appena inizializzato (dati |+>, ancelle |0>): SOLO detector
    #   X (deterministico); Z-stab random (i dati in |+> non fissano la parita`
    #   Z).
    if (round == 0):
        for q, (x, y) in geometry.usc_measure_x_positions.items():
            circuit.append_operation("DETECTOR", [stim.target_rec(q - NXR - NZR)], [x, y, 0])

    # Round 1: post-gate-S. Z-stab: confronto semplice col round precedente (il
    #   gate S interno e` diagonale in Z, non lo tocca). X-stab: confronto col
    #   round precedente + cross G (Z-stab USC round0, via s_gate_measure_x_to_z).
    elif (round == 1):
        for q, (x, y) in geometry.usc_measure_z_positions.items():
            corrente   = stim.target_rec(q - NZR)
            precedente = stim.target_rec(q - NXR - 2 * NZR - gap)
            circuit.append_operation("DETECTOR", [corrente, precedente], [x, y, round])

        for q, (x, y) in geometry.usc_measure_x_positions.items():
            corrente   = stim.target_rec(q - NXR - NZR)
            precedente = stim.target_rec(q - 2 * NXR - 2 * NZR - gap)
            targets = [corrente, precedente]
            if post_s_gate and q in geometry.s_gate_measure_x_to_z:
                for z_local in geometry.s_gate_measure_x_to_z[q]:
                    targets.append(stim.target_rec(z_local - NXR - 2 * NZR - gap))
            circuit.append_operation("DETECTOR", targets, [x, y, round])

    circuit.append_operation("TICK", [])

    return circuit


def usc_internal_s_gate(geometry: Geometry, circuit: stim.Circuit, errors: CircuitParameters) -> stim.Circuit:
    """
    Applica il gate S fold-trasversale, interamente interno a USC (Sezione F):
    CZ fra le coppie di dati specchiate rispetto all'asse di riflessione
    anti-diagonale, S fisico sui dati sull'asse (punti fissi), CZ fra le
    coppie di ancelle X<->Z specchiate, S_DAG fisico sulle ancelle sull'asse
    (se presenti). Va chiamato fra usc_qec_round(0) e usc_qec_round(1), PRIMA
    del CZ trasversale verso LDPC: prepara |+i>_L = S|+>_L sul qubit logico di
    USC, pronto per la teletrasportazione via CZ.

    Le CZ e le S_DAG sulle ANCELLE agiscono su ancille appena resettate a |0>
    dall'ultimo usc_qec_round (CZ|00>=|00>, S_DAG|0>=|0>): logicamente inerti,
    mantenute solo per rilevare errori fisici realistici sull'ancilla.
    """
    for control, target in geometry.S_gate_control_target_pairs:
        errors.append_CZ_depolarization(circuit, [geometry.index_usc_data_conversion(control), geometry.index_usc_data_conversion(target)])
    for control, target in geometry.S_gate_ancilla_pairs:
        errors.append_CZ_depolarization(circuit, [geometry.index_usc_measure_x_conversion(control), geometry.index_usc_measure_z_conversion(target)])
    circuit.append_operation("TICK", [])

    for q in geometry.S_gate_single:
        circuit.append_operation("S", geometry.index_usc_data_conversion(q))
    circuit.append_operation("TICK", [])

    return circuit


def usc_code_final_measure(geometry: Geometry, circuit: stim.Circuit, errors: CircuitParameters, round: int) -> stim.Circuit:
    """
    Misura finale (distruttiva) dei data qubit USC in base X, eseguita dopo il
    CZ trasversale (che completa il gate-teleportation).  Da questa misura si
    ricostruiscono gli stabilizzatori X di USC (una plaquette = una ancella) e
    si confrontano con l'ultima misura di ancilla X del round 1 (pre-CZ).

    Nessun detector Z viene chiuso qui: una misura in base X dei dati non
    permette di ricostruire gli Z-stab (basi incompatibili); l'ultimo
    confronto Z-stab resta quello del round 1.

    Ordine di protocollo assunto per gli offset:
      ... -> usc_qec_round(1, post_s_gate) -> ldpc_qec_round(1)
          -> cz_usc_lpdc -> usc_code_final_measure (qui)
    """
    NXR = len(geometry.usc_measure_x_positions)
    NZR = len(geometry.usc_measure_z_positions)
    NX_L = len(geometry.measure_x_positions)
    NZ_L = len(geometry.measure_z_positions)
    NL = NX_L + NZ_L
    Nd = len(geometry.usc_data_positions)

    # Misura distruttiva dei soli data qubit USC in base X (nessun reset: fine vita USC)
    errors.append_measure(circuit, [geometry.index_usc_data_conversion(q) for q in geometry.usc_data_positions.keys()], basis="X")
    # S con S-dagger fold: la lettura X della riga x dell USC (x = indice_x_fold) fissa la correzione del teletrasporto
    x_fold = indice_x_fold(geometry)
    circuit.append_operation("OBSERVABLE_INCLUDE", [stim.target_rec(u - Nd) for u in range(x_fold * geometry.usc_n, (x_fold + 1) * geometry.usc_n)], 0)

    for q, (x, y) in geometry.usc_measure_x_positions.items():
        recon      = [stim.target_rec(dl - Nd) for dl, _ in geometry.usc_measure_x_links[q]]   # X-stab ricostruito dai dati
        precedente = [stim.target_rec(q - NXR - NZR - NL - Nd)]                                 # ancilla X, round 1 (pre-CZ)
        targets = recon + precedente
        # F.3 -- post-CZ: un errore X su LDPC propaga come Z su USC, flippando
        # SIA lo Z-stab LDPC pre-CZ (round 1) SIA questo X-stab USC.
        if q in geometry.cz_measure_x_usc_to_z_ldpc:
            for stab_z_ldpc in geometry.cz_measure_x_usc_to_z_ldpc[q]:
                targets.append(stim.target_rec(stab_z_ldpc - NZ_L - Nd))
        circuit.append_operation("DETECTOR", targets, [x, y, round])

    # Nessun OBSERVABLE_INCLUDE qui: l'osservabile logica del protocollo e`
    # Z_bar_LDPC da sola (preservata dal gate S), definita in
    # ldpc_code_final_measure -- la misura X di USC non entra nell'osservabile
    # finale, serve solo a chiudere i detector nativi di USC (sopra).

    circuit.append_operation("TICK", [])

    return circuit



#====================================================================================================
# SEZIONE: transversal_cz.py
#====================================================================================================

"""Gate CZ trasversale fra USC (fold-trasversale, S-state) e il codice LDPC."""



# ══════════════════════════════════════════════════════════════════════════════
# 7. CZ TRASVERSALE  USC <-> LDPC
# Ogni qubit dati USC sulla riga i (reticolo principale) funge da controllo sui
# qubit dati LDPC appartenenti alla i-esima rappresentazione disgiunta
# dell'operatore logico Z-bar (colonne) dell'LDPC.  Nessun CNOT: la S-state e`
# gia` stata generata direttamente su USC (gate S interno, Sezione F/G).
# ══════════════════════════════════════════════════════════════════════════════

def cz_usc_lpdc(geometry: Geometry, circuit: stim.Circuit, errors: CircuitParameters) -> stim.Circuit:
    """
    Applica il CZ trasversale tra ogni riga del surface code (USC) e le
    differenti rappresentazioni disgiunte dell'operatore logico Z (colonne)
    dell'LDPC code: teleporta la S-state di USC in LDPC.
    """
    for usc_q in geometry.cz_data_usc_to_ldpc.keys():
        for ldpc_q in geometry.cz_data_usc_to_ldpc[usc_q]:
            errors.append_CZ_depolarization(circuit, [geometry.index_usc_data_conversion(usc_q), ldpc_q])

    circuit.append_operation("TICK", [])

    return circuit



#====================================================================================================
# SEZIONE: protocol.py
#====================================================================================================

"""rotation_protocol: assemblaggio del circuito completo del protocollo S-gate
(gate-teleportation fault-tolerant, USC come codice di trasporto)."""



# ══════════════════════════════════════════════════════════════════════════════
# 8. ROTATION PROTOCOL  —  assemblaggio del circuito completo
# ══════════════════════════════════════════════════════════════════════════════

SDAG_RUMOROSO = False   # True: CZ del fold con lo stesso rumore degli altri gate a due qubit; False: fold ideale


def trasposto_lacross(geometry, q):
    """Qubit speculare di q rispetto al fold del La-cross: (a,b) <-> (b,a) su entrambi i reticoli."""
    n, r = geometry.n, geometry.r
    if q < n * n:
        a, b = divmod(q, n)
        return b * n + a
    a, b = divmod(q - n * n, r)
    return n * n + b * r + a


def indice_x_fold(geometry):
    """Rappresentazione x di X_L letta alla fine; nell osservabile entra la riga x dell USC.
    Condizioni: il tCZ porta X_L(x) sulla colonna d-1-x dell USC (speculare della riga x rispetto
    al fold dell USC) e la trasposta di X_L(x) coincide con l immagine sul La-cross della riga x.
    Esiste per n = 6, 8, 11 (x = 1, 3, 2); non esiste per n = 5, 9, 12."""
    d = geometry.usc_n
    for x, rep in enumerate(geometry.x_logical_representations):
        if x >= d:
            continue
        rep = set(rep)
        img_usc = {u for u, qs in list(geometry.cz_data_usc_to_ldpc.items()) if len(rep & set(qs)) % 2}
        colonna = {i * d + (d - 1 - x) for i in range(d)}
        img_riga = set()
        for u in range(x * d, x * d + d):
            img_riga ^= set(geometry.cz_data_usc_to_ldpc[u])
        if img_usc == colonna and {trasposto_lacross(geometry, q) for q in rep} == img_riga:
            return x
    raise RuntimeError("nessuna rappresentazione di X_L compatibile con il fold (n = 5, 9, 12): usare n = 6, 8, 11")


def fold_sdag_lacross(geometry, circuit, errors):
    """S-dagger fold-trasversale sul La-cross, dopo l ultimo round e prima della lettura X:
    CZ fra i qubit speculari (a,b) <-> (b,a) di entrambi i reticoli, S_DAG sulla diagonale principale,
    S su quella secondaria. Riporta |+i>_L in un autostato di X_L: la lettura X finale legge Y_L."""
    n, r = geometry.n, geometry.r
    coppie = []
    for q in sorted(geometry.data_positions.keys()):
        t = trasposto_lacross(geometry, q)
        if q < t:
            coppie += [q, t]
    if SDAG_RUMOROSO:
        errors.append_CZ_depolarization(circuit, coppie)
    else:
        circuit.append_operation("CZ", coppie)
    circuit.append_operation("S_DAG", [a * n + a for a in range(n)])
    circuit.append_operation("S", [n * n + b * r + b for b in range(r)])
    circuit.append_operation("TICK", [])
    return circuit


def ldpc_code_final_measure_fold(geometry, circuit, errors, round):
    """Misura distruttiva X del La-cross dopo lo S-dagger fold. Il fold manda l X-stab (c,b) in
    X-stab(c,b) * Z-stab(b,c): detector = parita della lettura sul supporto dell X-stab + ultima misura
    dell X-stab (c,b) + ultima misura dello Z-stab (b,c). Osservabile: lettura su X_L(x), x = indice_x_fold."""
    n, r = geometry.n, geometry.r
    Nd = len(geometry.data_positions)
    NZ = len(geometry.measure_z_positions)
    NL = len(geometry.measure_positions)
    errors.append_measure(circuit, [q for q in geometry.data_positions.keys()], "X")
    for sx in geometry.measure_x_positions.keys():
        c_, b_ = divmod(sx, n)
        sz = b_ * r + c_
        targets = [stim.target_rec(q - Nd) for q, _ in geometry.measure_x_links[sx]]
        targets += [stim.target_rec(sx - NL - Nd), stim.target_rec(sz - NZ - Nd)]
        circuit.append_operation("DETECTOR", targets,
                                 [geometry.measure_x_positions[sx][0], geometry.measure_x_positions[sx][1], round])
    circuit.append_operation("TICK", [])
    x = indice_x_fold(geometry)
    circuit.append_operation("OBSERVABLE_INCLUDE",
                             [stim.target_rec(q - Nd) for q in geometry.x_logical_representations[x]], 0)
    return circuit


def rotation_protocol(n: int, k: int, p_err: float, q_L: int) -> stim.Circuit:

    # Costruzione circuito ed inizializzazione qubit (LDPC |0>, USC data |+>,
    # USC/LDPC ancilla |0>)
    geom = Geometry.from_matrix(n, k, q_L)
    rounds = compute_code_distance(geom.h)
    errors = CircuitParameters(p_err, p_err, p_err)
    circuit = code_generator(geom, errors)

    # Round 0: primo ciclo di QEC (USC prima, poi LDPC). USC in |+>: SOLO
    # detector X deterministici (Z-stab random). LDPC in |0>: SOLO detector Z
    # deterministici (X-stab random).
    circuit = usc_qec_round(geom, circuit, errors, 0)
    circuit = ldpc_qec_round(geom, circuit, errors, 0)
    circuit.append_operation("TICK", [])
    circuit.append_operation("SHIFT_COORDS", [], [0.0, 0.0, 1.0])

    # Gate S fold-trasversale, interno a USC: prepara |+i>_L = S|+>_L sul
    # qubit logico di USC (nessun cambio di gauge, nessun secondo codice).
    circuit = usc_internal_s_gate(geom, circuit, errors)

    # Round 1: QEC post-gate-S, con cross-correlation G (Z-stab USC round0,
    # via s_gate_measure_x_to_z) sul detector X di USC. LDPC non e` toccato
    # dal gate S (interno a USC), quindi round1 di LDPC resta memoria pura.
    circuit = usc_qec_round(geom, circuit, errors, 1, post_s_gate=True)
    circuit = ldpc_qec_round(geom, circuit, errors, 1)
    circuit.append_operation("TICK", [])
    circuit.append_operation("SHIFT_COORDS", [], [0.0, 0.0, 1.0])

    # CZ trasversale USC -> LDPC: teleporta la S-state (nessun CNOT, nessuna
    # gauge-fixing -- singola applicazione, niente "secondo CZ noiseless").
    circuit = cz_usc_lpdc(geom, circuit, errors)

    # Round 2: misura finale distruttiva di USC (F.3 su X-stab USC) + QEC
    # LDPC post-CZ (F.2 su X-stab LDPC).
    circuit = usc_code_final_measure(geom, circuit, errors, 2)
    circuit = ldpc_qec_round(geom, circuit, errors, 2, meas_per_inter_round=len(geom.usc_data_positions), post_cz=True)
    circuit.append_operation("TICK", [])
    circuit.append_operation("SHIFT_COORDS", [], [0.0, 0.0, 1.0])

    # Round di error correction successivi (LDPC-only, nessun gap: USC e` gia`
    # stato misurato).
    for round in range(3, rounds, 1):
        circuit = ldpc_qec_round(geom, circuit, errors, round, meas_per_inter_round=0)
        circuit.append_operation("TICK", [])
        circuit.append_operation("SHIFT_COORDS", [], [0.0, 0.0, 1.0])

    # S con S-dagger fold: dopo S lo stato e |+i>_L, che la sola lettura X non puo leggere.
    # Lo S-dagger fold-trasversale sul La-cross lo riporta in un autostato di X_L; la misura
    # finale resta la misura distruttiva X rumorosa (ldpc_code_final_measure non e piu usata).
    circuit = fold_sdag_lacross(geom, circuit, errors)
    circuit = ldpc_code_final_measure_fold(geom, circuit, errors, rounds)

    return circuit


#====================================================================================================
# SEZIONE: decoder / benchmark (struttura identica a Y_rotation)
#====================================================================================================

from ldpc.sinter_decoders.sinter_bposd_decoder import SinterBpOsdDecoder
import sinter
from matplotlib import pyplot as plt
import sys
np.set_printoptions(threshold=sys.maxsize)
import random
import argparse


# =========================
# ARGPARSE
# =========================
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--max_shots', type=int, required=True)
    parser.add_argument('--n', type=int, required=True)
    parser.add_argument('--cut', type=int, default=0)

    parser.add_argument(
        '--p_indices',
        type=int,
        nargs='+',   # permette lista: 0 1 2
        required=True,
        help="Indici dei punti logspace da usare (0-13)"
    )

    parser.add_argument('--file_num', type=int, required=True)
    parser.add_argument('--num_workers', type=int, default=30,
                        help='Numero worker sinter (default 30)')

    return parser.parse_args()


# =========================
# TASK GENERATION
# =========================
def generate_example_tasks(n: int, p_indices: list[int]):

    p_values = np.logspace(-4, -2, 14)

    # controllo sicurezza
    for idx in p_indices:
        if idx < 0 or idx >= len(p_values):
            raise ValueError(f"Indice {idx} fuori range (0-13)")

    selected_p = [p_values[i] for i in p_indices]

    print("Indici selezionati:", p_indices)
    print("Valori p:", selected_p)

    for p in selected_p:

        k = 2

        sc_circuit = rotation_protocol(
            n=n,
            k=k,
            p_err=p,
            q_L=0
        )

        distance = compute_code_distance(matrix_generator(n, k))

        yield sinter.Task(
            circuit=sc_circuit,
            detector_error_model=sc_circuit.detector_error_model(
                approximate_disjoint_errors=True
            ),
            json_metadata={
                'p': p,
                'd': distance,
                'rounds': distance,
            },
        )


# =========================
# MAIN
# =========================
def main():

    args = parse_args()

    # =========================
    # COSTRUZIONE STRINGA p
    # =========================
    p_values = np.logspace(-4, -2, 14)
    selected_p = [p_values[i] for i in args.p_indices]

    # nome compatto per file
    p_string = "_".join(map(str, args.p_indices))

    print(f"Running with n={args.n}, p={p_string}, shots={args.max_shots}")

    distance = compute_code_distance(matrix_generator(args.n, 2))

    samples = sinter.collect(
        num_workers=args.num_workers,
        max_shots=args.max_shots,
        max_errors=1000,
        tasks=generate_example_tasks(
            args.n,
            args.p_indices
        ),
        decoders=['bposd'],
        custom_decoders={
            'bposd': SinterBpOsdDecoder(
                max_iter=4,
                bp_method="ms",
                ms_scaling_factor=0.2,
                schedule="parallel",
                osd_method="osd_cs",
                osd_order=1
            )
        },
        print_progress=True,
        save_resume_filepath=f'logs/data_d{distance}/d{distance}_pidx{p_string}_shots{args.max_shots}_run{args.file_num}.csv',
    )

    # =========================
    # PLOT
    # =========================
    fig, axis = plt.subplots(1, 1)

    sinter.plot_error_rate(
        ax=axis,
        stats=samples,
        group_func=lambda stat: f"d={stat.json_metadata['d']}",
        x_func=lambda stat: stat.json_metadata['p'],
        failure_units_per_shot_func=lambda stat: stat.json_metadata['rounds'],
        line_fits=('log', 'log'),
    )

    axis.set_ylim(1e-7, 5e+0)
    axis.set_xlim(1e-4, 1e-2)
    axis.set_ylabel('Logical Error Rate')
    axis.set_title(f'n={args.n}')
    axis.loglog()
    axis.grid(which='major')
    axis.grid(which='minor')
    axis.set_xlabel('Physical Error Rate')
    axis.legend()

    fig.savefig(
        f"logs/data_d{distance}/d{distance}_pidx{p_string}_shots{args.max_shots}_run{args.file_num}.png",
        dpi=100
    )

    plt.close(fig)


# =========================
# ENTRY POINT
# =========================
if __name__ == '__main__':
    main()
