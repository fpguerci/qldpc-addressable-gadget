from typing import Tuple, Dict, List, Optional
import numpy as np
from collections import defaultdict
import stim
from itertools import combinations
import matplotlib.pyplot as plt
from dataclasses import dataclass
from deps import *
from functools import reduce
import operator



# ══════════════════════════════════════════════════════════════════════════════
# GEOMETRY
# Descrive la struttura topologica del codice qLDPC (HGP, il bersaglio della
# rotazione logica) e del codice di trasporto USC (Unrotated Surface Code),
# oltre ai mapping necessari per i gate CNOT/CZ trasversali fra i due codici.
#
# USC sostituisce il Bacon-Shor 2-body usato in precedenza (passando per RSC,
# Rotated Surface Code, come tappa intermedia): e` un vero stabilizer code
# (plaquette X/Z a 4 corpi nel bulk, 2 corpi al bordo), ottenuto dalla STESSA
# costruzione HGP del codice LDPC bersaglio applicata con k_usc=1.
# ══════════════════════════════════════════════════════════════════════════════

class Geometry:

    def __init__(self):

        # ── qLDPC (HGP) — codice bersaglio della rotazione ───────────────────

        # Dizionario coordinata -> indice qubit data (0, n*n + r*r - 1)
        self.data_labels: Dict[Tuple[float, float], int] = {}
        # Dizionario coordinata -> indice qubit di misura (0, 2*n*r - 1)
        self.measure_labels: Dict[Tuple[float, float], int] = {}

        # Dizionario indice qubit data (0, n*n + r*r - 1) -> coordinata
        self.data_positions: Dict[int, Tuple[float, float]] = {}
        # Dizionario indice qubit di misura (0, 2*n*r - 1) -> coordinata
        self.measure_positions: Dict[int, Tuple[float, float]] = {}

        # Dizionario indice qubit di misura Z (0, n*r - 1) -> coordinata
        self.measure_z_positions: Dict[int, Tuple[float, float]] = {}
        # Dizionario indice qubit di misura X (0, n*r - 1) -> coordinata
        self.measure_x_positions: Dict[int, Tuple[float, float]] = {}

        # Dizionario coordinata -> indice qubit di misura Z (0, n*r - 1)
        self.measure_z_labels: Dict[Tuple[float, float], int] = {}
        # Dizionario coordinata -> indice qubit di misura X (0, n*r - 1)
        self.measure_x_labels: Dict[Tuple[float, float], int] = {}

        # Collegamenti fra qubit di misura X (0, n*r - 1) e qubit dati (0, n*n + r*r - 1)
        self.measure_x_links: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
        # Collegamenti fra qubit di misura Z e qubit dati (0, n*n + r*r - 1)
        self.measure_z_links: Dict[int, List[Tuple[int, str]]] = defaultdict(list)

        # Collegamenti di un data qubit a tutti gli stabilizers X che lo toccano
        self.data_x_links: Dict[int, List[int]] = defaultdict(list)
        # Collegamenti di un data qubit a tutti gli stabilizers Z che lo toccano
        self.data_z_links: Dict[int, List[int]] = defaultdict(list)

        # Parametri del codice HGP
        self.n: int          # dimensione della matrice H (n x n, circolante)
        self.k: int          # parametro di shift della matrice H
        self.r: int          # r = n - k
        self.h: np.ndarray   # matrice di parita` classica
        self.distance: int   # distanza del codice LDPC

        # Parametri di individualizzazione del qubit logico q_l = q_1*k + q_2
        self.q_1: int
        self.q_2: int

        # Forma delle soluzioni (kernel di H)
        self.kernel: List[np.ndarray] = []

        # Rappresentazioni disgiunte dell'operatore logico X (una per riga del
        # reticolo principale, tutte equivalenti modulo prodotto di Z-stabilizers)
        self.x_logical_representations: List[List[int]] = []
        # Rappresentazioni disgiunte dell'operatore logico Z (una per colonna,
        # tutte equivalenti modulo prodotto di X-stabilizers)
        self.z_logical_representations: List[List[int]] = []

        # ── Unrotated Surface Code (USC) — codice di trasporto ───────────────
        # Sostituisce USC (Unrotated Surface Code).  Si ottiene banalmente dalla
        # STESSA costruzione HGP usata per il codice LDPC bersaglio (Sezione B),
        # applicata con k_usc=1: matrix_generator(n,1) e` la matrice di parita`
        # del codice a ripetizione classico (peso 2, nessuna struttura ciclica
        # complessa), e l'hypergraph product di un codice a ripetizione con se
        # stesso e` esattamente la costruzione standard del surface code
        # non-ruotato (Kitaev): reticolo n_usc x n_usc principale + (n_usc-1) x
        # (n_usc-1) secondario, senza link quasi-ciclici (k_usc=1 non li produce
        # mai, quindi nessun bordo "wrap-around").

        self.usc_n: int    # dimensione USC (= distanza del codice LDPC bersaglio)
        self.usc_r: int    # r_usc = usc_n - 1
        self.usc_h: np.ndarray  # matrice di parita` del codice a ripetizione

        # Dizionario coordinata -> indice qubit data USC (0, usc_n^2 + usc_r^2 - 1)
        self.usc_data_labels: Dict[Tuple[float, float], int] = {}
        # Dizionario coordinata -> indice qubit di misura USC
        self.usc_measure_labels: Dict[Tuple[float, float], int] = {}

        # Dizionario indice qubit data USC -> coordinata
        self.usc_data_positions: Dict[int, Tuple[float, float]] = {}
        # Dizionario indice qubit di misura USC -> coordinata
        self.usc_measure_positions: Dict[int, Tuple[float, float]] = {}

        # Dizionario indice qubit di misura Z USC -> coordinata
        self.usc_measure_z_positions: Dict[int, Tuple[float, float]] = {}
        # Dizionario indice qubit di misura X USC -> coordinata
        self.usc_measure_x_positions: Dict[int, Tuple[float, float]] = {}

        # Dizionario coordinata -> indice qubit di misura Z/X USC
        self.usc_measure_z_labels: Dict[Tuple[float, float], int] = {}
        self.usc_measure_x_labels: Dict[Tuple[float, float], int] = {}

        # Collegamenti fra qubit di misura X/Z USC e qubit dati USC, con
        # direzione (up/down/left/right) -- stessa convenzione del reticolo LDPC
        # (Sezione B): nessun link k- possibile qui, essendo k_usc=1.
        self.usc_measure_x_links: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
        self.usc_measure_z_links: Dict[int, List[Tuple[int, str]]] = defaultdict(list)

        # Collegamenti di un data qubit USC a tutti gli stabilizers X/Z USC che lo toccano
        self.usc_data_x_links: Dict[int, List[int]] = defaultdict(list)
        self.usc_data_z_links: Dict[int, List[int]] = defaultdict(list)

        # ── Mapping gate trasversali USC <-> LDPC ─────────────────────────────
        # cz_data_usc_to_ldpc / cnot_data_usc_to_ldpc: qubit dati USC (riga) ->
        # lista di qubit dati LDPC controllati dal CZ / CNOT trasversale
        # (principale via rappresentazioni logiche, Sezione E.1; secondario
        # via fan-out risolto in Sezione E.2 per il CNOT e Sezione E.3 per
        # il CZ).

        self.cz_data_usc_to_ldpc: Dict[int, List[int]] = defaultdict(list)
        self.cnot_data_usc_to_ldpc: Dict[int, List[int]] = defaultdict(list)
        self.cz_data_ldpc_to_usc: Dict[int, int] = {}
        self.cnot_data_ldpc_to_usc: Dict[int, int] = {}

        # ── Cross-correlazione post-CNOT (F.4) ────────────────────────────────
        # Per ogni stabilizzatore X di USC, combinazione di stabilizzatori X
        # nativi di LDPC la cui somma (XOR) riproduce esattamente l'impronta
        # lasciata dalla placchetta dopo il CNOT trasversale (principale +
        # secondario).  Va inclusa nello stesso detector della misura
        # dell'ancilla X di USC. Risolta e verificata (Sezione E.2).
        self.cnot_measure_x_usc_to_x_ldpc: Dict[int, List[int]] = defaultdict(list)

        # ── Cross-correlazioni lato CZ (F.1/F.2/F.3) — NON ANCORA RISOLTE ─────
        # Le quattro correlazioni incrociate USC<->LDPC (F.1-F.4), tutte
        # popolate in Sezione E.2/E.3/E.4: F.4/F.1 coprono il round1 (solo
        # CNOT, propagazione pura X/Z senza contaminazione), F.3/F.2 coprono
        # il round2 (CNOT+CZ, richiede la vera propagazione di Heisenberg per
        # la contaminazione Y/Z). In tutti e quattro i casi i collegamenti
        # secondari gia` fissati da E.2/E.3 si sono rivelati sufficienti —
        # nessun collegamento secondario aggiuntivo "al contrario" e` servito.
        self.cnot_z_measure_ldpc_to_usc: Dict[int, List[int]] = defaultdict(list)      # F.1
        self.cz_measure_x_ldpc_to_z_usc: Dict[int, List[int]] = defaultdict(list)      # F.2
        self.cz_measure_x_usc_to_z_ldpc: Dict[int, List[int]] = defaultdict(list)      # F.3


    @classmethod
    def from_matrix(cls, n: int, k: int, q_l: int, layout: str = 'grid'):
        """
        Costruisce la geometria completa a partire dai parametri del codice HGP.

        Fasi:
          A. Calcolo distanza del codice
          B. Reticolo LDPC (dati + ancilla X/Z) e link stabilizer
          C. Operatori logici X-bar, Z-bar (rappresentazioni disgiunte)
          D. Reticolo USC (Unrotated Surface Code) (d = distanza LDPC)
          E. Mapping CNOT/CZ trasversale USC <-> LDPC (righe USC <-> rappresentazioni)
          F. Cross-correlazioni stabilizer per detector post-gate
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
                

        # Reticolo secondario (r x r): dal prodotto HGP delle due copie della
        # matrice classica H, disposto sfalsato (mezzo passo) fra le celle del
        # reticolo principale.
        for i in range(r):
            for j in range(r):
                idx = n*n + i * r + j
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
                idx = i*n + j
                x = j
                y = n - 1.5 - i
                obj.measure_positions[idx] = (x, y)
                obj.measure_x_positions[idx] = (x, y)
                obj.measure_labels[(x, y)] = idx
                obj.measure_x_labels[(x, y)] = idx
                

        # Z stabilizers measure qubits
        for i in range(n):
            for j in range(r):
                idx = n*r + i*r+j
                x = j + 0.5
                y = n - 1 - i
                obj.measure_positions[idx] = (x, y)
                obj.measure_z_positions[idx-n*r] = (x, y)
                obj.measure_labels[(x, y)] = idx
                obj.measure_z_labels[(x, y)] = idx

        Hq = hypergraph_product(h)
        # Hq[0] = Hx ,  Hq[1] = Hz

        # Links measure qubits - data qubits.  Ogni link e` classificato in base
        # allo spostamento (dx, dy) fra ancilla e data qubit: 'up'/'down'/'left'/
        # 'right' per i vicini immediati sul reticolo, 'k-up'/'k-down'/'k-left'/
        # 'k-right' per i collegamenti "quasi-ciclici" a distanza k (necessari
        # solo quando k > 1, cioe` quando il codice HGP codifica piu` di un
        # qubit logico e la struttura circolante introduce questi wrap-around).
        for i in range(n*r):
            for j in range(n*n + r*r):

                if(Hq[0][i,j]==1):

                    dx = obj.data_positions[j][0] - obj.measure_x_positions[i][0]
                    dy = obj.data_positions[j][1] - obj.measure_x_positions[i][1]

                    if (dx == 0 and dy == 0.5): obj.measure_x_links[i].append((j,'up'))
                    elif (dx == 0 and dy == -0.5): obj.measure_x_links[i].append((j,'down'))
                    elif (dx == 0 and dy == -k+0.5): obj.measure_x_links[i].append((j,'k-down'))
                    elif (dx == 0.5 and dy == 0): obj.measure_x_links[i].append((j,'right'))
                    elif (dx == -0.5 and dy == 0): obj.measure_x_links[i].append((j,'left'))
                    elif (dx == -k+0.5 and dy == 0): obj.measure_x_links[i].append((j,'k-left'))

                if(Hq[1][i,j]==1):

                    dx = obj.data_positions[j][0] - obj.measure_z_positions[i][0]
                    dy = obj.data_positions[j][1] - obj.measure_z_positions[i][1]

                    if (dx == 0 and dy == 0.5): obj.measure_z_links[i].append((j,'up'))
                    elif (dx == 0 and dy == k-0.5): obj.measure_z_links[i].append((j,'k-up'))
                    elif (dx == 0 and dy == -0.5): obj.measure_z_links[i].append((j,'down'))
                    elif (dx == 0.5 and dy == 0): obj.measure_z_links[i].append((j,'right'))
                    elif (dx == k-0.5 and dy == 0): obj.measure_z_links[i].append((j,'k-right'))
                    elif (dx == -0.5 and dy == 0): obj.measure_z_links[i].append((j,'left'))

                else: continue

        # Linking data qubit con i loro diversi stabilizers (associazione inversa)
        for data in range(n*n + r*r):
            for measure in range(n*r):
                for x_link in obj.measure_x_links[measure]:
                    if (data == x_link[0]):
                        if(measure not in obj.data_x_links[data]):
                            obj.data_x_links[data].append(measure)

                for z_link in obj.measure_z_links[measure]:
                    if (data == z_link[0]):
                        if(measure not in obj.data_z_links[data]):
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

        obj.x_logical_representations = X_disjoint_representations(H, logicalX_indices(ker[q_2],q_1))
        obj.z_logical_representations = Z_disjoint_representations(H, logicalZ_indices(ker[q_1],q_2))

        # ── D. Reticolo USC (Unrotated Surface Code) ──────────────────────────
        # Sostituisce USC. Costruito con la STESSA logica della Sezione B
        # (reticolo principale + secondario da hypergraph_product), applicata
        # con k_usc=1: matrix_generator(n_usc,1) e` la matrice di parita` del
        # codice a ripetizione classico -> l'hypergraph product da` la
        # topologia standard del surface code non-ruotato (Kitaev), senza link
        # quasi-ciclici (k_usc=1 non li produce mai).
        n_usc = obj.distance
        k_usc = 1
        r_usc = n_usc - k_usc
        h_usc = matrix_generator(n_usc, k_usc)
        obj.usc_n = n_usc
        obj.usc_r = r_usc
        obj.usc_h = h_usc

        # Offset verticale: USC posizionato sopra il reticolo LDPC (continuita`
        # visiva col resto della figura, nessun significato fisico).
        y_off = n

        # Reticolo principale USC (n_usc x n_usc)
        for i in range(n_usc):
            for j in range(n_usc):
                idx = i * n_usc + j
                x = j
                y = y_off + (n_usc - 1 - i)
                obj.usc_data_positions[idx] = (x, y)
                obj.usc_data_labels[(x, y)] = idx

        # Reticolo secondario USC (r_usc x r_usc), sfalsato di mezzo passo
        for i in range(r_usc):
            for j in range(r_usc):
                idx = n_usc * n_usc + i * r_usc + j
                x = j + 0.5
                y = y_off + (n_usc - 1.5 - i)
                obj.usc_data_positions[idx] = (x, y)
                obj.usc_data_labels[(x, y)] = idx

        # Qubit di misura X USC (r_usc x n_usc)
        for i in range(r_usc):
            for j in range(n_usc):
                idx = i * n_usc + j
                x = j
                y = y_off + (n_usc - 1.5 - i)
                obj.usc_measure_positions[idx] = (x, y)
                obj.usc_measure_x_positions[idx] = (x, y)
                obj.usc_measure_labels[(x, y)] = idx
                obj.usc_measure_x_labels[(x, y)] = idx

        # Qubit di misura Z USC (n_usc x r_usc)
        for i in range(n_usc):
            for j in range(r_usc):
                idx = n_usc * r_usc + i * r_usc + j
                x = j + 0.5
                y = y_off + (n_usc - 1 - i)
                obj.usc_measure_positions[idx] = (x, y)
                obj.usc_measure_z_positions[idx - n_usc * r_usc] = (x, y)
                obj.usc_measure_labels[(x, y)] = idx
                obj.usc_measure_z_labels[(x, y)] = idx

        Hq_usc = hypergraph_product(h_usc)
        # Hq_usc[0] = Hx_usc , Hq_usc[1] = Hz_usc

        # Link ancelle di misura <-> data qubit USC: solo up/down/left/right,
        # essendo k_usc=1 (nessun link k- possibile per costruzione).
        for i in range(n_usc * r_usc):
            for j in range(n_usc * n_usc + r_usc * r_usc):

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
        for data in range(n_usc * n_usc + r_usc * r_usc):
            for measure in range(n_usc * r_usc):
                for x_link in obj.usc_measure_x_links[measure]:
                    if (data == x_link[0]):
                        if (measure not in obj.usc_data_x_links[data]):
                            obj.usc_data_x_links[data].append(measure)

                for z_link in obj.usc_measure_z_links[measure]:
                    if (data == z_link[0]):
                        if (measure not in obj.usc_data_z_links[data]):
                            obj.usc_data_z_links[data].append(measure)


        # ── E. Mapping CNOT/CZ trasversale USC <-> LDPC ───────────────────────
        # E.1 — Reticolo PRINCIPALE: stessa logica gia` usata per USC (il
        # reticolo principale di USC ha la stessa indicizzazione idx=i*n_usc+j,
        # quindi ogni riga i si mappa alla i-esima rappresentazione disgiunta
        # di X-bar/Z-bar del target, esattamente come prima).
        if (obj.distance != len(obj.z_logical_representations)):
            raise ValueError("La distanza del codice LPDC non corrisponde al numero di rappresentazioni dell'operatore logico.")

        for i in range(obj.distance):
            for j in range(obj.distance):
                for l in range(int(len(obj.z_logical_representations[i]) / n_usc)):
                    obj.cz_data_usc_to_ldpc[i * n_usc + j].append(obj.z_logical_representations[i][j + n_usc * l])

        for i in range(obj.distance):
            for j in range(obj.distance):
                for l in range(int(len(obj.x_logical_representations[i]) / n_usc)):
                    obj.cnot_data_usc_to_ldpc[i * n_usc + j].append(obj.x_logical_representations[i][j + n_usc * l])

        # E.2 — Reticolo SECONDARIO (solo CNOT, per ora) ─────────────────────
        # I qubit secondari di USC non portano supporto logico, ma le
        # placchette X di USC li toccano comunque (fanno parte della loro
        # forma nativa) — senza un collegamento fisico verso LDPC la loro
        # misura resterebbe scorrelata da qualunque cosa succeda su LDPC,
        # rendendo impossibile chiudere il detector. Il pairing non e` scelto
        # a caso: per ogni placchetta X di USC, la parte PRINCIPALE della sua
        # impronta su LDPC (dopo il CNOT) individua un'UNICA combinazione di
        # stabilizzatori X nativi di LDPC (gli X-stab di LDPC, ristretti al
        # reticolo principale, hanno rango pieno — la combinazione che copre
        # un dato bersaglio principale, se esiste, e` sempre unica). Quella
        # combinazione richiede pero` un preciso pattern sulla parte
        # secondaria di LDPC (effetto collaterale della propria definizione,
        # non scelto da noi) — lo riproduciamo collegando via CNOT
        # (fan-out: un qubit secondario USC puo` avere piu` bersagli) i qubit
        # secondari di USC coinvolti in quella placchetta.

        # Helper condiviso: risoluzione lineare su GF(2) (basi XOR, polinomiale)
        # di "quale sottoinsieme di stab_vectors XORa esattamente vec_target".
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
                    basis[lead] = (reduced, combo)

            target_int = to_int(vec_target)
            reduced, combo, _ = reduce_vec(target_int, frozenset())
            if reduced != 0:
                return []
            return sorted(combo)

        # Vettori di incidenza (supporto completo e ristretto al principale)
        # di tutti gli stabilizzatori X nativi di LDPC.
        Nd_ldpc = len(obj.data_positions)
        ldpc_xstab_vectors: Dict[int, np.ndarray] = {}
        for stab_x, links in obj.measure_x_links.items():
            vec = np.zeros(Nd_ldpc, dtype=int)
            for d, _ in links:
                vec[d] = 1
            ldpc_xstab_vectors[stab_x] = vec
        ldpc_xstab_princ = {k: v[:n * n] for k, v in ldpc_xstab_vectors.items()}

        # Per ogni placchetta X di USC: impronta principale (via il mapping
        # CNOT gia` costruito in E.1) -> combinazione X-stab LDPC unica ->
        # pattern richiesto sulla parte secondaria di LDPC.
        plaquette_secondary_usc: Dict[int, List[int]] = {}
        plaquette_req_secondary: Dict[int, np.ndarray] = {}
        for stab_x_usc, links in obj.usc_measure_x_links.items():
            principal_data = [d for d, _ in links if d < n_usc * n_usc]
            secondary_data = [d for d, _ in links if d >= n_usc * n_usc]
            plaquette_secondary_usc[stab_x_usc] = secondary_data

            attached_ldpc = set()
            for d in principal_data:
                for lq in obj.cnot_data_usc_to_ldpc[d]:
                    attached_ldpc.add(lq)
            target_princ = np.zeros(n * n, dtype=int)
            for q in attached_ldpc:
                target_princ[q] = 1

            combo = solve_gf2_combo(ldpc_xstab_princ, target_princ)
            obj.cnot_measure_x_usc_to_x_ldpc[stab_x_usc] = combo

            full = np.zeros(Nd_ldpc, dtype=int)
            for k in combo:
                full ^= ldpc_xstab_vectors[k]
            plaquette_req_secondary[stab_x_usc] = full[n * n:]

        # Matrice di incidenza: quali placchette X di USC toccano quale
        # qubit secondario di USC.
        usc_secondary_qubits = sorted({q for secs in plaquette_secondary_usc.values() for q in secs})
        plaquette_ids = sorted(plaquette_secondary_usc.keys())
        incidence: Dict[int, np.ndarray] = {
            u: np.array([1 if u in plaquette_secondary_usc[p] else 0 for p in plaquette_ids])
            for u in usc_secondary_qubits
        }

        # Per ciascun bit del reticolo secondario di LDPC, risolvo quali qubit
        # secondari di USC vanno collegati li` (via CNOT, fan-out) perche' la
        # combinazione delle placchette coinvolte riproduca il pattern
        # richiesto — stesso helper GF(2), applicato bit per bit.
        for t in range(r * r):
            target_bit = np.array([plaquette_req_secondary[p][t] for p in plaquette_ids])
            if not target_bit.any():
                continue
            sol = solve_gf2_combo(incidence, target_bit)
            for u in sol:
                obj.cnot_data_usc_to_ldpc[u].append(n * n + t)

        # E.3 — Reticolo SECONDARIO (CZ) ──────────────────────────────────────
        # Stessa identica logica di E.2, ma per il CZ: la parte principale
        # dell'impronta post-CZ (dopo CNOT+CZ, sui data qubit gia` toccati dal
        # CNOT) individua un'unica combinazione di Z-stab nativi di LDPC (rango
        # pieno anche per gli Z-stab, verificato), che richiede un pattern
        # sulla parte secondaria di LDPC — riprodotto collegando via CZ
        # (fan-out) i qubit secondari di USC.

        ldpc_zstab_vectors: Dict[int, np.ndarray] = {}
        for stab_z, links in obj.measure_z_links.items():
            vec = np.zeros(Nd_ldpc, dtype=int)
            for d, _ in links:
                vec[d] = 1
            ldpc_zstab_vectors[stab_z] = vec
        ldpc_zstab_princ = {k: v[:n * n] for k, v in ldpc_zstab_vectors.items()}

        # Circuito CNOT+CZ (solo principale per il CZ, per ora) usato per
        # calcolare l'impronta ESATTA post-CZ di ogni placchetta X di USC —
        # a differenza di E.2 (dove bastava propagare tramite i mapping senza
        # simulare nulla, essendo il CNOT da solo sempre puro X), qui serve
        # la vera propagazione di Heisenberg perche' il CZ, applicato dopo il
        # CNOT, introduce contaminazione Y/Z sui qubit gia` toccati.
        usc_x_plaquettes = {
            stab: [d for d, _ in links] for stab, links in obj.usc_measure_x_links.items()
        }
        Nd_usc_full = len(obj.usc_data_positions)
        total_q = Nd_ldpc + Nd_usc_full

        def usc_global(local: int) -> int:
            return Nd_ldpc + local

        prep_circuit = stim.Circuit()
        prep_circuit.append_operation("I", [total_q - 1])
        for usc_q_, ldpc_targets in obj.cnot_data_usc_to_ldpc.items():
            for ldpc_q_ in ldpc_targets:
                prep_circuit.append_operation("CNOT", [usc_global(usc_q_), ldpc_q_])
        for usc_q_, ldpc_targets in obj.cz_data_usc_to_ldpc.items():
            for ldpc_q_ in ldpc_targets:
                prep_circuit.append_operation("CZ", [usc_global(usc_q_), ldpc_q_])
        prep_tableau = prep_circuit.to_tableau(ignore_noise=True)

        plaquette_req_secondary_z: Dict[int, np.ndarray] = {}
        for stab_x_usc, data in usc_x_plaquettes.items():
            ps = stim.PauliString(total_q)
            for d in data:
                ps[usc_global(d)] = 'X'
            out = prep_tableau(ps)

            zprinc = np.zeros(n * n, dtype=int)
            for q in range(n * n):
                if out[q] in (2, 3):   # Y o Z (stim: 1=X,2=Y,3=Z)
                    zprinc[q] = 1

            combo = solve_gf2_combo(ldpc_zstab_princ, zprinc)
            obj.cz_measure_x_usc_to_z_ldpc[stab_x_usc] = combo

            full = np.zeros(Nd_ldpc, dtype=int)
            for k in combo:
                full ^= ldpc_zstab_vectors[k]
            plaquette_req_secondary_z[stab_x_usc] = full[n * n:]

        # Stessa matrice di incidenza di E.2 (le placchette toccano gli stessi
        # qubit secondari di USC, indipendentemente dal gate).
        for t in range(r * r):
            target_bit = np.array([plaquette_req_secondary_z[p][t] for p in plaquette_ids])
            if not target_bit.any():
                continue
            sol = solve_gf2_combo(incidence, target_bit)
            for u in sol:
                obj.cz_data_usc_to_ldpc[u].append(n * n + t)

        # E.4 — Correlazioni "al contrario": stabilizzatori nativi di LDPC
        # correlati con la combinazione (indotta) di Z-stab nativi di USC.
        # F.1 (post-CNOT): lo Z-stab nativo di LDPC, propagato all'indietro
        # attraverso il solo CNOT (Z_target -> Z_control Z_target), acquista
        # supporto Z su USC — risolto contro gli Z-stab nativi di USC (rango
        # pieno sul principale, verificato). Il CNOT da solo e` sempre puro
        # X/Z (nessuna contaminazione Y), quindi basta propagare via il
        # mapping — nessun tableau necessario.
        # F.2 (post-CZ): lo X-stab nativo di LDPC, immutato dal CNOT (e` il
        # bersaglio), acquisisce Z su USC tramite il CZ (X_ldpc -> X_ldpc
        # Z_usc) — qui serve la vera propagazione di Heisenberg perche' il
        # CZ secondario (appena aggiunto sopra) tocca anche il reticolo
        # secondario di USC, quindi ricostruisco il tableau con i mapping
        # ormai definitivi (principale + entrambi i secondari).
        # In entrambi i casi la combinazione risultante riproduce ESATTAMENTE
        # (verificato) l'intero pattern richiesto, incluso il secondario, con
        # i soli collegamenti gia` fissati da E.2/E.3 — non servono nuovi
        # collegamenti secondari "al contrario".

        usc_zstab_vectors: Dict[int, np.ndarray] = {}
        for stab_z_usc, links in obj.usc_measure_z_links.items():
            vec = np.zeros(Nd_usc_full, dtype=int)
            for d, _ in links:
                vec[d] = 1
            usc_zstab_vectors[stab_z_usc] = vec
        usc_zstab_princ = {k: v[:n_usc * n_usc] for k, v in usc_zstab_vectors.items()}

        # F.1 — propagazione all'indietro attraverso il CNOT completo
        # (principale + secondario), senza bisogno di un tableau.
        cnot_rev_multi: Dict[int, List[int]] = defaultdict(list)
        for usc_q_, ldpc_targets in obj.cnot_data_usc_to_ldpc.items():
            for ldpc_q_ in ldpc_targets:
                cnot_rev_multi[ldpc_q_].append(usc_q_)

        for stab_z, links in obj.measure_z_links.items():
            target_usc = np.zeros(Nd_usc_full, dtype=int)
            for d, _ in links:
                for uq in cnot_rev_multi.get(d, []):
                    target_usc[uq] ^= 1

            combo = solve_gf2_combo(usc_zstab_princ, target_usc[:n_usc * n_usc])
            obj.cnot_z_measure_ldpc_to_usc[stab_z] = combo

            full = np.zeros(Nd_usc_full, dtype=int)
            for k in combo:
                full ^= usc_zstab_vectors[k]
            if not np.array_equal(full, target_usc):
                raise RuntimeError(
                    f"F.1: lo Z-stab LDPC {stab_z} richiede un collegamento "
                    "secondario CNOT non ancora previsto da E.2 (caso non "
                    "gestito per questo (n, k))."
                )

        # F.2 — richiede la propagazione completa CNOT+CZ coi mapping ormai
        # definitivi (il CZ secondario e` stato aggiunto solo poco sopra).
        prep_circuit_full = stim.Circuit()
        prep_circuit_full.append_operation("I", [total_q - 1])
        for usc_q_, ldpc_targets in obj.cnot_data_usc_to_ldpc.items():
            for ldpc_q_ in ldpc_targets:
                prep_circuit_full.append_operation("CNOT", [usc_global(usc_q_), ldpc_q_])
        for usc_q_, ldpc_targets in obj.cz_data_usc_to_ldpc.items():
            for ldpc_q_ in ldpc_targets:
                prep_circuit_full.append_operation("CZ", [usc_global(usc_q_), ldpc_q_])
        prep_tableau_full = prep_circuit_full.to_tableau(ignore_noise=True)

        for stab_x, links in obj.measure_x_links.items():
            data = [d for d, _ in links]
            ps = stim.PauliString(total_q)
            for d in data:
                ps[d] = 'X'
            out = prep_tableau_full(ps)

            target_usc = np.zeros(Nd_usc_full, dtype=int)
            for local in range(Nd_usc_full):
                if out[usc_global(local)] in (2, 3):
                    target_usc[local] = 1

            combo = solve_gf2_combo(usc_zstab_princ, target_usc[:n_usc * n_usc])
            obj.cz_measure_x_ldpc_to_z_usc[stab_x] = combo

            full = np.zeros(Nd_usc_full, dtype=int)
            for k in combo:
                full ^= usc_zstab_vectors[k]
            if not np.array_equal(full, target_usc):
                raise RuntimeError(
                    f"F.2: lo X-stab LDPC {stab_x} richiede un collegamento "
                    "secondario CZ non ancora previsto da E.3 (caso non "
                    "gestito per questo (n, k))."
                )

        # Dizionari inversi (qubit LDPC -> qubit USC che lo controlla)
        for usc_q in obj.cz_data_usc_to_ldpc.keys():
            for ldpc_q in obj.cz_data_usc_to_ldpc[usc_q]:
                obj.cz_data_ldpc_to_usc[ldpc_q] = usc_q

        for usc_q in obj.cnot_data_usc_to_ldpc.keys():
            for ldpc_q in obj.cnot_data_usc_to_ldpc[usc_q]:
                obj.cnot_data_ldpc_to_usc[ldpc_q] = usc_q

        obj.cz_data_ldpc_to_usc = dict(sorted(obj.cz_data_ldpc_to_usc.items()))
        obj.cnot_data_ldpc_to_usc = dict(sorted(obj.cnot_data_ldpc_to_usc.items()))

        return obj

    # ── Conversione indici locali -> indici globali stim ─────────────────────
    # Layout globale:
    #   [LDPC data | LDPC X anc | LDPC Z anc | USC data | USC X anc | USC Z anc]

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
        return data_index + len(self.data_positions) + len(self.measure_positions) + len(self.usc_data_positions)

    def index_usc_measure_z_conversion(self, data_index: int) -> int:
        """Indice globale stim dell'ancilla Z-stab USC con indice locale data_index."""
        return (data_index + len(self.data_positions) + len(self.measure_positions)
                + len(self.usc_data_positions) + len(self.usc_measure_x_positions))


@dataclass
class CircuitParameters:
    after_gate_depolarization: float = 0
    before_measure_flip_probability: float = 0.1 * after_gate_depolarization
    after_reset_flip_probability: float = 0.1 * after_gate_depolarization

     # Nearest-neighbour (or local) two-qubit unitary
    def append_CZ_depolarization(
            self,
            circuit: stim.Circuit,
            targets: List[int],
    ) -> None:
        circuit.append_operation("CZ", targets)
        if self.after_gate_depolarization > 0:
            circuit.append_operation("DEPOLARIZE2", targets, self.after_gate_depolarization)

    # Nearest-neighbour (or local) two-qubit unitary
    def append_CNOT_depolarization(
            self,
            circuit: stim.Circuit,
            targets: List[int],
    ) -> None:
        circuit.append_operation("CNOT", targets)
        if self.after_gate_depolarization > 0:
            circuit.append_operation("DEPOLARIZE2", targets, self.after_gate_depolarization)
            
    def append_measure_reset(
            self,
            circuit: stim.Circuit,
            targets: List[int],
            basis: str = "Z"
    ) -> None:
        append_anti_basis_error(circuit, targets, self.before_measure_flip_probability, basis)
        circuit.append_operation("MR" + basis, targets)
        append_anti_basis_error(circuit, targets, self.after_reset_flip_probability, basis)
 

    def append_measure(self, circuit: stim.Circuit, targets: List[int], basis: str = "Z") -> None:
        append_anti_basis_error(circuit, targets, self.before_measure_flip_probability, basis)
        circuit.append_operation("M" + basis, targets)


    def append_reset(self, circuit: stim.Circuit, targets: List[int], basis: str = "Z") -> None:
        circuit.append_operation("R" + basis, targets)
        append_anti_basis_error(circuit, targets, self.after_reset_flip_probability, basis)



# ══════════════════════════════════════════════════════════════════════════════
# CODE GENERATOR — inizializzazione dei qubit di LDPC e USC.
#   - Qubit dati LDPC : |0>  (RZ)   (memoria Z, osservabile finale in base X)
#   - Qubit dati USC  : |+>  (RX)   (risorsa per il gate-teleport CNOT+CZ)
#   - Tutte le ancille (LDPC e USC): |0>  (RZ)
# ══════════════════════════════════════════════════════════════════════════════

def code_generator(geometry: Geometry, errors:CircuitParameters) -> stim.Circuit:
    circuit = stim.Circuit()

    # ── LDPC CODE ────────────────────────────────────────────────────────────

    # Disposizione dei qubit data
    for q, (x, y) in sorted(geometry.data_positions.items(), key=lambda item: (-item[1][1], item[1][0])):
        circuit.append_operation("QUBIT_COORDS", [q], [x, y])

    # Disposizione dei qubit misura X
    for q, (x, y) in sorted(geometry.measure_x_positions.items(), key=lambda item: (-item[1][1], item[1][0])):
        circuit.append_operation("QUBIT_COORDS", [geometry.index_measure_x_conversion(q)], [x, y])

    # Disposizione dei qubit misura Z
    for q, (x, y) in sorted(geometry.measure_z_positions.items(), key=lambda item: (-item[1][1], item[1][0])):
        circuit.append_operation("QUBIT_COORDS", [geometry.index_measure_z_conversion(q)], [x, y])

    # Inizializzazione dei qubit data in |0>
    errors.append_reset(circuit, [q for q in geometry.data_positions.keys()], basis="Z")

    # Inizializzazione dei qubit di misura X in |0>
    errors.append_reset(circuit, [geometry.index_measure_x_conversion(q) for q in geometry.measure_x_positions.keys()], basis="Z")

    # Inizializzazione dei qubit di misura Z in |0>
    errors.append_reset(circuit, [geometry.index_measure_z_conversion(q) for q in geometry.measure_z_positions.keys()], basis="Z")

    # ── USC CODE ─────────────────────────────────────────────────────────────

    # Disposizione dei qubit USC data
    for q, (x, y) in sorted(geometry.usc_data_positions.items(), key=lambda item: (-item[1][1], item[1][0])):
        circuit.append_operation("QUBIT_COORDS", [geometry.index_usc_data_conversion(q)], [x, y])

    # Disposizione dei qubit misura X USC
    for q, (x, y) in sorted(geometry.usc_measure_x_positions.items(), key=lambda item: (-item[1][1], item[1][0])):
        circuit.append_operation("QUBIT_COORDS", [geometry.index_usc_measure_x_conversion(q)], [x, y])

    # Disposizione dei qubit misura Z USC
    for q, (x, y) in sorted(geometry.usc_measure_z_positions.items(), key=lambda item: (-item[1][1], item[1][0])):
        circuit.append_operation("QUBIT_COORDS", [geometry.index_usc_measure_z_conversion(q)], [x, y])

    # Inizializzazione dei qubit data USC in |+>  (risorsa per il CNOT/CZ trasversale)
    errors.append_reset(circuit, [geometry.index_usc_data_conversion(q) for q in geometry.usc_data_positions.keys()], "X")

    # Inizializzazione dei qubit di misura X USC in |0>
    errors.append_reset(circuit, [geometry.index_usc_measure_x_conversion(q) for q in geometry.usc_measure_x_positions.keys()], basis="Z")

    # Inizializzazione dei qubit di misura Z USC in |0>
    errors.append_reset(circuit, [geometry.index_usc_measure_z_conversion(q) for q in geometry.usc_measure_z_positions.keys()], basis="Z")

    circuit.append_operation("TICK", [])

    return circuit



def ldpc_qec_round(geometry: Geometry, circuit: stim.Circuit, errors: CircuitParameters,
                   round: int, meas_per_inter_round: Optional[int] = None,
                   post_cnot: bool = False, post_cz: bool = False) -> stim.Circuit:
    """
    Ciclo QEC LDPC.

    Parametri:
      round: indice del round.
      meas_per_inter_round: numero di misure fra il blocco LDPC corrente e il
        blocco LDPC del round precedente (tipicamente NXR+NZR = un round USC
        completo; 0 se non c'e` nulla in mezzo, es. round LDPC-only di memoria
        dopo la misura finale di USC).  Default: NXR+NZR.
      post_cnot: se True, aggiunge la cross-correlation F.1 al detector Z:
        un errore X su USC propaga (via CNOT) come X anche su LDPC, quindi
        flippa SIA lo Z-stab USC pre-CNOT SIA lo Z-stab LDPC corrente.
      post_cz: se True, aggiunge la cross-correlation F.2 al detector X:
        un errore X su USC propaga (via CZ) come Z su LDPC, quindi flippa SIA
        lo Z-stab USC pre-CZ SIA l'X-stab LDPC corrente.
    """

    #Misuro Z-Stabilizers: ricordare che i qubit di misura-Z sono i target dei CZ e i dati sono i control

    if(geometry.k > 1):
        #Applico i CNOT tra qubit misura-Z e qubit dati a k-UP
        for q in geometry.measure_z_links.keys():
            for link in geometry.measure_z_links[q]:
                if(link[1]=='k-up'):
                    errors.append_CNOT_depolarization(circuit, [link[0], geometry.index_measure_z_conversion(q)])
        circuit.append_operation("TICK", [])    

        #Applico i CNOT tra quibit di misura-Z e qubit dati a k-RIGHT
        for q in geometry.measure_z_links.keys():
            for link in geometry.measure_z_links[q]:
                if(link[1]=='k-right'):
                    errors.append_CNOT_depolarization(circuit, [link[0], geometry.index_measure_z_conversion(q)])
        circuit.append_operation("TICK", [])

    #Applco i CNOT tra qubit di misura-Z e qubit dati DOWN
    for q in geometry.measure_z_links.keys():
        for link in geometry.measure_z_links[q]:
            if(link[1]=='down'):
                errors.append_CNOT_depolarization(circuit, [link[0], geometry.index_measure_z_conversion(q)])
    circuit.append_operation("TICK", [])

    #Applico i CNOT tra qubit di misura-Z e qubit dati LEFT
    for q in geometry.measure_z_links.keys():
        for link in geometry.measure_z_links[q]:
            if(link[1]=='left'):
                errors.append_CNOT_depolarization(circuit, [link[0], geometry.index_measure_z_conversion(q)])
    circuit.append_operation("TICK", [])

    #Applico i CNOT tra qubit di misura-Z e qubit dati UP
    for q in geometry.measure_z_links.keys():   
        for link in geometry.measure_z_links[q]:
            if(link[1]=='up'):
                errors.append_CNOT_depolarization(circuit, [link[0], geometry.index_measure_z_conversion(q)])
    circuit.append_operation("TICK", [])

    #Applico i CNOT tra qubit di misura-X e qubit dati RIGHT
    for q in geometry.measure_z_links.keys():
        for link in geometry.measure_z_links[q]:
            if(link[1]=='right'):
                errors.append_CNOT_depolarization(circuit, [link[0], geometry.index_measure_z_conversion(q)])
    circuit.append_operation("TICK", [])



    #Misuro X-Stabilizers: ricordare che i qubit di misura-X sono i control e i dati sono i target

    #Applico Hadamard su tutti i qubit di misura-X
    for q in geometry.measure_x_positions.keys():
        circuit.append_operation("H", geometry.index_measure_x_conversion(q))
    circuit.append_operation("TICK", [])

    if(geometry.k > 1):


        for q in geometry.measure_x_links.keys():
            for link in geometry.measure_x_links[q]:
                if(link[1]=='k-down'):
                    errors.append_CNOT_depolarization(circuit, [geometry.index_measure_x_conversion(q), link[0]])
        circuit.append_operation("TICK", [])



        #Applico i CNOT tra qubit misura-X e qubit dati k-LEFT

        for q in geometry.measure_x_links.keys():
            for link in geometry.measure_x_links[q]:
                if(link[1]=='k-left'):
                    errors.append_CNOT_depolarization(circuit, [geometry.index_measure_x_conversion(q), link[0]])
        circuit.append_operation("TICK", [])


    #Applico i CNOT tra qubit misura-X e qubit dati UP

    for q in geometry.measure_x_links.keys():
        for link in geometry.measure_x_links[q]:
            if(link[1]=='up'):
                errors.append_CNOT_depolarization(circuit, [geometry.index_measure_x_conversion(q), link[0]])
    circuit.append_operation("TICK", [])


    #Applico i CNOT tra qubit misura-X e qubit dati RIGHT

    for q in geometry.measure_x_links.keys():
        for link in geometry.measure_x_links[q]:
            if(link[1]=='right'):
                errors.append_CNOT_depolarization(circuit, [geometry.index_measure_x_conversion(q), link[0]])
    circuit.append_operation("TICK", [])


    #Applico i NOT tra qubit misura-X e qubit dati DOWN

    for q in geometry.measure_x_links.keys():
        for link in geometry.measure_x_links[q]:
            if(link[1]=='down'):
                errors.append_CNOT_depolarization(circuit, [geometry.index_measure_x_conversion(q), link[0]])
    circuit.append_operation("TICK", [])


    #Applico i CNOT tra qubit misura-X e qubit dati LEFT

    for q in geometry.measure_x_links.keys():
        for link in geometry.measure_x_links[q]:
            if(link[1]=='left'):
                errors.append_CNOT_depolarization(circuit, [geometry.index_measure_x_conversion(q), link[0]])
    circuit.append_operation("TICK", [])


    #Riapplico Hadamard su tutti i qubit di misura-X
    for q in geometry.measure_x_positions.keys():
        circuit.append_operation("H", geometry.index_measure_x_conversion(q))  
    circuit.append_operation("TICK", [])

    #Misura degli stabilizers: prima X e poi Z
    errors.append_measure_reset(circuit, [geometry.index_measure_x_conversion(q) for q in geometry.measure_x_positions.keys()])
    errors.append_measure_reset(circuit, [geometry.index_measure_z_conversion(q) for q in geometry.measure_z_positions.keys()])


    # -- Detector -------------------------------------------------------------
    #
    # Conteggi delle misure:
    #   NX   = n. stabilizzatori X LDPC          NZ  = n. stabilizzatori Z LDPC
    #   NL   = NX + NZ  (ancilla LDPC per round)
    #   NXR  = n. stab X USC    NZR = n. stab Z USC
    NX = len(geometry.measure_x_positions)
    NZ = len(geometry.measure_z_positions)
    NL = len(geometry.measure_positions)
    NXR = len(geometry.usc_measure_x_positions)
    NZR = len(geometry.usc_measure_z_positions)
    if meas_per_inter_round is None:
        meas_per_inter_round = NXR + NZR
    gap = meas_per_inter_round

    # -- Round 0: init in |0>, SOLO Z-stab deterministici (X-stab random) ------
    if (round == 0):
        for q in geometry.measure_z_positions.keys():
            x, y = geometry.measure_z_positions[q]
            circuit.append_operation("DETECTOR", [stim.target_rec(q - NZ)], [x, y, 0])

    # -- Round >= 1: memoria X + Z per-stab, con cross-correlation opzionale ---
    else:
        for stab_x in geometry.measure_x_positions.keys():
            x, y = geometry.measure_x_positions[stab_x]
            corrente   = stim.target_rec(stab_x - NL)
            precedente = stim.target_rec(stab_x - 2 * NL - gap)
            targets = [corrente, precedente]
            # F.2 -- post-CZ: un errore X su USC propaga come Z su LDPC, flippando
            # SIA lo Z-stab USC pre-CZ SIA questo X-stab LDPC.
            if post_cz and stab_x in geometry.cz_measure_x_ldpc_to_z_usc:
                for stab_z_usc in geometry.cz_measure_x_ldpc_to_z_usc[stab_x]:
                    targets.append(stim.target_rec(stab_z_usc - 2 * NL - gap - NZR))
            circuit.append_operation("DETECTOR", targets, [x, y, round])

        for stab_z in geometry.measure_z_positions.keys():
            x, y = geometry.measure_z_positions[stab_z]
            corrente   = stim.target_rec(stab_z - NZ)
            precedente = stim.target_rec(stab_z - NL - gap - NZ)
            targets = [corrente, precedente]
            # F.1 -- post-CNOT: un errore X su USC propaga come X su LDPC, flippando
            # SIA lo Z-stab USC pre-CNOT SIA questo Z-stab LDPC.
            if post_cnot and stab_z in geometry.cnot_z_measure_ldpc_to_usc:
                for stab_z_usc in geometry.cnot_z_measure_ldpc_to_usc[stab_z]:
                    targets.append(stim.target_rec(stab_z_usc - 2 * NL - gap - NZR))
            circuit.append_operation("DETECTOR", targets, [x, y, round])

    return circuit




def ldpc_code_final_measure(geometry: Geometry, circuit: stim.Circuit, errors: CircuitParameters, round: int) -> stim.Circuit:

    errors.append_measure(circuit, [q for q in geometry.data_positions.keys()], "X")

    #Correggo nel caso limite in cui considero d=2 --> round = 2, nonostante devo fare almeno 3 round di QEC: (0,1,2)
    if(round == 2):
        round+=1

    #Per gli stabilizers Z confronto tutti i qubit data con lo stabilizer del round precedente
    for q in geometry.measure_x_positions.keys():
            circuit.append_operation("DETECTOR", [stim.target_rec(link-len(geometry.data_positions)) for link , _ in geometry.measure_x_links[q]]
                                        + [stim.target_rec(q-len(geometry.data_positions)-len(geometry.measure_positions))],
                                        [geometry.measure_x_positions[q][0], geometry.measure_x_positions[q][1],  round])

    circuit.append_operation("TICK", [])

    #Aggiungo il prodotto di osservabili USC (prima riga) e LDPC (X_bar rappresentazione 0)
    circuit.append_operation("OBSERVABLE_INCLUDE",
                 [stim.target_rec(q  - len(geometry.data_positions)- len(geometry.usc_data_positions) - (round-2)*len(geometry.measure_positions)) for q in range(geometry.usc_n)]
                + [stim.target_rec(q -len(geometry.data_positions)) for q in geometry.x_logical_representations[0]]
                             , 0 )

    return circuit


def usc_qec_round(geometry: Geometry, circuit: stim.Circuit, errors: CircuitParameters,
                   round: int, meas_per_inter_round: Optional[int] = None,
                   post_cnot: bool = False, post_cz: bool = False) -> stim.Circuit:
    """
    Ciclo QEC USC (round 0 e 1, misura NON distruttiva di ancelle X e Z).
    Va chiamato PRIMA di ldpc_qec_round nello stesso round (stessa convenzione
    gia` usata in Z-rotation per rsc_qec_S).

    Parametri:
      meas_per_inter_round: numero di misure fra questo round USC e il
        precedente round USC (tipicamente NX_L+NZ_L = un round LDPC completo).
        Default: NX_L+NZ_L.
      post_cnot: se True, aggiunge la cross-correlation F.4 al detector X:
        un errore Z su LDPC propaga (via CNOT, gia` applicato) come Z anche
        su USC, quindi flippa SIA l'X-stab LDPC pre-CNOT (round 0) SIA
        questo X-stab USC.
      post_cz: riservato (nessuna cross e` richiesta sull'X-stab USC in
        questo round per il CZ: il CZ e` gestito da usc_code_final_measure).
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
    # NOTA: USC (come LDPC, Sezione B/D) etichetta i link con 'up'/'down'/
    # 'left'/'right' (non 'NW'/'NE'/'SW'/'SE', che sono le diagonali usate
    # dal reticolo RSC ruotato) -- stesso ordine di ldpc_qec_round.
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
    #   Z, esattamente come i vecchi Z-gauge di Bacon-Shor dopo l'init).
    if (round == 0):
        for q, (x, y) in geometry.usc_measure_x_positions.items():
            circuit.append_operation("DETECTOR", [stim.target_rec(q - NXR - NZR)], [x, y, 0])

    # Round 1: post-CNOT. Z-stab: confronto semplice col round precedente
    #   (il CNOT non propaga errori che flippano lo Z-stab USC). X-stab:
    #   confronto col round precedente + cross F.4 (LDPC round0 X-stab,
    #   misurato prima del CNOT).
    elif (round == 1):
        for q, (x, y) in geometry.usc_measure_z_positions.items():
            corrente   = stim.target_rec(q - NZR)
            precedente = stim.target_rec(q - NXR - 2 * NZR - gap)
            circuit.append_operation("DETECTOR", [corrente, precedente], [x, y, round])

        for q, (x, y) in geometry.usc_measure_x_positions.items():
            corrente   = stim.target_rec(q - NXR - NZR)
            precedente = stim.target_rec(q - 2 * NXR - 2 * NZR - gap)
            targets = [corrente, precedente]
            # F.4 -- post-CNOT: un errore Z su LDPC propaga come Z su USC,
            # flippando SIA l'X-stab LDPC pre-CNOT SIA questo X-stab USC.
            if post_cnot and q in geometry.cnot_measure_x_usc_to_x_ldpc:
                for stab_x_ldpc in geometry.cnot_measure_x_usc_to_x_ldpc[q]:
                    targets.append(stim.target_rec(stab_x_ldpc - NXR - NZR - gap))
            circuit.append_operation("DETECTOR", targets, [x, y, round])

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
      ... -> usc_qec_round(1, post_cnot) -> ldpc_qec_round(1, post_cnot)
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

    # Nessun OBSERVABLE_INCLUDE qui: la riga 0 di USC da sola (senza il termine
    # LDPC) e` intrinsecamente casuale a causa della teleportazione via CNOT
    # (eredita la casualita` del combo LDPC nativo misurato al round 0) e non
    # e` protetta da nessun detector -- accoppiarla alla rappresentazione 0 di
    # LDPC richiede la misura finale di LDPC, che non e` ancora avvenuta a
    # questo punto del circuito (target_rec non può riferirsi a una misura
    # futura). L'osservabile logica corretta (riga 0 USC x rappresentazione 0
    # LDPC) e` definita in ldpc_code_final_measure, dove entrambi i termini
    # sono gia` stati misurati.

    circuit.append_operation("TICK", [])

    return circuit



def cnot_usc_lpdc(geometry:Geometry, circuit: stim.Circuit, errors:CircuitParameters) -> stim.Circuit:

    """
    Applico il CNOT trasversale tra ogni riga del surface code (USC, control)
    e le differenti rappresentazioni disgiunte dell'operatore logico X (righe)
    dell'LDPC code (target): teleporta X_bar_USC in LDPC.
    """

    for usc_q in geometry.cnot_data_usc_to_ldpc.keys():
        for ldpc_q in geometry.cnot_data_usc_to_ldpc[usc_q]:
            errors.append_CNOT_depolarization(circuit, [geometry.index_usc_data_conversion(usc_q), ldpc_q])

    circuit.append_operation("TICK", [])

    return circuit



def cz_usc_lpdc(geometry:Geometry, circuit: stim.Circuit, errors:CircuitParameters) -> stim.Circuit:

    """
    Applico il CZ trasversale tra ogni riga del surface code (USC) e le
    differenti rappresentazioni disgiunte dell'operatore logico Z (colonne)
    dell'LDPC code: teleporta Z_bar_USC in LDPC.
    """

    for usc_q in geometry.cz_data_usc_to_ldpc.keys():
        for ldpc_q in geometry.cz_data_usc_to_ldpc[usc_q]:
            errors.append_CZ_depolarization(circuit, [geometry.index_usc_data_conversion(usc_q), ldpc_q])

    circuit.append_operation("TICK", [])

    return circuit




def rotation_protocol(n: int, k:int, p_err: float, q_L:int) -> stim.Circuit:

    #Costruzione circuito ed inizializzazione qubit (LDPC |0>, USC data |+>, USC/LDPC ancilla |0>)
    geom = Geometry.from_matrix(n, k, q_L)
    rounds = compute_code_distance(geom.h)
    errors = CircuitParameters(p_err, p_err, p_err)
    circuit = code_generator(geom, errors)



    #Round 0: primo ciclo di QEC (USC prima, poi LDPC)
    circuit = usc_qec_round(geom, circuit, errors, 0)
    circuit = ldpc_qec_round(geom, circuit, errors, 0)
    circuit.append_operation("TICK", [])
    circuit.append_operation("SHIFT_COORDS", [], [0.0, 0.0, 1.0])


    #Applico il CNOT trasversale USC -> LDPC (teleporta X_bar)
    circuit = cnot_usc_lpdc(geom, circuit, errors)


    #Round 1: QEC post-CNOT, con cross-correlation F.1 (Z-stab LDPC) e F.4 (X-stab USC)
    circuit = usc_qec_round(geom, circuit, errors, 1, post_cnot=True)
    circuit = ldpc_qec_round(geom, circuit, errors, 1, post_cnot=True)
    circuit.append_operation("TICK", [])
    circuit.append_operation("SHIFT_COORDS", [], [0.0, 0.0, 1.0])


    #Applico il CZ trasversale USC -> LDPC (teleporta Z_bar)
    circuit = cz_usc_lpdc(geom, circuit, errors)


    #Round 2: misura finale distruttiva di USC (F.3 su X-stab USC) + QEC LDPC post-CZ (F.2 su X-stab LDPC)
    circuit = usc_code_final_measure(geom, circuit, errors, 2)
    circuit = ldpc_qec_round(geom, circuit, errors, 2, meas_per_inter_round=len(geom.usc_data_positions), post_cz=True)
    circuit.append_operation("TICK", [])
    circuit.append_operation("SHIFT_COORDS", [], [0.0, 0.0, 1.0])

    #Round di error correction successivi (LDPC-only, nessun gap: USC e` gia` stato misurato)
    for round in range(3, rounds, 1):
        circuit = ldpc_qec_round(geom, circuit, errors, round, meas_per_inter_round=0)
        circuit.append_operation("TICK", [])
        circuit.append_operation("SHIFT_COORDS", [], [0.0, 0.0, 1.0])

    circuit = ldpc_code_final_measure(geom, circuit, errors, rounds)


    return circuit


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
def generate_example_tasks(n: int, p_indices:list[int]):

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
    
