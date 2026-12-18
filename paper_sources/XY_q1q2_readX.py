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



class Geometry:

    def __init__(self):

        # Dizionario coordinata -> indice qubit data (0, n*n + r*r - 1)
        self.data_labels: Dict[Tuple[float, float], int] = {}
         # Dizionario coordinata -> indice qubit di misura (0, 2*n*r - 1)
        self.measure_labels: Dict[Tuple[float, float], int] = {}

        # Dizionario indice qubit data (0, n*n + r*r - 1) -> coordinata 
        self.data_positions: Dict[int, Tuple[float, float]] = {}
        # Dizionario indice qubit di misura (0, 2*n*r - 1) -> coordinata
        self.measure_positions: Dict[int, Tuple[float, float]] = {}

        #Dizionario indice qubit di misura z (0, n*r - 1) -> coordinata
        self.measure_z_positions: Dict[int, Tuple[float, float]] = {}
        #Dizionario indice qubit di misura x (0, n*r - 1)-> coordinata
        self.measure_x_positions: Dict[int, Tuple[float, float]] = {}

        #Dizionario coordinata -> indice qubit di misura z (0, n*r -1)
        self.measure_z_labels: Dict[Tuple[float, float], int] = {}
        #Dizionario coordinata -> indice qubit di misura x (0, n*r -1)
        self.measure_x_labels: Dict[Tuple[float, float], int] = {}

        #dizionario collegamenti tra qubit di misura x (0, n*r -1) e qubit di dati (0, n*n + r*r - 1)
        self.measure_x_links: Dict[int, List[Tuple[int,str]]] = defaultdict(list)
        #dizionario collegamenti tra qubit di misura z e qubit di dati (0, n*n + r*r - 1)
        self.measure_z_links: Dict[int, List[Tuple[int,str]]] = defaultdict(list)

        #Dizionario collegamenti di un data qubit a tutti i stabilizers X che ci interagiscono
        self.data_x_links: Dict[int, List[int]] = defaultdict(list)

        #Dizionario collegamenti di un data qubit a tutti i stabilizers z che ci interagiscono
        self.data_z_links: Dict[int, List[int]] = defaultdict(list)

        #parametro n
        self.n: int

        #parametro k
        self.k: int

        #parametro r
        self.r: int 

        #matrice h
        self.h: np.ndarray
        
        #distanza 
        self.distance: int

        #parametri qi_L = (qi_1*k + qi_2) per identificare il primo qubit logico di riga qi_1 e colonna qi_2
        self.qi_1:int
        self.qi_2:int

        #parametri qj_L = (qj_1*k + qj_2) per identificare il secondo qubit logico di riga qj_1 e colonna qj_2
        self.qj_1:int
        self.qj_2:int

        #forma soluzioni
        self.kernel:List[np.ndarray] = []

        #Rappresentazioni disgiunte dell'operatore logico X del primo qubit logico
        self.x_logical_1_representations: List[List[int]] = []

        #Rappresentazioni disgiunte dell'operatore logico Z del primo qubit logico
        self.z_logical_1_representations: List[List[int]] = []

        #Rappresentazioni disgiunte dell'operatore logico X del secondo qubit logico
        self.x_logical_2_representations: List[List[int]] = []

        #Rappresentazioni disgiunte dell'operatore logico Z del secondo qubit logico
        self.z_logical_2_representations: List[List[int]] = []
    

    ############################################################################################################
        # Dizionario coordinata -> indice qubit data USC (0, n_usc*n_usc + r_usc*r_usc - 1)
        self.usc_data_labels: Dict[Tuple[float, float], int] = {}
        # Dizionario coordinata -> indice qubit di misura USC
        self.usc_measure_labels: Dict[Tuple[float, float], int] = {}

        # Dizionario indice qubit data USC -> coordinata
        self.usc_data_positions: Dict[int, Tuple[float, float]] = {}
        # Dizionario indice qubit di misura USC -> coordinata
        self.usc_measure_positions: Dict[int, Tuple[float, float]] = {}

        self.usc_measure_z_positions: Dict[int, Tuple[float, float]] = {}
        self.usc_measure_x_positions: Dict[int, Tuple[float, float]] = {}

        self.usc_measure_z_labels: Dict[Tuple[float, float], int] = {}
        self.usc_measure_x_labels: Dict[Tuple[float, float], int] = {}

        self.usc_measure_x_links: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
        self.usc_measure_z_links: Dict[int, List[Tuple[int, str]]] = defaultdict(list)

        self.usc_data_x_links: Dict[int, List[int]] = defaultdict(list)
        self.usc_data_z_links: Dict[int, List[int]] = defaultdict(list)

        # dimensioni del reticolo USC (HGP con k_usc=1)
        self.usc_n: int
        self.usc_r: int
        self.usc_h: np.ndarray

        # ── Mapping gate trasversali USC <-> LDPC ─────────────────────────────
        # Verso il primo qubit logico (rotazione Y: CNOT + CZ), principale via
        # rappresentazioni logiche (Sezione E.1), secondario via fan-out
        # (Sezione E.2b / E.3).
        self.cz_data_usc_to_ldpc_1: Dict[int, List[int]] = defaultdict(list)
        self.cnot_data_usc_to_ldpc_1: Dict[int, List[int]] = defaultdict(list)
        self.cz_data_ldpc_to_usc_1: Dict[int, int] = {}
        self.cnot_data_ldpc_to_usc_1: Dict[int, int] = {}

        # Verso il secondo qubit logico (rotazione X: solo CNOT), principale
        # via rappresentazioni logiche (Sezione E.1), secondario via fan-out
        # (Sezione E.2a).
        self.cnot_data_usc_to_ldpc_2: Dict[int, List[int]] = defaultdict(list)
        self.cnot_data_ldpc_to_usc_2: Dict[int, int] = {}

        # F.4-equivalenti: placchetta X USC <-> combinazione di X-stab nativi
        # di LDPC. I detector confrontano sempre col round USC precedente
        # (non round 0), quindi ciascuno chiude solo il contributo MARGINALE
        # del proprio CNOT: "_2" al round 1 (CNOT-q2 appena applicato), "_1"
        # al round 2 (CNOT-q1 appena applicato, con CNOT-q2 gia` chiuso da
        # round 1 -- NON cumulativo).
        self.cnot_measure_x_usc_to_x_ldpc_2: Dict[int, List[int]] = defaultdict(list)
        self.cnot_measure_x_usc_to_x_ldpc_1: Dict[int, List[int]] = defaultdict(list)

        # F.3-equivalente: placchetta X USC <-> combinazione di Z-stab nativi
        # di LDPC, chiusura finale (post CNOT-q2+CNOT-q1+CZ-q1) per q1 --
        # stessa logica della F.3 di Y-rotation (il CZ dopo i CNOT introduce
        # contaminazione Y/Z, richiede un tableau).
        self.cz_measure_x_usc_to_z_ldpc_1: Dict[int, List[int]] = defaultdict(list)

        # F.1-equivalenti ("al contrario"): Z-stab nativo di LDPC <-> combo di
        # Z-stab nativi di USC, stessa logica MARGINALE di sopra (round1:
        # solo q2; round2: solo il contributo marginale di q1).
        self.cnot_z_measure_ldpc_to_usc_2: Dict[int, List[int]] = defaultdict(list)
        self.cnot_z_measure_ldpc_to_usc_1: Dict[int, List[int]] = defaultdict(list)

        # F.2-equivalente ("al contrario"): X-stab nativo di LDPC <-> combo di
        # Z-stab nativi di USC, chiusura finale cumulativa, richiede tableau
        # (stessa logica della F.2 di Y-rotation).
        self.cz_measure_x_ldpc_to_z_usc_1: Dict[int, List[int]] = defaultdict(list)
    @classmethod
    def from_matrix(cls, n:int, k:int, q_l1:int, q_l2:int, layout: str = 'grid'):
        obj = cls()
        h = matrix_generator(n,k)
        obj.h = h
        r = n - k 
        obj.r = r
        obj.n = n
        obj.k = k 


        #Calcolo distanza codice
        if(k%2 == 0):
            s= int(n/(k**2 - 1))

            if(n % (k**2 - 1) == 0 ):
                obj.distance = int(s*(k**2 + 6*k - 8)/4)
            elif((n - k) % (k**2 - 1) == 0):
                obj.distance = int(s*(k**2 + 6*k - 8)/4) + 1
            else:
                raise ValueError("n e k non garantiscono la stessa lunghezza degli operatori.")

        
        elif(k%2 != 0):
            s = int(n/(k**2 - k  + 1))

            if(n % (k**2 - k + 1) == 0 ):
                obj.distance = int(s*(k**2 + 4*k - 5)/4)
            elif((n - k) % (k**2 - k + 1) == 0):
                obj.distance = int(s*(k**2 + 4*k - 5)/4) + 1
            else:
                raise ValueError("n e k non garantiscono la stessa lunghezza degli operatori.")



        # Reticolo principale
        for i in range(n):
            for j in range(n):
                idx = i * n + j
                x = j
                y = n - 1 - i
                obj.data_positions[idx] = (x, y)
                obj.data_labels[(x, y)] = idx
                

        # Reticolo secondario
        for i in range(r):
            for j in range(r):
                idx = n*n + i * r + j
                x = j + 0.5
                y = n - 1.5 - i
                obj.data_positions[idx] = (x, y)
                obj.data_labels[(x, y)] = idx
               

        # measurement qubits
        #I qubit di misura sono indicizzati considerando l'ordine
        # delle righe della matrice HGP che descrive i rispettivi stabilizers
        # i primi n*r sono dati dalle dighe di H_x e i secondi n*r da H_z

        #X stabilizers measure qubits
        for i in range(r):
            for j in range(n):
                idx = i*n + j
                x = j
                y = n - 1.5 - i
                obj.measure_positions[idx] = (x, y)
                obj.measure_x_positions[idx] = (x, y)
                obj.measure_labels[(x, y)] = idx
                obj.measure_x_labels[(x, y)] = idx
                

        #Z stabilizers measure qubits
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
        #Hq[0] = Hx
        #Hq[1] = Hz
        

        #Links measure qubits - data qubits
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

        #linking data qubit with their different stabilizers

        #scorro tu tutti i data qubit
        for data in range(n*n + r*r):
            #scorro tu sutti gli stabilziers
            for measure in range(n*r):
                for tuple in obj.measure_x_links[measure]:
                    if (data == tuple[0]):
                        if(measure not in obj.data_x_links[data]):
                            obj.data_x_links[data].append(measure)

                for tuple in obj.measure_z_links[measure]:
                    for tuple in obj.measure_z_links[measure]:
                        if (data == tuple[0]):
                            if(measure not in obj.data_z_links[data]):
                                obj.data_z_links[data].append(measure)
        
                
        #Calcolo le rappresentazioni degli operatori logici X e Z del qubit logico q_l selezionato
        GF2 = galois.GF(2)
        H = GF2(h)
        ker = H.null_space()

        kernel_list = [np.array(ker[i]) for i in range(ker.shape[0])]
        obj.kernel = kernel_list

        #parametri di individualizzazione del primo qubit logico di riga qi_1 e colonna qi_2
        qi_1 = int(q_l1 / k)
        qi_2 = q_l1 % k
        obj.qi_1 = qi_1  
        obj.qi_2 = qi_2

        #Osservabili logiche associate al primo qubit logico 
        obj.x_logical_1_representations = X_disjoint_representations(H, logicalX_indices(ker[qi_2],qi_1))
        obj.z_logical_1_representations = Z_disjoint_representations(H, logicalZ_indices(ker[qi_1],qi_2))


        #parametri di individualizzazione del primo qubit logico di riga qi_1 e colonna qi_2
        qj_1 = int(q_l2 / k)
        qj_2 = q_l2 % k
        obj.qj_1 = qj_1
        obj.qj_2 = qj_2

        #Osservabili logiche associate al secondo qubit logico 
        obj.x_logical_2_representations = X_disjoint_representations(H, logicalX_indices(ker[qj_2],qj_1))
        obj.z_logical_2_representations = Z_disjoint_representations(H, logicalZ_indices(ker[qj_1],qj_2))


        ####################################################################################################
        # D — Reticolo USC (Unrotated Surface Code), costruito via hypergraph
        # product della matrice di controllo della codice a ripetizione
        # classica (k_usc=1) -- stessa costruzione del reticolo LDPC (Sezione
        # B) applicata con k_usc=1, che elimina ogni k-link.
        n_usc = obj.distance
        k_usc = 1
        r_usc = n_usc - k_usc
        h_usc = matrix_generator(n_usc, k_usc)
        obj.usc_n = n_usc
        obj.usc_r = r_usc
        obj.usc_h = h_usc

        # Offset verticale: USC posizionato sopra il reticolo LDPC (continuita`
        # visiva, nessun significato fisico).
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
        # E.1 — Reticolo PRINCIPALE: ogni riga i di USC si mappa alla i-esima
        # rappresentazione disgiunta di ciascun operatore logico coinvolto:
        # X del qubit logico 2 (CNOT, rotazione X), X e Z del qubit logico 1
        # (CNOT+CZ, rotazione Y). Stessa logica gia` usata per il singolo
        # qubit in Y-rotation, qui applicata a tre mapping in parallelo sulla
        # STESSA griglia USC.
        if (obj.distance != len(obj.x_logical_1_representations)):
            raise ValueError("La distanza del codice LPDC non corrisponde al numero di rappresentazioni dell'operatore logico X (qubit 1).")
        if (obj.distance != len(obj.x_logical_2_representations)):
            raise ValueError("La distanza del codice LPDC non corrisponde al numero di rappresentazioni dell'operatore logico X (qubit 2).")
        if (obj.distance != len(obj.z_logical_1_representations)):
            raise ValueError("La distanza del codice LPDC non corrisponde al numero di rappresentazioni dell'operatore logico Z (qubit 1).")

        for i in range(obj.distance):
            for j in range(obj.distance):
                for l in range(int(len(obj.z_logical_1_representations[i]) / n_usc)):
                    obj.cz_data_usc_to_ldpc_1[i * n_usc + j].append(obj.z_logical_1_representations[i][j + n_usc * l])
                for l in range(int(len(obj.x_logical_1_representations[i]) / n_usc)):
                    obj.cnot_data_usc_to_ldpc_1[i * n_usc + j].append(obj.x_logical_1_representations[i][j + n_usc * l])
                for l in range(int(len(obj.x_logical_2_representations[i]) / n_usc)):
                    obj.cnot_data_usc_to_ldpc_2[i * n_usc + j].append(obj.x_logical_2_representations[i][j + n_usc * l])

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
        # di tutti gli stabilizzatori nativi X/Z di LDPC.
        Nd_ldpc = len(obj.data_positions)
        ldpc_xstab_vectors: Dict[int, np.ndarray] = {}
        for stab_x, links in obj.measure_x_links.items():
            vec = np.zeros(Nd_ldpc, dtype=int)
            for d, _ in links:
                vec[d] = 1
            ldpc_xstab_vectors[stab_x] = vec
        ldpc_xstab_princ = {k: v[:n * n] for k, v in ldpc_xstab_vectors.items()}

        # Matrice di incidenza USC (geometrica, indipendente dal gate/bersaglio):
        # quali placchette X di USC toccano quale qubit secondario di USC.
        # Calcolata una sola volta, riusata da E.2a/E.2b/E.3.
        plaquette_secondary_usc: Dict[int, List[int]] = {}
        for stab_x_usc, links in obj.usc_measure_x_links.items():
            plaquette_secondary_usc[stab_x_usc] = [d for d, _ in links if d >= n_usc * n_usc]
        usc_secondary_qubits = sorted({q for secs in plaquette_secondary_usc.values() for q in secs})
        plaquette_ids = sorted(plaquette_secondary_usc.keys())
        incidence: Dict[int, np.ndarray] = {
            u: np.array([1 if u in plaquette_secondary_usc[p] else 0 for p in plaquette_ids])
            for u in usc_secondary_qubits
        }

        def fanout_secondary(cnot_or_cz_dict: Dict[int, List[int]], plaquette_req_secondary: Dict[int, np.ndarray]) -> None:
            # Per ciascun bit del reticolo secondario di LDPC, risolve quali
            # qubit secondari di USC vanno collegati li` (fan-out) perche' la
            # combinazione delle placchette coinvolte riproduca il pattern
            # richiesto -- muta cnot_or_cz_dict in place.
            for t in range(r * r):
                target_bit = np.array([plaquette_req_secondary[p][t] for p in plaquette_ids])
                if not target_bit.any():
                    continue
                sol = solve_gf2_combo(incidence, target_bit)
                for u in sol:
                    cnot_or_cz_dict[u].append(n * n + t)

        # E.2a — F.4 per il qubit logico 2 (round 1, solo CNOT-q2 applicato) ──
        # Identica alla E.2 di Y-rotation: per ogni placchetta X di USC,
        # impronta principale via cnot_data_usc_to_ldpc_2 -> combinazione
        # unica di X-stab nativi di LDPC -> pattern richiesto sul secondario,
        # riprodotto con fan-out CNOT su cnot_data_usc_to_ldpc_2.
        plaquette_req_secondary_2: Dict[int, np.ndarray] = {}
        for stab_x_usc, links in obj.usc_measure_x_links.items():
            principal_data = [d for d, _ in links if d < n_usc * n_usc]

            attached_ldpc = set()
            for d in principal_data:
                for lq in obj.cnot_data_usc_to_ldpc_2[d]:
                    attached_ldpc.add(lq)
            target_princ = np.zeros(n * n, dtype=int)
            for q in attached_ldpc:
                target_princ[q] = 1

            combo = solve_gf2_combo(ldpc_xstab_princ, target_princ)
            obj.cnot_measure_x_usc_to_x_ldpc_2[stab_x_usc] = combo

            full = np.zeros(Nd_ldpc, dtype=int)
            for kk in combo:
                full ^= ldpc_xstab_vectors[kk]
            plaquette_req_secondary_2[stab_x_usc] = full[n * n:]

        fanout_secondary(obj.cnot_data_usc_to_ldpc_2, plaquette_req_secondary_2)

        # E.2b — F.4 per il qubit logico 1 (round 2) ────────────────────────
        # ATTENZIONE: il detector di usc_qec_round confronta round2 con
        # round1 (non round0) -- round1 chiude gia` interamente il contributo
        # di CNOT-q2. Quindi qui serve SOLO il contributo MARGINALE di
        # CNOT-q1 (esattamente come E.2a per q2, usando SOLO
        # cnot_data_usc_to_ldpc_1), non la somma cumulativa dei due CNOT.
        plaquette_req_secondary_1: Dict[int, np.ndarray] = {}
        for stab_x_usc, links in obj.usc_measure_x_links.items():
            principal_data = [d for d, _ in links if d < n_usc * n_usc]

            attached_ldpc = set()
            for d in principal_data:
                for lq in obj.cnot_data_usc_to_ldpc_1[d]:
                    attached_ldpc.add(lq)
            target_princ = np.zeros(n * n, dtype=int)
            for q in attached_ldpc:
                target_princ[q] = 1

            combo = solve_gf2_combo(ldpc_xstab_princ, target_princ)
            obj.cnot_measure_x_usc_to_x_ldpc_1[stab_x_usc] = combo

            full = np.zeros(Nd_ldpc, dtype=int)
            for kk in combo:
                full ^= ldpc_xstab_vectors[kk]
            plaquette_req_secondary_1[stab_x_usc] = full[n * n:]

        fanout_secondary(obj.cnot_data_usc_to_ldpc_1, plaquette_req_secondary_1)

        # E.3 — F.3 per il qubit logico 1 (misura finale, CNOT-q2+CNOT-q1+CZ-q1) ─
        # Stessa identica logica della E.3 di Y-rotation: il CZ, applicato
        # dopo i due CNOT, introduce contaminazione Y/Z sui qubit gia`
        # toccati -- serve la vera propagazione di Heisenberg (tableau), non
        # un semplice lookup via dizionario. Il tableau va costruito con i
        # mapping ORMAI DEFINITIVI (CNOT-q2 ed CNOT-q1 gia` completi di
        # secondario da E.2a/E.2b, CZ-q1 ancora solo principale a questo
        # punto -- il fan-out del CZ viene aggiunto subito dopo).
        Nd_usc_full = len(obj.usc_data_positions)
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

        def build_prep_tableau() -> stim.Tableau:
            # Ricostruita da zero ogni volta che serve (mai riusata da uno
            # stato precedente): un tableau costruito PRIMA che un fan-out
            # secondario venga aggiunto sarebbe stale non appena quel
            # fan-out viene applicato.
            c = stim.Circuit()
            c.append_operation("I", [total_q - 1])
            for usc_q_, ldpc_targets in obj.cnot_data_usc_to_ldpc_2.items():
                for ldpc_q_ in ldpc_targets:
                    c.append_operation("CNOT", [usc_global(usc_q_), ldpc_q_])
            for usc_q_, ldpc_targets in obj.cnot_data_usc_to_ldpc_1.items():
                for ldpc_q_ in ldpc_targets:
                    c.append_operation("CNOT", [usc_global(usc_q_), ldpc_q_])
            for usc_q_, ldpc_targets in obj.cz_data_usc_to_ldpc_1.items():
                for ldpc_q_ in ldpc_targets:
                    c.append_operation("CZ", [usc_global(usc_q_), ldpc_q_])
            return c.to_tableau(ignore_noise=True)

        usc_x_plaquettes = {
            stab: [d for d, _ in links] for stab, links in obj.usc_measure_x_links.items()
        }

        prep_tableau = build_prep_tableau()

        plaquette_req_secondary_z1: Dict[int, np.ndarray] = {}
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
            obj.cz_measure_x_usc_to_z_ldpc_1[stab_x_usc] = combo

            full = np.zeros(Nd_ldpc, dtype=int)
            for kk in combo:
                full ^= ldpc_zstab_vectors[kk]
            plaquette_req_secondary_z1[stab_x_usc] = full[n * n:]

        fanout_secondary(obj.cz_data_usc_to_ldpc_1, plaquette_req_secondary_z1)

        # E.4 — Correlazioni "al contrario" ────────────────────────────────
        # F.1-equivalente (post-CNOT, puro lookup via dizionario, marginale
        # come in E.2b) e F.2-equivalente (post-CZ, richiede di nuovo un
        # tableau -- ricostruito ora che cz_data_usc_to_ldpc_1 include anche
        # il secondario appena aggiunto sopra).
        usc_zstab_vectors: Dict[int, np.ndarray] = {}
        for stab_z_usc, links in obj.usc_measure_z_links.items():
            vec = np.zeros(Nd_usc_full, dtype=int)
            for d, _ in links:
                vec[d] = 1
            usc_zstab_vectors[stab_z_usc] = vec
        usc_zstab_princ = {k: v[:n_usc * n_usc] for k, v in usc_zstab_vectors.items()}

        def solve_f1(cnot_dict: Dict[int, List[int]], out_dict: Dict[int, List[int]], tag: str) -> None:
            rev_multi: Dict[int, List[int]] = defaultdict(list)
            for usc_q_, ldpc_targets in cnot_dict.items():
                for ldpc_q_ in ldpc_targets:
                    rev_multi[ldpc_q_].append(usc_q_)

            for stab_z, links in obj.measure_z_links.items():
                target_usc = np.zeros(Nd_usc_full, dtype=int)
                for d, _ in links:
                    for uq in rev_multi.get(d, []):
                        target_usc[uq] ^= 1

                combo = solve_gf2_combo(usc_zstab_princ, target_usc[:n_usc * n_usc])
                out_dict[stab_z] = combo

                full = np.zeros(Nd_usc_full, dtype=int)
                for kk in combo:
                    full ^= usc_zstab_vectors[kk]
                if not np.array_equal(full, target_usc):
                    raise RuntimeError(
                        f"{tag}: lo Z-stab LDPC {stab_z} richiede un collegamento "
                        "secondario CNOT non ancora previsto (caso non gestito "
                        "per questo (n, k))."
                    )

        # F.1 al round 1 (solo CNOT-q2 applicato)
        solve_f1(obj.cnot_data_usc_to_ldpc_2, obj.cnot_z_measure_ldpc_to_usc_2, "F.1(q2,round1)")

        # F.1 al round 2 -- stesso motivo di E.2b: il detector confronta
        # round2 con round1 (gia` chiuso per CNOT-q2), quindi serve solo il
        # contributo MARGINALE di CNOT-q1 (dizionario "_1" da solo).
        solve_f1(obj.cnot_data_usc_to_ldpc_1, obj.cnot_z_measure_ldpc_to_usc_1, "F.1(q1,round2)")

        # F.2 finale -- richiede la propagazione completa CNOT-q2+CNOT-q1+
        # CZ-q1 coi mapping ormai definitivi (il CZ secondario e` stato
        # aggiunto solo poco sopra, in E.3): ricostruisco il tableau da zero.
        prep_tableau_full = build_prep_tableau()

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
            obj.cz_measure_x_ldpc_to_z_usc_1[stab_x] = combo

            full = np.zeros(Nd_usc_full, dtype=int)
            for kk in combo:
                full ^= usc_zstab_vectors[kk]
            if not np.array_equal(full, target_usc):
                raise RuntimeError(
                    f"F.2(q1): lo X-stab LDPC {stab_x} richiede un collegamento "
                    "secondario CZ non ancora previsto (caso non gestito per "
                    "questo (n, k))."
                )

        # Dizionari inversi (qubit LDPC -> qubit USC che lo controlla)
        for usc_q in obj.cz_data_usc_to_ldpc_1.keys():
            for ldpc_q in obj.cz_data_usc_to_ldpc_1[usc_q]:
                obj.cz_data_ldpc_to_usc_1[ldpc_q] = usc_q

        for usc_q in obj.cnot_data_usc_to_ldpc_1.keys():
            for ldpc_q in obj.cnot_data_usc_to_ldpc_1[usc_q]:
                obj.cnot_data_ldpc_to_usc_1[ldpc_q] = usc_q

        for usc_q in obj.cnot_data_usc_to_ldpc_2.keys():
            for ldpc_q in obj.cnot_data_usc_to_ldpc_2[usc_q]:
                obj.cnot_data_ldpc_to_usc_2[ldpc_q] = usc_q

        obj.cz_data_ldpc_to_usc_1 = dict(sorted(obj.cz_data_ldpc_to_usc_1.items()))
        obj.cnot_data_ldpc_to_usc_1 = dict(sorted(obj.cnot_data_ldpc_to_usc_1.items()))
        obj.cnot_data_ldpc_to_usc_2 = dict(sorted(obj.cnot_data_ldpc_to_usc_2.items()))

        return obj


    def index_measure_x_conversion(self, data_index: int) -> int:
        #Ritorna l'indicizzazione del qubit secondo stim
        return data_index + len(self.data_positions)
    
    def index_measure_z_conversion(self, data_index: int) -> int:
        #Ritorna l'indicizzazione del qubit secondo stim
        return data_index + len(self.data_positions) + len(self.measure_x_positions)
    
    def index_usc_data_conversion(self, data_index: int) -> int:
        #Ritorna l'indicizzazione del qubit secondo stim
        return data_index + len(self.data_positions) + len(self.measure_positions)

    def index_usc_measure_x_conversion(self, data_index: int) -> int:
        #Ritorna l'indicizzazione del qubit secondo stim
        return data_index + len(self.data_positions) + len(self.measure_positions) + len(self.usc_data_positions)

    def index_usc_measure_z_conversion(self, data_index: int) -> int:
        #Ritorna l'indicizzazione del qubit secondo stim
        return data_index + len(self.data_positions) + len(self.measure_positions) + len(self.usc_data_positions) + len(self.usc_measure_x_positions)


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


def code_generator(geometry: Geometry, errors:CircuitParameters) -> stim.Circuit:
    circuit = stim.Circuit()
    
    #LDPC CODE

    #Disposizione dei qubit data
    for q, (x, y) in sorted(geometry.data_positions.items(), key=lambda item: (-item[1][1], item[1][0])):
        circuit.append_operation("QUBIT_COORDS", [q], [x, y])

    #Disposizione dei qubit misura x 
    for q, (x, y) in sorted(geometry.measure_x_positions.items(), key=lambda item: (-item[1][1], item[1][0])):
        circuit.append_operation("QUBIT_COORDS", [geometry.index_measure_x_conversion(q)], [x, y])

    #Disposizione dei qubit misura z
    for q, (x, y) in sorted(geometry.measure_z_positions.items(), key=lambda item: (-item[1][1], item[1][0])):
        circuit.append_operation("QUBIT_COORDS", [geometry.index_measure_z_conversion(q)], [x, y])

    #inizializzazione dei qubit data in |0>
    errors.append_reset(circuit, [q for q in geometry.data_positions.keys()], basis="Z")

    #inizializzazione dei qubit di misura X in |0>
    errors.append_reset(circuit, [geometry.index_measure_x_conversion(q) for q in geometry.measure_x_positions.keys()], basis = "Z")

    #inizializzazione dei qubit di misura Z in |0>
    errors.append_reset(circuit, [geometry.index_measure_z_conversion(q) for q in geometry.measure_z_positions.keys()], basis = "Z")


    # USC CODE

    #Disposizione dei qubit data USC
    for q, (x, y) in sorted(geometry.usc_data_positions.items(), key=lambda item: (-item[1][1], item[1][0])):
        circuit.append_operation("QUBIT_COORDS", [geometry.index_usc_data_conversion(q)], [x, y])

    #Disposizione dei qubit misura x
    for q, (x, y) in sorted(geometry.usc_measure_x_positions.items(), key=lambda item: (-item[1][1], item[1][0])):
        circuit.append_operation("QUBIT_COORDS", [geometry.index_usc_measure_x_conversion(q)], [x, y])

    #Disposizione dei qubit misura z
    for q, (x, y) in sorted(geometry.usc_measure_z_positions.items(), key=lambda item: (-item[1][1], item[1][0])):
        circuit.append_operation("QUBIT_COORDS", [geometry.index_usc_measure_z_conversion(q)], [x, y])

    #inizializzazione dei qubit data in |+>
    errors.append_reset(circuit, [geometry.index_usc_data_conversion(q) for q in geometry.usc_data_positions.keys()], "X")

    #inizializzazione dei qubit di misura X in |0>
    errors.append_reset(circuit, [geometry.index_usc_measure_x_conversion(q) for q in geometry.usc_measure_x_positions.keys()], basis = "Z")

    #inizializzazione dei qubit di misura Z in |0>
    errors.append_reset(circuit, [geometry.index_usc_measure_z_conversion(q) for q in geometry.usc_measure_z_positions.keys()], basis = "Z")

    
    circuit.append_operation("TICK", [])
    
    return circuit


def ldpc_qec_round(geometry: Geometry, circuit: stim.Circuit, errors:CircuitParameters, round: int,
                    meas_per_inter_round: Optional[int] = None,
                    cross_z_dict: Optional[Dict[int, List[int]]] = None,
                    cross_x_dict: Optional[Dict[int, List[int]]] = None) -> stim.Circuit:
    """
    Ciclo QEC LDPC.

    Parametri:
      meas_per_inter_round: numero di misure fra il blocco LDPC corrente e il
        blocco LDPC del round precedente (tipicamente NXR+NZR = un round USC
        completo; 0 se non c'e` nulla in mezzo). Default: NXR+NZR.
      cross_z_dict: se fornito, dizionario F.1-equivalente (Z-stab nativo
        LDPC -> combo di Z-stab nativi USC) da usare per chiudere il detector
        Z di questo round -- quale dizionario dipende da quali CNOT sono
        gia` stati applicati fisicamente a questo punto (q2 solo, oppure
        q2+q1 cumulativo).
      cross_x_dict: se fornito, dizionario F.2-equivalente (X-stab nativo
        LDPC -> combo di Z-stab nativi USC) da usare per chiudere il detector
        X di questo round, post-CZ.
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
            # F.2 -- post-CZ (solo qubit 1): un errore X su USC propaga come Z
            # su LDPC, flippando SIA lo Z-stab USC pre-CZ SIA questo X-stab LDPC.
            if cross_x_dict is not None and stab_x in cross_x_dict:
                for stab_z_usc in cross_x_dict[stab_x]:
                    targets.append(stim.target_rec(stab_z_usc - 2 * NL - gap - NZR))
            circuit.append_operation("DETECTOR", targets, [x, y, round])

        for stab_z in geometry.measure_z_positions.keys():
            x, y = geometry.measure_z_positions[stab_z]
            corrente   = stim.target_rec(stab_z - NZ)
            precedente = stim.target_rec(stab_z - NL - gap - NZ)
            targets = [corrente, precedente]
            # F.1 -- post-CNOT: un errore X su USC propaga come X su LDPC,
            # flippando SIA lo Z-stab USC pre-CNOT SIA questo Z-stab LDPC.
            if cross_z_dict is not None and stab_z in cross_z_dict:
                for stab_z_usc in cross_z_dict[stab_z]:
                    targets.append(stim.target_rec(stab_z_usc - 2 * NL - gap - NZR))
            circuit.append_operation("DETECTOR", targets, [x, y, round])

    return circuit


def ldpc_code_final_measure(geometry: Geometry, circuit: stim.Circuit, errors: CircuitParameters, round: int) -> stim.Circuit:

    errors.append_measure(circuit, [q for q in geometry.data_positions.keys()], "X")

    #Correggo nel caso limite in cui la distanza sia molto piccola, nonostante
    #si debbano fare almeno 4 round di QEC (0,1,2,3)
    if(round < 4):
        round = 4

    #Per gli stabilizers X confronto tutti i qubit data con lo stabilizer del round precedente
    for q in geometry.measure_x_positions.keys():
            circuit.append_operation("DETECTOR", [stim.target_rec(link-len(geometry.data_positions)) for link , _ in geometry.measure_x_links[q]]
                                        + [stim.target_rec(q-len(geometry.data_positions)-len(geometry.measure_positions))],
                                        [geometry.measure_x_positions[q][0], geometry.measure_x_positions[q][1],  round])

    circuit.append_operation("TICK", [])


    #Aggiungo il prodotto di osservabili USC (prima riga) e LDPC (X_bar rappresentazione 0
    #di entrambi i qubit logici -- stessa struttura combinata gia` usata nel
    #vecchio codice XY basato su Bacon-Shor).
    circuit.append_operation("OBSERVABLE_INCLUDE",
                 [stim.target_rec(q  - len(geometry.data_positions)- len(geometry.usc_data_positions) - (round-3)*len(geometry.measure_positions)) for q in range(geometry.usc_n)]
                + [stim.target_rec(q -len(geometry.data_positions)) for q in geometry.x_logical_1_representations[0]]
                + [stim.target_rec(q -len(geometry.data_positions)) for q in geometry.x_logical_2_representations[0]]
                             , 0 )

    return circuit


def usc_qec_round(geometry: Geometry, circuit: stim.Circuit, errors: CircuitParameters,
                   round: int, meas_per_inter_round: Optional[int] = None,
                   cross_x_dict: Optional[Dict[int, List[int]]] = None) -> stim.Circuit:
    """
    Ciclo QEC USC (round 0, 1, 2 -- misura NON distruttiva di ancelle X e Z).
    Va chiamato PRIMA di ldpc_qec_round nello stesso round.

    Parametri:
      meas_per_inter_round: numero di misure fra questo round USC e il
        precedente round USC (tipicamente NX_L+NZ_L = un round LDPC
        completo). Default: NX_L+NZ_L.
      cross_x_dict: se fornito, dizionario F.4-equivalente (placchetta X USC
        -> combo di X-stab nativi LDPC) da usare per chiudere il detector X
        di questo round -- diverso a seconda di quale/i CNOT sono gia` stati
        applicati fisicamente a questo punto (q2 solo al round 1, q2+q1
        cumulativo al round 2).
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
    # USC etichetta i link con 'up'/'down'/'left'/'right' (mai 'NW'/'NE'/
    # 'SW'/'SE', che sono le diagonali del reticolo ruotato) -- stesso
    # ordine di ldpc_qec_round.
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
    if (round == 0):
        for q, (x, y) in geometry.usc_measure_x_positions.items():
            circuit.append_operation("DETECTOR", [stim.target_rec(q - NXR - NZR)], [x, y, 0])
    else:
        for q, (x, y) in geometry.usc_measure_z_positions.items():
            corrente   = stim.target_rec(q - NZR)
            precedente = stim.target_rec(q - NXR - 2 * NZR - gap)
            circuit.append_operation("DETECTOR", [corrente, precedente], [x, y, round])

        for q, (x, y) in geometry.usc_measure_x_positions.items():
            corrente   = stim.target_rec(q - NXR - NZR)
            precedente = stim.target_rec(q - 2 * NXR - 2 * NZR - gap)
            targets = [corrente, precedente]
            if cross_x_dict is not None and q in cross_x_dict:
                for stab_x_ldpc in cross_x_dict[q]:
                    targets.append(stim.target_rec(stab_x_ldpc - NXR - NZR - gap))
            circuit.append_operation("DETECTOR", targets, [x, y, round])

    circuit.append_operation("TICK", [])

    return circuit


def usc_code_final_measure(geometry: Geometry, circuit: stim.Circuit, errors: CircuitParameters, round: int) -> stim.Circuit:
    """
    Misura finale (distruttiva) dei data qubit USC in base X, eseguita dopo il
    CZ trasversale verso il qubit logico 1 (che completa la rotazione Y su
    q1). Da questa misura si ricostruiscono gli stabilizzatori X di USC e si
    confrontano con l'ultima misura di ancilla X (round 2, pre-CZ).

    Nessun detector Z viene chiuso qui (misura in base X incompatibile con
    la ricostruzione degli Z-stab).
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
        precedente = [stim.target_rec(q - NXR - NZR - NL - Nd)]                                 # ancilla X, round 2 (pre-CZ)
        targets = recon + precedente
        # F.3 -- post-CZ (solo qubit 1): un errore X su LDPC propaga come Z su
        # USC, flippando SIA lo Z-stab LDPC pre-CZ SIA questo X-stab USC.
        if q in geometry.cz_measure_x_usc_to_z_ldpc_1:
            for stab_z_ldpc in geometry.cz_measure_x_usc_to_z_ldpc_1[q]:
                targets.append(stim.target_rec(stab_z_ldpc - NZ_L - Nd))
        circuit.append_operation("DETECTOR", targets, [x, y, round])

    # Nessun OBSERVABLE_INCLUDE qui: vedi ldpc_code_final_measure (la riga 0 di
    # USC da sola e` intrinsecamente casuale, il termine LDPC serve a
    # cancellare quella casualita` e non e` ancora disponibile a questo punto).

    circuit.append_operation("TICK", [])

    return circuit


def cnot_usc_lpdc(geometry: Geometry, circuit: stim.Circuit, errors: CircuitParameters, target: int) -> stim.Circuit:

    """
    Applico il CNOT trasversale tra ogni riga di USC (control) e le diverse
    rappresentazioni disgiunte dell'operatore logico X (righe) del qubit
    logico scelto (target=1 o target=2) di LDPC.
    """

    cnot_dict = geometry.cnot_data_usc_to_ldpc_1 if target == 1 else geometry.cnot_data_usc_to_ldpc_2

    for usc_q in cnot_dict.keys():
        for ldpc_q in cnot_dict[usc_q]:
            errors.append_CNOT_depolarization(circuit, [geometry.index_usc_data_conversion(usc_q), ldpc_q])

    circuit.append_operation("TICK", [])

    return circuit


def cz_usc_lpdc(geometry: Geometry, circuit: stim.Circuit, errors: CircuitParameters) -> stim.Circuit:

    """
    Applico il CZ trasversale tra ogni riga di USC e le diverse
    rappresentazioni disgiunte dell'operatore logico Z (colonne) del qubit
    logico 1 di LDPC (unico bersaglio del CZ in questo protocollo).
    """

    for usc_q in geometry.cz_data_usc_to_ldpc_1.keys():
        for ldpc_q in geometry.cz_data_usc_to_ldpc_1[usc_q]:
            errors.append_CZ_depolarization(circuit, [geometry.index_usc_data_conversion(usc_q), ldpc_q])

    circuit.append_operation("TICK", [])

    return circuit


def multiqubit_rotation_protocol(n: int, k: int, p_err: float, q_L1: int, q_L2: int) -> stim.Circuit:

    #Costruzione circuito ed inizializzazione qubit (LDPC |0>, USC data |+>, USC/LDPC ancilla |0>)
    geom = Geometry.from_matrix(n, k, q_L1, q_L2)
    rounds = compute_code_distance(geom.h)
    errors = CircuitParameters(p_err, p_err, p_err)
    circuit = code_generator(geom, errors)


    #Round 0: primo ciclo di QEC (USC prima, poi LDPC)
    circuit = usc_qec_round(geom, circuit, errors, 0)
    circuit = ldpc_qec_round(geom, circuit, errors, 0)
    circuit.append_operation("TICK", [])
    circuit.append_operation("SHIFT_COORDS", [], [0.0, 0.0, 1.0])


    #Applico il CNOT trasversale USC -> LDPC qubit 2 (rotazione X)
    circuit = cnot_usc_lpdc(geom, circuit, errors, target=2)


    #Round 1: QEC post-CNOT-q2, con cross-correlation F.1(q2)/F.4(q2)
    circuit = usc_qec_round(geom, circuit, errors, 1, cross_x_dict=geom.cnot_measure_x_usc_to_x_ldpc_2)
    circuit = ldpc_qec_round(geom, circuit, errors, 1, cross_z_dict=geom.cnot_z_measure_ldpc_to_usc_2)
    circuit.append_operation("TICK", [])
    circuit.append_operation("SHIFT_COORDS", [], [0.0, 0.0, 1.0])


    #Applico il CNOT trasversale USC -> LDPC qubit 1 (rotazione Y, parte X)
    circuit = cnot_usc_lpdc(geom, circuit, errors, target=1)


    #Round 2: QEC post-CNOT-q2+CNOT-q1 (cumulativo), con cross-correlation F.1(q1)/F.4(q1)
    circuit = usc_qec_round(geom, circuit, errors, 2, cross_x_dict=geom.cnot_measure_x_usc_to_x_ldpc_1)
    circuit = ldpc_qec_round(geom, circuit, errors, 2, cross_z_dict=geom.cnot_z_measure_ldpc_to_usc_1)
    circuit.append_operation("TICK", [])
    circuit.append_operation("SHIFT_COORDS", [], [0.0, 0.0, 1.0])


    #Applico il CZ trasversale USC -> LDPC qubit 1 (rotazione Y, parte Z) --
    #una volta sola, come in Y-rotation: applicarlo una seconda volta senza
    #errori (CZ^2 = I) lo annullerebbe completamente, sia l'effetto fisico
    #che quello logico, rendendo vacua qualunque correlazione F.3/F.2.
    circuit = cz_usc_lpdc(geom, circuit, errors)


    #Round 3: misura finale distruttiva di USC (F.3 su X-stab USC, q1) + QEC LDPC post-CZ (F.2 su X-stab LDPC, q1)
    circuit = usc_code_final_measure(geom, circuit, errors, 3)
    circuit = ldpc_qec_round(geom, circuit, errors, 3, meas_per_inter_round=len(geom.usc_data_positions), cross_x_dict=geom.cz_measure_x_ldpc_to_z_usc_1)
    circuit.append_operation("TICK", [])
    circuit.append_operation("SHIFT_COORDS", [], [0.0, 0.0, 1.0])

    #Round di error correction successivi (LDPC-only, nessun gap: USC e` gia` stato misurato)
    for round in range(4, rounds, 1):
        circuit = ldpc_qec_round(geom, circuit, errors, round, meas_per_inter_round=0)
        circuit.append_operation("TICK", [])
        circuit.append_operation("SHIFT_COORDS", [], [0.0, 0.0, 1.0])

    circuit = ldpc_code_final_measure(geom, circuit, errors, rounds)


    return circuit


from ldpc.sinter_decoders.sinter_bposd_decoder import SinterBpOsdDecoder
import sinter
import sys
np.set_printoptions(threshold=sys.maxsize)
import random
import argparse


# =========================
# ARGPARSE
# =========================
def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--max_shots", type=int, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--cut", type=int, default=0)

    parser.add_argument(
        "--p_indices",
        type=int,
        nargs="+",   # permette lista: 0 1 2
        required=True,
        help="Indici dei punti logspace da usare (0-13)"
    )

    parser.add_argument("--file_num", type=int, required=True)
    parser.add_argument("--num_workers", type=int, default=30,
                        help="Numero worker sinter (default 30)")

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

        sc_circuit = multiqubit_rotation_protocol(
            n=n,
            k=k,
            p_err=p,
            q_L1=1,
            q_L2=2
        )

        distance = compute_code_distance(matrix_generator(n, k))

        yield sinter.Task(
            circuit=sc_circuit,
            detector_error_model=sc_circuit.detector_error_model(
                approximate_disjoint_errors=True
            ),
            json_metadata={
                "p": p,
                "d": distance,
                "rounds": distance,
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
        decoders=["bposd"],
        custom_decoders={
            "bposd": SinterBpOsdDecoder(
                max_iter=4,
                bp_method="ms",
                ms_scaling_factor=0.2,
                schedule="parallel",
                osd_method="osd_cs",
                osd_order=1
            )
        },
        print_progress=True,
        save_resume_filepath=f"logs/data_d{distance}/d{distance}_pidx{p_string}_shots{args.max_shots}_run{args.file_num}.csv",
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
        line_fits=("log", "log"),
    )

    axis.set_ylim(1e-7, 5e+0)
    axis.set_xlim(1e-4, 1e-2)
    axis.set_ylabel("Logical Error Rate")
    axis.set_title(f"n={args.n}  (XY rotation: X su q2, Y su q1)")
    axis.loglog()
    axis.grid(which="major")
    axis.grid(which="minor")
    axis.set_xlabel("Physical Error Rate")
    axis.legend()

    fig.savefig(
        f"logs/data_d{distance}/d{distance}_pidx{p_string}_shots{args.max_shots}_run{args.file_num}.png",
        dpi=100
    )

    plt.close(fig)


# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    main()
