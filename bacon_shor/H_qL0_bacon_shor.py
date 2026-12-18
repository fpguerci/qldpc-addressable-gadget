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

        #parametri q_L
        self.q_1:int
        self.q_2:int

        #forma soluzioni
        self.kernel:List[np.ndarray] = []

        #Rappresentazioni disgiunte dell'operatore logico X
        self.x_logical_representations: List[List[int]] = []

        #Rappresentazioni disgiunte dell'operatore logico Z
        self.z_logical_representations: List[List[int]] = []
    

    ############################################################################################################
     # Dizionario coordinata -> indice qubit data BS (0, d*d - 1)
        self.bs_data_labels: Dict[Tuple[float, float], int] = {}
         # Dizionario coordinata -> indice qubit di misura BS (0, 2*d*(d-1) - 1)
        self.bs_measure_labels: Dict[Tuple[float, float], int] = {}

        # Dizionario indice qubit data BS (0, d*d - 1) -> coordinata 
        self.bs_data_positions: Dict[int, Tuple[float, float]] = {}
        # Dizionario indice qubit di misura BS (0, 2*d*(d-1) - 1) -> coordinata
        self.bs_measure_positions: Dict[int, Tuple[float, float]] = {}

        #Dizionario indice qubit di misura z BS (0, d*(d-1) - 1) -> coordinata
        self.bs_measure_z_positions: Dict[int, Tuple[float, float]] = {}
        #Dizionario indice qubit di misura x BS (0, d*(d-1) - 1)-> coordinata
        self.bs_measure_x_positions: Dict[int, Tuple[float, float]] = {}

         # Dizionario coordinata -> indice qubit di misura z BS (0, d*(d-1) -1)
        self.bs_measure_z_labels: Dict[Tuple[float, float], int] = {}
         # Dizionario coordinata -> indice qubit di misura x BS  (0, d*(d-1) -1)
        self.bs_measure_x_labels: Dict[Tuple[float, float], int] = {}

        #dizionario collegamenti tra qubit di misura x BS (0, d*(d-1) -1) e qubit di dati BS (0, d*d - 1)
        self.bs_measure_x_links: Dict[int, List[Tuple[int,str]]] = defaultdict(list)
        #dizionario collegamenti tra qubit di misura z BS e qubit di dati BS (0, d*d - 1)
        self.bs_measure_z_links: Dict[int, List[Tuple[int,str]]] = defaultdict(list)

        #diionario collegamenti di un data qubit BS a tutti i stabilizers X BS che ci interagiscono
        self.bs_data_x_links: Dict[int, List[int]] = defaultdict(list)

        #diionario collegamenti di un data qubit BS a tutti i stabilizers X BS che ci interagiscono
        self.bs_data_z_links: Dict[int, List[int]] = defaultdict(list)

        #dimensione del reticolo B-S
        self.bs_dim: int

        #Collegamento qubit data BS sulle righe e qubit data LDPC sulle rappresentazioni logiche Z
        self.cz_data_bs_to_ldpc: Dict[int, List[int]] = defaultdict(list)

        #Collegamento qubit data BS sulle righe a qubit data LDPC sulle rappresentazioni logiche X
        self.cnot_data_bs_to_ldpc: Dict[int, List[int]] = defaultdict(list)

        #Collegamento qubit data LDPC sulle rappresentazioni logiche Z a qubit data BS sulle righe
        self.cz_data_ldpc_to_bs: Dict[int, int] = {}

        #Collegamento qubit data LDPC sulle rappresentazioni logiche X a qubit data BS sulle righe
        self.cnot_data_ldpc_to_bs: Dict[int, int] = {}

        #Elenco degli stabilizers Z LDPC che toccano i data qubit delle rappresentazioni logiche X
        self.cnot_z_stabilizer_targets: List[int] = []

        #Elenco degli stabilizers X LDPC che toccano i data qubit delle rappresentazioni logiche Z
        self.cz_x_stabilizer_targets: List[int] = []

        #collegamento stabilizers Z LDPC a stabilizers Z BS per correggere gli errori X indotti dal BS sul LDPC nel CNOT
        self.cnot_z_measure_ldpc_to_bs: Dict[int, List[int]] = defaultdict(list)

        #Collegamento stabilizers X BS con stabilizers Z LDPC per correggere gli errori X del LDPC che si propagano come Z sul BS nel CZ
        self.cz_measure_x_bs_to_z_ldpc: Dict[int, List[int]] = defaultdict(list)

        #Collegamento stabilizers X LDPC con stabilizers Z BS per correggere gli errori X del BS che si propagano come Z sul LDPC nel CZ
        self.cz_measure_x_ldpc_to_z_bs: Dict[int, List[int]] = defaultdict(list)

        #Collegamento stabilizers X BS post CZ con stabilizers X LDPC prima del CNOT per correggere gli errori Z del LDPC che si propagano come Z sul BS nei gue gate
        self.cz_cnot_measure_x_bs_to_x_ldpc : Dict[int, List[int]] = defaultdict(list)




    @classmethod
    def from_matrix(cls, n:int, k:int, q_l:int, layout: str = 'grid'):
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
                for x_link in obj.measure_x_links[measure]:
                    if (data == x_link[0]):
                        if(measure not in obj.data_x_links[data]):
                            obj.data_x_links[data].append(measure)


                for z_link in obj.measure_z_links[measure]:
                    if (data == z_link[0]):
                        if(measure not in obj.data_z_links[data]):
                            obj.data_z_links[data].append(measure)
        
                
        #Calcolo le rappresentazioni degli operatori logici X e Z del qubit logico q_l selezionato
        GF2 = galois.GF(2)
        H = GF2(h)
        ker = H.null_space()

        kernel_list = [np.array(ker[i]) for i in range(ker.shape[0])]
        obj.kernel = kernel_list

        #parametri di individualizzazione del qubit logico di riga q_1 e colonna q_2
        q_1 = int(q_l / k)
        q_2 = q_l % k
        obj.q_1 = q_1  
        obj.q_2 = q_2

        obj.x_logical_representations = X_disjoint_representations(H, logicalX_indices(ker[q_2],q_1))
        obj.z_logical_representations = Z_disjoint_representations(H, logicalZ_indices(ker[q_1],q_2))


        ####################################################################################################

        #definisco la dimensione d del B-S code in base alla norm dell'operatore logico considerato
        obj.bs_dim = obj.distance
        d = obj.bs_dim
        
        # B-S data qubit
        for i in range(d):
            for j in range(d):
                idx = i * d + j
                x = j
                y = n + d - 1 - i
                obj.bs_data_positions[idx] = (x, y)
                obj.bs_data_labels[(x, y)] = idx

        #B-S X stabilizers measure qubits
        for i in range(d-1):
            for j in range(d):
                idx = i*d + j
                x = j
                y = n + d - 1.5 - i
                obj.bs_measure_positions[idx] = (x, y)
                obj.bs_measure_x_positions[idx] = (x, y)
                obj.bs_measure_labels[(x, y)] = idx
                obj.bs_measure_x_labels[(x, y)] = idx

        #Z stabilizers measure qubits
        for i in range(d):
            for j in range(d-1):
                idx = d*(d-1) + i*(d-1)+j
                x = j + 0.5
                y = n + d - 1 - i
                obj.bs_measure_positions[idx] = (x, y)
                obj.bs_measure_z_positions[idx-d*(d-1)] = (x, y)
                obj.bs_measure_labels[(x, y)] = idx
                obj.bs_measure_z_labels[(x, y)] = idx
            


        #Links BS measure qubits - data qubits
        for i in range(d-1):
            for j in range(d):
                obj.bs_measure_x_links[i*d+j].append((i*d+j, "up"))
                obj.bs_measure_x_links[i*d+j].append(((i+1)*d+j, "down"))


        for i in range(d):
            for j in range(d-1):
                obj.bs_measure_z_links[i*(d-1)+j].append((i*d+j, "left"))
                obj.bs_measure_z_links[i*(d-1)+j].append((i*d+j+1, "right"))
                
        

        #linking data qubit BS with their different stabilizers

        #scorro tu tutti i data qubit
        for data in range(d*d):
            
            #scorro tu sutti gli stabilziers
            for measure in range(d*(d-1)):
                
                for x_link in obj.bs_measure_x_links[measure]:
                    if (data == x_link[0]):
                        if(measure not in obj.bs_data_x_links[data]):
                            obj.bs_data_x_links[data].append(measure)

                for z_link in obj.bs_measure_z_links[measure]:
                    if (data == z_link[0]):
                        if(measure not in obj.bs_data_z_links[data]):
                            obj.bs_data_z_links[data].append(measure)





        #Riempio il dizionario che associa ad ogni qubit data BS una lista di qubit data di LDPC per il CZ
        #Significa che ad ogni riga del reticolo B-S associo le rappresentazioni dei qubit logici Z disposti sulle colonne
        if(obj.distance != len(obj.z_logical_representations)):
            raise ValueError("La distanza del codice LPDC non corrisponde al numero di rappresentazioni dell'operatore logico.")
        
        for i in range(obj.distance):
            for j in range(obj.distance):
                for l in range(int(len(obj.z_logical_representations[i])/d)):
                    obj.cz_data_bs_to_ldpc[i*d+j].append(obj.z_logical_representations[i][j + d*l])
    
        
        #Riempio il dizionario che associa ad ogni qubit data BS una lista di qubit data di LDPC per il CNOT
        for i in range(obj.distance):
            for j in range(obj.distance):
                for l in range(int(len(obj.x_logical_representations[i])/d)):
                    obj.cnot_data_bs_to_ldpc[i*d+j].append(obj.x_logical_representations[i][j + d*l])


        #Riempio il dizionario che associa ad ogni qubit data LDPC il qubit BS che lo controlla nel CZ
        for repr in obj.z_logical_representations:
            for q in repr:
                for bs_q in range(d*d):
                    if(q in obj.cz_data_bs_to_ldpc[bs_q]):
                        obj.cz_data_ldpc_to_bs[q] = bs_q 
                        
        obj.cz_data_ldpc_to_bs = dict(sorted(obj.cz_data_ldpc_to_bs.items()))


        #Riempio il dizionario che associa ad ogni qubit data LDPC il qubit BS che lo controlla nel CNOT
        for bs_data in obj.cnot_data_bs_to_ldpc.keys():
                for ldpc_data in obj.cnot_data_bs_to_ldpc[bs_data]:
                        obj.cnot_data_ldpc_to_bs[ldpc_data] = bs_data

        obj.cnot_data_ldpc_to_bs = dict(sorted(obj.cnot_data_ldpc_to_bs.items()))
        


##################################################################################################################################################################################################################



        # Voglio correggere gli errori X indotti dal BS sul LDPC nel CNOT
        # Devo associare ad ogni Z-stabilizer LDPC lo Z-stabilizer BS il quale tocca i data qubit BS che controllano nel CNOT i data qubit di LDPC collegati allo stabilizer LDPC di partenza

        #Restringo prima il set di stabilizers z a quelli che effettivamente toccano i qubit target
        for data in obj.cnot_data_ldpc_to_bs.keys():
            for stab_z in obj.data_z_links[data]:
                if(stab_z not in obj.cnot_z_stabilizer_targets):
                    obj.cnot_z_stabilizer_targets.append(stab_z) 
                    
        obj.cnot_z_stabilizer_targets.sort()        

        #Scorro su tutti gli stabilizers che toccano i data qubit delle rappresentazioni su LDPC
        for stab_z_ldpc in obj.cnot_z_stabilizer_targets:
        
            #calcolo i data qubit che interagiscono con tale stabilzier
            attached_data_ldpc = [data for data , _ in obj.measure_z_links[stab_z_ldpc]]
                            
            #Elimino i qubit data LDPC connessi allo stabilizer che non si trovano sul reticolo principale e quelli che non appartengono ad alcuna rappresentazione
            principal_attached_data_ldpc = []
            for target_data in attached_data_ldpc:
                    if(target_data < n*n and target_data in obj.cnot_data_ldpc_to_bs.keys()):
                        principal_attached_data_ldpc.append(target_data)

            #Preparo la lista di qubit BS che controllano i data qubit LDPC
            attached_data_bs = []

            #Calcolo per ogni data qubit LDPC il suo controllo BS e riempio la lista
            for data_ldpc in principal_attached_data_ldpc:
                attached_data_bs.append(obj.cnot_data_ldpc_to_bs[data_ldpc])

            #Ordino la lista
            attached_data_bs.sort()
                        
            """
            Questa lista alla fine conterra` solo coppie di data qubit BS poiche` partendo dallo stabilizer Z di LDPC sto cercando quanti data qubit LDPC
            toccano un operatore logico X definito su una riga del reticolo prinicpale. Poiche tale stabilizers deve commutare con tale operatore avro` che
            tocchera l'operatore al piu in due qubit LDPC. Da questi risalgo a due qubit data BS poiche` ogni target del CNOT e` associato ad un solo control BS.
            """
            #Devo trovare tutti gli stabilizers Z di BS che connettono i due data qubit trovati
            #Considero il primo stabilizer Z di BS del primo qubit q1 quello di partenza
            bs_q1 = attached_data_bs[0]
            bs_q2 = attached_data_bs[1]
            
            #Poiche devo collegare q1 con q2 dove q2 > q1 significa che partendo da q1 devo considerare gli stabilizers Z di BS
            #che si trovano a destra, quindi se q1 tocca un solo stabilizer significa che si trova in fonda a sinistra della riga del reticolo BS
            #mentre se ne tocca due devo partire dal secondo stabilizers che si trova a destra del data qubit BS. 
            #introduco quindi la quantita` che mi riporta sicuramente lo stabilizers di destra


            if(len(obj.bs_data_z_links[bs_q1]) == 1):
                obj.cnot_z_measure_ldpc_to_bs[stab_z_ldpc].append(obj.bs_data_z_links[bs_q1][0])            
            elif(len(obj.bs_data_z_links[bs_q1]) == 2):
                obj.cnot_z_measure_ldpc_to_bs[stab_z_ldpc].append(obj.bs_data_z_links[bs_q1][1])

            stab = obj.cnot_z_measure_ldpc_to_bs[stab_z_ldpc][0]

            if(bs_q2 not in [t[0] for t in obj.bs_measure_z_links[stab]]):
                last_stab = False
                for i in range(d-1):
                    if(bs_q2 not in [t[0] for t in obj.bs_measure_z_links[stab]] and last_stab == False):

                        obj.cnot_z_measure_ldpc_to_bs[stab_z_ldpc].append(stab+1)
                        stab += 1

                    elif(bs_q2 in obj.bs_measure_z_links[stab]):
                        last_stab = True


            
#################################################################################################################################################################################################

        #Voglio correggere gli errori X del BS che si propagano come Z sul LDPC nel CZ
        #Devo associare ad ogni X-stabilizer LDPC lo Z-stabilizer BS il quale tocca i data qubit BS che controllano nel CZ i data qubit di LDPC collegati allo stabilizer LDPC di partenza
        
        #Restringo prima il set di stabilizers X a quelli che effettivamente toccano i qubit target
        for data in obj.cz_data_ldpc_to_bs.keys():
            for stab_x in obj.data_x_links[data]:
                if(stab_x not in obj.cz_x_stabilizer_targets):
                    obj.cz_x_stabilizer_targets.append(stab_x)
        
        obj.cz_x_stabilizer_targets.sort()  
    
        #Scorro su tutti gli stabilizers che toccano i data qubit delle rappresentazioni su LDPC
        for stab_x_ldpc in obj.cz_x_stabilizer_targets:
        
            #calcolo i data qubit che interagiscono con tale stabilizer
            attached_data_ldpc = [data for data , _ in obj.measure_x_links[stab_x_ldpc]]
                            
            #Elimino i qubit data connessi allo stabilizer che non si trovano sul reticolo principale e quelli che non appartengono ad alcuna rappresentazione
            principal_attached_data_ldpc = []
            for target_data in attached_data_ldpc:
                    if(target_data < n*n and target_data in obj.cz_data_ldpc_to_bs.keys()):
                        principal_attached_data_ldpc.append(target_data)

            #Preparo la lista di qubit BS che controllano i LDPC qubit
            attached_data_bs = []

            #Calcolo per ogni data qubit LDPC il suo controllo BS e riempio la lista
            for data_ldpc in principal_attached_data_ldpc:
                attached_data_bs.append(obj.cz_data_ldpc_to_bs[data_ldpc])

            #ordino la lista
            attached_data_bs.sort()

            """
            Questa lista alla fine conterra` solo coppie di data qubit BS poiche` partendo dallo stabilizer X di LDPC sto cercando quanti data qubit LDPC
            toccano l;operatore logico Z definito sulla colonna del reticolo prinicpale. Poiche tale stabilizer deve commutare con tale operatore avro` che
            tocchera` l'operatore al piu in due qubit LDPC. Da questi risalgo a due qubit data BS poiche` ogni target del CZ e` associato ad un solo control BS.
            """

            #Devo trovare tutti gli stabilizers Z di BS che connettono i due data qubit trovati
            #Considero il primo stabilizer Z di BS del primo qubit q1 quello di partenza
            bs_q1 = attached_data_bs[0]
            bs_q2 = attached_data_bs[1]
            
            #Poiche devo collegare q1 con q2 dove q2 > q1 significa che partendo da q1 devo considerare gli stabilizers X
            #che si trovano in basso, quindi se q1 tocca un solo stabilizer significa che si trova in fonda a sinistra del reticolo BS
            #mentre se ne tocca due devo partire dal secondo che si trova a destra.
            #introduco quindi la quantita` che mi riporta sicuramente lo stabilizers di destra


            if(len(obj.bs_data_z_links[bs_q1]) == 1):
                obj.cz_measure_x_ldpc_to_z_bs[stab_x_ldpc].append(obj.bs_data_z_links[bs_q1][0])            
            elif(len(obj.bs_data_z_links[bs_q1]) == 2):
                obj.cz_measure_x_ldpc_to_z_bs[stab_x_ldpc].append(obj.bs_data_z_links[bs_q1][1])

            stab = obj.cz_measure_x_ldpc_to_z_bs[stab_x_ldpc][0]

            if(bs_q2 not in [t[0] for t in obj.bs_measure_z_links[stab]]):
                last_stab = False
                for i in range(d-1):
                    if(bs_q2 not in [t[0] for t in obj.bs_measure_z_links[stab]] and last_stab == False):
                        stab += 1
                        obj.cz_measure_x_ldpc_to_z_bs[stab_x_ldpc].append(stab)
                        
                    elif(bs_q2 in obj.bs_measure_z_links[stab] and last_stab == False):
                        last_stab = True



#############################################################################################################################################################################################


    #Voglio trovare gli stabilizers Z che toccano i data LDPC associati ai data BS degli stabilizers X di BS
        for bs_stab_x in obj.bs_measure_x_links.keys():

            #Calcolo i data qubit BS che interagiscono con tale stabilzier
            attached_data_bs = [data for data , _ in obj.bs_measure_x_links[bs_stab_x]]
                            
            #Preparo la lista di qubit LDPC che controllano i BS qubit
            attached_data_ldpc = []

            #Calcolo per ogni data qubit BS il suo controllo LDPC e riempio la lista
            for data_bs in attached_data_bs:
                for ldpc_data in obj.cz_data_bs_to_ldpc[data_bs]:
                    attached_data_ldpc.append(ldpc_data)

            #Elimino i duplicati
            attached_data_ldpc = list(set(attached_data_ldpc))

            #Riordina
            attached_data_ldpc.sort()
            """
            Questa lista contiene i qubit data LDPC che sono controllati dall stabilizer X di BS considerato.
            """

            
            #Voglio trovare la combinazione degli stabilizers Z di LDPC che tocchino un numero dispari di volte 
            #i data qubit LDPC della lista attached_data_ldpc e un numero pari di volte gli altri data qubit LDPC

            #Trasformo la lista degli attached data in un vettore n dimensionale con 1 se il qubit e` presente e 0 altrimenti
            vec_data = np.zeros(n, dtype=int)
            for idx in attached_data_ldpc:
                col = idx % n
                vec_data[col] = 1

            #il primo stabilizer Z sara` quello che tocca il primo data qubit LDPC
            stab0: int
            for stab_z in range(n*r):
                if((attached_data_ldpc[0], "left") in obj.measure_z_links[stab_z]):
                    #print("Lo stabilizer Z con collegamento sinistro il data qubit: ",attached_data_ldpc[0], " e`: ", stab_z)
                    stab0 = stab_z
                    break
        
            #Definisco il set di vettori stabilizers n dimensioanli a partire dai risepttivi data qubit collegati
            stab_vectors: Dict[int, np.ndarray] = {}
            for stab_inc in range(r-stab0%r):
                vec = np.zeros(n, dtype=int)
                data_atttached_to_stab = [data for data , _ in obj.measure_z_links[stab0 + stab_inc]]

                data_atttached_to_stab = [data for data in data_atttached_to_stab if data < n*n]

                for data_ldpc in data_atttached_to_stab:
                    col = data_ldpc % n
                    vec[col] = 1
                
                stab_vectors[stab0 + stab_inc] = vec
                
            #Con questo dizionario calcolo tutte le combinazioni di somma dei vettori in modulo 2 che mi ridiano in vettore vec_data
            #print("Caso stabilizer BS ", bs_stab_x)
            #print("Data qubit LDPC toccati: ", attached_data_ldpc)
            #for vec in stab_vectors.keys():
            #    print("Rappresentazione vettoriale di riga dello stabilizer: ", vec, " ---> ", stab_vectors[vec])
            

            def index_sum_stabs(stab_vectors: Dict[int, np.ndarray], vec_target:np.ndarray) -> List[int]:

                GF2 = galois.GF(2)
                galois_vectors : Dict[int, galois.FieldArray] = {}

                for key in stab_vectors.keys():
                    galois_vectors[key] = GF2(stab_vectors[key])

                target = GF2(vec_target)

                keys = list(galois_vectors.keys())
    
                # Prova tutte le combinazioni di vettori
                for r in range(1, len(keys) + 1):
                    for combo in itertools.combinations(keys, r):
                    # somma dei vettori in GF(2)
                        total = reduce(operator.add, (galois_vectors[k] for k in combo))            
                        if np.array_equal(total, target):
                            return list(combo)
    
                # Se nessuna combinazione funziona
                print("Nessuna combinazione trovata per lo stabilizer BS ", bs_stab_x)
                return []

            stab_list = index_sum_stabs(stab_vectors, vec_data)
            #print("Gli stabilizers Z LDPC sono" ,stab_list)
            #print()

            obj.cz_measure_x_bs_to_z_ldpc[bs_stab_x] = stab_list

        

#############################################################################################################################################################################################


        #Connetto gli stabilizers X di BS a quelli X di LDPC per il CNOT
         #Voglio trovare gli stabilizers X che toccano i data LDPC associati ai data BS degli stabilizers X di BS
        for bs_stab_x in obj.bs_measure_x_links.keys(): 

            #Calcolo i data qubit BS che interagiscono con tale stabilzier
            attached_data_bs = [data for data , _ in obj.bs_measure_x_links[bs_stab_x]]
                            
            #Preparo la lista di qubit LDPC che controllano i BS qubit
            attached_data_ldpc = []

            #Calcolo per ogni data qubit BS il suo controllo LDPC e riempio la lista
            for data_bs in attached_data_bs:
                for ldpc_data in obj.cnot_data_bs_to_ldpc[data_bs]:
                    attached_data_ldpc.append(ldpc_data)

            #Elimino i duplicati
            attached_data_ldpc = list(set(attached_data_ldpc))

            #Riordina
            attached_data_ldpc.sort()
            """
            Questa lista contiene i qubit data LDPC che sono controllati dall stabilizer X di BS considerato.
            """
            
            #Voglio trovare la combinazione degli stabilizers X di LDPC che tocchino un numero dispari di volte 
            #i data qubit LDPC della lista attached_data_ldpc e un numero pari di volte gli altri data qubit LDPC

            #Trasformo la lista degli attached data in un vettore n dimensionale con 1 se il qubit e` presente e 0 altrimenti
            vec_data = np.zeros(n, dtype=int)
            for idx in attached_data_ldpc:
                row = int(idx/n)
                vec_data[row] = 1

            #il primo stabilizer X sara` quello che tocca il primo data qubit LDPC in alto
            stab0: int
            for stab_x in range(n*r):
                if((attached_data_ldpc[0], "up") in obj.measure_x_links[stab_x]):
                    #print("Lo stabilizer X con collegamento in alto il data qubit: ",attached_data_ldpc[0], " e`: ", stab_x)
                    stab0 = stab_x
                    break
            
            
            #Definisco il set di vettori stabilizers n dimensioanli a partire dai risepttivi data qubit collegati
            stab_vectors: Dict[int, np.ndarray] = {}
            for stab_inc in range(r-int(stab0/n)%r):
                vec = np.zeros(n, dtype=int)
                data_atttached_to_stab = [data for data , _ in obj.measure_x_links[stab0 + n*stab_inc]]

                data_atttached_to_stab = [data for data in data_atttached_to_stab if data < n*n]

                for data_ldpc in data_atttached_to_stab:
                    row = int(data_ldpc / n)
                    vec[row] = 1
                
                stab_vectors[stab0 + n*stab_inc] = vec
                
            #Con questo dizionario calcolo tutte le combinazioni di somma dei vettori in modulo 2 che mi ridiano in vettore vec_data
            #print("Caso X stabilizer BS ", bs_stab_x)
            #print("Data qubit LDPC toccati: ", attached_data_ldpc)
            #for vec in stab_vectors.keys():
            #    print("Rappresentazione vettoriale di colonna dello stabilizer: ", vec, " ---> ", stab_vectors[vec])
            

            def index_sum_stabs(stab_vectors: Dict[int, np.ndarray], vec_target:np.ndarray) -> List[int]:

                GF2 = galois.GF(2)
                galois_vectors : Dict[int, galois.FieldArray] = {}

                for key in stab_vectors.keys():
                    galois_vectors[key] = GF2(stab_vectors[key])

                target = GF2(vec_target)

                keys = list(galois_vectors.keys())
    
                # Prova tutte le combinazioni di vettori
                for r in range(1, len(keys) + 1):
                    for combo in itertools.combinations(keys, r):
                    # somma dei vettori in GF(2)
                        total = reduce(operator.add, (galois_vectors[k] for k in combo))            
                        if np.array_equal(total, target):
                            return list(combo)
    
                # Se nessuna combinazione funziona
                print("Nessuna combinazione trovata per lo stabilizer BS ", bs_stab_x)
                return []

            stab_list = index_sum_stabs(stab_vectors, vec_data)
            #print("Gli stabilizers X LDPC sono" ,stab_list)
            #print()

            obj.cz_cnot_measure_x_bs_to_x_ldpc[bs_stab_x] = stab_list
            



        return obj


    def index_measure_x_conversion(self, data_index: int) -> int:
        #Ritorna l'indicizzazione del qubit secondo stim
        return data_index + len(self.data_positions)
    
    def index_measure_z_conversion(self, data_index: int) -> int:
        #Ritorna l'indicizzazione del qubit secondo stim
        return data_index + len(self.data_positions) + len(self.measure_x_positions)
    
    def index_bs_data_conversion(self, data_index: int) -> int:
        #Ritorna l'indicizzazione del qubit secondo stim
        return data_index + len(self.data_positions) + len(self.measure_positions)
    
    def index_bs_measure_x_conversion(self, data_index: int) -> int:
        #Ritorna l'indicizzazione del qubit secondo stim
        return data_index + len(self.data_positions) + len(self.measure_positions) + len(self.bs_data_positions) 
    
    def index_bs_measure_z_conversion(self, data_index: int) -> int:
        #Ritorna l'indicizzazione del qubit secondo stim
        return data_index + len(self.data_positions) + len(self.measure_positions) + len(self.bs_data_positions) + len(self.bs_measure_x_positions)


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


    # B-S CODE

    #Disposizione dei qubit B-S data
    for q, (x, y) in sorted(geometry.bs_data_positions.items(), key=lambda item: (-item[1][1], item[1][0])):
        circuit.append_operation("QUBIT_COORDS", [geometry.index_bs_data_conversion(q)], [x, y])

    #Disposizione dei qubit misura x 
    for q, (x, y) in sorted(geometry.bs_measure_x_positions.items(), key=lambda item: (-item[1][1], item[1][0])):
        circuit.append_operation("QUBIT_COORDS", [geometry.index_bs_measure_x_conversion(q)], [x, y])

    #Disposizione dei qubit misura z
    for q, (x, y) in sorted(geometry.bs_measure_z_positions.items(), key=lambda item: (-item[1][1], item[1][0])):
        circuit.append_operation("QUBIT_COORDS", [geometry.index_bs_measure_z_conversion(q)], [x, y])

    #inizializzazione dei qubit data in |+>
    errors.append_reset(circuit, [geometry.index_bs_data_conversion(q) for q in geometry.bs_data_positions.keys()], "X")

    #inizializzazione dei qubit di misura X in |0>
    errors.append_reset(circuit, [geometry.index_bs_measure_x_conversion(q) for q in geometry.bs_measure_x_positions.keys()], basis = "Z")

    #inizializzazione dei qubit di misura Z in |0>
    errors.append_reset(circuit, [geometry.index_bs_measure_z_conversion(q) for q in geometry.bs_measure_z_positions.keys()], basis = "Z")

    
    circuit.append_operation("TICK", [])
    
    return circuit



def ldpc_qec_round(geometry: Geometry, circuit: stim.Circuit, errors:CircuitParameters, round: int) -> stim.Circuit:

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


####################################################################################################################################################


    
    #Protocollo per il PRIMO CICLO di misura degli stabilizers successivi all'inizializzazione
    if(round == 0):
        
        """
        #indicizzo i detector della prima misura solo per gli stabilizer Z  (ultimi n*r misurati)
        for q in geometry.measure_x_positions.keys():
            circuit.append_operation("DETECTOR", [stim.target_rec(q-2*len(geometry.measure_z_positions))],
                                  [geometry.measure_x_positions[q][0], geometry.measure_x_positions[q][1], 0])
        """

        #indicizzo i detector della prima misura solo per gli stabilizer Z  (ultimi n*r misurati)
        for q in geometry.measure_z_positions.keys():
            circuit.append_operation("DETECTOR", [stim.target_rec(q-len(geometry.measure_z_positions))],
                                  [geometry.measure_z_positions[q][0], geometry.measure_z_positions[q][1], 0])



    
    elif(round == 1):
    

        #indicizzo i detector della prima misura per gli stabilizer X  (ultimi n*r misurati)
        for q in geometry.measure_x_positions.keys():
            circuit.append_operation("DETECTOR", [stim.target_rec(q-len(geometry.measure_positions))]
                                     +  [stim.target_rec(q-2*len(geometry.measure_positions) - len(geometry.bs_measure_positions))],
                                  [geometry.measure_x_positions[q][0], geometry.measure_x_positions[q][1], round])

        #Accoppio i detector Z con quelli del round precedente e quelli del BS code
        #Se uno stabilizers appartiene alla lista di quelli che toccano dei data qubit taregt del protocollo allora li devo collegare con le misure degli stabilizers Z di BS
        for stab_z in geometry.measure_z_positions.keys():
            if(stab_z in geometry.cnot_z_measure_ldpc_to_bs.keys()):
                circuit.append("DETECTOR",
                            [stim.target_rec(stab_z - len(geometry.measure_z_positions)),  #ultima misura stabilizer z ldpc
                             stim.target_rec(stab_z - len(geometry.measure_positions) - len(geometry.bs_measure_positions) - len(geometry.measure_z_positions))] #penultima misura stabilizer z ldpc
                            + [stim.target_rec(stab_z_bs - 2*len(geometry.measure_positions) - 3*len(geometry.bs_measure_z_positions) ) for stab_z_bs in geometry.cnot_z_measure_ldpc_to_bs[stab_z]], #misura Z stabilizers bs pre-CNOT
                             [geometry.measure_z_positions[stab_z][0], geometry.measure_z_positions[stab_z][1], round])
  
            else:
                circuit.append("DETECTOR",
                            [stim.target_rec(stab_z - len(geometry.measure_z_positions)),  #ultima misura stabilizer z ldpc
                             stim.target_rec(stab_z - len(geometry.measure_positions) - len(geometry.bs_measure_positions) - len(geometry.measure_z_positions))], #penultima misura stabilizer z ldpc
                             [geometry.measure_z_positions[stab_z][0], geometry.measure_z_positions[stab_z][1], round])
                 


    #Protocollo per i d-1 cicli di misura successivi al primo di inizializzazione
    elif(round == 2):

        #RICORDA: misurando prima bs e poi ldpc abbiamo che le ultime misure sono sempre di ldpc
        #Indicizzo i detectors
        for stab_x in geometry.measure_x_positions.keys():
            if(stab_x in geometry.cz_measure_x_ldpc_to_z_bs.keys()):
                circuit.append_operation("DETECTOR", 
                        [stim.target_rec(stab_x-len(geometry.measure_positions)), 
                        stim.target_rec(stab_x-2*len(geometry.measure_positions) -len(geometry.bs_data_positions) - 2*len(geometry.bs_measure_x_positions))]
                        + [stim.target_rec(stab_z_bs - 2*len(geometry.measure_positions) - 3*len(geometry.bs_measure_x_positions) - len(geometry.bs_data_positions)) for stab_z_bs in geometry.cz_measure_x_ldpc_to_z_bs[stab_x]] ,
                                    [geometry.measure_x_positions[stab_x][0], geometry.measure_x_positions[stab_x][1], round])
            
            else:
                circuit.append_operation("DETECTOR", 
                        [stim.target_rec(stab_x-len(geometry.measure_positions)), 
                        stim.target_rec(stab_x-2*len(geometry.measure_positions) -len(geometry.bs_data_positions) - 2*len(geometry.bs_measure_x_positions))],
                        [geometry.measure_x_positions[stab_x][0], geometry.measure_x_positions[stab_x][1], round])
        
        for q in geometry.measure_z_positions.keys():
            circuit.append_operation("DETECTOR", [stim.target_rec(q-len(geometry.measure_z_positions)), 
                                                  stim.target_rec(q-3*len(geometry.measure_z_positions)-len(geometry.bs_data_positions) - 2*len(geometry.bs_measure_z_positions))],
                                    [geometry.measure_z_positions[q][0], geometry.measure_z_positions[q][1],  round])        

    
    elif( round > 2):
        for q in geometry.measure_x_positions.keys():
            circuit.append_operation("DETECTOR", [stim.target_rec(q-len(geometry.measure_positions)), 
                                                  stim.target_rec(q-2*len(geometry.measure_positions))],
                                    [geometry.measure_x_positions[q][0], geometry.measure_x_positions[q][1],  round]) 
            
        for q in geometry.measure_z_positions.keys():
                        circuit.append_operation("DETECTOR", [stim.target_rec(q-len(geometry.measure_z_positions)), 
                                                  stim.target_rec(q-3*len(geometry.measure_z_positions) )],
                                    [geometry.measure_z_positions[q][0], geometry.measure_z_positions[q][1],  round]) 



    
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

    #Aggiungo il prodotto di osservabili BS e LDPC
    circuit.append_operation("OBSERVABLE_INCLUDE", 
                 [stim.target_rec(q  - len(geometry.data_positions)- len(geometry.bs_data_positions) - (round-2)*len(geometry.measure_positions)) for q in range(geometry.bs_dim)]
                + [stim.target_rec(q -len(geometry.data_positions)) for q in geometry.x_logical_representations[0]]
                             , 0 )
    
    return circuit


def bs_qec_round(geometry:Geometry, circuit: stim.Circuit, errors:CircuitParameters, round: int, gauge:str) -> stim.Circuit:

    """
    Considero di eseguire questo round di error correction sempre dopo aver eseguito il round di error correction del LDPC code,
    questo signifia che bisognera` contare il numero di misure eseguite dall'altra funzione in modo da poter confrontare le misure corrette
    """

    if(gauge == "Z"):
        
        #Definisco gli stabilizers Z

        #Applico i CNOT tra qubit misura-Z e qubit dati a SINISTRA
        for q in geometry.bs_measure_z_positions.keys():
                for link in geometry.bs_measure_z_links[q]:
                    if(link[1] == "left"):
                        errors.append_CNOT_depolarization(circuit, [geometry.index_bs_data_conversion(link[0]), geometry.index_bs_measure_z_conversion(q)])
        circuit.append_operation("TICK", [])
        

         #Applico i CNOT tra qubit misura-Z e qubit dati a DESTRA
        for q in geometry.bs_measure_z_positions.keys():
                for link in geometry.bs_measure_z_links[q]:
                    if(link[1] == 'right'):
                        errors.append_CNOT_depolarization(circuit, [geometry.index_bs_data_conversion(link[0]), geometry.index_bs_measure_z_conversion(q)])
        circuit.append_operation("TICK", [])    



        #Misura degli stabilizers
        errors.append_measure_reset(circuit, [geometry.index_bs_measure_x_conversion(q) for q in geometry.bs_measure_x_positions.keys()])
        errors.append_measure_reset(circuit, [geometry.index_bs_measure_z_conversion(q) for q in geometry.bs_measure_z_positions.keys()])

                
        if(round == 0):
            #etichetto i detector del primo round di misura
            for q in geometry.bs_measure_z_positions.keys():
                circuit.append_operation("DETECTOR", [stim.target_rec(q-len(geometry.bs_measure_z_positions))],
                                         [geometry.bs_measure_z_positions[q][0], geometry.bs_measure_z_positions[q][1], 0])
            

        #round post applicazione CNOT
        if(round == 1):
            #collego i detector degli ultimi due round di misura successivi per gli stabilizers Z
            for q in geometry.bs_measure_z_positions.keys():
                circuit.append_operation("DETECTOR", [stim.target_rec(q -len(geometry.bs_measure_z_positions)), stim.target_rec(q - len(geometry.measure_positions) - 3*len(geometry.bs_measure_z_positions))],
                                         [geometry.bs_measure_z_positions[q][0], geometry.bs_measure_z_positions[q][1], round])
    
    return circuit


def bs_code_final_measure(geometry: Geometry, circuit: stim.Circuit, errors: CircuitParameters, round: int, gauge:str) -> stim.Circuit:

    """
    Questa funzione mi serve per eseguire la misura nella base X di tutti i data qubit del BS code.
    Successivamente considero di correggere le misure integrando gia qui l'error correction.
    Per questo round, poiche` un errore X nel LDPC code potrebbe risalire con il CZ come errore Z e coroompere le misure,
    dovro` ricostruire con le misure gli stabilizers X del BS code e collegarli agli stabilizers Z del LDPC code.
    """

     #Misura degli stabilizers
    errors.append_measure(circuit, [geometry.index_bs_measure_x_conversion(q) for q in geometry.bs_measure_x_positions.keys()])
    errors.append_measure(circuit, [geometry.index_bs_measure_z_conversion(q) for q in geometry.bs_measure_z_positions.keys()])
    errors.append_measure(circuit, [geometry.index_bs_data_conversion(q) for q in geometry.bs_data_positions.keys()], basis="X")

    #Ricostruisco gli stabilizers X del BS code e li collego alle misure degli stabilizers Z del LDPC code
    #Devo creare una funzione che mi consenta di trovare gli stabilizers Z di LDPC collegati a quelli di BS
    
    
    for i in range(geometry.bs_dim-1):
          circuit.append_operation("DETECTOR",
                [stim.target_rec(link - len(geometry.bs_data_positions)) for j in range(geometry.bs_dim) for link, _ in geometry.bs_measure_x_links[i * geometry.bs_dim + j]] 

                #Collegamento stabilizers X BS con stabilizers Z LDPC per correggere gli errori X del LDPC che si propagano come Z sul BS nel CZ
               + [stim.target_rec(stab_ldpc_z - len(geometry.bs_data_positions) - 2*len(geometry.bs_measure_z_positions) -len(geometry.measure_z_positions)) for j in range(geometry.bs_dim) for stab_ldpc_z in geometry.cz_measure_x_bs_to_z_ldpc[i*geometry.bs_dim + j]]

                #Collegamento stabilizers X BS post CZ con stabilizers X LDPC prima del CNOT per correggere gli errori Z del LDPC che si propagano come Z sul BS nei gue gate
               + [stim.target_rec(stab_ldpc_x - len(geometry.bs_data_positions) - 4*len(geometry.bs_measure_z_positions) -4*len(geometry.measure_z_positions)) for j in range(geometry.bs_dim) for stab_ldpc_x in geometry.cz_cnot_measure_x_bs_to_x_ldpc[i*geometry.bs_dim + j]] , 
                    
                 [geometry.bs_measure_x_positions[i*geometry.bs_dim][0], geometry.bs_measure_x_positions[i*geometry.bs_dim][1], round])
    

    

    return circuit



def cnot_bs_lpdc(geometry:Geometry, circuit: stim.Circuit, errors:CircuitParameters) -> stim.Circuit:
   
    """
    Voglio applicare il cnot tra ogni riga del bacon shor code
     e le differenti rappresentazioni degli operatori logici X (righe) dell'ldpc code.
    """

    #Applico i CNOT tra qubit di BS e quelli target di LDPC
    for bs_q in geometry.cnot_data_bs_to_ldpc.keys():
        for ldpc_q in geometry.cnot_data_bs_to_ldpc[bs_q]:
            errors.append_CNOT_depolarization(circuit, [geometry.index_bs_data_conversion(bs_q), ldpc_q])

    circuit.append_operation("TICK", [])


    return circuit



def cz_bs_lpdc(geometry:Geometry, circuit: stim.Circuit, errors:CircuitParameters) -> stim.Circuit:

    """"
    Voglio applicare il cnot tra ogni riga del bacon shor code
    e le differenti rappresentazioni degli operatori logici Z (colonne) dell'ldpc code.
    """ 

    #Applico i CZ tra qubit di BS e quelli target di LDPC
    for bs_q in geometry.cz_data_bs_to_ldpc.keys():
        for ldpc_q in geometry.cz_data_bs_to_ldpc[bs_q]:
            errors.append_CZ_depolarization(circuit, [geometry.index_bs_data_conversion(bs_q), ldpc_q])

    circuit.append_operation("TICK", [])


    return circuit




def rotation_protocol(n: int, k:int, p_err: float, q_L:int) -> stim.Circuit:
    
    #Costruizione circuito ed inizializzazione qubit
    geom = Geometry.from_matrix(n, k, q_L)
    rounds = compute_code_distance(geom.h)
    errors = CircuitParameters(p_err, p_err, p_err)
    circuit = code_generator(geom, errors)
    

    
    #Primo round di error correction
    circuit = bs_qec_round(geom, circuit, errors, 0, "Z")
    circuit = ldpc_qec_round(geom, circuit, errors, 0)
    circuit.append_operation("TICK", [])
    circuit.append_operation("SHIFT_COORDS", [], [0.0, 0.0, 1.0])

    
    #Applico il CNOT tra BS e LDPC
    circuit = cnot_bs_lpdc(geom, circuit, errors)
    
    
    #Secondo round di error correction
    circuit = bs_qec_round(geom, circuit, errors, 1, "Z")
    circuit = ldpc_qec_round(geom, circuit, errors, 1)
    circuit.append_operation("TICK", [])
    circuit.append_operation("SHIFT_COORDS", [], [0.0, 0.0, 1.0])
    
    
    #Applico il CZ tra bs e ldpc
    circuit = cz_bs_lpdc(geom, circuit, errors)

    
    #Terzo round di error correction
    circuit = bs_code_final_measure(geom, circuit, errors, 2, "Z")
    
    circuit = ldpc_qec_round(geom, circuit, errors, 2)
    circuit.append_operation("TICK", [])
    circuit.append_operation("SHIFT_COORDS", [], [0.0, 0.0, 1.0])
    
    #Round di error correction successivi
    for round in range(3, rounds, 1):
        circuit = ldpc_qec_round(geom, circuit, errors, round)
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
                approximate_disjoint_errors=True,
                allow_gauge_detectors=True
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
    
