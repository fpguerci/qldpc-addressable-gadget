import numpy as np
from typing import  List, Tuple, Optional
import galois
import stim
import itertools
from itertools import combinations

def vector_H(n: int, k: int)-> List[int]:
    c = [0] * n 
    c[0] = 1     
    c[1] = 1     
    if 0 <= k < n:
        c[k] = 1  
    return c



def matrix_generator(n: int, k: int)-> np.ndarray:
    c = vector_H(n, k)
    matrice = np.zeros((n - k, n), dtype=int)
    for i in range(n - k):
        matrice[i] = np.roll(c, i) 
    return matrice



def to_binary_matrix(mat) -> np.ndarray:
    """Assicura che mat sia una matrice binaria numpy.ndarray (dtype=np.uint8)"""
    return np.asarray(mat) % 2



def kronecker_mod2(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Kronecker product in GF(2) tra due matrici binarie.
    Restituisce un ndarray dtype uint8 con valori 0/1.
    """
    K = np.kron(A, B) % 2
    return K.astype(np.uint8)



def hypergraph_product(H) -> Tuple[np.ndarray, np.ndarray]:
    """
    Costruisce le matrici di check Hx e Hz per il CSS code dato dalla matrice di controllo classica H
    secondo la costruzione hypergraph product (Tillich--Zemor).

    Input:
        H: matrice (m x n) binaria
    

    Output:
        Hx, Hz: matrici binarie (mod 2) per i controlli X e Z del codice quantistico.

    Ordinamento colonne (qubit): [V1 x V2 , C1 x C2]
    Ordinamento righe (check): [C1 x V2 , V1 x C2]
    """
    H = to_binary_matrix(H)

    r, n = H.shape

    # Blocchi usati nelle formule
    # Hx = [ H kron I_{n}   |  I_{r} kron H.T ]
    # Hz = [ I_{n} kron H   |  H.T kron I_{r} ]

    I_n = np.eye(n, dtype=np.uint8)
    I_r = np.eye(r, dtype=np.uint8)

    block_A = kronecker_mod2(H, I_n)           # shape: (r*n) x (n*n)
    block_B = kronecker_mod2(I_r, H.T)         # shape: (r*n) x (r*r)
    Hx = np.concatenate([block_A, block_B], axis=1) % 2

    block_C = kronecker_mod2(I_n, H)           # shape: (n*r) x (n*n)
    block_D = kronecker_mod2(H.T, I_r)         # shape: (n*r) x (r*r)
    Hz = np.concatenate([block_C, block_D], axis=1) % 2

    return Hx.astype(np.uint8), Hz.astype(np.uint8)




def append_anti_basis_error(circuit: stim.Circuit, targets: List[int], p: float, basis: str) -> None:
    if p > 0:
        if basis == "X":
            circuit.append_operation("Z_ERROR", targets, p)
        else:
            circuit.append_operation("X_ERROR", targets, p)




def compute_code_distance(H: np.ndarray) -> int:
    GF2 = galois.GF(2)
    h = GF2(H)
    ker = h.null_space()
    r, n = H.shape
    k = n - r
    d = n 
    for vec in ker:
        norm = 0
        for i in range(len(vec)):
            if(vec[i]==1):
                norm +=1
        if(norm < d ):
            d = norm
    return d




def logicalX_indices(v: np.ndarray, i: int) -> List[int]:
    """
    Questa funzione riporta una lista degli indici dei qubit data del reticolo ldpc coinvolti 
    in un certo operatore logico X della forma descritta da v e nella riga i
    """
    n = v.size
    vec: List[int] = []
    
    for j in range(n):
        idx = i * n + j   # mappa j-esima componente di v
        if(v[j] == 1):
            vec.append(idx)
    
    return vec


def logicalZ_indices(v: np.ndarray, j: int) -> List[int]:
    """
    Questa funzione riporta una lista degli indici dei qubit data del reticolo ldpc coinvolti 
    in un certo operatore logico Z della forma descritta da v e nella colonna j
    """
    n = v.size
    vec: List[int] = []
    
    for i in range(n):
        idx = i * n + j   # mappa i-esima componente di v
        if(v[i] == 1):
            vec.append(idx)
    
    return vec




def X_disjoint_representations(h: np.ndarray, logical_op: List[int]) -> List[List[int]]:
    """
    fornisco una lista di liste di indici di qubit che definiscono il supporto di diverse rappresentazioni non sovrapposte delle stesso operatore logico
    il numero di queste rappresentazioni e` pari alla norma dell'operatore logico di partenza
    """
    r, n = h.shape

    GF2 = galois.GF(2)

    #Calcolo la forma vettoriale dei macrostabilizers
    macrostabs = h.tolist()
    macrostabs = GF2(macrostabs)

    #Calcolo su quale riga si trova l'operatore e la sua forma
    row_op = int(logical_op[0]/n)
    shape_op: List[int] = []
    
    for idx in logical_op:
        shape_op.append(idx%n)

    #Creo un vettore che rappresenta l'operatore logico
    vec_op = GF2.Zeros(n)
    vec_op[row_op] = 1


    #Calcolo tutte le possibili combinazioni dei macrostabilizers in modo da avere tutte le possibli trasformazioni dell'operatore logico
    stab_sums: List[galois.FieldArray] = []

    for combo in (tuple(reversed(c)) for c in itertools.product([0, 1], repeat=r)):  # tutte le combinazioni di 0/1
        s = GF2.Zeros(n)
        for coeff, v in zip(combo, macrostabs):
            if coeff == 1:
                s += v
        stab_sums.append(s)

    #Elimino il vettore nullo ed i doppioni
    non_null = [v for v in stab_sums if np.any(v)]
    unique = list({tuple(map(int, v)): v for v in non_null}.values())
    sorted_vec = sorted(unique, key=lambda v: np.count_nonzero(v))

    #Definisco la lista degli stabilizers che agiscono effettivamente sull'operatore logico di cui voglio trovare le rappresentazioni
    attached_stabs: List[galois.FieldArray] = []
    for vec in sorted_vec:
        if(vec[row_op] == 1):
            attached_stabs.append(vec)
        else:
            continue

    #Calcolo tutte le rappresentazioni differenti che posso avere con i macrostabilizers che agiscono sull'opertore logico di partenza
    all_reprs: List[galois.FieldArray] = []
    all_reprs.append(vec_op)

    for stab in attached_stabs:
        all_reprs.append(vec_op + stab)

    #Adesso calcolo le rappresentazioni equivalenti dell'operatore logico di partenza prendendo solo quelle che non hanno overlap
    non_overlap_ops: List[galois.FieldArray] = []
    non_overlap_ops.append(vec_op)
    
    for vec in all_reprs:
        overlap = False
        for ops in non_overlap_ops:
            for i in range(n):
                if(vec[i] == 1 and  ops[i] == 1):
                    overlap = True
                else:
                    continue
        if(overlap == False):
            non_overlap_ops.append(vec)
    
    #Adesso ritrasformo i vettori in indici dei qubit su cui le varie rappresentazioni sono definite
    representations: List[List[int]] = []

    for vec in non_overlap_ops:
        op:List[int] = []
        for i in range(n):
            if(vec[i] == 1):
                for j  in shape_op:
                    op.append(i*n+j)
        representations.append(op)

    #ordino le rappresentazioni in base al primo elemento della lista
    #representations.sort(key=lambda x: x[0])

    return representations


def Z_disjoint_representations(h: np.ndarray, logical_op: List[int]) -> List[List[int]]:
    """
    fornisco una lista di liste di indici di qubit che definiscono il supporto di diverse rappresentazioni non sovrapposte delle stesso operatore logico
    il numero di queste rappresentazioni e` pari alla norma dell'operatore logico di partenza
    """
    r, n = h.shape

    GF2 = galois.GF(2)

    #Calcolo la forma vettoriale dei macrostabilizers
    macrostabs = h.tolist()
    macrostabs = GF2(macrostabs)

    #Calcolo su quale colonna si trova l'operatore e la sua forma
    col_op = logical_op[0]%n
    shape_op: List[int] = []
    
    for idx in logical_op:
        shape_op.append(int(idx/n))

    #Creo un vettore che rappresenta l'operatore logico
    vec_op = GF2.Zeros(n)
    vec_op[col_op] = 1


    #Calcolo tutte le possibili combinazioni dei macrostabilizers in modo da avere tutte le possibli trasformazioni dell'operatore logico
    stab_sums: List[galois.FieldArray] = []

    for combo in (tuple(reversed(c)) for c in itertools.product([0, 1], repeat=r)):  # tutte le combinazioni di 0/1
        s = GF2.Zeros(n)
        for coeff, v in zip(combo, macrostabs):
            if coeff == 1:
                s += v
        stab_sums.append(s)

    #Elimino il vettore nullo ed i doppioni
    non_null = [v for v in stab_sums if np.any(v)]
    unique = list({tuple(map(int, v)): v for v in non_null}.values())
    sorted_vec = sorted(unique, key=lambda v: np.count_nonzero(v))

    #Definisco la lista degli stabilizers che agiscono effettivamente sull'operatore logico di cui voglio trovare le rappresentazioni
    attached_stabs: List[galois.FieldArray] = []
    for vec in sorted_vec:
        if(vec[col_op] == 1):
            attached_stabs.append(vec)
        else:
            continue

    #Calcolo tutte le rappresentazioni differenti che posso avere con i macrostabilizers che agiscono sull'opertore logico di partenza
    all_reprs: List[galois.FieldArray] = []
    all_reprs.append(vec_op)

    for stab in attached_stabs:
        all_reprs.append(vec_op + stab)

    #Adesso calcolo le rappresentazioni equivalenti dell'operatore logico di partenza prendendo solo quelle che non hanno overlap
    non_overlap_ops: List[galois.FieldArray] = []
    non_overlap_ops.append(vec_op)
    
    for vec in all_reprs:
        overlap = False
        for ops in non_overlap_ops:
            for i in range(n):
                if(vec[i] == 1 and  ops[i] == 1):
                    overlap = True
                else:
                    continue
        if(overlap == False):
            non_overlap_ops.append(vec)
    
    #Adesso ritrasformo i vettori in indici dei qubit su cui le varie rappresentazioni sono definite
    representations: List[List[int]] = []

    for vec in non_overlap_ops:
        op:List[int] = []
        for j in range(n):
            if(vec[j] == 1):
                for i in shape_op:
                    op.append(i*n+j)
        representations.append(op)

    #ordino le rappresentazioni in base al primo elemento della lista
    #representations.sort(key=lambda x: x[0])
    return representations


"""
GF2 = galois.GF(2)
n = 5
k = 2
h = matrix_generator(n,k)
H = GF2(h)
ker = H.null_space()
q_l = 3
q_1 = int(q_l / k)
q_2 = q_l % k

kernel_list = [np.ndarray(ker[i]) for i in range(ker.shape[0])]
print(ker)
print(kernel_list)



print(f"Il numero di rappresentazioni del codice e`: {len(Z_disjoint_representations(h, logicalZ_indices(ker[q_1],q_2)))}")


#Calcolo distanza codice
if(k%2 == 0):
    print(f"k e` pari")
    s = int(n/(k**2 - 1))

    if(n % (k**2 - 1) == 0 ):
        print(f"k e` {s} volte (k^2 -1)")
        distance = int(s*(k^2 + 6*k - 8)/4)
    elif((n - k) % (k**2 - 1) == 0):
        print(f"k e` {s} volte (k^2 -1) + k")
        distance = int(s*(k**2 + 6*k - 8)/4 + 1)
    else:
        raise ValueError("n e k non garantiscono la stessa lunghezza degli operatori.")

        
elif(k%2 != 0):
    print("k e` dispari")
    s = int(n/(k**2 - k  + 1))

    if(n % (k**2 - k + 1) == 0 ):
        distance = int(s*(k**2 + 4*k - 5)/4)
    elif((n - k) % (k**2 - k + 1) == 0):
        distance = int(s*(k**2 + 4*k - 5)/4) + 1
    else:
        raise ValueError("n e k non garantiscono la stessa lunghezza degli operatori.")

print(f"La distanza del codice e`: {distance}")
"""