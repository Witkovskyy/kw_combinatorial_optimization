import numpy as np
import math
import time
from numba import njit # njit to skrót od @jit(nopython=True)

# =====================================================================
# SEKCJA NUMBY: Te funkcje są kompilowane do kodu maszynowego.
# Nie ma tu 'self', plików, ani zaawansowanych obiektów Pythona.
# =====================================================================

@njit
def construct_tour_numba(n_cities, pheromone, eta, alpha):
    tour = np.zeros(n_cities, dtype=np.int32)
    start = np.random.randint(0, n_cities)
    tour[0] = start
    
    unvisited = np.ones(n_cities, dtype=np.bool_)
    unvisited[start] = False
    
    curr = start
    for step in range(1, n_cities):
        # tau = feromon^alpha
        tau = np.power(pheromone[curr], alpha)
        numerator = tau * eta[curr]
        
        # Ręczne maskowanie (Numba woli proste pętle od zaawansowanych maskowań wektorowych)
        for i in range(n_cities):
            if not unvisited[i]:
                numerator[i] = 0.0
                
        sum_num = np.sum(numerator)
        
        if sum_num == 0:
            # Fallback (wszystko wyparowało) - równe prawdopodobieństwo dla nieodwiedzonych
            probs = np.zeros(n_cities)
            count = np.sum(unvisited)
            for i in range(n_cities):
                if unvisited[i]:
                    probs[i] = 1.0 / count
        else:
            probs = numerator / sum_num
            
        # Numba-friendly losowanie z prawdopodobieństwem (Ruletka)
        r = np.random.random()
        cum_sum = 0.0
        next_city = -1
        for i in range(n_cities):
            if unvisited[i]:
                cum_sum += probs[i]
                if r <= cum_sum:
                    next_city = i
                    break
                    
        # Zabezpieczenie przed błędami precyzji float
        if next_city == -1: 
            next_city = np.argmax(probs)
            
        tour[step] = next_city
        unvisited[next_city] = False
        curr = next_city
        
    return tour

@njit
def calculate_dist_numba(tour, dist_matrix):
    d = 0.0
    n = len(tour)
    # Prosta pętla w Numbie jest szybsza niż np.roll!
    for i in range(n):
        d += dist_matrix[tour[i], tour[(i+1) % n]]
    return d

@njit
def run_aco_numba(n_iterations, n_ants, n_cities, pheromone, eta, alpha, rho, Q, dist_matrix):
    best_tour = np.zeros(n_cities, dtype=np.int32)
    best_dist = np.inf

    for i in range(n_iterations):
        all_tours = np.zeros((n_ants, n_cities), dtype=np.int32)
        all_distances = np.zeros(n_ants)
        
        for ant in range(n_ants):
            tour = construct_tour_numba(n_cities, pheromone, eta, alpha)
            dist = calculate_dist_numba(tour, dist_matrix)
            
            all_tours[ant] = tour
            all_distances[ant] = dist
            
            if dist < best_dist:
                best_dist = dist
                best_tour = tour.copy()
        
        # Parowanie feromonów
        pheromone = pheromone * (1.0 - rho)
        
        # Nakładanie nowych feromonów
        for ant in range(n_ants):
            tour = all_tours[ant]
            dist = all_distances[ant]
            deposit = Q / dist
            
            for step in range(n_cities):
                c1 = tour[step]
                c2 = tour[(step + 1) % n_cities]
                pheromone[c1, c2] += deposit
                
        # Numba wspiera proste printy!
        if (i + 1) % 10 == 0:
            print("Iteracja", i+1, ": Najlepszy wynik =", best_dist)
            
    return best_dist, best_tour

# =====================================================================
# SEKCJA CZYSTEGO PYTHONA: Klasa i I/O
# =====================================================================

class ACO_TSP:
    def __init__(self, dist_matrix, n_ants=50, n_iterations=100, alpha=1.0, beta=2.0, rho=0.1, Q=100):
        self.dist_matrix = dist_matrix
        self.n_cities = len(dist_matrix)
        self.n_ants = n_ants
        self.n_iterations = n_iterations
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.Q = Q
        
        self.pheromone = np.ones((self.n_cities, self.n_cities)) / self.n_cities
        
        # Przygotowanie macierzy eta w czystym Pythonie
        self.eta = np.zeros((self.n_cities, self.n_cities))
        for i in range(self.n_cities):
            for j in range(self.n_cities):
                if i != j and self.dist_matrix[i, j] > 0:
                    self.eta[i, j] = (1.0 / self.dist_matrix[i, j]) ** self.beta

    def run(self):
        # Klasa jest tylko "wtyczką", która wywołuje skompilowaną funkcję
        # i przekazuje jej zrzucone dane.
        best_dist, best_tour = run_aco_numba(
            self.n_iterations, 
            self.n_ants, 
            self.n_cities, 
            self.pheromone, 
            self.eta, 
            self.alpha, 
            self.rho, 
            self.Q, 
            self.dist_matrix
        )
        return best_dist, best_tour

def load_data_from_file(filename):
    """Zwykła funkcja Pythona - Numba nie umie czytać z plików."""
    coords = []
    with open(filename, 'r') as f:
        for line in f:
            parts = line.split()
            if len(parts) == 3:
                coords.append((float(parts[1]), float(parts[2])))
    
    n = len(coords)
    dist_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                d = math.sqrt((coords[i][0] - coords[j][0])**2 + (coords[i][1] - coords[j][1])**2)
                dist_matrix[i][j] = d
            else:
                dist_matrix[i][j] = 1e-9 
    return dist_matrix

if __name__ == "__main__":
    file_name = "sample3.txt" 
    
    try:
        matrix = load_data_from_file(file_name)
        print(f"Wczytano {len(matrix)} miast.")
        
        # Konfiguracja (rozsądne parametry)
        aco = ACO_TSP(matrix, n_ants=50, n_iterations=100, alpha=1, beta=3.0, rho=0.3, Q=100)
        
        # Ważne: Pierwsze uruchomienie Numby zajmuje ułamek sekundy na kompilację.
        # Dlatego często "rozgrzewa" się ją na małych danych, ale tu mierzymy całość.
        start_time = time.perf_counter()
        best_val, best_path = aco.run()
        end_time = time.perf_counter()
    
        execution_time = end_time - start_time
        print(f"\nCzas wykonania ACO (Numba): {execution_time:.4f} sekund")
        
        print("\n--- WYNIK KOŃCOWY ---")
        print(f"Najkrótsza trasa: {best_val:.2f}")
        print(f"Kolejność odwiedzin: {[int(p+1) for p in best_path]}")
        
    except FileNotFoundError:
        print(f"Błąd: Nie znaleziono pliku {file_name}")