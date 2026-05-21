import numpy as np
import math
import time
from numba import njit, objmode, prange

@njit
def calculate_dist_numba(tour, dist_matrix):
    n = len(tour)
    total = 0.0

    for i in range(n):
        total += dist_matrix[tour[i], tour[(i + 1) % n]]

    return total


@njit
def reverse_segment_numba(tour, pos, start, end):
    while start < end:
        tmp = tour[start]
        tour[start] = tour[end]
        tour[end] = tmp
        
        pos[tour[start]] = start
        pos[tour[end]] = end
        
        start += 1
        end -= 1


@njit
def three_opt_numba(tour, dist_matrix, candidate_matrix):
    n = len(tour)
    k_candidates = candidate_matrix.shape[1]

    pos = np.empty(n, dtype=np.int32)
    for i in range(n):
        pos[tour[i]] = i

    dlb = np.zeros(n, dtype=np.bool_)

    improved = True
    epsilon = 1e-6
    loops = 0

    while improved and loops < 1000:
        improved = False
        loops += 1

        for i in range(n):
            if dlb[i]:
                continue

            A = tour[i]
            B = tour[(i + 1) % n]
            city_improved = False

            for kk in range(k_candidates):
                C_city = candidate_matrix[A, kk]
                j = pos[C_city]

                if i == j or (i + 1) % n == j or (j + 1) % n == i:
                    continue

                idx1, idx2 = i, j
                if idx1 > idx2: idx1, idx2 = idx2, idx1

                A_2, B_2 = tour[idx1], tour[idx1 + 1]
                C_2, D_2 = tour[idx2], tour[(idx2 + 1) % n]

                if dist_matrix[A_2, C_2] + dist_matrix[B_2, D_2] < dist_matrix[A_2, B_2] + dist_matrix[C_2, D_2] - epsilon:
                    reverse_segment_numba(tour, pos, idx1 + 1, idx2)
                    
                    dlb[idx1] = False
                    dlb[(idx1 + 1) % n] = False
                    dlb[idx2] = False
                    dlb[(idx2 + 1) % n] = False
                    
                    city_improved = True
                    improved = True
                    break

                for mm in range(k_candidates):
                    E_city = candidate_matrix[tour[idx2], mm]
                    k = pos[E_city]

                    idx1, idx2, idx3 = i, j, k
                    if idx1 > idx2: idx1, idx2 = idx2, idx1
                    if idx2 > idx3: idx2, idx3 = idx3, idx2
                    if idx1 > idx2: idx1, idx2 = idx2, idx1

                    if idx1 == idx2 or idx2 == idx3 or idx1 == idx3: continue
                    if (idx1 + 1) % n == idx2 or (idx2 + 1) % n == idx3 or (idx3 + 1) % n == idx1: continue

                    A_3 = tour[idx1]
                    B_3 = tour[idx1 + 1]
                    C_3 = tour[idx2]
                    D_3 = tour[idx2 + 1]
                    E_3 = tour[idx3]
                    F_3 = tour[(idx3 + 1) % n]

                    old_cost = dist_matrix[A_3, B_3] + dist_matrix[C_3, D_3] + dist_matrix[E_3, F_3]

                    nc1 = dist_matrix[A_3, D_3] + dist_matrix[E_3, B_3] + dist_matrix[C_3, F_3]
                    if nc1 < old_cost - epsilon:
                        reverse_segment_numba(tour, pos, idx1 + 1, idx2)
                        reverse_segment_numba(tour, pos, idx2 + 1, idx3)
                        reverse_segment_numba(tour, pos, idx1 + 1, idx3)
                        
                        dlb[idx1] = False; dlb[(idx1 + 1) % n] = False
                        dlb[idx2] = False; dlb[(idx2 + 1) % n] = False
                        dlb[idx3] = False; dlb[(idx3 + 1) % n] = False
                        
                        city_improved = True
                        improved = True
                        break

                    nc2 = dist_matrix[A_3, C_3] + dist_matrix[B_3, E_3] + dist_matrix[D_3, F_3]
                    if nc2 < old_cost - epsilon:
                        reverse_segment_numba(tour, pos, idx1 + 1, idx2)
                        reverse_segment_numba(tour, pos, idx2 + 1, idx3)
                        
                        dlb[idx1] = False; dlb[(idx1 + 1) % n] = False
                        dlb[idx2] = False; dlb[(idx2 + 1) % n] = False
                        dlb[idx3] = False; dlb[(idx3 + 1) % n] = False
                        
                        city_improved = True
                        improved = True
                        break

                if improved: break
            
            if not city_improved:
                dlb[i] = True

            if improved: break

    return calculate_dist_numba(tour, dist_matrix)

@njit
def construct_tour_numba(n_cities, pheromone, eta, alpha, candidate_matrix):
    tour = np.zeros(n_cities, dtype=np.int32)
    start = np.random.randint(0, n_cities)
    tour[0] = start
    
    unvisited = np.ones(n_cities, dtype=np.bool_)
    unvisited[start] = False
    
    k_candidates = candidate_matrix.shape[1]
    curr = start
    
    valid_candidates = np.zeros(k_candidates, dtype=np.int32)
    numerator = np.zeros(k_candidates, dtype=np.float64)
    fallback_num = np.zeros(n_cities, dtype=np.float64)
    
    for step in range(1, n_cities):
        n_valid = 0
        sum_num = 0.0
        
        for idx in range(k_candidates):
            candidate = candidate_matrix[curr, idx]
            if unvisited[candidate]:
                valid_candidates[n_valid] = candidate
                
                val = pheromone[curr, candidate] * eta[curr, candidate]
                numerator[n_valid] = val
                sum_num += val
                n_valid += 1
                
        next_city = -1
        
        if n_valid > 0:
            if sum_num == 0.0:
                next_city = valid_candidates[np.random.randint(0, n_valid)]
            else:
                r = np.random.random() * sum_num
                cum_sum = 0.0
                for i in range(n_valid):
                    cum_sum += numerator[i]
                    if r <= cum_sum:
                        next_city = valid_candidates[i]
                        break
                if next_city == -1:
                    next_city = valid_candidates[n_valid - 1]
                    
        else:
            sum_num_fallback = 0.0
            for i in range(n_cities):
                if unvisited[i]:
                    val = pheromone[curr, i] * eta[curr, i]
                    fallback_num[i] = val
                    sum_num_fallback += val
                else:
                    fallback_num[i] = 0.0
            
            if sum_num_fallback == 0.0:
                for i in range(n_cities):
                    if unvisited[i]:
                        next_city = i
                        break
            else:
                r = np.random.random() * sum_num_fallback
                cum_sum = 0.0
                for i in range(n_cities):
                    if unvisited[i]:
                        cum_sum += fallback_num[i]
                        if r <= cum_sum:
                            next_city = i
                            break
                if next_city == -1:
                    for i in range(n_cities):
                        if unvisited[i]:
                            next_city = i
                            break
                            
        tour[step] = next_city
        unvisited[next_city] = False
        curr = next_city
        
    return tour

@njit
def run_aco_numba(n_iterations, n_ants, n_cities, pheromone, eta, alpha, rho, Q, dist_matrix, time_limit, candidate_matrix):
    best_tour = np.zeros(n_cities, dtype=np.int32)
    best_dist = np.inf
    
    with objmode(start_time='float64'):
        start_time = time.time()

    for i in range(n_iterations):
        all_tours = np.zeros((n_ants, n_cities), dtype=np.int32)
        all_distances = np.zeros(n_ants)
     
        
        for ant in range(n_ants):
            tour = construct_tour_numba(n_cities, pheromone, eta, alpha, candidate_matrix)
            all_tours[ant] = tour
            all_distances[ant] = calculate_dist_numba(tour, dist_matrix)
            
        best_indices = np.argsort(all_distances)
        n_elite = min(10, n_ants) 
        
        for idx in range(n_elite):
            ant_id = best_indices[idx]
            tour = all_tours[ant_id]
            
            optimized_dist = three_opt_numba(tour, dist_matrix, candidate_matrix)
            all_distances[ant_id] = optimized_dist
            
            if optimized_dist < best_dist:
                best_dist = optimized_dist
                best_tour = tour.copy()

        pheromone = pheromone * (1.0 - rho)
        for ant in range(n_ants):
            tour = all_tours[ant]
            dist = all_distances[ant]
            deposit = Q / dist
            for step in range(n_cities):
                c1 = tour[step]
                c2 = tour[(step + 1) % n_cities]
                pheromone[c1, c2] += deposit
                
        pheromone = np.clip(pheromone, 0.0001, 20.0)
                
        if (i + 1) % 10 == 0:
            print("Iteracja", i+1, ": Najlepszy wynik =", best_dist)
            
            with objmode(current_time='float64'):
                current_time = time.time()
                
            if current_time - start_time >= time_limit:
                print("--- PRZERWANIE: Osiągnięto limit czasu! ---")
                break
            
    return best_dist, best_tour


class ACO_TSP:
    def __init__(self, dist_matrix, n_ants=40, n_iterations=99999, alpha=1.0, beta=5.0, rho=0.1, Q=2000, time_limit=180.0):
        self.dist_matrix = dist_matrix
        self.n_cities = len(dist_matrix)
        self.n_ants = n_ants
        self.n_iterations = n_iterations
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.Q = Q
        self.time_limit = time_limit
        
        self.pheromone = np.ones((self.n_cities, self.n_cities)) / self.n_cities
        
        self.eta = np.zeros((self.n_cities, self.n_cities))
        for i in range(self.n_cities):
            for j in range(self.n_cities):
                if i != j and self.dist_matrix[i, j] > 0:
                    self.eta[i, j] = (1.0 / self.dist_matrix[i, j]) ** self.beta

        self.k_neighbors = min(40, self.n_cities - 1)
        self.candidate_matrix = np.zeros((self.n_cities, self.k_neighbors), dtype=np.int32)
        
        for i in range(self.n_cities):
            sorted_indices = np.argsort(self.dist_matrix[i])
            self.candidate_matrix[i] = sorted_indices[1:self.k_neighbors + 1]

    def run(self):
        best_dist, best_tour = run_aco_numba(
            self.n_iterations, self.n_ants, self.n_cities, 
            self.pheromone, self.eta, self.alpha, self.rho, self.Q, 
            self.dist_matrix, self.time_limit, self.candidate_matrix
        )
        return best_dist, best_tour

def load_data_from_file(filename):
    coords = []
    with open(filename, 'r') as f:
        for line in f:
            parts = line.strip().replace(',', ' ').split()
            if len(parts) >= 3:
                try:
                    coords.append((float(parts[1]), float(parts[2])))
                except ValueError:
                    continue
    
    n = len(coords)
    dist_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                d = round(math.sqrt((coords[i][0] - coords[j][0])**2 + (coords[i][1] - coords[j][1])**2))
                dist_matrix[i][j] = d
            else:
                dist_matrix[i][j] = 1e-9 
    return dist_matrix

if __name__ == "__main__":
    file_name = "eil101.txt"
    
    try:
        matrix = load_data_from_file(file_name)
        print(f"Wczytano {len(matrix)} miast.")
        
        aco = ACO_TSP(
            matrix, 
            n_ants=50,          
            n_iterations=99999,  
            alpha=1.0, 
            beta=3.0,          
            rho=0.09,           
            Q=1000, 
            time_limit=180.0
        )

        start_time = time.perf_counter()
        best_val, best_path = aco.run()
        end_time = time.perf_counter()
    
        print(f"\nCałkowity czas działania skryptu: {end_time - start_time:.4f} sekund")
        print("\n--- WYNIK KOŃCOWY ---")
        print(f"Najkrótsza trasa: {best_val:.2f}")
        print(f"Kolejność odwiedzin: {[int(p+1) for p in best_path]}")
        
    except FileNotFoundError:
        print(f"Błąd: Nie znaleziono pliku {file_name}")