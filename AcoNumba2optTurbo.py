# ACO Turbo

import numpy as np
import math
import time
from numba import njit, objmode, prange


@njit
def calculate_dist_numba(tour, dist_matrix):
    d = 0.0
    n = len(tour)
    for i in range(n):
        d += dist_matrix[tour[i], tour[(i + 1) % n]]
    return d

@njit
def two_opt_numba(tour, dist_matrix):
    n = len(tour)
    best_dist = calculate_dist_numba(tour, dist_matrix)
    improved = True
    
    while improved:
        improved = False
        for i in range(1, n - 2):
            for j in range(i + 1, n - 1):
                old_dist = dist_matrix[tour[i-1], tour[i]] + dist_matrix[tour[j], tour[j+1]]
                new_edge_1 = dist_matrix[tour[i-1], tour[j]]
                
                # 2-opt cutoff
                if new_edge_1 >= old_dist:
                    continue 
                    
                new_edge_2 = dist_matrix[tour[i], tour[j+1]]
                if new_edge_1 + new_edge_2 < old_dist:
                    tour[i:j+1] = tour[i:j+1][::-1]
                    best_dist = best_dist - old_dist + (new_edge_1 + new_edge_2)
                    improved = True
        if not improved:
            break
    return best_dist

@njit
def construct_tour_numba(n_cities, pheromone, eta, alpha, candidate_matrix):
    tour = np.zeros(n_cities, dtype=np.int32)
    start = np.random.randint(0, n_cities)
    tour[0] = start
    
    unvisited = np.ones(n_cities, dtype=np.bool_)
    unvisited[start] = False
    
    k_candidates = candidate_matrix.shape[1]
    curr = start
    
    for step in range(1, n_cities):
        valid_candidates = np.zeros(k_candidates, dtype=np.int32)
        n_valid = 0
        
        for idx in range(k_candidates):
            candidate = candidate_matrix[curr, idx]
            if unvisited[candidate]:
                valid_candidates[n_valid] = candidate
                n_valid += 1
                
        next_city = -1
        
        if n_valid > 0:
            numerator = np.zeros(n_valid)
            for i in range(n_valid):
                c = valid_candidates[i]
                tau = np.power(pheromone[curr, c], alpha)
                numerator[i] = tau * eta[curr, c]
                
            sum_num = np.sum(numerator)
            if sum_num == 0:
                next_city = valid_candidates[np.random.randint(0, n_valid)]
            else:
                probs = numerator / sum_num
                r = np.random.random()
                cum_sum = 0.0
                for i in range(n_valid):
                    cum_sum += probs[i]
                    if r <= cum_sum:
                        next_city = valid_candidates[i]
                        break
                if next_city == -1:
                    next_city = valid_candidates[np.argmax(probs)]
                    
        else:
            numerator = np.zeros(n_cities)
            for i in range(n_cities):
                if unvisited[i]:
                    tau = np.power(pheromone[curr, i], alpha)
                    numerator[i] = tau * eta[curr, i]
            
            sum_num = np.sum(numerator)
            if sum_num == 0:
                for i in range(n_cities):
                    if unvisited[i]:
                        next_city = i
                        break
            else:
                probs = numerator / sum_num
                r = np.random.random()
                cum_sum = 0.0
                for i in range(n_cities):
                    if unvisited[i]:
                        cum_sum += probs[i]
                        if r <= cum_sum:
                            next_city = i
                            break
                if next_city == -1:
                    next_city = np.argmax(probs)
                    
        tour[step] = next_city
        unvisited[next_city] = False
        curr = next_city
        
    return tour

@njit(parallel=True)
def run_aco_numba(n_iterations, n_ants, n_cities, pheromone, eta, alpha, rho, Q, dist_matrix, time_limit, candidate_matrix):
    best_tour = np.zeros(n_cities, dtype=np.int32)
    best_dist = np.inf
    
    with objmode(start_time='float64'):
        start_time = time.time()

    for i in range(n_iterations):
        all_tours = np.zeros((n_ants, n_cities), dtype=np.int32)
        all_distances = np.zeros(n_ants)
        
        for ant in prange(n_ants):
            tour = construct_tour_numba(n_cities, pheromone, eta, alpha, candidate_matrix)
            dist = calculate_dist_numba(tour, dist_matrix)
            all_tours[ant] = tour
            all_distances[ant] = dist
            
        best_indices = np.argsort(all_distances)
        n_elite = min(3, n_ants) 
        
        for idx in range(n_elite):
            ant_id = best_indices[idx]
            tour = all_tours[ant_id]
            
            optimized_dist = two_opt_numba(tour, dist_matrix)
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
                print("--- PRZERWANIE: Osiagnieto limit czasu! ---")
                break
            
    return best_dist, best_tour

class ACO_TSP:
    def __init__(self, dist_matrix, n_ants=50, n_iterations=100, alpha=1.0, beta=2.0, rho=0.1, Q=100, time_limit=180.0):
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
        
        self.k_neighbors = 40  
        if self.n_cities <= self.k_neighbors:
            self.k_neighbors = self.n_cities - 1
            
        self.candidate_matrix = np.zeros((self.n_cities, self.k_neighbors), dtype=np.int32)
        
        for i in range(self.n_cities):
            sorted_indices = np.argsort(self.dist_matrix[i])
            self.candidate_matrix[i] = sorted_indices[1:self.k_neighbors + 1]

        self.eta = np.zeros((self.n_cities, self.n_cities))
        for i in range(self.n_cities):
            for j in range(self.n_cities):
                if i != j and self.dist_matrix[i, j] > 0:
                    self.eta[i, j] = (1.0 / self.dist_matrix[i, j]) ** self.beta

    def run(self):
        best_dist, best_tour = run_aco_numba(
            self.n_iterations, 
            self.n_ants, 
            self.n_cities, 
            self.pheromone, 
            self.eta, 
            self.alpha, 
            self.rho, 
            self.Q, 
            self.dist_matrix,
            self.time_limit,
            self.candidate_matrix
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
    file_name = "tsp250.txt"
    
    try:
        matrix = load_data_from_file(file_name)
        print(f"Wczytano {len(matrix)} miast.")
        
        aco = ACO_TSP(matrix, n_ants=50, n_iterations=99999, alpha=1.0, beta=3.0, rho=0.09, Q=1000, time_limit=180.0)
        
        start_time = time.perf_counter()
        best_val, best_path = aco.run()
        end_time = time.perf_counter()
    
        execution_time = end_time - start_time
        print(f"\nCałkowity czas dzialania skryptu: {execution_time:.4f} sekund")
        
        print("\n--- WYNIK KOŃCOWY ---")
        print(f"Najkrótsza trasa: {best_val:.2f}")
        print(f"Kolejność odwiedzin: {[int(p+1) for p in best_path]}")
        
    except FileNotFoundError:
        print(f"Błąd: Nie znaleziono pliku {file_name}")