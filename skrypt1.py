import time
import numpy as np
import random
import math

class ACO_TSP:
    def __init__(self, dist_matrix, n_ants=20, n_iterations=100, alpha=1.0, beta=2.0, rho=0.1, Q=100):
        self.dist_matrix = dist_matrix
        self.n_cities = len(dist_matrix)
        self.n_ants = n_ants
        self.n_iterations = n_iterations
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.Q = Q
        # Inicjalizacja feromonów
        self.pheromone = np.ones((self.n_cities, self.n_cities)) / self.n_cities

    def run(self):
        best_tour = None
        best_dist = float('inf')

        for i in range(self.n_iterations):
            all_tours = []
            all_distances = []
            
            for _ in range(self.n_ants):
                tour = self._construct_tour()
                dist = self._calculate_dist(tour)
                all_tours.append(tour)
                all_distances.append(dist)
                
                if dist < best_dist:
                    best_dist = dist
                    best_tour = tour
            
            self._update_pheromones(all_tours, all_distances)
            if (i + 1) % 10 == 0:
                print(f"Iteracja {i+1}: Najlepszy wynik = {best_dist:.2f}")
                
        return best_dist, best_tour

    def _construct_tour(self):
        tour = [random.randint(0, self.n_cities - 1)]
        visited = {tour[0]}
        
        while len(visited) < self.n_cities:
            curr = tour[-1]
            probs = self._get_probabilities(curr, visited)
            next_city = np.random.choice(range(self.n_cities), p=probs)
            tour.append(next_city)
            visited.add(next_city)
        return tour

    def _get_probabilities(self, curr, visited):
        numerator = []
        for next_city in range(self.n_cities):
            if next_city not in visited:
                # atrakcyjność = (feromon^alpha) * ((1/dystans)^beta)
                tau = self.pheromone[curr][next_city] ** self.alpha
                eta = (1.0 / self.dist_matrix[curr][next_city]) ** self.beta
                numerator.append(tau * eta)
            else:
                numerator.append(0)
        
        return np.array(numerator) / sum(numerator)

    def _calculate_dist(self, tour):
        d = 0
        for i in range(len(tour)):
            d += self.dist_matrix[tour[i]][tour[(i+1) % self.n_cities]]
        return d

    def _update_pheromones(self, tours, distances):
        self.pheromone *= (1 - self.rho) # Parowanie
        for tour, dist in zip(tours, distances):
            for i in range(len(tour)):
                # Dodanie feromonu na krawędziach trasy
                self.pheromone[tour[i]][tour[(i+1) % self.n_cities]] += self.Q / dist

def load_data_from_file(filename):
    """Wczytuje ID, X, Y i zwraca macierz odległości."""
    coords = []
    with open(filename, 'r') as f:
        for line in f:
            parts = line.split()
            if len(parts) == 3:
                # Ignorujemy ID (parts[0]), bierzemy X (parts[1]) i Y (parts[2])
                coords.append((float(parts[1]), float(parts[2])))
    
    n = len(coords)
    dist_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                d = math.sqrt((coords[i][0] - coords[j][0])**2 + (coords[i][1] - coords[j][1])**2)
                dist_matrix[i][j] = d
            else:
                dist_matrix[i][j] = 1e-9 # Unikanie dzielenia przez zero
    return dist_matrix

# --- GŁÓWNY PROGRAM ---
if __name__ == "__main__":
    # Zakładamy, że dane są w pliku 'instancja.txt'
    # Zapisz swoje dane do tego pliku przed uruchomieniem
    file_name = "sample3.txt" 
    
    try:
        matrix = load_data_from_file(file_name)
        print(f"Wczytano {len(matrix)} miast.")
        
        # Konfiguracja ACO
        aco = ACO_TSP(matrix, n_ants=50, n_iterations=200, alpha=1.0, beta=3.0, rho=0.2, Q=100)
        start_time = time.perf_counter()
        best_val, best_path = aco.run()
        # STOP STOPERA
        end_time = time.perf_counter()
    
        execution_time = end_time - start_time
        print(f"\nCzas wykonania ACO: {execution_time:.4f} sekund")
        
        print("\n--- WYNIK KOŃCOWY ---")
        print(f"Najkrótsza trasa: {best_val:.2f}")
        print(f"Kolejność odwiedzin (ID miast): {[int(p+1) for p in best_path]}") # +1 żeby wrócić do ID z pliku
        
    except FileNotFoundError:
        print(f"Błąd: Nie znaleziono pliku {file_name}")