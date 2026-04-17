import numpy as np
import random
import math
import time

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
        
        # Inicjalizacja feromonów
        self.pheromone = np.ones((self.n_cities, self.n_cities)) / self.n_cities
        
        # PREKALKULACJA: Obliczamy (1/dystans)^beta raz na samym początku!
        # Unikamy dzielenia przez zero w miejscach, gdzie dystans jest mikroskopijny
        with np.errstate(divide='ignore'):
            self.eta = 1.0 / self.dist_matrix
        self.eta[self.eta == np.inf] = 0 # Zabezpieczenie zer na przekątnej
        self.eta = np.power(self.eta, self.beta)

    def run(self):
        best_tour = None
        best_dist = float('inf')

        for i in range(self.n_iterations):
            all_tours = np.zeros((self.n_ants, self.n_cities), dtype=int)
            all_distances = np.zeros(self.n_ants)
            
            for ant in range(self.n_ants):
                tour = self._construct_tour()
                dist = self._calculate_dist(tour)
                
                all_tours[ant] = tour
                all_distances[ant] = dist
                
                if dist < best_dist:
                    best_dist = dist
                    best_tour = tour.copy()
            
            self._update_pheromones(all_tours, all_distances)
            
            if (i + 1) % 10 == 0:
                print(f"Iteracja {i+1}: Najlepszy wynik = {best_dist:.2f}")
                
        return best_dist, best_tour

    def _construct_tour(self):
        tour = np.zeros(self.n_cities, dtype=int)
        start = random.randint(0, self.n_cities - 1)
        tour[0] = start
        
        # Używamy tablicy boolean do szybkiego sprawdzania odwiedzonych miast
        unvisited = np.ones(self.n_cities, dtype=bool)
        unvisited[start] = False
        
        curr = start
        for step in range(1, self.n_cities):
            # tau = feromon^alpha
            tau = np.power(self.pheromone[curr], self.alpha)
            
            # licznik = tau * eta (eta jest już podniesione do potęgi beta w __init__)
            numerator = tau * self.eta[curr]
            
            # Wyzerowanie prawdopodobieństwa dla miast już odwiedzonych (Maskowanie)
            numerator[~unvisited] = 0.0
            
            # Obliczenie prawdopodobieństw
            sum_num = np.sum(numerator)
            if sum_num == 0:
                # Fallback w przypadku błędu numerycznego (np. wszystkie feromony wyparowały)
                probs = unvisited / np.sum(unvisited)
            else:
                probs = numerator / sum_num
            
            # Wybór następnego miasta
            next_city = np.random.choice(self.n_cities, p=probs)
            
            tour[step] = next_city
            unvisited[next_city] = False
            curr = next_city
            
        return tour

    def _calculate_dist(self, tour):
        # Szybkie obliczanie dystansu przy użyciu indeksowania NumPy
        # tour_shifted to ta sama trasa przesunięta o 1, co pozwala zsumować wszystkie krawędzie naraz
        tour_shifted = np.roll(tour, -1)
        return np.sum(self.dist_matrix[tour, tour_shifted])

    def _update_pheromones(self, tours, distances):
        self.pheromone *= (1 - self.rho) # Parowanie
        
        # Szybka aktualizacja feromonów bez użycia podwójnych pętli Pythonowych
        for tour, dist in zip(tours, distances):
            deposit = self.Q / dist
            tour_shifted = np.roll(tour, -1)
            self.pheromone[tour, tour_shifted] += deposit
            # Jeśli graf jest nieskierowany (TSP), warto też dodawać feromony w drugą stronę:
            # self.pheromone[tour_shifted, tour] += deposit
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