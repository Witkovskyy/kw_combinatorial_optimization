import numpy as np
import random
import math

class ACS_TSP_PDF:
    def __init__(self, dist_matrix, n_ants=20, n_iterations=100, alpha=0.1, rho=0.1, q0=0.9):
        self.dist_matrix = dist_matrix
        self.n_cities = len(dist_matrix)
        self.n_ants = n_ants
        self.n_iterations = n_iterations
        self.alpha = alpha  # parametr aktualizacji globalnej
        self.rho = rho      # parametr aktualizacji lokalnej
        self.q0 = q0        # parametr pseudo-ruletki
        
        # [cite: 28] Na początku ilość feromonów na każdej krawędzi jest równa 1
        self.pheromone = np.ones((self.n_cities, self.n_cities))
        self.tau0 = 0.01 # Wartość tymczasowa, zostanie obliczona po iteracji 0

    def run(self):
        global_best_tour = None
        global_best_dist = float('inf')

        # [cite: 29] Główna pętla iteracji
        for iteracja in range(self.n_iterations):
            tours = []
            distances = []

            for m in range(self.n_ants):
                # [cite: 33] Wylosuj wierzchołek startowy
                tour = [random.randint(0, self.n_cities - 1)]
                visited = np.zeros(self.n_cities, dtype=bool)
                visited[tour[0]] = True
                
                # Budowanie trasy
                for _ in range(self.n_cities - 1):
                    v = tour[-1]
                    # [cite: 43] atr[u] = feromony[v][u] / odleglosc[v][u]
                    with np.errstate(divide='ignore'):
                        attractiveness = self.pheromone[v] / self.dist_matrix[v]
                    attractiveness[visited] = 0
                    
                    # [cite: 45-47] Losowanie q i porównanie z q0
                    q = random.random()
                    if q <= self.q0:
                        # [cite: 48] Wybór najlepszego wierzchołka
                        u = np.argmax(attractiveness)
                    else:
                        # [cite: 52] Losowanie z prawdopodobieństwem proporcjonalnym do atr
                        prob_sum = attractiveness.sum()
                        if prob_sum == 0:
                            u = random.choice(np.where(~visited)[0])
                        else:
                            probs = attractiveness / prob_sum
                            u = np.random.choice(range(self.n_cities), p=probs)
                    
                    # [cite: 56] Lokalna aktualizacja feromonów (od iteracji 1)
                    if iteracja > 0:
                        self.pheromone[v, u] = (1 - self.rho) * self.pheromone[v, u] + self.rho * self.tau0
                        self.pheromone[u, v] = self.pheromone[v, u]

                    tour.append(u)
                    visited[u] = True

                # [cite: 60] Wykonaj operację 2-opt
                tour = self._two_opt(np.array(tour))
                dist = self._calculate_dist(tour)
                
                # [cite: 61] Aktualizacja global_best_tour
                if dist < global_best_dist:
                    global_best_dist = dist
                    global_best_tour = tour.copy()
            
            # [cite: 63-68] Specjalna obsługa po iteracji 0
            if iteracja == 0:
                self.tau0 = 1 / (self.n_cities * global_best_dist)
                self.pheromone[:, :] = self.tau0
                print(f"Zakończono iterację 0. tau0 = {self.tau0:.6f}")
            else:
                # [cite: 69-74] Globalna aktualizacja feromonów
                # Najpierw parowanie na wszystkich krawędziach
                self.pheromone *= (1 - self.alpha)
                # Potem dodanie feromonu tylko na najlepszej trasie
                deposit = self.alpha / global_best_dist
                for k in range(self.n_cities):
                    v, u = global_best_tour[k], global_best_tour[(k+1) % self.n_cities]
                    self.pheromone[v, u] += deposit
                    self.pheromone[u, v] = self.pheromone[v, u]

            if (iteracja + 1) % 10 == 0:
                print(f"Iteracja {iteracja+1}: Rekord = {global_best_dist:.2f}")

        return global_best_dist, global_best_tour

    def _two_opt(self, tour):
        # [cite: 75-91] Algorytm 2-opt z limitem 10 iteracji poprawy
        best_tour = tour.copy()
        improvement_iters = 0
        
        while improvement_iters < 10:
            improved = False
            for i in range(self.n_cities - 1):
                for j in range(i + 1, self.n_cities):
                    # Kopiowanie i odwracanie segmentu [cite: 81-82]
                    new_tour = best_tour.copy()
                    new_tour[i:j+1] = best_tour[i:j+1][::-1]
                    
                    if self._calculate_dist(new_tour) < self._calculate_dist(best_tour):
                        best_tour = new_tour
                        improved = True
                        improvement_iters += 1
                        break # "goto start" [cite: 87]
                if improved: break
            if not improved: break
        return best_tour

    def _calculate_dist(self, tour):
        return self.dist_matrix[tour, np.roll(tour, -1)].sum()

def load_data(filename):
    data = np.loadtxt(filename)
    coords = data[:, 1:]
    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff**2, axis=-1))
    np.fill_diagonal(dist_matrix, 1e-9)
    return dist_matrix

if __name__ == "__main__":
    matrix = load_data("instancja.txt")
    # Parametry zgodne z przykładem w PDF[cite: 93]: alpha=0.1, rho=0.1, q0=0.9
    aco = ACS_TSP_PDF(matrix, n_ants=22, n_iterations=100, alpha=0.1, rho=0.1, q0=0.9)
    
    val, path = aco.run()
    print(f"\nNajlepszy wynik (PDF ACS): {val:.2f}")
    print(f"Trasa (ID): {[p+1 for p in path]}")