import numpy as np
import math
import time
import os
from numba import njit


@njit
def calculate_distance_numba(c1_x, c1_y, c2_x, c2_y):
    dx = c1_x - c2_x
    dy = c1_y - c2_y
    return math.sqrt(dx**2 + dy**2)

@njit
def solve_greedy_from_start(start_idx, n_cities, coords):
    """Oblicza trasę zachłanną zaczynając od konkretnego indeksu."""
    visited = np.zeros(n_cities, dtype=np.bool_)
    tour = np.zeros(n_cities, dtype=np.int32)
    
    curr = start_idx
    tour[0] = curr
    visited[curr] = True
    total_cost = 0.0
    
    for step in range(1, n_cities):
        best_v = -1
        min_d = np.inf
        
        for v in range(n_cities):
            if not visited[v]:
                d = calculate_distance_numba(coords[curr, 0], coords[curr, 1], 
                                            coords[v, 0], coords[v, 1])
                if d < min_d:
                    min_d = d
                    best_v = v
        
        curr = best_v
        tour[step] = curr
        visited[curr] = True
        total_cost += min_d
        
    total_cost += calculate_distance_numba(coords[curr, 0], coords[curr, 1], 
                                          coords[start_idx, 0], coords[start_idx, 1])
    
    return total_cost, tour

@njit
def run_single_greedy_numba(n_cities, coords):
    """Uruchamia algorytm zachłanny TYLKO dla pierwszego miasta (indeks 0)."""
    best_cost, best_tour = solve_greedy_from_start(0, n_cities, coords)
    return best_cost, best_tour


def load_data(filename):
    city_ids = []
    coords = []
    if not os.path.exists(filename):
        print(f"BŁĄD: Plik '{filename}' nie istnieje!")
        return None, None

    try:
        with open(filename, 'r') as f:
            for line in f:
                parts = line.strip().replace(',', ' ').split()
                if len(parts) >= 3:
                    city_ids.append(int(parts[0]))
                    coords.append([float(parts[1]), float(parts[2])])
        
        return np.array(city_ids), np.array(coords)
    except Exception as e:
        print(f"Błąd podczas wczytywania: {e}")
        return None, None

if __name__ == "__main__":
    PLIK = "sample900.txt" 
    
    ids, coords = load_data(PLIK)
    
    if ids is not None and len(ids) > 0:
        n = len(ids)
        print(f"Wczytano {n} miast. Obliczam trasę startując od pierwszego miasta...")
        
        start_time = time.perf_counter()
        
        best_cost, best_tour_indices = run_single_greedy_numba(n, coords)
        
        end_time = time.perf_counter()
        
        final_path_ids = [str(ids[idx]) for idx in best_tour_indices]
        
        print("\n--- WYNIK (SINGLE START GREEDY) ---")
        print(f"Najlepsza trasa: {' -> '.join(final_path_ids)} -> {final_path_ids[0]}")
        print(f"Całkowity koszt: {best_cost:.2f}")
        print(f"Czas wykonania: {end_time - start_time:.4f} sekundy")
    else:
        print("Brak danych do przetworzenia.")