import math
import os

def calculate_distance(c1, c2):
    dx = c1[1] - c2[1]
    dy = c1[2] - c2[2]
    return math.sqrt(dx**2 + dy**2)

def greedy_tsp(cities):
    n = len(cities)
    if n == 0: return None
    
    start_node = cities[0]
    
    u = start_node
    partial_path = [u]
    total_cost = 0.0
    
    while True:
        connected_cities = [v for v in cities if v not in partial_path]
        
        if not connected_cities:
            if len(partial_path) == n:
                return_cost = calculate_distance(u, start_node)
                return partial_path, total_cost + return_cost
            break
        else:
            v = min(connected_cities, key=lambda city: calculate_distance(u, city))
            total_cost += calculate_distance(u, v)
            partial_path.append(v)
            u = v

    return None

def load_data(filename):
    cities = []
    if not os.path.exists(filename):
        print(f"--- BŁĄD: Plik '{filename}' nie istnieje! ---")
        return []

    try:
        with open(filename, 'r') as f:
            lines = f.readlines()
            for i, line in enumerate(lines):
                line = line.strip()
                if not line: continue
                
                parts = line.replace(',', ' ').split()
                
                if len(parts) >= 3:
                    try:
                        city_id = int(parts[0])
                        x = float(parts[1])
                        y = float(parts[2])
                        cities.append((city_id, x, y))
                    except ValueError:
                        continue
        
        print(f"Pomyślnie wczytano {len(cities)} miast.")
        return cities
    except Exception as e:
        print(f"Błąd: {e}")
        return []

if __name__ == "__main__":
    PLIK = "berlin51.txt" 
    
    lista_miast = load_data(PLIK)
    
    if lista_miast:
        print(f"Obliczam trasę zachłanną startując od miasta ID: {lista_miast[0][0]}...")
        wynik = greedy_tsp(lista_miast)
        
        if wynik:
            trasa, koszt = wynik
            ids = [str(c[0]) for c in trasa]
            print("\n--- WYNIK ---")
            print(f"Trasa: {' -> '.join(ids)} -> {ids[0]}")
            print(f"Całkowity koszt: {koszt:.2f}")
    else:
        print("Brak danych.")