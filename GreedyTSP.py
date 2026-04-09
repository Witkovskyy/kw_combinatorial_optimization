import math
import os

def calculate_distance(c1, c2):
    dx = c1[1] - c2[1]
    dy = c1[2] - c2[2]
    return math.sqrt(dx**2 + dy**2)

def greedy_tsp(cities):
    n = len(cities)
    if n == 0: return None
    
    found_tours = []
    for start_node in cities:
        u = start_node
        partial_path = [u]
        total_cost = 0.0
        
        while True:
            connected_cities = [v for v in cities if v not in partial_path]
            if not connected_cities:
                if len(partial_path) == n:
                    return_cost = calculate_distance(u, start_node)
                    found_tours.append((partial_path, total_cost + return_cost))
                break
            else:
                v = min(connected_cities, key=lambda city: calculate_distance(u, city))
                total_cost += calculate_distance(u, v)
                partial_path.append(v)
                u = v

    if found_tours:
        return min(found_tours, key=lambda x: x[1])
    return None

def load_data(filename):
    cities = []
    if not os.path.exists(filename):
        print(f"--- BŁĄD: Plik '{filename}' nie istnieje w tym folderze! ---")
        return []

    print(f"--- Próba otwarcia pliku: {filename} ---")
    try:
        with open(filename, 'r') as f:
            lines = f.readlines()
            print(f"Znaleziono {len(lines)} linii w pliku.")
            
            for i, line in enumerate(lines):
                line = line.strip()
                if not line: continue
                
                # Próba rozdzielenia danych (obsługa przecinka, tabulatora i spacji)
                if ',' in line:
                    parts = line.split(',')
                else:
                    parts = line.split() # Dzieli po dowolnym białym znaku (spacje/taby)
                
                if len(parts) >= 3:
                    try:
                        city_id = int(parts[0])
                        x = int(parts[1])
                        y = int(parts[2])
                        cities.append((city_id, x, y))
                    except ValueError:
                        print(f"Linia {i+1}: Błąd formatu (nie są to liczby całkowite): {line}")
        
        print(f"Pomyślnie wczytano {len(cities)} miast.")
        return cities
    except Exception as e:
        print(f"Wystąpił nieoczekiwany błąd: {e}")
        return []

if __name__ == "__main__":
    # Upewnij się, że ta nazwa jest identyczna z nazwą Twojego pliku!
    PLIK = "instancja.txt" 
    
    lista_miast = load_data(PLIK)
    
    if lista_miast:
        print("Obliczam trasę... (może to chwilę potrwać dla dużej liczby miast)")
        wynik = greedy_tsp(lista_miast)
        
        if wynik:
            trasa, koszt = wynik
            ids = [str(c[0]) for c in trasa]
            print("\n--- WYNIK ---")
            print(f"Najlepsza trasa: {' -> '.join(ids)} -> {ids[0]}")
            print(f"Całkowity koszt: {koszt:.2f}")
        else:
            print("NIL")
    else:
        print("Program zakończony: brak danych do przetworzenia.")