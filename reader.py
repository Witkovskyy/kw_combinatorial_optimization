import numpy as np
from pathlib import Path

def ReadFile(path_to_file):

    path = Path(path_to_file)
    if not path.is_file():
        raise FileNotFoundError(f"Nie znaleziono pliku: {path}")
    
    with path.open("r") as f:
        n = int(f.readline().strip())
        points = np.zeros((n, 3), dtype=int)
        for i in range(0, n):
            line = f.readline().strip()
            if not line: break
            points[i] = np.fromstring(line, sep=' ')
    return(points)

            


print(ReadFile("sample1.txt"))
