import argparse
import numpy as np

def main():
    parser = argparse.ArgumentParser(description="Skrypt do przetwarzania pliku i liczby.")

    parser.add_argument("nazwa_pliku", help="Nazwa pliku do przetworzenia")
    parser.add_argument("liczba", type=int, help="Liczba powtórzeń (musi być liczbą całkowitą)")

    args = parser.parse_args()

    print(f"Przetwarzam plik: {args.nazwa_pliku}")
    print(f"Generuję punkty w liczbie: {args.liczba}")
    generate_points(args.nazwa_pliku, args.liczba)

def generate_points(filename, n):

    numrange = 5000
    total_possibilities = numrange**2

    rng = np.random.default_rng()
    indices = rng.choice(total_possibilities, size=n, replace=False)


    x = indices // numrange
    y = indices % numrange

    points = np.column_stack((x, y))
    with open(filename, 'w') as f:
        f.write(f"{n}\n")
        i = 1
        for point in points:
            f.write(f"{i} {point[0]} {point[1]}\n")
            i += 1


if __name__ == "__main__":
    main()