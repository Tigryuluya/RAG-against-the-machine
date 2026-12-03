def constellation_mapper(stars: list[tuple[int, int]], dim: int) -> list[str]:
    grid = [["." for _ in range(dim)] for _ in range(dim)]

    for row, col in stars:
        if 0 <= row < dim and 0 <= col < dim:
            grid[row][col] = "*"

            print(row, col)

    return [''.join(row) for row in grid ]

if __name__ == "__main__":
    print(constellation_mapper([(0, 0), (1, 1), (2, 2)], 3))  # Expected: ['*..', '.*.', '..*']
    # print(constellation_mapper([(1, 1), (0, 1), (2, 1), (1, 0), (1, 2)], 3))  # Expected: ['.*.', '***', '.*.']
    # print(constellation_mapper([], 2))  # Expected: ['..', '..']
    # print(constellation_mapper([(0, 0), (0, 0), (1, 1)], 2))  # Expected: ['*.', '.*']
    # print(constellation_mapper([(0, 0), (5, 5)], 3))  # Expected: ['*..', '...', '...']
    # print(constellation_mapper([(1, 0), (1, 1), (1, 2)], 3))  # Expected: ['...', '***', '...']