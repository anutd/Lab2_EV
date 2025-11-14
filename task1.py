import numpy as np


def computing_eigenvalues_eigenvectors(matrix):
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Input matrix must be square")

    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    eigenvalues = np.real(eigenvalues)
    eigenvectors = np.real(eigenvectors)

    print(f"Matrix:\n{matrix}\n")
    print(f"Eigenvalues: {eigenvalues}")
    print(f"Eigenvectors (columns):\n{eigenvectors}")

    print("\nVerification (A·v = λ·v):")
    for i in range(len(eigenvalues)):
        λ = eigenvalues[i]
        v = eigenvectors[:, i]

        Av = np.dot(matrix, v)
        λv = λ * v

        is_equal = np.allclose(Av, λv)
        print(f"λ{i + 1}: A·v ≈ λ·v? {is_equal}")

    return eigenvalues, eigenvectors


matrices = [
    np.array([[2, 1], [1, 2]]),
    np.array([[3, 1, 1], [1, 3, 1], [1, 1, 3]])
]

for i, matrix in enumerate(matrices, 1):
    print(f"Example {i}:")
    computing_eigenvalues_eigenvectors(matrix)