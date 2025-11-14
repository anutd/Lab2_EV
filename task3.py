import numpy as np


def encrypt_message(message, key_matrix):
    message_vector = np.array([ord(char) for char in message])
    eigenvalues, eigenvectors = np.linalg.eig(key_matrix)
    diagonalized_key_matrix = np.dot(np.dot(eigenvectors, np.diag(eigenvalues)), np.linalg.inv(eigenvectors))
    encrypted_vector = np.dot(diagonalized_key_matrix, message_vector)
    return encrypted_vector


def decrypt_message(encrypted_vector, key_matrix):
    eigenvalues, eigenvectors = np.linalg.eig(key_matrix)
    diagonalized_key_matrix = np.dot(np.dot(eigenvectors, np.diag(eigenvalues)), np.linalg.inv(eigenvectors))
    message_vector = np.dot(np.linalg.inv(diagonalized_key_matrix), encrypted_vector)

    message = ""
    for char in np.real(np.around(message_vector)).astype(np.int64):
        message += chr(char)
    return message


print(f"Write a message: ")
message = input().strip()
print(f"Original message length: {len(message)}")

key_matrix = np.random.randint(0, 256, (len(message), len(message)))
print(f"\nRandomly Generated Key Matrix ({key_matrix.shape}):")
print(key_matrix)

encrypted_vector = encrypt_message(message, key_matrix)
decrypted = decrypt_message(encrypted_vector, key_matrix)

print(f"\nOriginal message: '{message}'")
print(f"Encrypted vector: {encrypted_vector}")
print(f"Decrypted message: '{decrypted}'")
print(f"Success: {message == decrypted}")


