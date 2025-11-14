import numpy as np
from matplotlib.image import imread
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# 1
image_raw = imread(" architecture.jpg")
print("Original image shape:", image_raw.shape)
#2
image_sum = image_raw.sum(axis=2)
print("Black&White image size:", image_sum.shape)
image_bw = image_sum/image_sum.max()
print("Number of main color channels:", image_bw.max())
#3
pca = PCA()
pca.fit(image_bw)

explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance) * 100

components_95 = np.argmax(cumulative_variance >= 95) + 1
print("Number of components needed to cover 95% of the variance: ", components_95)

# graph of the corresponding process
plt.figure(figsize=(10, 6))
plt.plot(cumulative_variance, linewidth=2)
plt.axhline(y=95, color='r', linestyle='--', label='95% Variance')
plt.axvline(x=components_95, color='g', linestyle='--', label=f'{components_95} Components')
plt.xlabel('Principal Components')
plt.ylabel('Cumulative Explained Variance (%)')
plt.title('Cumulative Explained Variance by the components')
plt.legend()
plt.grid(True)
plt.show()

# reconstructing black&white image
pca_optimal = PCA(n_components = components_95)
compressed = pca_optimal.fit_transform(image_bw)
reconstructed = pca_optimal.inverse_transform(compressed)

# displaying the resulting image
fig, axes = plt.subplots(1, 2, figsize=(12, 6))
axes[0].imshow(image_bw, cmap='gray')
axes[0].set_title("Original Image")
axes[0].axis('off')

axes[1].imshow(reconstructed, cmap='gray')
axes[1].set_title(f"Reconstructed with {components_95} Components")
axes[1].axis('off')
plt.show()

# 4
component_counts = [5, 15, 25, 75, 100, 170]
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

for i, n_comp in enumerate(component_counts):
    row = i // 3
    col = i % 3

    pca_temp = PCA(n_components=n_comp)
    compressed_temp = pca_temp.fit_transform(image_bw)
    reconstructed_temp = pca_temp.inverse_transform(compressed_temp)

    axes[row, col].imshow(reconstructed_temp, cmap='gray')
    axes[row, col].set_title(f"Components: {n_comp}")
    axes[row, col].axis('off')

plt.tight_layout()
plt.show()

original_size = image_bw.size
compressed_size = n_comp * (1 + image_bw.shape[1])
compression_ratio = original_size / compressed_size

print(f"\nCompression Statistics:")
print(f"Original size: {original_size} pixels")
print(f"Compressed size (with {components_95} components): ~{compressed_size} parameters")
print(f"Compression ratio: ~{compression_ratio:.1f}:1")


