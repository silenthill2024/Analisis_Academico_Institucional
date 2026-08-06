import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

# ==========================
# Crear datos de ejemplo
# ==========================
X, y = make_blobs(
    n_samples=300,
    centers=4,
    cluster_std=1.0,
    random_state=42
)
# ==========================
# Probar diferentes valores de K
# ==========================
resultados = []
for k in range(2, 8):

    modelo = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )
    etiquetas = modelo.fit_predict(X)
    inercia = modelo.inertia_
    silhouette = silhouette_score(X, etiquetas)
    davies = davies_bouldin_score(X, etiquetas)
    resultados.append([
        k,  inercia,  silhouette,  davies
    ])
# ==========================
# Tabla de resultados
# ==========================
tabla = pd.DataFrame(
    resultados,
    columns=[
        "Clusters", "Inercia", "Silhouette", "Davies-Bouldin"
    ]
)
print("\n=== RESULTADOS ===")
print(tabla)
# ==========================
# Mejor configuración
# ==========================
mejor = tabla.loc[tabla["Silhouette"].idxmax()]
print("\nMejor número de clusters según Silhouette:")
print(mejor)
# ==========================
# Graficar el mejor modelo
# ==========================
k_mejor = int(mejor["Clusters"])
modelo = KMeans(
    n_clusters=k_mejor,
    random_state=42,
    n_init=10
)
etiquetas = modelo.fit_predict(X)
plt.figure(figsize=(7,6))
plt.scatter(
    X[:,0],
    X[:,1],
    c=etiquetas,
    cmap="viridis"
)
plt.scatter(
    modelo.cluster_centers_[:,0],
    modelo.cluster_centers_[:,1],
    color="red",
    marker="X",
    s=200,
    label="Centroides"
)
plt.title(f"Clusters (K={k_mejor})")
plt.xlabel("Variable 1")
plt.ylabel("Variable 2")
plt.legend()
plt.show()
# ==========================
# Gráfica Inercia
# ==========================
plt.figure(figsize=(6,4))
plt.plot(
    tabla["Clusters"],
    tabla["Inercia"],
    marker="o"
)
plt.title("Inercia vs Número de Clusters")
plt.xlabel("Número de Clusters")
plt.ylabel("Inercia")
plt.grid()
plt.show()
# ==========================
# Gráfica Silhouette
# ==========================
plt.figure(figsize=(6,4))
plt.plot(
    tabla["Clusters"],
    tabla["Silhouette"],
    marker="o"
)
plt.title("Silhouette Score")
plt.xlabel("Número de Clusters")
plt.ylabel("Silhouette")
plt.grid()
plt.show()
# ==========================
# Gráfica Davies-Bouldin
# ==========================
plt.figure(figsize=(6,4))
plt.plot(
    tabla["Clusters"],
    tabla["Davies-Bouldin"],
    marker="o"
)
plt.title("Davies-Bouldin Index")
plt.xlabel("Número de Clusters")
plt.ylabel("Índice")
plt.grid()
plt.show()