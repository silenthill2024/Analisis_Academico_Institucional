import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Datos: [Horas de estudio, Calificación]
datos = np.array([
    [2, 55],
    [3, 58],
    [2.5, 60],
    [4, 65],
    [5, 70],
    [5.5, 72],
    [6, 75],
    [7, 80],
    [8, 85],
    [8.5, 88],
    [9, 92],
    [10, 95]
])

# Crear modelo K-Means
kmeans = KMeans(n_clusters=3, random_state=42)

# Entrenar modelo
kmeans.fit(datos)

# Obtener grupos
grupos = kmeans.labels_

# Obtener centroides
centroides = kmeans.cluster_centers_

print("Grupo asignado a cada estudiante:")
print(grupos)

print("\nCentroides:")
print(centroides)

# Graficar
plt.figure(figsize=(8,6))

plt.scatter(
    datos[:,0],
    datos[:,1],
    c=grupos,
    cmap='rainbow',
    s=100
)

plt.scatter(
    centroides[:,0],
    centroides[:,1],
    marker='X',
    s=300,
    color='black',
    label='Centroides'
)

plt.title("Agrupación de Estudiantes con K-Means")
plt.xlabel("Horas de estudio por semana")
plt.ylabel("Calificación")
plt.legend()
plt.grid(True)

plt.show()