import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Datos de clientes
clientes = {
    "Edad": [22, 25, 30, 35, 40, 45, 50, 55, 60, 65],
    "Ingresos": [15000, 18000, 25000, 32000, 40000, 50000, 60000, 70000, 85000, 95000],
    "Compras_Mensuales": [8, 7, 6, 5, 5, 4, 3, 3, 2, 1],
    "Gasto_Promedio": [200, 250, 350, 500, 700, 900, 1200, 1500, 1800, 2200]
}

# Crear DataFrame
df = pd.DataFrame(clientes)

# Normalizar los datos
scaler = StandardScaler()
datos_normalizados = scaler.fit_transform(df)

# Aplicar PCA
pca = PCA(n_components=2)
datos_pca = pca.fit_transform(datos_normalizados)

# Crear DataFrame con los resultados
resultado = pd.DataFrame(
    datos_pca,
    columns=["Componente Principal 1", "Componente Principal 2"]
)

# Graficar
plt.figure(figsize=(8, 6))
plt.scatter(
    resultado["Componente Principal 1"],
    resultado["Componente Principal 2"]
)

plt.xlabel("Componente Principal 1")
plt.ylabel("Componente Principal 2")
plt.title("Reducción de Dimensionalidad con PCA")
plt.grid(True)
plt.show()