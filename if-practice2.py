### Generacion de Datos ###
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt

# Semilla para reproducibilidad
rng = np.random.RandomState(42)

# Datos normales (agrupados)
X_normal = 0.3 * rng.randn(100, 2)
X_train = np.r_[X_normal + 2, X_normal - 2] # Crea dos clusters

# Anomalías (dispersos)
X_outliers = rng.uniform(low=-4, high=4, size=(20, 2))

# Combinar todos los datos para el entrenamiento/prueba
X = np.r_[X_train, X_outliers]


###Cargar y Preparar Datos ###
# Simulación de datos (en la práctica, usarías un CSV real)
# Creamos un DataFrame para simular el ejemplo

n_normal = 1000  # 1000 transacciones normales
n_fraude = 10    # 10 transacciones fraudulentas

# Datos normales (Monto ~ N(50, 20), Frecuencia ~ N(5, 2))
data_normal = {
    'Monto': np.clip(rng.normal(50, 20, n_normal), 1, 200),
    'Frecuencia': np.clip(rng.normal(5, 2, n_normal), 1, 15),
    'Clase': 0 # 0 para normal
}
df_normal = pd.DataFrame(data_normal)

# Datos de fraude (Monto ~ N(500, 100), Frecuencia ~ N(20, 5) - Outliers)
data_fraude = {
    'Monto': np.clip(rng.normal(500, 100, n_fraude), 100, 1000),
    'Frecuencia': np.clip(rng.normal(20, 5, n_fraude), 15, 30),
    'Clase': 1 # 1 para fraude
}
df_fraude = pd.DataFrame(data_fraude)

df = pd.concat([df_normal, df_fraude], ignore_index=True)
X_fraude = df[['Monto', 'Frecuencia']]

###Entrenar y Predecir ###
# Calcular la proporción esperada de anomalías (contaminación)
contamination_rate = len(df_fraude) / len(df) # En este caso: 10 / 1010 ≈ 0.0099

# Inicializar y entrenar el modelo
model_fraude = IsolationForest(
    n_estimators=100,
    contamination=contamination_rate,
    random_state=42,
    # El tamaño máximo de muestra es opcional, pero 256 es el default eficiente
    max_samples=256
)

model_fraude.fit(X_fraude)

# Predicción
df['Anomalia_Predicha'] = model_fraude.predict(X_fraude)

# Mapear -1 (anomalía/fraude) a 1 y 1 (normal) a 0 para comparar
df['Anomalia_Predicha'] = df['Anomalia_Predicha'].apply(lambda x: 1 if x == -1 else 0)

# Comparar predicciones con las etiquetas reales (solo si tuvieras etiquetas reales)
fraude_real = df[df['Clase'] == 1]
fraude_detectado = df[df['Anomalia_Predicha'] == 1]

print("\n### Resultados de Detección ###")
print(f"Transacciones fraudulentas reales: {len(fraude_real)}")
print(f"Transacciones predichas como anómalas: {len(fraude_detectado)}")
print("\nCasos predichos como anómalos (primeras 5 filas):\n", fraude_detectado.head())