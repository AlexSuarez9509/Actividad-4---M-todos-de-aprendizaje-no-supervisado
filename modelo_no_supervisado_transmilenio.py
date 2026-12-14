"""
Actividad 4 - Métodos no supervisados (Técnicas de agrupamiento)
Proyecto: Sistema inteligente de transporte masivo - TransMilenio
Autor: Henry Alexander Urazan Suarez

Objetivo: agrupar las estaciones según su patrón de demanda por hora
(sin etiquetas) para identificar tipos de estación y apoyar decisiones de
frecuencia de buses. Modelos: K-Means y Agrupamiento jerárquico.
"""
import pandas as pd, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, dendrogram

# 1. CARGA DE DATOS ------------------------------------------------------------
df = pd.read_csv("C:/Users/38512120/Downloads/Actividad 4 - Métodos de aprendizaje no supervisado/datos/validaciones_transmilenio.csv")
print("Registros:", df.shape[0], "| Estaciones:", df["estacion"].nunique())
print(df.head(), "\n")
print("Valores nulos:\n", df.isnull().sum(), "\n")

# 2. CONSTRUCCIÓN DE VARIABLES POR ESTACIÓN -----------------------------------
habil = df[df["dia_semana"] < 5]
# Perfil horario: promedio de validaciones por hora en días hábiles
perfil = habil.pivot_table(index="estacion", columns="hora",
                           values="validaciones", aggfunc="mean")
# Variables resumen
def franja(h0, h1):
    return perfil.loc[:, h0:h1].sum(axis=1)
total = perfil.sum(axis=1)
X = pd.DataFrame({
    "demanda_diaria": total,
    "pct_pico_am": franja(5, 8) / total * 100,      # 5-8 a.m.
    "pct_valle": franja(10, 15) / total * 100,      # 10 a.m.-3 p.m.
    "pct_pico_pm": franja(16, 19) / total * 100,    # 4-7 p.m.
    "hora_max": perfil.idxmax(axis=1),
})
print("=== VARIABLES POR ESTACIÓN ===\n", X.round(1).head(10), "\n")

# 3. ESTANDARIZACIÓN -----------------------------------------------------------
X_esc = StandardScaler().fit_transform(X)

# 4. SELECCIÓN DE K: MÉTODO DEL CODO Y SILUETA --------------------------------
inercias, siluetas = [], []
rango = range(2, 9)
for k in rango:
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_esc)
    inercias.append(km.inertia_)
    siluetas.append(silhouette_score(X_esc, km.labels_))
    print(f"k={k}  inercia={km.inertia_:.1f}  silueta={siluetas[-1]:.3f}")
k_opt = list(rango)[int(np.argmax(siluetas))]
print("\nK seleccionado por mayor silueta:", k_opt, "\n")

# 5. MODELO 1: K-MEANS ---------------------------------------------------------
kmeans = KMeans(n_clusters=k_opt, n_init=10, random_state=42).fit(X_esc)
X["cluster"] = kmeans.labels_

resumen = X.groupby("cluster").mean().round(1)
resumen["n_estaciones"] = X["cluster"].value_counts().sort_index()
print("=== PERFIL PROMEDIO DE CADA GRUPO ===\n", resumen, "\n")

# Interpretación automática de cada grupo
def nombrar(r):
    if r["demanda_diaria"] == resumen["demanda_diaria"].max():
        return "Portal / alta demanda"
    if r["pct_valle"] == resumen["pct_valle"].max():
        return "Centro / uso mixto todo el día"
    if r["pct_pico_am"] > r["pct_pico_pm"] + 10:
        return "Residencial / origen (sale gente en la mañana)"
    if r["pct_pico_pm"] > r["pct_pico_am"] + 10:
        return "Empleo / destino (sale gente en la tarde)"
    return "Centro / uso mixto todo el día"
nombres = {c: nombrar(r) for c, r in resumen.iterrows()}
X["tipo_estacion"] = X["cluster"].map(nombres)
for c in sorted(nombres):
    print(f"Grupo {c} - {nombres[c]}:")
    print("   ", ", ".join(X[X.cluster == c].index), "\n")

# 6. MODELO 2: AGRUPAMIENTO JERÁRQUICO (Ward) ----------------------------------
jer = AgglomerativeClustering(n_clusters=k_opt, linkage="ward").fit(X_esc)
print("Silueta K-Means:", round(silhouette_score(X_esc, kmeans.labels_), 3))
print("Silueta Jerárquico:", round(silhouette_score(X_esc, jer.labels_), 3))
print("Coincidencia K-Means vs Jerárquico (ARI):",
      round(adjusted_rand_score(kmeans.labels_, jer.labels_), 3), "\n")

# 7. APLICACIÓN AL PROYECTO: RUTA SAN MATEO -> CALLE 100 -----------------------
for e in ["San Mateo", "Portal Sur", "Calle 100"]:
    print(f"{e}: {X.loc[e, 'tipo_estacion']}")
print("\nSugerencia: reforzar buses hacia el norte en la mañana desde las "
      "estaciones residenciales y portales, y hacia el sur en la tarde desde "
      "las estaciones de empleo.\n")

# Asignar una estación nueva a un grupo
nueva = pd.DataFrame([[13000, 45, 18, 15, 6]], columns=X.columns[:5])
esc = StandardScaler().fit(X.iloc[:, :5])
grupo = kmeans.predict(esc.transform(nueva))[0]
print("Estación nueva (pico 6 a.m.) asignada a:", nombres[grupo])

X.to_csv("resultados_clusters.csv", encoding="utf-8")

# 8. GRÁFICOS ------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(list(rango), inercias, "o-"); ax[0].set_title("Método del codo")
ax[0].set_xlabel("k"); ax[0].set_ylabel("Inercia")
ax[1].plot(list(rango), siluetas, "o-", color="green"); ax[1].set_title("Coeficiente de silueta")
ax[1].set_xlabel("k")
plt.savefig("codo_silueta.png", dpi=120, bbox_inches="tight")

pca = PCA(n_components=2).fit_transform(X_esc)
plt.figure(figsize=(9, 6))
for c in sorted(nombres):
    m = X["cluster"].values == c
    plt.scatter(pca[m, 0], pca[m, 1], s=60, label=nombres[c])
for i, e in enumerate(X.index):
    if e in ("San Mateo", "Calle 100", "Portal Sur", "Museo del Oro"):
        plt.annotate(e, pca[i], fontsize=9, weight="bold")
plt.legend(fontsize=8); plt.title("Grupos de estaciones (K-Means, vista PCA)")
plt.savefig("clusters_pca.png", dpi=120, bbox_inches="tight")

plt.figure(figsize=(10, 5))
for c in sorted(nombres):
    perfil.loc[X[X.cluster == c].index].mean().plot(label=nombres[c])
plt.legend(fontsize=8); plt.xlabel("Hora"); plt.ylabel("Validaciones promedio")
plt.title("Perfil horario promedio por grupo")
plt.savefig("perfiles_horarios.png", dpi=120, bbox_inches="tight")

plt.figure(figsize=(14, 5))
dendrogram(linkage(X_esc, "ward"), labels=X.index.tolist(), leaf_rotation=90, leaf_font_size=7)
plt.title("Dendrograma - Agrupamiento jerárquico (Ward)")
plt.savefig("dendrograma.png", dpi=120, bbox_inches="tight")
print("\nGráficos guardados: codo_silueta.png, clusters_pca.png, perfiles_horarios.png, dendrograma.png")
