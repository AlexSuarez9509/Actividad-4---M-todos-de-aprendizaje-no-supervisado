"""Genera un dataset sintético de validaciones (entradas) por estación y hora en
TransMilenio, con la misma estructura de los datos abiertos de validaciones.
Semilla fija -> reproducible."""
import numpy as np, pandas as pd
rng = np.random.default_rng(7)
# Estaciones (incluye la ruta San Mateo -> Calle 100 de la Actividad 2)
EST = {
 "periferia": ["San Mateo","Terreros","León XIII","La Despensa","Bosa","Perdomo","Madelena",
               "Sevillana","Venecia","Kennedy","Biblioteca Tintal","Patio Bonito","Molinos",
               "Consuelo","Socorro","Bicentenario","Danubio","Suba-Transversal 91"],
 "portal":    ["Portal Sur","Portal Usme","Portal Américas","Portal Tunal","Portal 80",
               "Portal Norte","Portal Suba","Portal 20 de Julio","Portal Eldorado"],
 "empleo":    ["Calle 100","Calle 85","Virrey","Calle 72","Calle 76","Héroes","Calle 63",
               "Calle 57","Marly","Calle 45","Av. El Dorado","CAD","Salitre El Greco","Polo",
               "Escuela Militar","Pepe Sierra"],
 "centro":    ["Museo del Oro","Las Aguas","Universidades","Av. Jiménez","Calle 19","Calle 22",
               "Tercer Milenio","San Victorino","Ricaurte","Paloquemao","Comuneros","Calle 26"]}
TRONCAL = {"periferia":"Sur/Américas","portal":"Portal","empleo":"Caracas/Autonorte/Calle 26","centro":"Centro"}
def perfil(tipo, h):
    g = lambda m, s: np.exp(-((h-m)**2)/(2*s**2))
    if tipo == "periferia": return 0.15 + 1.0*g(6,1.2) + 0.25*g(18,2)
    if tipo == "portal":    return 0.20 + 1.0*g(5.5,1.0) + 0.35*g(17,2.5)
    if tipo == "empleo":    return 0.10 + 0.25*g(7,1.5) + 1.0*g(17.5,1.2)
    return 0.35 + 0.55*g(12.5,3) + 0.45*g(17,1.5)          # centro / mixta
ESCALA = {"periferia":1800, "portal":5500, "empleo":2200, "centro":2000}
filas = []
fechas = pd.date_range("2026-11-02", "2026-11-29", freq="D")   # 4 semanas
for tipo, lista in EST.items():
    for est in lista:
        tam = ESCALA[tipo] * rng.uniform(0.6, 1.4)
        for f in fechas:
            factor_dia = 0.45 if f.dayofweek >= 5 else 1.0
            for h in range(4, 24):
                val = tam*perfil(tipo, h)*factor_dia*rng.normal(1, 0.10)
                filas.append({"fecha": f.date(), "dia_semana": f.dayofweek,
                              "estacion": est, "hora": h,
                              "validaciones": int(max(val, 0))})
pd.DataFrame(filas).to_csv("C:/Users/38512120/Downloads/Actividad 4 - Métodos de aprendizaje no supervisado/datos/validaciones_transmilenio.csv", index=False, encoding="utf-8")
print("Registros generados:", len(filas), "| Estaciones:", sum(map(len, EST.values())))
