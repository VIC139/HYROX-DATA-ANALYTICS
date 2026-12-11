import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="HYROX DATA ANALYTICS",
    page_icon="🏃",
    layout="wide"
)

URL = "https://docs.google.com/spreadsheets/d/e/2PACX-1vQRF-yiOIXf73BJRGZvqZZMQa3pyxhnsffy0eIIslARVoqvHdfZTHFyhQVe2KusuQkTt0XUpxfx9D0e/pub?gid=270377221&single=true&output=csv"

@st.cache_data(ttl=60)
def cargar_datos():
    return pd.read_csv(URL)

st.title("🏃 HYROX DATA ANALYTICS")
st.subheader("Aplicación del Big Data para analizar patrones de rendimiento físico")

st.info("Proyecto académico demostrativo. Los datos son ficticios y el índice es una comparación estadística exploratoria, no una puntuación oficial de HYROX.")

try:
    df = cargar_datos()
    df.columns = df.columns.astype(str).str.strip().str.upper().str.replace(" ", "_")

    def encontrar(texto):
        coincidencias = [c for c in df.columns if texto in c]
        if not coincidencias:
            raise ValueError("No se encontró la columna: " + texto)
        return coincidencias[0]

    datos = pd.DataFrame()
    datos["ATLETA"] = df[encontrar("NUMERO_DE_ATLETA")].astype(str).str.strip()

    columnas = {
        "Tiempo total": encontrar("TIEMPO_TOTAL_DE_COMPETENCIA"),
        "Tiempo estaciones": encontrar("TIEMPO_TOTAL_DE_ESTACIONES"),
        "Tiempo carrera": encontrar("TIEMPO_TOTAL_DE_CARRERA"),
        "Tiempo transiciones": encontrar("TIEMPO_TOTAL_DE_TRANSICIONES"),
        "Frecuencia cardiaca": encontrar("RECUPERACION_DESPUES_DEL_ESFUERZO")
    }

    for nombre, columna in columnas.items():
        datos[nombre] = pd.to_numeric(df[columna], errors="coerce")

    datos = datos.dropna().copy()

    if len(datos) < 2:
        st.error("Se necesitan al menos dos atletas con datos completos.")
        st.stop()

    indicadores = list(columnas.keys())
    promedios = datos[indicadores].mean()
    desviaciones = datos[indicadores].std(ddof=0).replace(0, 1)

    # Índice exploratorio: los tiempos menores son favorables.
    # La frecuencia cardiaca se muestra como indicador descriptivo,
    # no como medida aislada de condición física.
    z = (promedios - datos[indicadores]) / desviaciones
    z["Frecuencia cardiaca"] = 0

    datos["INDICE HYROX"] = 100 + 10 * z.mean(axis=1)

    ranking = datos.sort_values(
        "INDICE HYROX", ascending=False
    ).reset_index(drop=True)

    ranking.insert(0, "POSICION", range(1, len(ranking) + 1))

    a, b, c = st.columns(3)
    a.metric("Atletas registrados", len(datos))
    b.metric("Indicadores analizados", 5)
    c.metric("Índice promedio", "100.00")

    st.divider()

    st.header("🏆 Ranking de rendimiento")
    st.table(ranking.round(2))

    st.header("📊 Comparación de atletas")
    grafica = ranking.set_index("ATLETA")[["INDICE HYROX"]]
    st.bar_chart(grafica)

    st.header("🔎 Análisis individual")
    atleta = st.selectbox("Selecciona un atleta", datos["ATLETA"].tolist())
    fila = datos[datos["ATLETA"] == atleta].iloc[0]

    st.write("Resultados del atleta:", atleta)
    st.table(fila[indicadores].to_frame("Resultado"))

    st.header("🕸️ Gráfica radar")
    z_individual = (promedios - fila[indicadores]) / desviaciones
    z_individual["Frecuencia cardiaca"] = 0
    valores = (50 + 10 * z_individual).tolist()

    angulos = np.linspace(0, 2*np.pi, len(indicadores), endpoint=False)
    valores += valores[:1]
    angulos = np.append(angulos, angulos[0])

    fig, ax = plt.subplots(figsize=(7, 6), subplot_kw={"polar": True})
    ax.plot(angulos, valores, marker="o", label=atleta)
    ax.fill(angulos, valores, alpha=0.2)
    ax.plot(angulos, [50]*len(angulos), "--", label="Promedio del grupo")
    ax.set_xticks(angulos[:-1])
    ax.set_xticklabels(indicadores)
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

    st.header("🧠 Interpretación automática")
    fortalezas = z_individual.sort_values(ascending=False)
    st.write("Indicadores relativamente favorables:", fortalezas.index[0], "y", fortalezas.index[1])
    st.write("Indicadores con oportunidad de mejora:", fortalezas.index[-1], "y", fortalezas.index[-2])
    st.caption("Interpretación basada en reglas estadísticas; no es un modelo de IA entrenado ni un diagnóstico deportivo. Los datos son ficticios.")

    if st.button("Actualizar datos"):
        st.cache_data.clear()
        st.rerun()

except Exception as error:
    st.error("No se pudieron procesar los datos.")
    st.exception(error)
