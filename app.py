import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="Gaswell Analytics",
    page_icon="🔥",
    layout="wide"
)

@st.cache_data
def load_data():
    return pd.read_csv("gaswell_clusters.csv")

try:
    df = load_data()
except FileNotFoundError:
    st.error("No se encontró el archivo 'gaswell_clusters.csv'. Asegúrate de subirlo a la raíz del repositorio.")
    st.stop()

st.title("Gaswell Analytics: Segmentación Inteligente de Pozos de Gas Natural")
st.markdown(
    "Plataforma interactiva de apoyo a la toma de decisiones operativas basada en "
    "**Machine Learning No Supervisado (K-Means, K=4)** sobre 11,426 pozos productores (2001–2017)."
)

# --- Barra lateral de filtros ---
st.sidebar.header("Filtros Operativos")

segmentos_disponibles = sorted(df["segmento"].dropna().unique())
segmentos = st.sidebar.multiselect(
    "Seleccionar Segmento(s):",
    options=segmentos_disponibles,
    default=segmentos_disponibles
)

condados_disponibles = sorted(df["county"].dropna().unique())
condados = st.sidebar.multiselect(
    "Filtrar por Condado (opcional):",
    options=condados_disponibles,
    default=[]
)

formaciones_disponibles = sorted(df["formation"].dropna().unique())
formaciones = st.sidebar.multiselect(
    "Filtrar por Formación Geológica (opcional):",
    options=formaciones_disponibles,
    default=[]
)

df_filt = df[df["segmento"].isin(segmentos)].copy()
if condados:
    df_filt = df_filt[df_filt["county"].isin(condados)]
if formaciones:
    df_filt = df_filt[df_filt["formation"].isin(formaciones)]

if df_filt.empty:
    st.warning("No hay pozos que coincidan con los filtros seleccionados.")
    st.stop()

# --- KPIs principales ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Pozos Seleccionados", f"{len(df_filt):,}")
col2.metric("Gas Acumulado (MMcf)", f"{df_filt['gas_total'].sum() / 1e6:,.2f}")
col3.metric("Productividad Mediana (Mcf/mes)", f"{df_filt['gas_per_month'].median():,.2f}")
col4.metric("Meses Activos/Año (Mediana)", f"{df_filt['months_mean'].median():.2f}")

st.divider()

# --- Visualizaciones interactivas ---
c1, c2 = st.columns(2)

with c1:
    st.subheader("Proyección de Clusters (PCA 2D)")
    fig_pca = px.scatter(
        df_filt,
        x="PCA1",
        y="PCA2",
        color="segmento",
        hover_data=["API Well Number", "county", "formation", "gas_total", "gas_per_month", "months_mean"],
        opacity=0.65,
        labels={"PCA1": "Componente Principal 1", "PCA2": "Componente Principal 2", "segmento": "Segmento"}
    )
    fig_pca.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.35, xanchor="center", x=0.5))
    st.plotly_chart(fig_pca, use_container_width=True)

with c2:
    st.subheader("Distribución de Gas Acumulado por Segmento")
    resumen = df_filt.groupby("segmento", as_index=False).agg(
        gas_total=("gas_total", "sum"),
        pozos=("API Well Number", "count")
    ).sort_values("gas_total", ascending=True)
    fig_bar = px.bar(
        resumen,
        x="gas_total",
        y="segmento",
        orientation="h",
        color="segmento",
        hover_data=["pozos"],
        labels={"gas_total": "Gas Total Acumulado (Mcf)", "segmento": ""}
    )
    fig_bar.update_layout(showlegend=False)
    st.plotly_chart(fig_bar, use_container_width=True)

st.divider()

# --- Resumen ejecutivo y explorador ---
st.subheader("Explorador de Pozos Priorizados (Top 100 por Producción)")
cols_show = [
    "API Well Number", "segmento", "county", "formation",
    "gas_total", "gas_per_month", "water_gas_ratio",
    "oil_gas_ratio", "years_active", "months_mean"
]
df_tabla = df_filt[cols_show].sort_values("gas_total", ascending=False)
st.dataframe(df_tabla.head(100), use_container_width=True)

csv_export = df_tabla.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Descargar lista filtrada (CSV)",
    data=csv_export,
    file_name="pozos_filtrados_gaswell.csv",
    mime="text/csv"
)
