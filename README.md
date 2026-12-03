# Gaswell Analytics: Segmentación Inteligente de Pozos de Gas Natural

Proyecto Final del curso **Machine Learning (2026-2)** — **Universidad Peruana Cayetano Heredia (UPCH)**  
**Docente:** Dr. Yannick Patrick Carrasco Merma

---

## Enlaces del Proyecto
* **Aplicación Web Interactiva (Streamlit):** [Página: Gaswell Analytics](https://gaswellanalyticssegmentaciondepozosdegas-ndpoeghebwqcx8gubzmug.streamlit.app/)

* **Notebook de Análisis y Modelado (Kaggle):** [Gaswell Analytics - Segmentacion de Pozos de Gas Natural](https://www.kaggle.com/code/janderhuamanisalazar/gaswell-analytics-segmentacion-de-pozos-de-gas-n)
* **Dataset Original (Kaggle):** [Oil and Gas Annual Production: Beginning 2001](https://www.kaggle.com/datasets/aravindpcoder/oil-and-gas-annual-production-beginning-2001)

---

## 1. Dominio del Problema
La gestión operativa de miles de pozos productores de gas natural exige priorizar presupuestos de mantenimiento, inspecciones de campo y estrategias de recuperación. Evaluar cada pozo manualmente resulta ineficiente debido a la gran heterogeneidad en volúmenes producidos, carga de agua, años de vida útil y continuidad operativa.

* **Usuario final:** Ingenieros de producción, analistas de reservorios y jefes de operaciones.
* **Propuesta de valor:** Aplicar **Machine Learning no supervisado (Clustering)** sobre 17 años de historial productivo (2001–2017) para segmentar automáticamente **11,426 pozos productores de gas** en perfiles operativos accionables.

---

## 2. Preparación de Datos y Feature Engineering
A partir de 225,032 registros anuales originales, se construyó un pipeline reproducible:
1. **Filtrado y limpieza:** Selección de registros con `Gas Produced, Mcf > 0`, corrección de anomalías en meses activos (`clip` a máximo 12 meses/año) e imputación de valores faltantes.
2. **Agregación por pozo (`API Well Number`):** Consolidación en **11,426 pozos únicos**.
3. **Variables operativas (6 features):** `gas_total`, `gas_per_month`, `water_gas_ratio`, `oil_gas_ratio`, `years_active` y `months_mean`.
4. **Transformación y escalamiento:** Aplicación de `log1p` a las variables con alta asimetría seguida de `StandardScaler`.

---

## 3. Modelos Evaluados y Selección (K = 4)
Se evaluaron valores de $K \in [2, 8]$ mediante Método del Codo, *Silhouette Score* y *Davies-Bouldin Index*, comparando tres algoritmos de clustering:

| Modelo | Silhouette Score (↑) | Davies-Bouldin (↓) | Calinski-Harabasz (↑) |
| :--- | :---: | :---: | :---: |
| **K-Means (Modelo Ganador)** | **0.4976** | **0.9555** | **7,409.9** |
| Jerárquico (Ward) | 0.4421 | 1.1276 | 6,248.7 |
| Gaussian Mixture Model (GMM) | 0.2373 | 1.5417 | 4,184.6 |

---

## 4. Perfilamiento de Clusters e Impacto Estimado

| Segmento | Pozos | % Pozos | % Gas Total | Gas/Mes (Mediana) | Meses/Año (Mediana) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **C0: Productores Principales (Gas Seco)** | 7,698 | 67.37% | 98.85% | 104.58 Mcf | 11.59 |
| **C3: Intermitentes de Rendimiento Medio** | 1,221 | 10.69% | 1.04% | 34.11 Mcf | 7.12 |
| **C1: Marginales / Gas Asociado** | 1,810 | 15.84% | 0.11% | 0.73 Mcf | 12.00 |
| **C2: Petroleros / Alta Carga de Agua** | 697 | 6.10% | 0.00% | 0.09 Mcf | 11.50 |

### Impacto Operativo Proyectado
* **Optimización de inspecciones (~22% de esfuerzo liberado):** Los segmentos C1 y C2 agrupan 2,507 pozos (21.94% de la flota) pero aportan apenas el 0.11% del gas. Reasignar mantenimiento rutinario hacia el Cluster 0 protege el 98.85% de la producción.
* **Recuperación por continuidad (+41,648 Mcf/año):** Si se logra recuperar 1 mes adicional de operación al año en los 1,221 pozos intermitentes del Cluster 3 (mediana de 34.11 Mcf/mes), se estima una recuperación conservadora de **~41,648 Mcf adicionales por año**.

---

## 5. Arquitectura de la Solución

```text
[1. Capa de Datos]
    Registros anuales de producción (CSV / Base de Datos)
            │
            ▼
[2. Capa de ML / Procesamiento Batch]
    Pipeline Python (Pandas + Scikit-Learn: limpieza, log1p, StandardScaler, K-Means)
            │
            ▼
[3. Capa de Persistencia]
    Dataset segmentado (gaswell_clusters.csv) + Modelo serializado (.pkl)
            │
            ▼
[4. Capa de Aplicación (Usuario Final)]
    Dashboard Web en Streamlit (Filtros por segmento, KPIs, PCA y exportación CSV)
```

---

## 6. Estructura del Repositorio y Ejecución Local

```text
gaswell-analytics/
├── app.py                  # Aplicación web interactiva en Streamlit
├── gaswell_clusters.csv    # Dataset procesado y segmentado (generado en Kaggle)
├── requirements.txt        # Dependencias de Python
├── README.md               # Documentación técnica del proyecto
└── .gitignore              # Archivos excluidos del control de versiones
```

Para ejecutar la aplicación localmente:
```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 7. Integrantes
* Adim Orfel Gomez Rodriguez
* Diego Ccahuana Condori
* Jander Huamani Salazar
* Javier Crhistofherd Silva Salinas
* Raul Guevara Silva
