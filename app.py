# ============================================================
# CHURNPREDICT AI
# SISTEMA INTELIGENTE DE PREDICCION DE ABANDONO DE CLIENTES
#
# Actividad 2 - Aplicacion interactiva en Streamlit
# Modelos: Regresion Logistica, Random Forest y MLP
# ============================================================


# ============================================================
# 1. IMPORTACION DE LIBRERIAS
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path


# ============================================================
# 2. CONFIGURACION GENERAL
# ============================================================

st.set_page_config(
    page_title="ChurnPredict AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 3. ESTILOS VISUALES
# ============================================================

st.markdown(
    """
    <style>

    /* Tipografia general */

    html, body, [class*="css"] {
        font-family: 'Segoe UI', Arial, sans-serif;
    }

    /* Contenedor principal */

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }

    /* Encabezado principal */

    .hero {
        background: linear-gradient(
            120deg,
            #0B2545,
            #134B8A,
            #1976D2
        );

        padding: 35px;
        border-radius: 16px;
        color: white;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        font-size: 2.5rem;
        font-weight: 750;
        margin-bottom: 10px;
    }

    .hero p {
        color: #E3F2FD;
        font-size: 1.05rem;
    }

    /* Tarjetas informativas */

    .info-card {
        background: #F1F6FD;
        border: 1px solid #D5E4F4;
        border-left: 5px solid #1976D2;
        padding: 20px;
        border-radius: 12px;
        margin-bottom: 15px;
        color: #17365D;
    }

    .info-card h3 {
        color: #133E70;
        margin-bottom: 8px;
    }

    .info-card p {
        color: #314B6A;
        margin-bottom: 0;
    }

    /* Tarjetas de resultados */

    .resultado-alto {
        background: #FDECEC;
        border: 1px solid #F4B8B8;
        border-left: 6px solid #D32F2F;
        border-radius: 12px;
        padding: 22px;
        color: #8B1A1A;
        margin-top: 15px;
    }

    .resultado-bajo {
        background: #E8F5E9;
        border: 1px solid #B7DFC0;
        border-left: 6px solid #2E7D32;
        border-radius: 12px;
        padding: 22px;
        color: #185C2A;
        margin-top: 15px;
    }

    .resultado-alto h3,
    .resultado-bajo h3 {
        color: inherit;
        margin-bottom: 8px;
    }

    /* Etiquetas */

    .etiqueta {
        color: #1976D2;
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 1.2px;
        text-transform: uppercase;
    }

    /* Separadores */

    hr {
        border-color: #DEE7F2;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 4. RUTAS DE ARCHIVOS
# ============================================================

RUTA_BASE = Path(__file__).resolve().parent

RUTA_MODELOS = RUTA_BASE / "modelos"


ARCHIVOS_MODELOS = {

    "Random Forest":
        "modelo_random_forest.pkl",

    "Regresión Logística":
        "modelo_logistico.pkl",

    "Red Neuronal MLP":
        "modelo_red_neuronal.pkl"

}


# ============================================================
# 5. FUNCION PARA CARGAR MODELOS
# ============================================================

@st.cache_resource
def cargar_modelo(nombre_archivo):

    ruta = RUTA_MODELOS / nombre_archivo

    if not ruta.exists():

        raise FileNotFoundError(
            f"No se encontró el archivo: {ruta}"
        )

    # Cargar exclusivamente archivos propios y confiables
    modelo = joblib.load(ruta)

    return modelo


# ============================================================
# 6. FUNCION PARA CARGAR RESULTADOS
# ============================================================

@st.cache_data
def cargar_comparacion():

    ruta = RUTA_MODELOS / "comparacion_modelos.csv"

    if ruta.exists():

        return pd.read_csv(ruta)

    return None


# ============================================================
# 7. ENCABEZADO PRINCIPAL
# ============================================================

st.markdown(
    """
    <div class="hero">
        <p class="etiqueta" style="color:#BFDFFF;">
            MACHINE LEARNING · ANALÍTICA PREDICTIVA
        </p>
        <h1>📊 ChurnPredict AI</h1>
        <p style="font-size:20px;font-weight:600;color:#FFFFFF;">
            Sistema Inteligente de Predicción de Abandono de Clientes
        </p>
        <p style="font-size:15px;color:#E3F2FD;">
            Plataforma de aprendizaje automático que permite
            identificar clientes con riesgo de cancelar sus servicios,
            mediante modelos predictivos entrenados en Google Colab.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# ============================================================
# 8. TARJETAS DE INDICADORES
# ============================================================

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        label="Clientes analizados",
        value="7.043"
    )

with col2:

    st.metric(
        label="Modelos entrenados",
        value="3"
    )

with col3:

    st.metric(
        label="Variables predictivas",
        value="19"
    )

with col4:

    st.metric(
        label="Mejor F1-Score",
        value="0.627"
    )


st.caption(
    "Indicadores históricos del entrenamiento "
    "realizado en Google Colab."
)

st.divider()


# ============================================================
# 9. MENU LATERAL
# ============================================================

st.sidebar.title("📊 ChurnPredict AI")

st.sidebar.markdown(
    "Sistema de análisis predictivo"
)

st.sidebar.divider()

pagina = st.sidebar.radio(

    "Navegación",

    [
        "🔍 Predicción de clientes",
        "📈 Comparación de modelos",
        "ℹ️ Acerca del proyecto"
    ]

)

st.sidebar.divider()

st.sidebar.info(
    "Proyecto académico de aprendizaje automático. "
    "Modelos entrenados previamente en Google Colab."
)


# ============================================================
# 10. PAGINA DE PREDICCION
# ============================================================

if pagina == "🔍 Predicción de clientes":

    st.header("🔍 Predicción de abandono")

    st.write(
        "Ingrese las características del cliente "
        "y seleccione el modelo que desea utilizar."
    )

    # --------------------------------------------------------
    # SELECCION DEL MODELO
    # --------------------------------------------------------

    st.subheader("1. Configuración del modelo")

    modelo_seleccionado = st.selectbox(

        "Seleccione el algoritmo predictivo",

        list(ARCHIVOS_MODELOS.keys())

    )

    st.info(
        f"Modelo seleccionado: {modelo_seleccionado}"
    )

    st.divider()

    # --------------------------------------------------------
    # VARIABLES DEMOGRAFICAS
    # --------------------------------------------------------

    st.subheader("2. Características del cliente")

    st.markdown(
        """
        <div class="info-card">
            <h3>👤 Información demográfica</h3>
            <p>
                Características generales del cliente
                y de su grupo familiar.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    col_a, col_b = st.columns(2)

    with col_a:

        gender = st.selectbox(
            "Género",
            ["Female", "Male"]
        )

        SeniorCitizen = st.selectbox(
            "¿Es adulto mayor?",
            [0, 1],
            format_func=lambda x:
                "Sí" if x == 1 else "No"
        )

    with col_b:

        Partner = st.selectbox(
            "¿Tiene pareja?",
            ["Yes", "No"]
        )

        Dependents = st.selectbox(
            "¿Tiene dependientes?",
            ["No", "Yes"]
        )

    tenure = st.slider(
        "Antigüedad del cliente (meses)",
        min_value=0,
        max_value=72,
        value=12
    )

    st.divider()

    # --------------------------------------------------------
    # SERVICIOS CONTRATADOS
    # --------------------------------------------------------

    st.markdown(
        """
        <div class="info-card">
            <h3>🌐 Servicios contratados</h3>
            <p>
                Configure los servicios de telefonía,
                internet y entretenimiento del cliente.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    col_c, col_d = st.columns(2)

    with col_c:

        PhoneService = st.selectbox(
            "Servicio telefónico",
            ["Yes", "No"]
        )

        # Evitar combinaciones incompatibles

        if PhoneService == "No":

            MultipleLines = "No phone service"

            st.info(
                "Sin servicio telefónico: "
                "múltiples líneas no disponible."
            )

        else:

            MultipleLines = st.selectbox(
                "Múltiples líneas telefónicas",
                ["No", "Yes"]
            )

        InternetService = st.selectbox(
            "Servicio de internet",
            ["DSL", "Fiber optic", "No"]
        )

    # Servicios dependientes de internet

    if InternetService == "No":

        OnlineSecurity = "No internet service"
        OnlineBackup = "No internet service"
        DeviceProtection = "No internet service"
        TechSupport = "No internet service"
        StreamingTV = "No internet service"
        StreamingMovies = "No internet service"

        st.info(
            "El cliente no tiene internet. "
            "Los servicios asociados se configuraron "
            "automáticamente como no disponibles."
        )

    else:

        with col_c:

            OnlineSecurity = st.selectbox(
                "Seguridad en línea",
                ["No", "Yes"]
            )

            OnlineBackup = st.selectbox(
                "Respaldo en línea",
                ["No", "Yes"]
            )

            DeviceProtection = st.selectbox(
                "Protección de dispositivos",
                ["No", "Yes"]
            )

        with col_d:

            TechSupport = st.selectbox(
                "Soporte técnico",
                ["No", "Yes"]
            )

            StreamingTV = st.selectbox(
                "Streaming de televisión",
                ["No", "Yes"]
            )

            StreamingMovies = st.selectbox(
                "Streaming de películas",
                ["No", "Yes"]
            )

    st.divider()

    # --------------------------------------------------------
    # CONTRATO Y FACTURACION
    # --------------------------------------------------------

    st.markdown(
        """
        <div class="info-card">
            <h3>💳 Contrato y facturación</h3>
            <p>
                Información contractual y económica
                utilizada para estimar el riesgo
                de abandono del cliente.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    col_e, col_f = st.columns(2)

    with col_e:

        Contract = st.selectbox(
            "Tipo de contrato",
            [
                "Month-to-month",
                "One year",
                "Two year"
            ],
            format_func=lambda x: {
                "Month-to-month": "Mes a mes",
                "One year": "Un año",
                "Two year": "Dos años"
            }[x]
        )

        PaperlessBilling = st.selectbox(
            "Facturación electrónica",
            ["Yes", "No"]
        )

        PaymentMethod = st.selectbox(
            "Método de pago",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ],
            format_func=lambda x: {
                "Electronic check": "Cheque electrónico",
                "Mailed check": "Cheque por correo",
                "Bank transfer (automatic)":
                    "Transferencia bancaria automática",
                "Credit card (automatic)":
                    "Tarjeta de crédito automática"
            }[x]
        )

    with col_f:

        MonthlyCharges = st.number_input(
            "Cargo mensual",
            min_value=0.0,
            max_value=10000.0,
            value=70.0,
            step=1.0
        )

        TotalCharges = st.number_input(
            "Cargo total acumulado",
            min_value=0.0,
            max_value=1000000.0,
            value=840.0,
            step=10.0
        )

    st.caption(
        "Los importes deben ingresarse en la misma "
        "unidad monetaria que el conjunto de datos original."
    )

    st.divider()

    # --------------------------------------------------------
    # CONSTRUCCION DEL DATAFRAME
    # --------------------------------------------------------

    datos_cliente = pd.DataFrame({

        "gender": [gender],

        "SeniorCitizen": [SeniorCitizen],

        "Partner": [Partner],

        "Dependents": [Dependents],

        "tenure": [tenure],

        "PhoneService": [PhoneService],

        "MultipleLines": [MultipleLines],

        "InternetService": [InternetService],

        "OnlineSecurity": [OnlineSecurity],

        "OnlineBackup": [OnlineBackup],

        "DeviceProtection": [DeviceProtection],

        "TechSupport": [TechSupport],

        "StreamingTV": [StreamingTV],

        "StreamingMovies": [StreamingMovies],

        "Contract": [Contract],

        "PaperlessBilling": [PaperlessBilling],

        "PaymentMethod": [PaymentMethod],

        "MonthlyCharges": [MonthlyCharges],

        "TotalCharges": [TotalCharges]

    })

    # Asegurar tipos numéricos

    columnas_numericas = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    for columna in columnas_numericas:

        datos_cliente[columna] = pd.to_numeric(
            datos_cliente[columna],
            errors="raise"
        )

    # --------------------------------------------------------
    # VISUALIZACION DE DATOS
    # --------------------------------------------------------

    with st.expander(
        "📋 Ver las 19 variables del cliente"
    ):

        st.dataframe(
            datos_cliente,
            use_container_width=True
        )

    # --------------------------------------------------------
    # VALIDACIONES
    # --------------------------------------------------------

    advertencias = []

    if tenure == 0 and TotalCharges > 0:

        advertencias.append(
            "El cliente tiene cero meses de antigüedad, "
            "pero registra cargos acumulados."
        )

    if tenure > 0 and TotalCharges == 0:

        advertencias.append(
            "El cliente tiene antigüedad, "
            "pero no registra cargos acumulados."
        )

    if tenure > 0 and MonthlyCharges > 0:

        relacion_cargos = (
            TotalCharges / (tenure * MonthlyCharges)
        )

        if relacion_cargos < 0.3 or relacion_cargos > 3:

            advertencias.append(
                "Los cargos acumulados son poco habituales "
                "respecto a la antigüedad y al cargo mensual. "
                "Verifique los valores ingresados."
            )

    for mensaje in advertencias:

        st.warning(mensaje)

    # --------------------------------------------------------
    # MOTOR DE PREDICCION
    # --------------------------------------------------------

    st.subheader("3. Ejecutar predicción")

    st.write(
        "El sistema procesará la información "
        "utilizando el modelo seleccionado."
    )

    if st.button(
        "🔍 Analizar riesgo de abandono",
        type="primary",
        use_container_width=True
    ):

        try:

            # Seleccionar archivo del modelo

            archivo_modelo = ARCHIVOS_MODELOS[
                modelo_seleccionado
            ]

            # Cargar Pipeline entrenado

            modelo = cargar_modelo(
                archivo_modelo
            )

            # Confirmar columnas esperadas

            if hasattr(modelo, "feature_names_in_"):

                columnas_esperadas = list(
                    modelo.feature_names_in_
                )

                datos_prediccion = datos_cliente[
                    columnas_esperadas
                ]

            else:

                datos_prediccion = datos_cliente

            # Ejecutar clasificación

            prediccion = modelo.predict(
                datos_prediccion
            )[0]

            # Calcular probabilidades

            probabilidades = modelo.predict_proba(
                datos_prediccion
            )[0]

            clases = list(modelo.classes_)

            # Confirmar etiquetas de clasificación

            if set(clases) != {0, 1}:

                raise ValueError(
                    "El modelo no utiliza las clases "
                    "esperadas: 0 y 1."
                )

            indice_abandono = clases.index(1)

            probabilidad_abandono = float(
                probabilidades[indice_abandono]
            )

            probabilidad_no_abandono = (
                1 - probabilidad_abandono
            )

            # Validar resultado numérico

            if not np.isfinite(probabilidad_abandono):

                raise ValueError(
                    "El modelo devolvió una probabilidad "
                    "no válida."
                )

            st.divider()

            st.header("📊 Resultado del análisis")

            st.success(
                "Predicción realizada correctamente."
            )

            st.write(
                "**Modelo utilizado:**",
                modelo_seleccionado
            )

            # Clasificación según modelo

            # ==================================================
            # RESULTADO DE LA CLASIFICACIÓN
            # ==================================================

            if prediccion == 1:

                st.error(
                    "⚠️ CLIENTE CLASIFICADO CON RIESGO DE ABANDONO"
                )

                st.markdown(
                    """
                    **Interpretación del resultado:**

                    El modelo identifica al cliente dentro de la
                    categoría de abandono del servicio.

                    Esta clasificación se basa en los patrones
                    aprendidos durante el entrenamiento.
                    """
                )

            else:

                st.success(
                    "✅ CLIENTE CLASIFICADO COMO NO ABANDONO"
                )

                st.markdown(
                    """
                    **Interpretación del resultado:**

                    El modelo identifica al cliente dentro de la
                    categoría de permanencia en el servicio.

                    Este resultado no garantiza que el cliente
                    permanecerá, sino que representa la
                    clasificación generada por el algoritmo.
                    """
                )

            st.write("")


            # Indicadores de resultados

            resultado_col1, resultado_col2 = st.columns(2)

            with resultado_col1:

                st.metric(
                    "Probabilidad de abandono",
                    f"{probabilidad_abandono * 100:.2f}%"
                )

            with resultado_col2:

                st.metric(
                    "Probabilidad de permanencia",
                    f"{probabilidad_no_abandono * 100:.2f}%"
                )

            # Barra visual de probabilidad

            st.subheader("Indicador de probabilidad")

            st.progress(
                probabilidad_abandono
            )

            st.caption(
                "La barra representa la probabilidad "
                "estimada de abandono por el modelo."
            )

            # Interpretación orientativa

            if probabilidad_abandono < 0.30:

                nivel_riesgo = "Bajo"

            elif probabilidad_abandono < 0.60:

                nivel_riesgo = "Moderado"

            else:

                nivel_riesgo = "Alto"

            st.info(
                f"**Nivel orientativo de riesgo:** "
                f"{nivel_riesgo}"
            )

            st.caption(
                "Los niveles bajo, moderado y alto "
                "son categorías visuales orientativas. "
                "No sustituyen la clasificación del modelo "
                "ni representan umbrales validados "
                "durante el entrenamiento."
            )

            # Interpretación adicional

            st.subheader("Interpretación del resultado")

            st.write(
                f"El modelo **{modelo_seleccionado}** "
                f"estimó una probabilidad de abandono "
                f"del **{probabilidad_abandono * 100:.2f}%**."
            )

            st.write(
                "Esta estimación se obtuvo a partir "
                "de las características ingresadas "
                "y los patrones aprendidos durante "
                "el entrenamiento en Google Colab."
            )

        except FileNotFoundError as error:

            st.error(
                "No se encontró el archivo del modelo."
            )

            st.code(str(error))

        except Exception as error:

            st.error(
                "No fue posible realizar la predicción."
            )

            st.exception(error)


# ============================================================
# 11. PAGINA DE COMPARACION DE MODELOS
# ============================================================

elif pagina == "📈 Comparación de modelos":

    st.header("📈 Comparación de algoritmos")

    st.write(
        "Resultados obtenidos durante la primera "
        "actividad de entrenamiento y evaluación."
    )

    comparacion = cargar_comparacion()

    if comparacion is not None:

        st.subheader(
            "Resultados originales del entrenamiento"
        )

        st.dataframe(
            comparacion,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning(
            "No se encontró comparacion_modelos.csv "
            "en la carpeta modelos."
        )

    st.divider()

    # Resultados históricos del proyecto

    datos_metricas = pd.DataFrame({

        "Modelo": [
            "Regresión Logística",
            "Random Forest",
            "Red Neuronal MLP"
        ],

        "Accuracy": [
            0.738112,
            0.770759,
            0.792761
        ],

        "F1-Score": [
            0.613613,
            0.627451,
            0.550769
        ],

        "ROC-AUC": [
            0.841298,
            0.840228,
            0.840066
        ]

    })

    st.subheader("Visualización de métricas")

    metrica = st.selectbox(
        "Seleccione una métrica",
        [
            "Accuracy",
            "F1-Score",
            "ROC-AUC"
        ]
    )

    datos_grafico = datos_metricas.set_index(
        "Modelo"
    )[[metrica]]

    st.bar_chart(
        datos_grafico
    )

    st.divider()

    st.subheader("Conclusión del entrenamiento")

    st.success(
        "Random Forest fue seleccionado como "
        "modelo principal por obtener el mejor "
        "F1-Score entre los tres algoritmos."
    )

    st.write(
        "Aunque la red neuronal MLP obtuvo "
        "la mayor exactitud general, Random Forest "
        "presentó el mejor equilibrio entre "
        "Precision y Recall para la clase "
        "de abandono."
    )

    st.caption(
        "Las métricas corresponden al conjunto "
        "de prueba utilizado durante la primera "
        "actividad. No son evaluaciones en tiempo "
        "real de los clientes ingresados."
    )


# ============================================================
# 12. PAGINA DE INFORMACION
# ============================================================

elif pagina == "ℹ️ Acerca del proyecto":

    st.header("ℹ️ Acerca de ChurnPredict AI")

    st.markdown(
        """
        ### Objetivo

        Desarrollar una aplicación interactiva que permita
        estimar la probabilidad de abandono de clientes
        de una empresa de telecomunicaciones mediante
        modelos de aprendizaje automático.

        ### Conjunto de datos

        Se utilizó el conjunto de datos
        **Telco Customer Churn**.

        El conjunto original contiene:

        - 7.043 registros de clientes.
        - 21 variables originales.
        - Información demográfica.
        - Servicios contratados.
        - Información de facturación.
        - Condiciones contractuales.
        - Variable objetivo de abandono.

        ### Modelos implementados

        **1. Regresión Logística**

        Modelo estadístico utilizado para estimar
        probabilidades de clasificación binaria.

        **2. Random Forest**

        Algoritmo basado en múltiples árboles de decisión
        que permite identificar patrones y relaciones
        entre las variables.

        **3. Red Neuronal MLP**

        Red neuronal artificial multicapa que permite
        aprender relaciones entre las características
        de los clientes.

        ### Metodología

        El desarrollo se realizó mediante:

        1. Exploración de datos.
        2. Limpieza y transformación.
        3. División de entrenamiento y prueba.
        4. Entrenamiento de modelos.
        5. Evaluación mediante métricas.
        6. Selección del modelo.
        7. Almacenamiento de los modelos.
        8. Integración con Streamlit.

        ### Herramientas utilizadas

        - Python.
        - Google Colab.
        - Pandas.
        - NumPy.
        - Scikit-learn.
        - Joblib.
        - Streamlit.

        ### Alcance

        Esta herramienta constituye un prototipo
        académico para realizar predicciones
        utilizando datos similares a los empleados
        durante el entrenamiento.

        Los resultados son estimaciones estadísticas
        y no garantizan el comportamiento futuro
        de un cliente.
        """
    )


# ============================================================
# 13. PIE DE PAGINA
# ============================================================

st.divider()

st.caption(
    "ChurnPredict AI | Proyecto académico "
    "de Aprendizaje Automático | "
    "Desarrollado con Python y Streamlit"
)
