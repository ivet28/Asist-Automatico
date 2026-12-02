"""
Sistema de asistencia por reconocimiento facial
Modelo: red neuronal convolucional entrenada en Teachable Machine (exportada como Keras .h5)
App web: Streamlit
"""
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

# ------------------------------------------------------------------ Configuración
st.set_page_config(page_title="Asistencia por reconocimiento facial", page_icon="📷", layout="centered")
ZONA = ZoneInfo("America/Mexico_City")
CLASE_DESCONOCIDO = "Desconocido"
# Carpeta donde está app.py (los archivos del modelo se buscan aquí, no en la raíz del repositorio)
CARPETA = os.path.dirname(os.path.abspath(__file__))


# ------------------------------------------------------------------ Modelo
@st.cache_resource
def cargar_modelo():
    """Carga el modelo de Teachable Machine (sirve con TensorFlow viejo o nuevo)."""
    import tensorflow as tf

    # Teachable Machine guarda un parámetro 'groups' que las versiones nuevas de Keras no aceptan.
    class DepthwiseConv2DCompatible(tf.keras.layers.DepthwiseConv2D):
        def __init__(self, *args, **kwargs):
            kwargs.pop("groups", None)
            super().__init__(*args, **kwargs)

    # El archivo puede llamarse keras_model.h5 o keras_Model.h5
    ruta = next((os.path.join(CARPETA, r) for r in ("keras_model.h5", "keras_Model.h5")
                 if os.path.exists(os.path.join(CARPETA, r))), None)
    if ruta is None:
        st.error("No encontré el archivo keras_model.h5 en la carpeta de la app.")
        st.stop()
    return tf.keras.models.load_model(
        ruta, compile=False, custom_objects={"DepthwiseConv2D": DepthwiseConv2DCompatible}
    )


@st.cache_data
def cargar_clases():
    """Lee labels.txt. Cada línea viene como '0 Nombre'."""
    with open(os.path.join(CARPETA, "labels.txt"), "r", encoding="utf-8") as f:
        return [linea.strip().split(" ", 1)[-1] for linea in f if linea.strip()]


def predecir(modelo, imagen):
    """Prepara la foto igual que Teachable Machine y devuelve las probabilidades."""
    imagen = ImageOps.fit(imagen.convert("RGB"), (224, 224), Image.Resampling.LANCZOS)
    datos = (np.asarray(imagen).astype(np.float32) / 127.5) - 1
    return modelo.predict(datos[np.newaxis, ...], verbose=0)[0]


# ------------------------------------------------------------------ Estado de la sesión
if "registro" not in st.session_state:
    st.session_state.registro = {}  # nombre -> {"Hora": ..., "Confianza (%)": ...}

clases = cargar_clases()
alumnos = [c for c in clases if c.lower() != CLASE_DESCONOCIDO.lower()]
modelo = cargar_modelo()

# ------------------------------------------------------------------ Barra lateral
with st.sidebar:
    st.header("Configuración")
    umbral = st.slider("Umbral de confianza (%)", 50, 99, 80, 1,
                       help="Solo se registra la asistencia si el modelo está así de seguro o más.") / 100
    st.write(f"**Alumnos en el modelo:** {len(alumnos)}")
    st.caption(", ".join(alumnos))
    if st.button("Nueva lista (borrar registro)"):
        st.session_state.registro = {}
        st.rerun()

# ------------------------------------------------------------------ Página principal
st.title("📷 Asistencia por reconocimiento facial")
st.write("Toma una foto del alumno. Si el modelo lo reconoce con suficiente seguridad, "
         "se registra su asistencia con la hora.")

modo = st.radio("Origen de la foto", ["Cámara", "Subir imagen"], horizontal=True)
if modo == "Cámara":
    archivo = st.camera_input("Mira a la cámara y toma la foto")
else:
    archivo = st.file_uploader("Sube una foto del rostro", type=["jpg", "jpeg", "png"])

if archivo is not None:
    imagen = Image.open(archivo)
    probabilidades = predecir(modelo, imagen)
    indice = int(np.argmax(probabilidades))
    nombre = clases[indice]
    confianza = float(probabilidades[indice])

    col1, col2 = st.columns([1, 1])
    with col1:
        st.image(imagen, caption="Foto analizada", use_container_width=True)
    with col2:
        st.metric("Predicción", nombre, f"{confianza * 100:.1f} % de confianza", delta_color="off")

        if nombre.lower() == CLASE_DESCONOCIDO.lower() or confianza < umbral:
            st.warning(f"**Desconocido.** La confianza ({confianza * 100:.1f} %) no alcanza el umbral "
                       f"de {umbral * 100:.0f} % o la persona no es del grupo. El profesor debe confirmar.")
        elif nombre in st.session_state.registro:
            st.info(f"**{nombre}** ya tenía asistencia registrada a las "
                    f"{st.session_state.registro[nombre]['Hora']}.")
        else:
            ahora = datetime.now(ZONA)
            st.session_state.registro[nombre] = {
                "Fecha": ahora.strftime("%Y-%m-%d"),
                "Hora": ahora.strftime("%H:%M:%S"),
                "Confianza (%)": round(confianza * 100, 1),
            }
            st.success(f"✅ Asistencia registrada: **{nombre}** a las {ahora.strftime('%H:%M:%S')}")

    with st.expander("Ver la confianza para cada clase"):
        st.bar_chart(pd.DataFrame({"Confianza (%)": probabilidades * 100}, index=clases))

# ------------------------------------------------------------------ Lista de asistencia
st.divider()
st.subheader("Lista de asistencia de hoy")

filas = []
for alumno in alumnos:
    r = st.session_state.registro.get(alumno)
    filas.append({
        "Alumno": alumno,
        "Estado": "Presente" if r else "Ausente",
        "Fecha": r["Fecha"] if r else "",
        "Hora": r["Hora"] if r else "",
        "Confianza (%)": r["Confianza (%)"] if r else None,
    })
lista = pd.DataFrame(filas)

presentes = int((lista["Estado"] == "Presente").sum())
c1, c2 = st.columns(2)
c1.metric("Presentes", presentes)
c2.metric("Ausentes", len(alumnos) - presentes)
st.dataframe(lista, hide_index=True, use_container_width=True)

st.download_button(
    "⬇️ Descargar lista (CSV)",
    lista.to_csv(index=False).encode("utf-8-sig"),
    file_name=f"asistencia_{datetime.now(ZONA).strftime('%Y-%m-%d')}.csv",
    mime="text/csv",
)
