"""
Sistema de asistencia por reconocimiento facial
-----------------------------------------------
Modelo: red neuronal convolucional entrenada en Teachable Machine (exportada como Keras .h5)
App web: Streamlit

Pestañas:
  1. Pasar lista        -> cámara, reconocimiento y registro con control de tiempo
  2. Lista de la clase  -> presentes, retardos y sin registrar; registro manual
  3. Historial          -> porcentaje de asistencia por alumno en todas las clases
  4. Aprendizaje automático -> cómo decide el modelo y evaluación en vivo (precisión y matriz de confusión)
"""
import hashlib
import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

# ============================================================== Configuración general
st.set_page_config(page_title="Asistencia por reconocimiento facial",
                   page_icon=":material/how_to_reg:", layout="wide")
ZONA = ZoneInfo("America/Mexico_City")
DESCONOCIDO = "Desconocido"
CARPETA = os.path.dirname(os.path.abspath(__file__))
ARCHIVO_HISTORIAL = os.path.join(CARPETA, "historial_asistencia.csv")
COLUMNAS_HISTORIAL = ["Sesion", "Fecha", "Materia", "Alumno", "Estado", "Hora", "Confianza (%)", "Tipo"]


# ============================================================== Modelo
@st.cache_resource
def cargar_modelo():
    """Carga el modelo exportado de Teachable Machine."""
    import tensorflow as tf

    class DepthwiseConv2DCompatible(tf.keras.layers.DepthwiseConv2D):
        """Ignora el parámetro 'groups' que algunas versiones de Keras no aceptan."""
        def __init__(self, *args, **kwargs):
            kwargs.pop("groups", None)
            super().__init__(*args, **kwargs)

    ruta = next((os.path.join(CARPETA, n) for n in ("keras_model.h5", "keras_Model.h5")
                 if os.path.exists(os.path.join(CARPETA, n))), None)
    if ruta is None:
        st.error("No se encontró keras_model.h5 en la carpeta de la app.", icon=":material/error:")
        st.stop()
    return tf.keras.models.load_model(
        ruta, compile=False, custom_objects={"DepthwiseConv2D": DepthwiseConv2DCompatible})


@st.cache_data
def cargar_clases():
    """Lee labels.txt (cada línea: '0 Nombre')."""
    with open(os.path.join(CARPETA, "labels.txt"), "r", encoding="utf-8") as f:
        return [linea.strip().split(" ", 1)[-1] for linea in f if linea.strip()]


def preparar_imagen(imagen):
    """Mismo preprocesamiento que Teachable Machine: recorte 224x224 y valores de -1 a 1."""
    recorte = ImageOps.fit(imagen.convert("RGB"), (224, 224), Image.Resampling.LANCZOS)
    datos = (np.asarray(recorte).astype(np.float32) / 127.5) - 1
    return recorte, datos


def contar_capas(m):
    return sum(contar_capas(c) if hasattr(c, "layers") else 1 for c in m.layers)


# ============================================================== Historial (archivo CSV)
def leer_historial():
    if os.path.exists(ARCHIVO_HISTORIAL):
        try:
            return pd.read_csv(ARCHIVO_HISTORIAL)
        except Exception:
            pass
    return pd.DataFrame(columns=COLUMNAS_HISTORIAL)


def guardar_historial(df):
    st.session_state.historial = df
    try:
        df.to_csv(ARCHIVO_HISTORIAL, index=False)
    except Exception:
        pass  # si el servidor no permite escribir, queda en memoria y se puede descargar


# ============================================================== Estado de la sesión
def iniciar_estado():
    valores = {
        "clase": None,          # datos de la clase en curso
        "registro": {},         # alumno -> {Hora, Estado, Confianza (%), Tipo}
        "evaluaciones": [],     # (real, decisión, confianza) para medir el modelo
        "fotos_evaluadas": set(),
        "cache_pred": {},       # id de foto -> probabilidades
        "ultima": None,         # última predicción (para la pestaña de aprendizaje automático)
    }
    for k, v in valores.items():
        if k not in st.session_state:
            st.session_state[k] = v
    if "historial" not in st.session_state:
        st.session_state.historial = leer_historial()


iniciar_estado()
clases = cargar_clases()
alumnos = [c for c in clases if c.lower() != DESCONOCIDO.lower()]
modelo = cargar_modelo()


def minutos_transcurridos():
    c = st.session_state.clase
    return (datetime.now(ZONA) - c["inicio"]).total_seconds() / 60


def registrar(nombre, confianza, tipo="Automático"):
    """Registra al alumno según el tiempo transcurrido. Devuelve el estado asignado."""
    c = st.session_state.clase
    if c is None:
        return "sin_clase"
    if nombre in st.session_state.registro:
        return "repetido"
    m = minutos_transcurridos()
    if m <= c["tolerancia"]:
        estado = "Presente"
    elif m <= c["limite"]:
        estado = "Retardo"
    else:
        return "cerrado"
    st.session_state.registro[nombre] = {
        "Hora": datetime.now(ZONA).strftime("%H:%M:%S"),
        "Estado": estado,
        "Confianza (%)": round(confianza * 100, 1) if confianza is not None else None,
        "Tipo": tipo,
    }
    return estado


def tabla_clase():
    filas = []
    for a in alumnos:
        r = st.session_state.registro.get(a)
        filas.append({"Alumno": a,
                      "Estado": r["Estado"] if r else "Sin registrar",
                      "Hora": r["Hora"] if r else "",
                      "Confianza (%)": r["Confianza (%)"] if r else None,
                      "Tipo": r["Tipo"] if r else ""})
    return pd.DataFrame(filas)


def cerrar_clase():
    c = st.session_state.clase
    sesion = f"{c['inicio'].strftime('%Y-%m-%d %H:%M')} {c['materia']}"
    df = tabla_clase()
    df["Estado"] = df["Estado"].replace({"Sin registrar": "Falta"})
    df.insert(0, "Sesion", sesion)
    df.insert(1, "Fecha", c["inicio"].strftime("%Y-%m-%d"))
    df.insert(2, "Materia", c["materia"])
    historial = pd.concat([st.session_state.historial, df[COLUMNAS_HISTORIAL]], ignore_index=True)
    guardar_historial(historial)
    st.session_state.clase = None
    st.session_state.registro = {}


# ============================================================== Barra lateral
with st.sidebar:
    st.header(":material/settings: Configuración")
    umbral = st.slider("Umbral de confianza (%)", 50, 99, 80, 1,
                       help="El modelo solo registra si está así de seguro o más.") / 100

    st.subheader(":material/schedule: Clase")
    if st.session_state.clase is None:
        materia = st.text_input("Materia o grupo", "Inteligencia Artificial")
        tolerancia = st.number_input("Minutos para llegar a tiempo", 1, 120, 10)
        limite = st.number_input("Minutos máximos para retardo", 1, 180, 20,
                                 help="Después de este tiempo ya no se registra la asistencia (cuenta como falta).")
        if limite < tolerancia:
            st.warning("El límite de retardo debe ser mayor o igual a la tolerancia.", icon=":material/warning:")
        if st.button("Iniciar clase", icon=":material/play_arrow:", type="primary",
                     disabled=limite < tolerancia):
            st.session_state.clase = {"materia": materia, "inicio": datetime.now(ZONA),
                                      "tolerancia": tolerancia, "limite": limite}
            st.session_state.registro = {}
            st.rerun()
    else:
        c = st.session_state.clase
        st.write(f"**{c['materia']}**")
        st.caption(f"Inició a las {c['inicio'].strftime('%H:%M')} · a tiempo hasta "
                   f"{(c['inicio'] + timedelta(minutes=c['tolerancia'])).strftime('%H:%M')} · "
                   f"retardo hasta {(c['inicio'] + timedelta(minutes=c['limite'])).strftime('%H:%M')}")
        if st.button("Cerrar clase y guardar", icon=":material/stop_circle:", type="primary"):
            cerrar_clase()
            st.toast("Clase cerrada y guardada en el historial", icon=":material/save:")
            st.rerun()

    st.divider()
    st.caption(f"Alumnos en el modelo ({len(alumnos)}): " + ", ".join(alumnos))

# ============================================================== Encabezado
st.title(":material/how_to_reg: Asistencia por reconocimiento facial")
st.caption("Red neuronal convolucional entrenada con Teachable Machine · App en Streamlit")

tab_lista, tab_clase, tab_hist, tab_ml = st.tabs([
    ":material/photo_camera: Pasar lista",
    ":material/groups: Lista de la clase",
    ":material/bar_chart: Historial y porcentajes",
    ":material/neurology: Aprendizaje automático",
])


# ============================================================== 1. Pasar lista
@st.fragment(run_every=1)
def reloj():
    """Se actualiza cada segundo para mostrar el tiempo de la clase."""
    c = st.session_state.clase
    if c is None:
        st.info("Configura la clase en la barra lateral y presiona **Iniciar clase** para empezar a registrar.",
                icon=":material/info:")
        return
    m = minutos_transcurridos()
    if m <= c["tolerancia"]:
        fase, resta = "A tiempo", c["tolerancia"] - m
    elif m <= c["limite"]:
        fase, resta = "Retardo", c["limite"] - m
    else:
        fase, resta = "Cerrado", 0
    mm, ss = divmod(int(resta * 60), 60)
    col1, col2, col3 = st.columns(3)
    col1.metric("Fase", fase, border=True)
    col2.metric("Tiempo restante de la fase", f"{mm:02d}:{ss:02d}", border=True)
    col3.metric("Registrados", f"{len(st.session_state.registro)} de {len(alumnos)}", border=True)
    st.progress(min(1.0, max(0.0, m / c["limite"])),
                text=f"{m:.1f} de {c['limite']} minutos de registro")


with tab_lista:
    # El reloj va en su propio contenedor (se llena al final) para que su actualización
    # cada segundo no afecte a la cámara.
    zona_reloj = st.container()
    izquierda, derecha = st.columns([1, 1])
    with izquierda:
        modo = st.radio("Origen de la foto", ["Cámara", "Subir imagen"], horizontal=True)
        if modo == "Subir imagen":
            archivo = st.file_uploader("Sube una foto del rostro", type=["jpg", "jpeg", "png"])
        else:
            archivo = st.camera_input("Mira a la cámara y toma la foto")

    with derecha:
        if archivo is None:
            st.caption("Aquí aparecerá el resultado del reconocimiento.")
        else:
            foto_id = hashlib.md5(archivo.getvalue()).hexdigest()
            imagen = Image.open(archivo)
            recorte, datos = preparar_imagen(imagen)
            if foto_id not in st.session_state.cache_pred:
                st.session_state.cache_pred[foto_id] = modelo.predict(datos[np.newaxis, ...], verbose=0)[0]
            probs = st.session_state.cache_pred[foto_id]
            i = int(np.argmax(probs))
            nombre, confianza = clases[i], float(probs[i])
            aceptado = nombre.lower() != DESCONOCIDO.lower() and confianza >= umbral
            decision = nombre if aceptado else DESCONOCIDO
            st.session_state.ultima = {"recorte": recorte, "probs": probs, "nombre": nombre,
                                       "confianza": confianza, "decision": decision, "umbral": umbral}

            st.metric("Predicción del modelo", nombre, f"{confianza * 100:.1f} % de confianza",
                      delta_color="off", border=True)
            st.progress(confianza, text=f"Confianza {confianza * 100:.1f} % · umbral {umbral * 100:.0f} %")

            if not aceptado:
                st.warning(f"**Desconocido.** La persona no es del grupo o la confianza no alcanza el "
                           f"{umbral * 100:.0f} %. El profesor puede registrarla a mano en *Lista de la clase*.",
                           icon=":material/person_off:")
            else:
                resultados = st.session_state.setdefault("resultados", {})
                if foto_id not in resultados:
                    resultado = registrar(nombre, confianza)
                    if resultado != "sin_clase":   # si no hay clase, se intenta de nuevo al iniciarla
                        resultados[foto_id] = resultado
                else:
                    resultado = resultados[foto_id]
                r = st.session_state.registro.get(nombre)
                if resultado == "Presente":
                    st.success(f"**{nombre}**: asistencia a tiempo ({r['Hora']}).", icon=":material/check_circle:")
                elif resultado == "Retardo":
                    st.warning(f"**{nombre}**: registrado con retardo ({r['Hora']}).", icon=":material/schedule:")
                elif resultado == "repetido":
                    st.info(f"**{nombre}** ya estaba registrado a las {r['Hora']}.", icon=":material/info:")
                elif resultado == "cerrado":
                    st.error("El tiempo de registro terminó: cuenta como falta.", icon=":material/timer_off:")
                else:
                    st.info("Inicia la clase en la barra lateral para guardar la asistencia.",
                            icon=":material/info:")

            # Evaluación del modelo: el profesor indica quién era en realidad
            with st.container(border=True):
                st.markdown(":material/fact_check: **¿Acertó el modelo?** Indica quién era en realidad "
                            "para medir su precisión (pestaña *Aprendizaje automático*).")
                if foto_id in st.session_state.fotos_evaluadas:
                    st.caption("Esta foto ya fue evaluada.")
                else:
                    opciones = alumnos + [DESCONOCIDO + " (persona ajena)"]
                    real = st.selectbox("Persona real", opciones,
                                        index=opciones.index(nombre) if nombre in alumnos else len(opciones) - 1)
                    if st.button("Guardar evaluación", icon=":material/rule:"):
                        st.session_state.evaluaciones.append(
                            {"Real": real.replace(" (persona ajena)", ""), "Decisión de la app": decision,
                             "Predicción": nombre, "Confianza (%)": round(confianza * 100, 1)})
                        st.session_state.fotos_evaluadas.add(foto_id)
                        st.rerun()

    with zona_reloj:
        reloj()

# ============================================================== 2. Lista de la clase
with tab_clase:
    df = tabla_clase()
    presentes = df[df["Estado"] == "Presente"]
    retardos = df[df["Estado"] == "Retardo"]
    pendientes = df[df["Estado"] == "Sin registrar"]
    etiqueta_pend = "Sin registrar" if st.session_state.clase else "Ausentes"

    c1, c2, c3 = st.columns(3)
    for col, titulo, icono, datos_grupo in (
        (c1, "Presentes", ":material/check_circle:", presentes),
        (c2, "Retardos", ":material/schedule:", retardos),
        (c3, etiqueta_pend, ":material/cancel:", pendientes),
    ):
        with col.container(border=True):
            st.markdown(f"{icono} **{titulo}: {len(datos_grupo)}**")
            if datos_grupo.empty:
                st.caption("Nadie")
            for _, fila in datos_grupo.iterrows():
                st.write(f"{fila['Alumno']}" + (f" · {fila['Hora']}" if fila["Hora"] else ""))

    st.dataframe(df, hide_index=True,
                 column_config={"Confianza (%)": st.column_config.NumberColumn(format="%.1f %%")})

    col_a, col_b = st.columns([2, 1])
    with col_a:
        if st.session_state.clase is not None and not pendientes.empty:
            with st.container(border=True):
                st.markdown(":material/edit_note: **Registro manual** (si el modelo no reconoció a un alumno)")
                elegido = st.selectbox("Alumno", pendientes["Alumno"].tolist())
                if st.button("Registrar manualmente", icon=":material/person_add:"):
                    estado = registrar(elegido, None, tipo="Manual")
                    if estado == "cerrado":
                        st.error("El tiempo de registro ya terminó.", icon=":material/timer_off:")
                    else:
                        st.rerun()
    with col_b:
        st.download_button("Descargar lista (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"asistencia_{datetime.now(ZONA).strftime('%Y-%m-%d')}.csv",
                           mime="text/csv", icon=":material/download:")

# ============================================================== 3. Historial y porcentajes
with tab_hist:
    hist = st.session_state.historial
    st.caption("Cada clase cerrada se agrega al historial. En Streamlit Cloud el archivo se borra si la app "
               "se reinicia: descarga el historial al terminar y vuelve a subirlo cuando lo necesites.")

    with st.expander("Subir un historial guardado", icon=":material/upload:"):
        subido = st.file_uploader("Archivo historial (CSV)", type=["csv"], key="subir_hist")
        if subido is not None and st.button("Agregar al historial", icon=":material/merge:"):
            nuevo = pd.read_csv(subido)
            combinado = pd.concat([hist, nuevo], ignore_index=True).drop_duplicates(subset=["Sesion", "Alumno"])
            guardar_historial(combinado)
            st.rerun()

    if hist.empty:
        st.info("Todavía no hay clases cerradas. Inicia una clase, registra a los alumnos y presiona "
                "**Cerrar clase y guardar**.", icon=":material/info:")
    else:
        minimo = st.slider("Asistencia mínima requerida (%)", 50, 100, 80, 5)
        total_clases = hist["Sesion"].nunique()
        resumen = (hist.assign(Presente=hist["Estado"].eq("Presente"),
                               Retardo=hist["Estado"].eq("Retardo"),
                               Falta=hist["Estado"].eq("Falta"))
                   .groupby("Alumno")[["Presente", "Retardo", "Falta"]].sum().astype(int))
        resumen["Clases"] = resumen.sum(axis=1)
        resumen["Asistencia (%)"] = ((resumen["Presente"] + resumen["Retardo"]) / resumen["Clases"] * 100).round(1)
        resumen["Puntualidad (%)"] = (resumen["Presente"] / resumen["Clases"] * 100).round(1)
        resumen = resumen.reset_index().sort_values("Asistencia (%)")

        m1, m2, m3 = st.columns(3)
        m1.metric("Clases registradas", total_clases, border=True)
        m2.metric("Asistencia promedio del grupo", f"{resumen['Asistencia (%)'].mean():.1f} %", border=True)
        en_riesgo = resumen[resumen["Asistencia (%)"] < minimo]
        m3.metric(f"Alumnos debajo de {minimo} %", len(en_riesgo), border=True)

        graf = resumen.rename(columns={"Alumno": "alumno", "Asistencia (%)": "asistencia"})
        barras = alt.Chart(graf).mark_bar().encode(
            x=alt.X("asistencia:Q", title="Asistencia (%)", scale=alt.Scale(domain=[0, 100])),
            y=alt.Y("alumno:N", sort="-x", title=None),
            color=alt.condition(alt.datum.asistencia < minimo, alt.value("#d9534f"), alt.value("#2b6cb0")),
            tooltip=[alt.Tooltip("alumno:N", title="Alumno"), alt.Tooltip("asistencia:Q", title="Asistencia (%)"),
                     "Presente:Q", "Retardo:Q", "Falta:Q", "Clases:Q"])
        regla = alt.Chart(pd.DataFrame({"x": [minimo]})).mark_rule(strokeDash=[4, 4]).encode(x="x:Q")
        st.altair_chart((barras + regla).properties(height=40 * len(resumen) + 40,
                                                    title="Asistencia por alumno (línea = mínimo requerido)"))

        st.dataframe(resumen, hide_index=True, column_config={
            "Asistencia (%)": st.column_config.ProgressColumn(format="%.1f %%", min_value=0, max_value=100),
            "Puntualidad (%)": st.column_config.ProgressColumn(format="%.1f %%", min_value=0, max_value=100)})

        if not en_riesgo.empty:
            st.error("En riesgo por faltas: " + ", ".join(en_riesgo["Alumno"]), icon=":material/report:")

        alumno_sel = st.selectbox("Ver el detalle de un alumno", resumen["Alumno"].tolist())
        st.dataframe(hist[hist["Alumno"] == alumno_sel][["Fecha", "Materia", "Estado", "Hora", "Tipo"]],
                     hide_index=True)

        st.download_button("Descargar historial (CSV)", hist.to_csv(index=False).encode("utf-8-sig"),
                           file_name="historial_asistencia.csv", mime="text/csv", icon=":material/download:")
        if st.checkbox("Quiero borrar todo el historial"):
            if st.button("Borrar historial", icon=":material/delete:"):
                guardar_historial(pd.DataFrame(columns=COLUMNAS_HISTORIAL))
                st.rerun()

# ============================================================== 4. Aprendizaje automático
with tab_ml:
    st.subheader("Cómo decide el modelo")
    st.write("La app usa **aprendizaje automático supervisado**: el modelo aprendió a partir de fotos "
             "etiquetadas con el nombre de cada alumno (los ejemplos) y ahora clasifica fotos nuevas que nunca vio. "
             "El modelo es una **red neuronal convolucional (aprendizaje profundo)** creada con "
             "**transferencia de aprendizaje**: Teachable Machine parte de MobileNet, una red ya entrenada con "
             "millones de imágenes que sabe detectar bordes, formas y texturas, y solo entrena las últimas capas "
             "para distinguir a nuestros alumnos.")

    pasos = [
        (":material/photo_camera:", "1. Foto", "La cámara captura el rostro."),
        (":material/crop:", "2. Preprocesamiento", "Se recorta a 224 × 224 píxeles y los valores pasan de 0–255 a −1…1."),
        (":material/neurology:", "3. Red convolucional", "Las capas convolucionales extraen rasgos: ojos, cejas, contorno."),
        (":material/percent:", "4. Probabilidades", "La capa final (softmax) da una probabilidad por clase; suman 100 %."),
        (":material/rule:", "5. Decisión", "Si la mayor supera el umbral, se registra; si no, es Desconocido."),
    ]
    for col, (icono, titulo, texto) in zip(st.columns(5), pasos):
        with col.container(border=True):
            st.markdown(f"{icono} **{titulo}**")
            st.caption(texto)

    st.subheader("Datos del modelo")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Clases", len(clases), border=True)
    d2.metric("Capas", contar_capas(modelo), border=True)
    d3.metric("Parámetros", f"{modelo.count_params():,}", border=True)
    d4.metric("Entrada", "224 × 224 × 3", border=True)
    with st.expander("Ver la estructura de la red (model.summary)", icon=":material/account_tree:"):
        lineas = []
        try:
            modelo.summary(print_fn=lambda x, **k: lineas.append(x), expand_nested=True)
        except TypeError:
            modelo.summary(print_fn=lambda x, **k: lineas.append(x))
        st.code("\n".join(lineas), language=None)

    st.subheader("Última predicción")
    u = st.session_state.ultima
    if u is None:
        st.info("Toma una foto en **Pasar lista** para ver aquí cómo la analizó el modelo.", icon=":material/info:")
    else:
        a, b = st.columns([1, 2])
        with a:
            st.image(u["recorte"], caption="Lo que ve la red: 224 × 224 píxeles", width=224)
        with b:
            datos_probs = pd.DataFrame({"clase": clases, "prob": (u["probs"] * 100).round(1)})
            datos_probs["elegida"] = datos_probs["clase"] == u["nombre"]
            barras = alt.Chart(datos_probs).mark_bar().encode(
                x=alt.X("prob:Q", title="Probabilidad (%)", scale=alt.Scale(domain=[0, 100])),
                y=alt.Y("clase:N", sort="-x", title=None),
                color=alt.condition(alt.datum.elegida, alt.value("#2b6cb0"), alt.value("#a0aec0")),
                tooltip=[alt.Tooltip("clase:N", title="Clase"), alt.Tooltip("prob:Q", title="Probabilidad (%)")])
            regla = alt.Chart(pd.DataFrame({"x": [u["umbral"] * 100]})).mark_rule(
                strokeDash=[4, 4], color="#d9534f").encode(x="x:Q")
            st.altair_chart((barras + regla).properties(
                height=45 * len(clases) + 40, title="Probabilidad que dio la red a cada clase (línea = umbral)"))
            st.caption(f"Decisión: **{u['decision']}** · la clase con mayor probabilidad fue {u['nombre']} "
                       f"con {u['confianza'] * 100:.1f} %.")

    st.subheader("Evaluación del modelo en vivo")
    ev = pd.DataFrame(st.session_state.evaluaciones)
    if ev.empty:
        st.info("Después de cada foto, en **Pasar lista** indica quién era en realidad. Aquí se calculará "
                "la precisión del modelo y su matriz de confusión.", icon=":material/info:")
    else:
        aciertos = int((ev["Real"] == ev["Decisión de la app"]).sum())
        suplantaciones = int(((ev["Decisión de la app"] != DESCONOCIDO) &
                              (ev["Decisión de la app"] != ev["Real"])).sum())
        ajenos = ev[ev["Real"] == DESCONOCIDO]
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Fotos evaluadas", len(ev), border=True)
        e2.metric("Precisión", f"{aciertos / len(ev) * 100:.1f} %", f"{aciertos} aciertos", delta_color="off",
                  border=True)
        e3.metric("Registrados con otro nombre", suplantaciones, border=True)
        e4.metric("Ajenos rechazados",
                  f"{int((ajenos['Decisión de la app'] == DESCONOCIDO).sum())} de {len(ajenos)}", border=True)

        orden = alumnos + [DESCONOCIDO]
        matriz = (ev.rename(columns={"Real": "real", "Decisión de la app": "decision"})
                  .groupby(["real", "decision"]).size().reset_index(name="fotos"))
        ejes = dict(x=alt.X("decision:N", sort=orden, title="Decisión de la app"),
                    y=alt.Y("real:N", sort=orden, title="Persona real"))
        calor = alt.Chart(matriz).mark_rect().encode(
            color=alt.Color("fotos:Q", title="Fotos", scale=alt.Scale(scheme="blues")),
            tooltip=[alt.Tooltip("real:N", title="Persona real"), alt.Tooltip("decision:N", title="Decisión"),
                     alt.Tooltip("fotos:Q", title="Fotos")], **ejes)
        texto = alt.Chart(matriz).mark_text(fontSize=14).encode(text="fotos:Q", **ejes)
        st.altair_chart((calor + texto).properties(
            height=60 * len(orden), title="Matriz de confusión (filas: persona real, columnas: decisión de la app)"))
        st.caption("La diagonal son los aciertos. Cualquier número fuera de la diagonal es un error del modelo.")
        st.dataframe(ev, hide_index=True)
        st.download_button("Descargar evaluación (CSV)", ev.to_csv(index=False).encode("utf-8-sig"),
                           file_name="evaluacion_modelo.csv", mime="text/csv", icon=":material/download:")
