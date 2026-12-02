# Sistema de asistencia por reconocimiento facial

App web que registra la asistencia de un grupo reconociendo el rostro de cada alumno con una
red neuronal convolucional (CNN) entrenada en [Teachable Machine](https://teachablemachine.withgoogle.com/).

## Cómo funciona

1. La cámara toma la foto del alumno.
2. El modelo (`keras_model.h5`) calcula la probabilidad de cada clase de `labels.txt`.
3. Si la confianza es de 80 % o más (ajustable), se registra la asistencia con fecha y hora.
4. Si no, la persona se marca como **Desconocido** para que el profesor la confirme.
5. La lista del día se puede descargar en CSV.

## Archivos

| Archivo | Contenido |
| --- | --- |
| `app.py` | Código de la app en Streamlit |
| `keras_model.h5` | Modelo entrenado en Teachable Machine |
| `labels.txt` | Nombres de las clases (alumnos y "Desconocido") |
| `requirements.txt` | Librerías necesarias |

## Ejecutar en tu computadora

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Herramientas

Teachable Machine · Python · TensorFlow/Keras · Streamlit · GitHub · Streamlit Community Cloud
