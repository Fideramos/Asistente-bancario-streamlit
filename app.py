import re
import sys
import unicodedata
import tempfile
import urllib.request
from pathlib import Path

import streamlit as st
import joblib
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input


BASE = Path(__file__).resolve().parent
RUTA_MODULO = BASE / "modulo_asistente_bancario.py"
RUTA_SVM = BASE / "modelo_intenciones_svm_v2.joblib"
RUTA_RESNET = Path(tempfile.gettempdir()) / "resnet50_bancario_avance3.keras"
URL_RESNET = (
    "https://github.com/Fideramos/Asistente-bancario-streamlit/"
    "releases/download/v1.0.0/resnet50_bancario_avance3.keras"
)
RUTA_INTEGRACION = BASE / "funciones_integracion_asistente.py"


for ruta in (RUTA_MODULO, RUTA_SVM, RUTA_INTEGRACION):
    if not ruta.is_file():
        st.error(f"Falta el archivo requerido: {ruta.name}")
        st.stop()


if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

import modulo_asistente_bancario as mab


NEGACIONES = {"no", "nunca", "jamas", "sin"}

STOPWORDS_PERSONALIZADAS = {
    "de", "la", "el", "los", "las", "un", "una", "unos", "unas",
    "por", "para", "con", "que", "como", "a", "en", "mi", "me",
    "yo", "quiero", "es", "cual", "cuando", "donde", "quien", "mas",
    "del", "al", "se", "hay", "favor", "sobre", "esta", "este", "estos",
    "estas", "puedo", "puede", "podria", "necesito", "tengo", "quisiera"
} - NEGACIONES


def normalizar_texto(texto):
    texto = str(texto).lower()
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(
        c for c in texto
        if unicodedata.category(c) != "Mn"
    )
    texto = re.sub(r"[^a-zñ0-9\s]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def tokenizar(texto):
    return [
        p for p in normalizar_texto(texto).split()
        if p not in STOPWORDS_PERSONALIZADAS or p in NEGACIONES
    ]


@st.cache_resource(show_spinner="Cargando modelos de IA…")
def cargar_asistente():
    mab.memoria_asistente = {
        "ultimo_tema": None,
        "ultimas_interacciones": []
    }

    mab.respuestas_intenciones = {
        "tarjeta_perdida": (
            "Si perdiste tu tarjeta, comunícate de inmediato con tu banco "
            "por su aplicación, teléfono o sitio oficial para bloquearla."
        ),
        "cargo_no_reconocido": (
            "Para reportar un cargo no reconocido, revisa los movimientos "
            "y contacta a tu banco mediante sus canales oficiales."
        ),
        "contactar_asesor": (
            "Para recibir atención personalizada, comunícate con tu banco "
            "por sus canales oficiales."
        ),
        "consultar_movimientos": (
            "Puedes consultar tus movimientos desde la aplicación "
            "o banca en línea oficial de tu banco."
        ),
        "analizar_imagen": (
            "Puedo ayudarte a identificar información general en una "
            "imagen bancaria. No compartas contraseñas, NIP ni códigos "
            "de seguridad."
        )
    }

    mab.NEGACIONES = NEGACIONES
    mab.STOPWORDS_PERSONALIZADAS = STOPWORDS_PERSONALIZADAS
    mab.normalizar_texto = normalizar_texto
    mab.tokenizar = tokenizar

    mab.modelo_svm = joblib.load(RUTA_SVM)

    if not RUTA_RESNET.is_file():
        with st.spinner(
            "Descargando el modelo de imágenes desde GitHub (90 MB)…"
        ):
            try:
                urllib.request.urlretrieve(URL_RESNET, RUTA_RESNET)
            except Exception as exc:
                raise RuntimeError(
                    "No se pudo descargar el modelo de imágenes desde GitHub: "
                    f"{exc}"
                ) from exc

    mab.modelo_resnet = load_model(RUTA_RESNET, compile=False)

    mab.categorias_imagen = [
        "tarjetas_bancarias",
        "documentos_bancarios",
        "capturas_banca_digital"
    ]

    mab.preprocess_input = preprocess_input

    namespace = {
        "mab": mab,
        "unicodedata": unicodedata,
        "np": np,
        "Image": Image
    }

    exec(
        compile(
            RUTA_INTEGRACION.read_text(encoding="utf-8"),
            str(RUTA_INTEGRACION),
            "exec"
        ),
        namespace
    )

    for nombre in [
        "clasificar_texto",
        "clasificar_imagen",
        "obtener_contexto",
        "actualizar_memoria",
        "detectar_datos_sensibles",
        "ciclo_decision",
        "evaluar_coincidencia_multimodal",
        "decidir_respuesta_contextual",
        "asistente_con_memoria",
        "normalizar_seguimiento",
        "resolver_seguimiento"
    ]:
        if nombre in namespace:
            setattr(mab, nombre, namespace[nombre])

    def clasificar_imagen(ruta_imagen):
        # Reiniciar la bandera en cada clasificación.
        mab.imagen_no_admitida = False

        if not ruta_imagen:
            return {
                "categoria": None,
                "confianza": None
            }

        imagen = (
            Image.open(ruta_imagen)
            .convert("RGB")
            .resize((224, 224))
        )

        arreglo = np.expand_dims(
            np.asarray(imagen, dtype=np.float32),
            axis=0
        )

        arreglo = mab.preprocess_input(arreglo)

        predicciones = mab.modelo_resnet.predict(
            arreglo,
            verbose=0
        )[0]

        indice = int(np.argmax(predicciones))
        categoria = mab.categorias_imagen[indice]
        confianza = float(predicciones[indice])

        # Las capturas de banca digital no están admitidas.
        if categoria not in {
            "tarjetas_bancarias",
            "documentos_bancarios"
        }:
            mab.imagen_no_admitida = True

            return {
                "categoria": "categoria_no_admitida",
                "categoria_predicha": categoria,
                "confianza": confianza
            }

        return {
            "categoria": categoria,
            "confianza": confianza
        }

    mab.clasificar_imagen = clasificar_imagen
    namespace["clasificar_imagen"] = clasificar_imagen

    def evaluar_coincidencia_multimodal(intencion, categoria_imagen):
        relaciones = {
            "tarjeta_perdida": {
                "tarjetas_bancarias"
            },
            "analizar_imagen": {
                "tarjetas_bancarias",
                "documentos_bancarios"
            },
            "cargo_no_reconocido": {
                "documentos_bancarios"
            },
            "consultar_movimientos": {
                "documentos_bancarios"
            }
        }

        permitidas = {
            "tarjetas_bancarias",
            "documentos_bancarios"
        }

        if not intencion or categoria_imagen not in permitidas:
            return "sin_coincidencia_clara"

        compatibles = relaciones.get(intencion)

        if compatibles is None:
            return "sin_coincidencia_clara"

        if categoria_imagen in compatibles:
            return "coincidencia"

        if categoria_imagen == "documentos_bancarios":
            return "posible_coincidencia"

        return "sin_coincidencia_clara"

    mab.evaluar_coincidencia_multimodal = evaluar_coincidencia_multimodal
    namespace["evaluar_coincidencia_multimodal"] = evaluar_coincidencia_multimodal

    return mab


st.set_page_config(
    page_title="Asistente Bancario Multimodal",
    page_icon="🏦",
    layout="centered"
)

st.title("Asistente Bancario Inteligente Multimodal")
st.write("Consulta información general y adjunta una imagen opcional.")

st.warning(
    "No ingreses contraseñas, NIP, números completos de tarjeta "
    "ni códigos de seguridad."
)


try:
    mab = cargar_asistente()
except Exception as exc:
    st.error("No se pudieron cargar los modelos o módulos del asistente.")
    st.code(f"{type(exc).__name__}: {exc}")
    st.stop()


if "mensajes" not in st.session_state:
    st.session_state.mensajes = []

if "memoria" not in st.session_state:
    st.session_state.memoria = {
        "ultimo_tema": None,
        "ultimas_interacciones": []
    }


for mensaje in st.session_state.mensajes:
    with st.chat_message(mensaje["role"]):
        st.markdown(mensaje["content"])


with st.form("consulta_form", clear_on_submit=True):
    texto = st.text_input(
        "Tu consulta",
        placeholder="Ej. ¿Qué hago si perdí mi tarjeta?"
    )

    archivo = st.file_uploader(
        "Imagen opcional (tarjeta o documento bancario)",
        type=["png", "jpg", "jpeg"]
    )

    enviar = st.form_submit_button("Enviar consulta")


if enviar:
    if not texto.strip() and archivo is None:
        st.info("Escribe una consulta o adjunta una imagen.")
    else:
        texto_usuario = texto.strip() or "Consulta con imagen adjunta"

        st.session_state.mensajes.append({
            "role": "user",
            "content": texto_usuario
            + ("\n\n*Imagen adjunta*" if archivo else "")
        })

        try:
            ruta_imagen = None

            if archivo is not None:
                sufijo = Path(archivo.name).suffix or ".png"

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=sufijo
                ) as temporal:
                    temporal.write(archivo.getvalue())
                    ruta_imagen = temporal.name

            # Mantener la memoria conversacional separada por sesión.
            mab.memoria_asistente = dict(st.session_state.memoria)

            # Evitar que una clasificación anterior afecte esta consulta.
            mab.imagen_no_admitida = False

            resultado = mab.asistente_con_memoria(
                texto=texto.strip() or None,
                ruta_imagen=ruta_imagen
            )

            if getattr(mab, "imagen_no_admitida", False):
                respuesta = (
                    "La imagen fue identificada como una captura de banca "
                    "digital, una categoría que este asistente no admite. "
                    "Puedes adjuntar una imagen de una tarjeta bancaria "
                    "o de un documento bancario. No compartas contraseñas, "
                    "NIP ni códigos de seguridad."
                )
            else:
                respuesta = resultado.get(
                    "respuesta",
                    "No se obtuvo respuesta."
                )

            st.session_state.memoria = dict(mab.memoria_asistente)

        except Exception as exc:
            respuesta = (
                "Ocurrió un error al procesar la consulta. Intenta "
                "nuevamente y no incluyas información confidencial."
            )

            st.session_state.mensajes.append({
                "role": "assistant",
                "content": respuesta
            })

            st.error(
                f"Detalle técnico: {type(exc).__name__}: {exc}"
            )

        else:
            st.session_state.mensajes.append({
                "role": "assistant",
                "content": respuesta
            })

        st.rerun()


if st.button("Limpiar conversación"):
    st.session_state.mensajes = []
    st.session_state.memoria = {
        "ultimo_tema": None,
        "ultimas_interacciones": []
    }
    st.rerun()
