"""Funciones de integración del asistente bancario."""

import re

import numpy as np

from PIL import Image



def clasificar_texto(texto):
    """
    Recibe un mensaje y devuelve la intención identificada.
    Utiliza el Pipeline SVM que ya está cargado en mab.
    """
    if not texto or not str(texto).strip():
        return {
            "intencion": None,
            "confianza": None
        }

    texto = str(texto).strip()

    # El Pipeline aplica su propio TF-IDF y después clasifica.
    intencion = mab.modelo_svm.predict([texto])[0]

    # LinearSVC entrega márgenes, no probabilidades.
    confianza = None
    clasificador = mab.modelo_svm.named_steps["clasificador"]

    if hasattr(clasificador, "decision_function"):
        puntajes = mab.modelo_svm.decision_function(
            mab.modelo_svm.named_steps["tfidf"].transform([texto])
        )

        # Para clasificación multiclase, tomamos el mayor margen.
        confianza = float(np.max(puntajes))

    return {
        "intencion": str(intencion),
        "confianza": confianza
    }




def clasificar_imagen(ruta_imagen):
    """
    Recibe la ruta de una imagen y devuelve su categoría.
    Redimensiona a 224x224 y aplica el preprocesamiento disponible
    en el módulo mab.
    """
    if not ruta_imagen:
        return {
            "categoria": None,
            "confianza": None
        }

    # Abrir y convertir la imagen a RGB.
    imagen = Image.open(ruta_imagen).convert("RGB")
    imagen = imagen.resize((224, 224))

    # Convertir a arreglo numérico.
    arreglo = np.asarray(imagen, dtype=np.float32)
    arreglo = np.expand_dims(arreglo, axis=0)

    # Aplicar el preprocesamiento de ResNet disponible en mab.
    arreglo = mab.preprocess_input(arreglo)

    # Ejecutar inferencia; training=False desactiva comportamiento de entrenamiento.
    predicciones = mab.modelo_resnet.predict(arreglo, verbose=0)[0]

    indice = int(np.argmax(predicciones))
    categoria = mab.categorias_imagen[indice]
    confianza = float(predicciones[indice])

    return {
        "categoria": categoria,
        "confianza": confianza
    }




def obtener_contexto():
    """Devuelve una copia del contexto actual del asistente."""
    return {
        "ultimo_tema": mab.memoria_asistente["ultimo_tema"],
        "ultimas_interacciones": list(
            mab.memoria_asistente["ultimas_interacciones"]
        )
    }




def actualizar_memoria(texto=None, intencion=None, categoria_imagen=None):
    """
    Guarda únicamente información general no sensible.
    El parámetro texto se revisa, pero no se almacena.
    """
    if texto and detectar_datos_sensibles(texto)["contiene_datos_sensibles"]:
        return

    interaccion = {
        "intencion": intencion,
        "categoria_imagen": categoria_imagen
    }

    mab.memoria_asistente["ultimo_tema"] = intencion

    historial = mab.memoria_asistente["ultimas_interacciones"]
    historial.append(interaccion)

    # Conservar solo las últimas 5 interacciones.
    mab.memoria_asistente["ultimas_interacciones"] = historial[-5:]




def detectar_datos_sensibles(texto):
    texto = str(texto or "")

    patrones = {
        "posible_tarjeta": r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)",
        "posible_codigo": r"\b(?:CVV|CVC|NIP|PIN)\s*[:\-]?\s*\d{3,6}\b",
        "posible_contrasena": r"\b(?:contraseña|password|clave)\s*[:=]\s*\S+",
        "posible_codigo_verificacion": r"\b(?:código de verificación|OTP)\s*[:=]?\s*\d{4,8}\b"
    }

    coincidencias = [
        nombre
        for nombre, patron in patrones.items()
        if re.search(patron, texto, flags=re.IGNORECASE)
    ]

    return {
        "contiene_datos_sensibles": bool(coincidencias),
        "tipos_detectados": coincidencias
    }




def ciclo_decision(intencion=None, texto=None):
    """
    Decide una acción general a partir de la intención detectada.
    No ejecuta operaciones bancarias.
    """
    if not intencion:
        return {
            "accion": "preguntar",
            "intencion_final": None,
            "motivo": "No logré identificar tu solicitud. ¿Puedes explicarla de otra forma?"
        }

    # Casos que conviene derivar a canales oficiales.
    intenciones_derivar = {
        "tarjeta_perdida",
        "cargo_no_reconocido",
        "contactar_asesor"
    }

    if intencion in intenciones_derivar:
        return {
            "accion": "derivar",
            "intencion_final": intencion,
            "motivo": mab.respuestas_intenciones.get(
                intencion,
                "Te recomiendo contactar a tu banco por sus canales oficiales."
            )
        }

    if intencion in mab.respuestas_intenciones:
        return {
            "accion": "responder",
            "intencion_final": intencion,
            "motivo": "Intención reconocida."
        }

    return {
        "accion": "preguntar",
        "intencion_final": intencion,
        "motivo": "No tengo una respuesta configurada para esa solicitud."
    }




def evaluar_coincidencia_multimodal(intencion, categoria_imagen):
    """
    Compara la intención del mensaje con la categoría visual.
    Devuelve una etiqueta de relación, no una certeza sobre el contenido.
    """
    relaciones = {
        "tarjeta_perdida": {"tarjetas_bancarias"},
        "banca_digital": {"capturas_banca_digital"},
        "analizar_imagen": {
            "tarjetas_bancarias",
            "documentos_bancarios",
            "capturas_banca_digital"
        },
        "cargo_no_reconocido": {
            "documentos_bancarios",
            "capturas_banca_digital"
        },
        "consultar_movimientos": {
            "documentos_bancarios",
            "capturas_banca_digital"
        }
    }

    if not intencion or not categoria_imagen:
        return "sin_coincidencia_clara"

    categorias_compatibles = relaciones.get(intencion)

    if categorias_compatibles is None:
        return "sin_coincidencia_clara"

    if categoria_imagen in categorias_compatibles:
        return "coincidencia"

    if categoria_imagen == "documentos_bancarios":
        return "posible_coincidencia"

    return "sin_coincidencia_clara"




respuestas_intenciones = {'saludo': 'Hola. ¿En qué puedo ayudarte con tu banca?', 'consultar_movimientos': 'Para revisar tus movimientos, entra a la aplicación o banca digital de tu institución y busca la sección de movimientos o historial.', 'consultar_saldo': 'Para consultar tu saldo, utiliza la aplicación o los canales oficiales de tu institución bancaria.', 'banca_digital': 'Puedo orientarte sobre el uso general de la banca digital. ¿Qué función necesitas revisar?', 'recuperar_acceso': 'Para recuperar el acceso, utiliza la opción oficial de recuperación de tu banco. No compartas contraseñas ni códigos.', 'tarjeta_perdida': 'Si perdiste tu tarjeta, repórtala y solicita su bloqueo inmediatamente mediante los canales oficiales de tu banco.', 'cargo_no_reconocido': 'Si identificas un cargo que no reconoces, repórtalo a tu banco mediante sus canales oficiales para que te indiquen cómo levantar una aclaración.', 'contactar_asesor': 'Para recibir atención personalizada, contacta a tu banco mediante sus canales oficiales.', 'analizar_imagen': 'Puedo identificar el tipo general de imagen, pero no validar su autenticidad ni realizar operaciones bancarias.', 'aclaracion': '¿Podrías explicar un poco más qué necesitas revisar?', 'despedida': 'Gracias por conversar. Estoy aquí si necesitas algo más.'}

# Funciones coordinadoras del asistente
def decidir_respuesta_contextual(texto, intencion=None):

    # 1. Consultar primero el contexto de la conversación.
    respuesta_contextual = resolver_seguimiento(
        texto=texto,
        intencion=intencion
    )

    # 2. Si existe seguimiento, responder directamente
    # sin permitir que el clasificador cambie el tema.
    if respuesta_contextual:
        contexto = obtener_contexto()

        return {
            "accion": "responder",
            "origen": "memoria_contextual",
            "intencion": contexto.get("ultimo_tema"),
            "respuesta": respuesta_contextual
        }

    # 3. Si no existe seguimiento, aplicar la decisión general.
    decision = ciclo_decision(
        intencion=intencion,
        texto=texto
    )

    if decision["accion"] == "responder":
        diccionario = globals().get("respuestas_intenciones", {})
        respuesta = diccionario.get(
            decision["intencion_final"],
            "La solicitud fue identificada, pero no hay una respuesta configurada."
        )
    else:
        respuesta = decision["motivo"]

    return {
        "accion": decision["accion"],
        "origen": "ciclo_decision",
        "intencion": decision["intencion_final"],
        "respuesta": respuesta
    }


def asistente_con_memoria(texto=None, ruta_imagen=None):

    # 1. Validar entrada
    if not texto and not ruta_imagen:
        return {
            "accion": "preguntar",
            "respuesta": "¿En qué puedo ayudarte?"
        }

    # 2. Control de seguridad
    if texto and detectar_datos_sensibles(texto)["contiene_datos_sensibles"]:
        return {
            "accion": "bloquear",
            "respuesta": (
                "Por seguridad, no puedo procesar información "
                "confidencial. No compartas contraseñas, NIP, "
                "números completos de tarjeta ni códigos de seguridad."
            )
        }

    # 3. Clasificar texto
    resultado_texto = clasificar_texto(texto) if texto else None

    intencion = (
        resultado_texto["intencion"]
        if resultado_texto else None
    )

    # 4. Clasificar imagen
    resultado_imagen = (
        clasificar_imagen(ruta_imagen)
        if ruta_imagen else None
    )

    categoria_imagen = (
        resultado_imagen["categoria"]
        if resultado_imagen else None
    )

    # 5. Aplicar memoria y ciclo de decisión
    if texto:
        decision = decidir_respuesta_contextual(
            texto=texto,
            intencion=intencion
        )
    else:
        decision = {
            "accion": "responder",
            "origen": "clasificador_visual",
            "intencion": None,
            "respuesta": (
                "La imagen fue identificada como: "
                + categoria_imagen
            )
        }

    respuesta = decision["respuesta"]
    accion = decision["accion"]
    coincidencia = None

    # 6. Coordinar texto e imagen
    if texto and ruta_imagen:
        coincidencia = evaluar_coincidencia_multimodal(
            decision["intencion"],
            categoria_imagen
        )

        if coincidencia == "coincidencia":
            if decision["intencion"] == "tarjeta_perdida":
                accion = "derivar"
                respuesta = (
                    "La imagen corresponde a una tarjeta bancaria "
                    "y coincide con tu reporte de pérdida. "
                    "Te recomendamos solicitar su bloqueo "
                    "inmediatamente mediante los canales oficiales "
                    "de tu banco."
                )

            elif decision["intencion"] == "banca_digital":
                respuesta = (
                    "La imagen corresponde a una captura de banca "
                    "digital y coincide con tu consulta. "
                    "Puedo orientarte sobre el uso general "
                    "de la aplicación."
                )

        elif coincidencia == "posible_coincidencia":
            accion = "preguntar"
            respuesta = (
                "La imagen parece corresponder a un documento "
                "bancario relacionado con tu reporte. "
                "Sin embargo, necesito que aclares qué operación "
                "deseas revisar. No compartas información confidencial."
            )

        elif coincidencia == "sin_coincidencia_clara":
            respuesta = (
                "He identificado el tipo de imagen, pero no encuentro "
                "una relación clara con tu solicitud. "
                "¿Podrías explicarme qué deseas revisar?"
            )

    # 7. Registrar únicamente contexto no sensible
    actualizar_memoria(
        texto=texto,
        intencion=(
            decision["intencion"]
            if decision.get("intencion") else intencion
        ),
        categoria_imagen=categoria_imagen
    )

    # 8. Devolver resultado
    return {
        "accion": accion,
        "modalidad": (
            "texto e imagen" if texto and ruta_imagen
            else "texto" if texto
            else "imagen"
        ),
        "intencion": decision.get("intencion"),
        "categoria_imagen": categoria_imagen,
        "confianza_imagen": (
            resultado_imagen["confianza"]
            if resultado_imagen else None
        ),
        "coincidencia_multimodal": coincidencia,
        "origen_decision": (
            "coordinador_multimodal"
            if texto and ruta_imagen
            else decision.get("origen")
        ),
        "respuesta": respuesta
    }




# Funciones para resolver mensajes de seguimiento
def normalizar_seguimiento(texto):
    texto = str(texto).lower().strip()
    texto = unicodedata.normalize("NFD", texto)
    return "".join(
        c for c in texto
        if unicodedata.category(c) != "Mn"
    )


def resolver_seguimiento(texto, intencion=None):

    contexto = obtener_contexto()
    texto_normalizado = normalizar_seguimiento(texto)

    # Recuperar el tema de la última interacción registrada.
    interacciones = contexto.get("ultimas_interacciones", [])

    tema_anterior = contexto.get("ultimo_tema")

    if interacciones:
        tema_registrado = interacciones[-1].get("intencion")
        if tema_registrado:
            tema_anterior = tema_registrado

    # Seguimiento de tarjeta perdida.
    patrones_bloqueo = [
        "como la bloqueo",
        "como bloquearla",
        "como puedo bloquearla",
        "puedo bloquearla",
        "donde puedo bloquearla",
        "bloquearla",
        "reportarla"
    ]

    if tema_anterior == "tarjeta_perdida":
        if any(p in texto_normalizado for p in patrones_bloqueo):
            return (
                "Como mencionaste que perdiste tu tarjeta, "
                "te recomiendo reportarla y solicitar su bloqueo "
                "inmediatamente mediante la aplicación, banca "
                "telefónica o canales oficiales de tu banco. "
                "No compartas tu NIP ni códigos de seguridad."
            )

    # Seguimiento de consulta de movimientos.
    patrones_movimientos = [
        "y como",
        "y donde",
        "como puedo",
        "como reviso",
        "los de la semana",
        "los de ayer",
        "los anteriores",
        "esos movimientos",
        "revisarlos"
    ]

    if tema_anterior == "consultar_movimientos":
        if any(p in texto_normalizado for p in patrones_movimientos):
            return (
                "Para revisar tus movimientos de la semana pasada, "
                "ingresa a la aplicación o banca digital de tu "
                "institución. Busca la sección de movimientos o "
                "historial y selecciona el periodo de fechas "
                "que deseas consultar."
            )

    return None


