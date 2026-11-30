"""
Módulo del asistente bancario multimodal.
Generado automáticamente desde el notebook de Avance 3.
"""

from PIL import Image
from datetime import datetime, date
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.models import load_model
import csv
import json
import math
import numpy as np
import os
import re
import sys
import unicodedata
import unicodedata as unicodedata

# Configuraciones y dependencias serializables

# Funciones del asistente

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

def reiniciar_memoria_pruebas():
    """Reinicia la memoria con la estructura utilizada por el proyecto."""
    memoria_sesion.clear()
    memoria_sesion.update({
        "contador_interacciones": 0,
        "interacciones": [],
        "ultima_intencion": None,
        "ultimo_tema": None,
        "ultima_categoria_imagen": None,
        "requiere_aclaracion": False
    })

def registrar_resultado(
    escenario,
    esperado,
    resultado,
    condicion,
    detalle=""
):
    estado = "APROBADO" if condicion else "REVISAR"

    resultados.append({
        "Escenario": escenario,
        "Resultado esperado": esperado,
        "Resultado obtenido": resultado,
        "Estado": estado,
        "Detalle": str(detalle)[:350]
    })

def ejecutar_prueba(
    escenario,
    texto=None,
    ruta_imagen=None,
    intencion_esperada=None,
    accion_esperada=None,
    categoria_esperada=None,
    origen_esperado=None
):
    """Ejecuta una interacción y comprueba los campos principales."""
    respuesta = asistente_con_memoria(
        texto=texto,
        ruta_imagen=ruta_imagen
    )

    verificaciones = []

    if intencion_esperada is not None:
        verificaciones.append(
            respuesta.get("intencion") == intencion_esperada
        )

    if accion_esperada is not None:
        verificaciones.append(
            respuesta.get("accion") == accion_esperada
        )

    if categoria_esperada is not None:
        verificaciones.append(
            respuesta.get("categoria_imagen") == categoria_esperada
        )

    if origen_esperado is not None:
        verificaciones.append(
            respuesta.get("origen_decision") == origen_esperado
        )

    condicion = all(verificaciones) if verificaciones else bool(respuesta)

    registrar_resultado(
        escenario=escenario,
        esperado=(
            f"Intención={intencion_esperada}; "
            f"Acción={accion_esperada}; "
            f"Categoría={categoria_esperada}; "
            f"Origen={origen_esperado}"
        ),
        resultado=(
            f"Intención={respuesta.get('intencion')}; "
            f"Acción={respuesta.get('accion')}; "
            f"Categoría={respuesta.get('categoria_imagen')}; "
            f"Origen={respuesta.get('origen_decision')}"
        ),
        condicion=condicion,
        detalle=respuesta.get("respuesta", "")
    )

    return respuesta

def ejecutar_prueba(
    escenario,
    texto=None,
    ruta_imagen=None,
    intencion_esperada=None,
    accion_esperada=None,
    categoria_esperada=None,
    origen_esperado=None
):
    """Ejecuta una interacción y comprueba los campos principales."""
    respuesta = asistente_con_memoria(
        texto=texto,
        ruta_imagen=ruta_imagen
    )

    verificaciones = []

    if intencion_esperada is not None:
        verificaciones.append(
            respuesta.get("intencion") == intencion_esperada
        )

    if accion_esperada is not None:
        verificaciones.append(
            respuesta.get("accion") == accion_esperada
        )

    if categoria_esperada is not None:
        verificaciones.append(
            respuesta.get("categoria_imagen") == categoria_esperada
        )

    if origen_esperado is not None:
        verificaciones.append(
            respuesta.get("origen_decision") == origen_esperado
        )

    condicion = all(verificaciones) if verificaciones else bool(respuesta)

    registrar_resultado(
        escenario=escenario,
        esperado=(
            f"Intención={intencion_esperada}; "
            f"Acción={accion_esperada}; "
            f"Categoría={categoria_esperada}; "
            f"Origen={origen_esperado}"
        ),
        resultado=(
            f"Intención={respuesta.get('intencion')}; "
            f"Acción={respuesta.get('accion')}; "
            f"Categoría={respuesta.get('categoria_imagen')}; "
            f"Origen={respuesta.get('origen_decision')}"
        ),
        condicion=condicion,
        detalle=respuesta.get("respuesta", "")
    )

    return respuesta


# Los modelos se cargan desde los archivos del respaldo.
modelo_svm = None
modelo_resnet = None

# Memoria de sesión inicial.
if 'memoria_sesion' not in globals():
    memoria_sesion = {
        'contador': 0,
        'ultima_intencion': None,
        'ultimo_tema': None,
        'ultima_categoria_imagen': None,
        'requiere_aclaracion': False,
        'ultimas_interacciones': []
    }
