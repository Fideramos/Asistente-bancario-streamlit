---
title: Asistente Bancario Inteligente Multimodal
emoji: 🏦
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.23.3
app_file: app.py
pinned: false
---

# Asistente Bancario Inteligente Multimodal

## Contenido del Space

Este Space ejecuta la interfaz Gradio y carga los modelos ya entrenados. No realiza entrenamiento.

Archivos requeridos:
- `app.py`
- `requirements.txt`
- `modulo_asistente_bancario.py`
- `funciones_integracion_asistente.py`
- `modelo_intenciones_svm_v2.joblib`
- `resnet50_bancario_avance3.keras`

## Publicación

1. Crea un Space nuevo en Hugging Face y selecciona **Gradio**.
2. Sube todos los archivos listados arriba, conservando exactamente sus nombres.
3. Espera a que termine la construcción. La primera carga puede tardar por TensorFlow y el modelo visual.
4. Prueba consultas de texto, tarjeta bancaria, documento bancario y captura de banca digital (debe rechazar esta última).
5. Abre la URL pública en una ventana privada y repite las pruebas.

El modelo `.keras` pesa aproximadamente 95 MB; si la carga por navegador falla, utiliza Git LFS o la carga de archivos grandes de Hugging Face. No subas credenciales, secretos ni imágenes bancarias reales.

La aplicación es una demostración académica y no realiza operaciones bancarias ni valida autenticidad de documentos. La URL pública depende de que el Space permanezca publicado y de las condiciones de Hugging Face.
