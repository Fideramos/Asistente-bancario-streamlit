# Asistente Bancario Inteligente Multimodal — Streamlit

## Archivos
- `app.py`: interfaz Streamlit y carga de los modelos.
- `requirements.txt`: dependencias.
- Los dos modelos y dos módulos Python originales del proyecto.

## Publicación con Streamlit Community Cloud
1. Crear una cuenta en GitHub y un repositorio nuevo.
2. Subir los archivos de esta carpeta al repositorio, conservando sus nombres.
3. Entrar a https://share.streamlit.io/ e iniciar sesión con GitHub.
4. Elegir **Create app**, seleccionar el repositorio y la rama, y poner `app.py` como archivo principal.
5. Desplegar y esperar la instalación.

**Nota sobre el modelo de 95 MB:** GitHub limita los archivos individuales subidos desde el navegador a 25 MB. Para el archivo `.keras`, será necesario Git LFS o una vía de carga compatible; no se debe renombrar ni dividir el modelo. Si la cuenta/flujo de Streamlit no puede acceder al archivo LFS, habrá que alojar el modelo en almacenamiento compatible y adaptar la descarga. Antes de publicar, revisar la cuota gratuita y las condiciones vigentes de Streamlit Community Cloud.

No publiques datos bancarios reales, credenciales, NIP ni imágenes de clientes. El Space/app público puede exponer el código y los archivos del repositorio.
