"""
main_codif.py — Pipeline de codificación masiva de respuestas abiertas con LLMs.
Procesa comentarios de encuestas y los clasifica automáticamente mediante IA.
"""

import os
import json
import time
import logging
import requests
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('LLM-CODIFICATION')

# ─── Configuración desde variables de entorno ─────────────────
TOKEN_REFRESH_EVERY = 50

AUTH_URL     = os.getenv("API_AUTH_URL")
APP_ID       = os.getenv("APP_ID")
API_USER     = os.getenv("API_USER")
API_BASE_URL = os.getenv("API_BASE_URL")
PROVIDER     = os.getenv("PROVIDER")
PROMPT_ID    = os.getenv("PROMPT_ID")
MODEL_TYPE   = os.getenv("MODEL_TYPE", "AZURE_OPENAI")
LLM_MODEL_ID = os.getenv("LLM_MODEL_ID")
ORG_NAME     = os.getenv("ORG_NAME", "MyOrganization")
PROJECT_NAME = os.getenv("PROJECT_NAME", "text_classification")

AUTH_HEADERS = {
    'x-application-id': APP_ID,
    'Content-Type': 'application/json'
}


# ─── Auth ──────────────────────────────────────────────────────
def get_token() -> str:
    payload = json.dumps({"name": API_USER})
    try:
        response = requests.post(AUTH_URL, headers=AUTH_HEADERS, data=payload)
        if response.status_code == 200:
            return response.text
        logger.error("Error recuperando token. Status: %s", response.status_code)
        exit()
    except Exception as exc:
        logger.error("Error de conexión: %s", exc)
        exit()


# ─── Payload LLM ───────────────────────────────────────────────
def get_payload(comentario: str) -> str:
    return json.dumps({
        "data": {"comment": comentario},
        "llmConfig": {
            "modelType": MODEL_TYPE,
            "llmModelId": LLM_MODEL_ID,
            "tuningParameters": {
                "temperature": 0,
                "responseFormat": "json_object"
            }
        },
        "observabilityMetadata": {
            "feature": "classification",
            "organization": ORG_NAME,
            "project": PROJECT_NAME
        }
    })


# ─── Extracción de códigos de la respuesta IA ─────────────────
def extraer_codigos(response_text: str) -> str:
    try:
        data = json.loads(response_text)
        codigos = data.get("codigos", ["24"])
        codigos_limpios = sorted(
            set(str(c).strip() for c in codigos if str(c).strip()),
            key=lambda x: int(x) if x.isdigit() else 99
        )
        return ", ".join(codigos_limpios)
    except Exception:
        return "24"


# ─── Proceso principal ─────────────────────────────────────────
def main_process():
    with open("config/launch.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    path_input  = config['path_input']
    file_name   = config['file_name']
    path_output = config['path_output']
    sheet_name  = config.get('sheet_name', 'Sheet1')
    text_column = config.get('text_column', 'COMMENT')
    id_column   = config.get('id_column', 'ID')

    url = f"{API_BASE_URL}/prompt/{PROVIDER}/{PROMPT_ID}/execute"

    logger.info("🚀 Lanzando codificación masiva. Archivo: %s", file_name)

    df = pd.read_excel(f"{path_input}/{file_name}", sheet_name=sheet_name)

    resultados  = []
    errores_list = []
    token   = get_token()
    headers = {'Content-Type': 'application/json', 'Authorization': token}

    numtotal = len(df)
    start    = time.time()

    for contador, (_, row) in enumerate(df.iterrows(), start=1):

        # Refresco periódico de token
        if contador % TOKEN_REFRESH_EVERY == 0:
            token = get_token()
            headers['Authorization'] = token

        comentario_raw = str(row[text_column]).strip() if pd.notna(row[text_column]) else ""

        print(f"\nRegistro {contador} de {numtotal}")
        print(f"ID: {row[id_column]} | Comentario: {comentario_raw[:100]}")

        # Filtro de optimización — evitar llamadas innecesarias a la API
        if not comentario_raw or comentario_raw.upper() in ["NO", ".", "NS/NC", "-", "NAN"]:
            coded = "24"
            print(f"⏩ Omitido (vacío/corto) → código: {coded}")
            resultados.append({**row.to_dict(), 'CODED': coded})
            continue

        payload    = get_payload(comentario_raw)
        start1     = time.time()
        exito      = False
        response_text = '{"codigos": ["24"]}'

        # Sistema de reintentos con backoff
        for intento in range(1, 6):
            try:
                response = requests.post(url, headers=headers, data=payload, timeout=30)
                if response.status_code == 200:
                    response_text = response.text
                    exito = True
                    break
                logger.error("Intento %d - Status %d: %s", intento, response.status_code, response.text)
                time.sleep(2)
            except Exception as exc:
                logger.error("Intento %d - Excepción: %s", intento, exc)
                time.sleep(2)

        if not exito:
            errores_list.append(row.to_dict())

        coded       = extraer_codigos(response_text)
        elapsed_ms  = (time.time() - start1) * 1000
        print(f"🤖 CODED: {coded} ({elapsed_ms:,.0f} ms)")
        resultados.append({**row.to_dict(), 'CODED': coded})

    # ─── Guardado de entregables ───────────────────────────────
    os.makedirs(path_output, exist_ok=True)
    df_resultado = pd.DataFrame(resultados)

    # Entregable 1 — Log Maestro
    output_file = f'{path_output}/OUTPUT_LOG_MAESTRO.xlsx'
    df_resultado.to_excel(output_file, index=False)
    logger.info("💾 Log Maestro guardado: %s", output_file)

    # Entregable 2 — Base Aplanada para tabulación multi-etiqueta
    registros_aplanados = []
    for _, row in df_resultado.iterrows():
        codigos_lista = [c.strip() for c in str(row['CODED']).split(',') if c.strip()]
        for cod in codigos_lista:
            nuevo = row.to_dict()
            nuevo['CODED'] = int(cod) if cod.isdigit() else cod
            registros_aplanados.append(nuevo)

    df_aplanado = pd.DataFrame(registros_aplanados)
    output_aplanado = f'{path_output}/OUTPUT_APLANADO.xlsx'
    df_aplanado.to_excel(output_aplanado, index=False)
    logger.info("💾 Base Aplanada guardada: %s", output_aplanado)

    # Entregable 3 — Errores
    if errores_list:
        pd.DataFrame(errores_list).to_excel(f'{path_output}/errores.xlsx', index=False)
        logger.warning("⚠️ %d registros con error guardados.", len(errores_list))

    elapsed = time.time() - start
    logger.info(
        "🏁 Proceso completo. Tiempo: %dh %dmin %.2fs",
        int(elapsed // 3600), int((elapsed % 3600) // 60), elapsed % 60
    )


if __name__ == "__main__":
    main_process()