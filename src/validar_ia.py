"""
validar_ia.py — Framework de validación cruzada Humano vs IA.
Evalúa la calidad del modelo mediante métricas F1-Score, Jaccard, Precisión y Recall.
"""

import os
import json
import time
import requests
import pandas as pd
from datetime import datetime

# ─── Configuración desde variables de entorno ─────────────────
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

TOKEN_REFRESH_EVERY = 50

with open("config/launch.json", "r", encoding="utf-8") as f:
    config     = json.load(f)
    path_input  = config['path_input']
    file_name   = config['file_name']
    path_output = config['path_output']
    sheet_name  = config.get('sheet_name', 'Sheet1')
    text_column = config.get('text_column', 'COMMENT')
    human_col   = config.get('human_column', 'CODED_HUMAN')


# ─── Auth ──────────────────────────────────────────────────────
def get_token() -> str:
    payload = json.dumps({"name": API_USER})
    try:
        response = requests.post(AUTH_URL, headers=AUTH_HEADERS, data=payload)
        if response.status_code == 200:
            return response.text
        print(f"Error token. Status: {response.status_code}")
        return ""
    except requests.exceptions.RequestException as e:
        return f"Error de conexión: {e}"


# ─── Helpers de métricas ───────────────────────────────────────
def parse_codes(raw) -> frozenset:
    """Convierte cualquier representación de códigos en frozenset de strings."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return frozenset()
    if isinstance(raw, (int, float)):
        return frozenset({str(int(raw))})
    s = str(raw).replace(".0", "").strip()
    if not s or s.lower() == "nan":
        return frozenset()
    return frozenset(c.strip() for c in s.replace(";", ",").split(",") if c.strip())


def extraer_codigos_ia(response_text: str) -> str:
    try:
        data = json.loads(response_text)
        codigos = data.get("codigos", ["24"])
        limpios = sorted(
            set(str(c).strip() for c in codigos if str(c).strip()),
            key=lambda x: int(x) if x.isdigit() else 99
        )
        return ", ".join(limpios)
    except Exception:
        return "24"


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def f1_metrics(a: frozenset, b: frozenset):
    prec = len(a & b) / len(b) if b else 0.0
    rec  = len(a & b) / len(a) if a else 0.0
    f1v  = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1v


# ─── Proceso de validación ─────────────────────────────────────
def main():
    archivo_entrada = f"{path_input}/{file_name}"
    print(f"📂 Cargando: {archivo_entrada}")
    df = pd.read_excel(archivo_entrada, sheet_name=sheet_name)

    if human_col not in df.columns:
        raise ValueError(f"El Excel no contiene la columna '{human_col}'.")

    numtotal = len(df)
    print(f"   → {numtotal} registros cargados\n")

    url     = f"{API_BASE_URL}/prompt/{PROVIDER}/{PROMPT_ID}/execute"
    token   = get_token()
    headers = {'Content-Type': 'application/json', 'Authorization': token}

    resultados = []
    errores    = []
    start      = time.time()

    for contador, (_, row) in enumerate(df.iterrows(), start=1):

        if contador % TOKEN_REFRESH_EVERY == 0:
            token = get_token()
            headers['Authorization'] = token

        comentario = str(row[text_column]).strip() if pd.notna(row[text_column]) else "nan"

        payload = json.dumps({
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
                "feature": "validation",
                "organization": ORG_NAME,
                "project": PROJECT_NAME
            }
        })

        response_text = '{"codigos": ["24"]}'
        exito = False
        for intento in range(1, 4):
            try:
                resp = requests.post(url, headers=headers, data=payload, timeout=20)
                if resp.status_code == 200:
                    response_text = resp.text
                    exito = True
                    break
                time.sleep(2)
            except Exception:
                time.sleep(2)

        if not exito:
            errores.append({"ID": row.get("ID", ""), "COMMENT": comentario})

        ia_str  = extraer_codigos_ia(response_text)
        ia_set  = parse_codes(ia_str)
        hum_set = parse_codes(row.get(human_col, ''))

        em           = ia_set == hum_set
        jacc         = jaccard(hum_set, ia_set)
        prec, rec, f1v = f1_metrics(hum_set, ia_set)
        hum_str      = ", ".join(sorted(hum_set, key=lambda x: int(x) if x.isdigit() else 99))
        marca        = "✅" if em else ("🟡" if jacc >= 0.5 else "❌")

        print(f"[{contador:>3}/{numtotal}] {marca}  Humano: {hum_str or '–':12} | IA: {ia_str or '–':12} | Jaccard: {jacc:.2f}")

        resultados.append({
            'ID'           : row.get("ID", ""),
            'COMMENT'      : comentario,
            'CODED_HUMAN'  : hum_str,
            'CODED_IA'     : ia_str,
            'EXACT_MATCH'  : em,
            'JACCARD'      : round(jacc, 4),
            'PRECISION'    : round(prec, 4),
            'RECALL'       : round(rec, 4),
            'F1'           : round(f1v, 4),
        })

    # ─── Métricas globales ─────────────────────────────────────
    df_res      = pd.DataFrame(resultados)
    n           = len(df_res)
    exact_pct   = df_res['EXACT_MATCH'].sum() / n * 100
    jaccard_avg = df_res['JACCARD'].mean()    * 100
    f1_avg      = df_res['F1'].mean()         * 100
    prec_avg    = df_res['PRECISION'].mean()  * 100
    rec_avg     = df_res['RECALL'].mean()     * 100
    elapsed     = time.time() - start

    print(f"\n{'='*55}")
    print(f"  MÉTRICAS DE VALIDACIÓN  ({n} registros, {elapsed/60:.1f} min)")
    print(f"{'='*55}")
    print(f"  Exact Match    : {exact_pct:.1f}%  ({int(df_res['EXACT_MATCH'].sum())}/{n})")
    print(f"  Jaccard medio  : {jaccard_avg:.1f}%")
    print(f"  Precisión media: {prec_avg:.1f}%")
    print(f"  Recall medio   : {rec_avg:.1f}%")
    print(f"  F1 medio       : {f1_avg:.1f}%  ← métrica principal")
    print(f"  Errores red    : {len(errores)}")
    print(f"{'='*55}")

    # ─── Guardar Excel ─────────────────────────────────────────
    os.makedirs(path_output, exist_ok=True)
    ts             = datetime.now().strftime("%Y%m%d_%H%M%S")
    archivo_salida = f"{path_output}/Validacion_IA_{ts}.xlsx"

    df_metricas = pd.DataFrame([
        ('Exact Match',   round(exact_pct,   2), 'Sets de códigos idénticos'),
        ('Jaccard medio', round(jaccard_avg, 2), 'Intersección / unión de sets'),
        ('Precisión',     round(prec_avg,    2), 'De los códigos IA, % que coinciden con humano'),
        ('Recall',        round(rec_avg,     2), 'De los códigos humano, % que detecta la IA'),
        ('F1 medio',      round(f1_avg,      2), 'Media armónica Precisión-Recall (métrica principal)'),
    ], columns=['Métrica', 'Valor (%)', 'Descripción'])

    with pd.ExcelWriter(archivo_salida, engine='openpyxl') as writer:
        df_res.to_excel(writer, sheet_name='Detalle', index=False)
        df_metricas.to_excel(writer, sheet_name='Métricas', index=False)
        if errores:
            pd.DataFrame(errores).to_excel(writer, sheet_name='Errores', index=False)

    print(f"\n✅ Guardado en: {archivo_salida}")


if __name__ == "__main__":
    main()