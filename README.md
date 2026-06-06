# 🤖 LLM Text Classification & Validation Pipeline

Pipeline de codificación automática de respuestas abiertas de encuestas 
mediante LLMs, con framework de validación cruzada Humano vs IA.

Desarrollado durante prácticas profesionales en empresa del sector 
investigación de mercados (cliente confidencial).

## ⚙️ Stack técnico

- **LLM:** Azure OpenAI via API REST con Prompt Engineering
- **Observabilidad:** LLMOps con Langfuse
- **Procesamiento:** Python, Pandas
- **Validación:** F1-Score, Jaccard, Precisión, Recall
- **Output:** Excel multi-hoja (log maestro + base aplanada)

## 🏗️ Arquitectura

src/
├── main_codif.py   → codificación masiva con reintentos y refresco de token
└── validar_ia.py   → validación cruzada Humano vs IA con métricas
config/
└── launch.json     → configuración de rutas y columnas

## 🚀 Funcionalidades

- Codificación masiva de texto libre mediante LLMs (Azure OpenAI)
- Sistema de reintentos automáticos con backoff (hasta 5 intentos)
- Refresco periódico de token de autenticación
- Filtros de optimización para evitar llamadas innecesarias a la API
- Soporte multi-etiqueta con aplanado automático para tabulación
- Framework de validación con métricas: F1-Score, Jaccard, Precisión, Recall
- Exportación de resultados en Excel multi-hoja

## 📋 Instalación

# 1. Clonar el repositorio
git clone https://github.com/tu-usuario/llm-text-classification.git

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Configurar variables de entorno
cp .env.example .env
# Edita .env con tus credenciales

# 4. Configurar rutas y columnas
# Edita config/launch.json

# 5. Ejecutar codificación
python src/main_codif.py

# 6. Ejecutar validación
python src/validar_ia.py

## ⚠️ Nota

Las credenciales y URLs de la API son confidenciales.
Usa .env.example como plantilla.