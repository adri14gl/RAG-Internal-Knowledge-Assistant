# Chatbot RAG sobre documentación interna

Aplicación de línea de comandos que responde preguntas en español sobre la
documentación interna de una empresa ficticia. El proyecto combina LangChain y
OpenAI para implementar un flujo de **Retrieval-Augmented Generation (RAG)**:
los documentos se dividen en fragmentos, se indexan mediante embeddings y se
recuperan antes de generar cada respuesta.

Los documentos de NovaCore Solutions incluidos en `documents/` son ficticios y
se utilizan únicamente como base de conocimiento de demostración.

## Funcionalidades

- Carga automática de documentos Markdown desde `documents/`.
- División de texto con `RecursiveCharacterTextSplitter`.
- Embeddings `text-embedding-3-small` y almacenamiento vectorial en memoria.
- Recuperación de los fragmentos más relevantes para cada consulta.
- Muestra las fuentes de los fragmentos recuperados junto a la respuesta.
- Generación de respuestas con `gpt-4.1`, restringidas al contexto recuperado.
- Historial conversacional durante la ejecución de la aplicación.

## Arquitectura

```text
Pregunta del usuario
      |
      v
Embeddings de la consulta -> Búsqueda por similitud
                          |
                          v
          Contexto recuperado + historial conversacional
                          |
                          v
                  ChatGPT genera la respuesta
```

El flujo de carga se ejecuta al iniciar la aplicación: cada archivo `*.md` se
lee, se divide en fragmentos de 800 caracteres con un solapamiento de 120 y se
añade a un `InMemoryVectorStore`.

## Estructura del proyecto

```text
.
├── core/
│   ├── chatbot.py       # Historial, prompt y llamadas al modelo
│   └── rag_system.py    # Carga, fragmentación, embeddings y retrieval
├── documents/
│   ├── documento1.md     # Información general de la empresa ficticia
│   └── documento2.md     # Políticas y procedimientos ficticios
├── .env.example          # Plantilla de configuración
├── .gitignore
├── main.py               # Interfaz de línea de comandos
├── requirements.txt
└── README.md
```

## Requisitos

- Python 3.10 o posterior.
- Una clave válida de la API de OpenAI.
- Conexión a Internet para generar embeddings y respuestas.

## Instalación

1. Crea un entorno virtual:

  ```bash
  python -m venv .venv
  ```

2. Actívalo:

  ```powershell
  # Windows PowerShell
  .\.venv\Scripts\Activate.ps1
  ```

  ```bash
  # macOS y Linux
  source .venv/bin/activate
  ```

3. Instala las dependencias:

  ```bash
  python -m pip install -r requirements.txt
  ```

4. Crea la configuración local a partir de la plantilla:

  ```powershell
  # Windows PowerShell
  Copy-Item .env.example .env
  ```

  ```bash
  # macOS y Linux
  cp .env.example .env
  ```

  Abre `.env` y define tu clave:

  ```dotenv
  OPENAI_API_KEY=tu_clave_de_openai
  ```

  El archivo `.env` está excluido por `.gitignore` y no debe subirse al
  repositorio.

## Uso

Ejecuta la aplicación desde la raíz del proyecto:

```bash
python main.py
```

Escribe una pregunta sobre la documentación. Para cerrar la sesión utiliza
`/salir`, `quit` o `Ctrl+C`.

## Pruebas

Instala las dependencias de desarrollo y ejecuta las pruebas sin llamar a
OpenAI:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

La suite comprueba que el chatbot conserva el contexto recuperado y muestra
las fuentes asociadas.

## Configuración

La variable de entorno necesaria es:

| Variable | Descripción |
| --- | --- |
| `OPENAI_API_KEY` | Clave utilizada por los embeddings y el modelo de chat de OpenAI. |

El modelo de chat se configura en `core/chatbot.py` y el modelo de embeddings,
el tamaño de fragmento y el número de resultados recuperados se configuran en
`core/rag_system.py`.

## Limitaciones conocidas

- El índice vectorial se mantiene únicamente en memoria y se reconstruye en
  cada ejecución.
- Solo se cargan archivos Markdown situados directamente en `documents/`.
- El historial de conversación se pierde al cerrar el programa.
- Cada consulta puede realizar llamadas a la API de OpenAI y generar costes.
- No se incluyen autenticación, persistencia, evaluación automática ni
  observabilidad para un entorno de producción.

No introduzcas documentos confidenciales, datos personales, credenciales ni
información propietaria en este ejemplo sin revisar antes las condiciones de
uso y privacidad del proveedor de IA.

## Licencia

Este repositorio no incluye todavía un archivo de licencia. Añade la licencia
que corresponda antes de reutilizar el código en otros proyectos.
