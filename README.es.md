[English](README.md) | **Español** | [中文](README.zh.md)

# sfoltire

[![CI](https://github.com/jonidimo/sfoltire/actions/workflows/ci.yml/badge.svg)](https://github.com/jonidimo/sfoltire/actions/workflows/ci.yml) [![Release](https://img.shields.io/github/v/release/jonidimo/sfoltire)](https://github.com/jonidimo/sfoltire/releases) [![Licencia](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE) ![rustls, zero OpenSSL](https://img.shields.io/badge/Rust-rustls%20%C2%B7%20zero--OpenSSL-orange?logo=rust) [![Benchmark Dossier](https://img.shields.io/badge/Benchmark%20Dossier-interactive-blue)](https://jonidimo.github.io/sfoltire/)

**Context Gateway** local y compatible con OpenAI, **RAG híbrido de 4 patas** y **Libro de Verdad Bitemporal**, escrito en Rust + PostgreSQL 17 (`pgvector`). Mantiene vivas las sesiones largas de agentes de código y multimodales en una sola GPU de consumo (p. ej. RTX 3090, 24 GB) donde los límites del KV-cache (`106K–131K` tokens) terminan en `HTTP 400 context_length_exceeded`.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ui-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/ui-light.png">
    <img alt="Interfaz web de sfoltire" src="docs/assets/ui-light.png" width="900">
  </picture>
</p>

## Benchmarks destacados

Medido en una RTX 3090 (24 GB) con Qwen4-35B-A3B (TabbyAPI EXL3, 131K ctx) y Qwen3.8-27B (llama.cpp, 106K ctx). Las cifras provienen directamente del dossier.

<p align="center"><img src="docs/assets/benchmarks-hero.svg" alt="B5 overflow 8/8 vs 0/8, B2 peak 29.8K vs 98.9K, B7 4/4 vs 0/4" width="900"></p>

| Suite | Direct | Headroom | **sfoltire** |
| --- | --- | --- | --- |
| **B5** Desborde real (185K crudo > 131K) | `0/8` (HTTP 400) | `0/8` (HTTP 400) | **`8/8`** (pico 41.4K) |
| **B2** Pico de contexto (~65K de código Python) | `98.9K` | `97.8K` | **`29.8K`** (-69.8%) |
| **B1** Tokens totales (código determinista + fuzz + JSON, Qwen4) | suma `59.1K–66.5K` (pico `23.3K–26.5K`, `8/8`) | suma `39.3K–49.3K` (`-25.9%` a `-33.5%`, pico `14.9K–19.0K`, **`0/8 FALLA`** en `xhigh`) | **suma `4.0K–8.0K`** (`-87.7%` a `-93.8%`, pico `1.4K–3.6K`, `8/8` en low/xhigh y Qwen4 off) |
| **B4** Agente real (Pi 1.10.0, `n=1`) | `9/9` | — | **`9/9`** (8/8 unittest + `EP-8841`) |
| **B6** Búsqueda híbrida | FTS `R@1 0.20` | — | **`R@1 0.20 → 0.76` / MRR `0.813`** |
| **B7** Contradicción de contexto obsoleto | `0/4` | `0/4` | **`4/4`** |

### 👉 [**Abrir el dossier interactivo de benchmarks**](https://jonidimo.github.io/sfoltire/) — trilingüe, oscuro/claro, sin CDNs externos

## Arquitectura

```mermaid
flowchart LR
  A["Coding Agent<br/>(Pi / OpenCode / Hermes)"] --> G["sfoltire Gateway<br/>:8083"]
  subgraph S["sfoltire"]
    direction TB
    G --> R["Prefix-Safe ReFold"]
    G --> T["Epistemic Truth Ledger"]
    G --> H["4-Leg Hybrid Search<br/>PostgreSQL 17 + pgvector"]
    G --> M["Media Normalizer"]
  end
  R --> L["Local LLM<br/>(TabbyAPI / llama.cpp / LM Studio / Ollama)"]
  T --> L
  H --> L
  M --> L
```

## Inicio rápido (instalador, Docker o binario nativo)

**Windows 10 / 11 / LTSC (PowerShell)** - el instalador detecta Docker/WSL, PostgreSQL, puertos de LLM locales y harnesses de código, verifica el SHA-256 del release y ofrece un menú numerado (**[1] Instalación Nativa Completa** — PostgreSQL 17 portable + pgvector en `%LOCALAPPDATA%\Programs\sfoltire`, sin Docker y sin privilegios de Administrador; **[2] Stack Docker completo**; binario nativo + bandeja, integración de harnesses, helper WSL2 para LTSC y **[u] Desinstalar**):

```powershell
irm https://raw.githubusercontent.com/jonidimo/sfoltire/main/scripts/install.ps1 | iex
```

Si preferís inspeccionarlo primero:

```powershell
irm https://raw.githubusercontent.com/jonidimo/sfoltire/main/scripts/install.ps1 -OutFile install.ps1
notepad install.ps1
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

**Linux / macOS** - mismo menú (binario en `~/.local/bin`, stack Docker, integración de harnesses):

```bash
curl -fsSL https://raw.githubusercontent.com/jonidimo/sfoltire/main/scripts/install.sh | bash
# inspeccionar primero:
curl -fsSL https://raw.githubusercontent.com/jonidimo/sfoltire/main/scripts/install.sh -o install.sh
less install.sh && bash install.sh
```

**Modo Nativo Completo (cero Docker, cero admin).** En Windows corré el instalador desde un PowerShell normal, sin elevar ( `initdb.exe` rechaza tokens de Administrador) y elegí `[1]`: descarga binarios del release verificados por SHA-256 más el zip portable oficial de PostgreSQL 17.12 de EDB, extrae el pgvector compilado por nuestro propio workflow de release (nunca un `vector.dll` de terceros), inicializa un cluster en `%LOCALAPPDATA%\sfoltire\pgdata` con `--encoding=UTF8 --locale=C` y contraseña generada al azar (re-ejecutar nunca borra datos existentes ni la contraseña del `.env`), configura opcionalmente un embedder local `llama-server`, corre `sfoltire migrate`, instala los accesos del Menú Inicio y lanza la bandeja — que después supervisa el PostgreSQL portable y el embedder y siempre apaga PostgreSQL con `pg_ctl stop -m fast`. En Linux/macOS la ruta nativa instala PostgreSQL 17 + pgvector vía el repositorio apt de PGDG (Debian/Ubuntu) o Homebrew para PostgreSQL con pgvector v0.8.7 compilado desde fuente contra él (macOS; el formula pgvector de Homebrew solo apunta a majors de PostgreSQL más nuevos).

**Desinstalación (1 comando).** Windows: menú `[u]` en `install.ps1`, el acceso **Uninstall sfoltire** del Menú Inicio, o `irm https://raw.githubusercontent.com/jonidimo/sfoltire/main/scripts/uninstall.ps1 | iex` (`-Purge` también borra los datos del usuario). Linux/macOS: menú `[u]`, o `curl -fsSL https://raw.githubusercontent.com/jonidimo/sfoltire/main/scripts/uninstall.sh | bash` (`--purge` borra `~/.sfoltire`). Ambos detienen solo los procesos que inició sfoltire, corren `sfoltire integrate --uninstall --all`, quitan accesos y entradas del PATH, y conservan los datos salvo que confirmes `[y/N]` (default No) o pases `-Purge`/`--purge`.

**Docker Compose (cualquier OS)**

```bash
git clone https://github.com/jonidimo/sfoltire.git
cd sfoltire
cp .env.example .env   # configurá SFOLTIRE_UPSTREAM con tu LLM local
docker compose up -d
```

**PowerShell (Windows, Docker Desktop)**

```powershell
git clone https://github.com/jonidimo/sfoltire.git
cd sfoltire
Copy-Item .env.example .env
docker compose up -d
```

Luego abrí `http://localhost:8083` (interfaz web) y apuntá tu agente de código (`pi`, `opencode`, Hermes, ...) a `http://localhost:8083/v1`. El primer arranque descarga ~2.3 GB de pesos de `bge-m3` (quedan en un volumen de Docker).

> [!IMPORTANT]
> **Conectividad host en Windows + Docker Desktop.** Para que `host.docker.internal` llegue a tu LLM local, activá **"Serve on Local Network"** en LM Studio, o ejecutá `llama-server` / TabbyAPI con `--host 0.0.0.0`, y permití la app en **redes privadas** en el Firewall de Windows.
>
> **¿Laptop modesta?** Corré el LLM en otra máquina: `SFOLTIRE_UPSTREAM=http://<IP-LAN-DEL-LLM>:8080/v1`.

**Binarios nativos:** `.exe` (Windows) y paquetes Linux y macOS en [GitHub Releases](https://github.com/jonidimo/sfoltire/releases). Levantá Postgres + embedder con `docker compose up -d postgres embedder` y luego `sfoltire migrate && sfoltire serve`.

```text
 Cline · Roo Code · OpenCode · Pi · MinAgent · Cherry Studio · Open WebUI
        └──► sfoltire :8083  (gateway de contexto · RAG · ReFold · pizarra)
                └──► Ollama · LM Studio · llama.cpp · TabbyAPI (:8080 / :1234 / :11434)
        apuntá la base URL OpenAI de cada cliente a http://127.0.0.1:8083/v1
```

> **OpenCode + Ollama:** dejá intacto el provider nativo `ollama` de OpenCode y agregá un provider `sfoltire` separado con `baseURL` en `http://127.0.0.1:8083/v1`; pisar el `baseURL` de `ollama` rompe el descubrimiento por `/api/tags` (`UnsupportedPackageError`). Las sesiones abiertas necesitan `/models` una vez para tomar el provider nuevo.
>
> **Ollama devuelve HTTP 400 en chats largos:** su fachada OpenAI usa 4096 tokens por defecto sin importar la ventana del modelo; arrancá `ollama serve` con `OLLAMA_CONTEXT_LENGTH=32768` (o tu ventana real); sfoltire lee el valor vivo desde `/api/ps`.

## Windows sin Docker (Windows 10 LTSC / `.exe` nativo)

Docker Desktop ahora exige Windows 10 22H2 (build 19045) o Windows 11 23H2+, así que en **Windows 10 LTSC 2021** (`21H2`, build `19044`) el instalador muestra *"We've detected that you have an incompatible version of Windows"*, y LTSC no tiene actualización a 22H2. Alternativa nativa:

1. Descargá `sfoltire-windows-x86_64.zip` de [Releases](https://github.com/jonidimo/sfoltire/releases) y descomprimilo, por ejemplo en `C:\sfoltire`.
2. Copiá `.env.example` a `.env` junto a `sfoltire.exe` (se carga solo al arrancar; las variables de entorno reales tienen prioridad).
3. Apuntá `DATABASE_URL` a PostgreSQL 17 con `pgvector` + `pg_trgm`:
   - **Servidor en la LAN (sin instalar nada):** `DATABASE_URL=postgres://<usuario>:<clave>@<IP-LAN>:5433/sfoltire`
   - **PostgreSQL 17 nativo:** instalador de EDB + compilar `pgvector` con Visual Studio C++ y `nmake` (ver el README de pgvector); las migraciones crean las extensiones (el usuario necesita permiso, o corré `CREATE EXTENSION vector; CREATE EXTENSION pg_trgm;` como superusuario en la base y en `template1`).
4. Configurá los endpoints compatibles con OpenAI:
   - `SFOLTIRE_UPSTREAM=http://127.0.0.1:8080/v1` (llama.cpp, LM Studio, Ollama, TabbyAPI, ...)
   - `SFOLTIRE_EMBED_URL=http://127.0.0.1:8082` (por ejemplo `llama-server --embedding`) o `SFOLTIRE_EMBED_DISABLED=true` para arrancar sin la pata vectorial.
   - Sin Docker no existe `host.docker.internal`: usá `127.0.0.1` o la IP de LAN de la máquina.
5. Desde PowerShell (no hagas doble clic en el `.exe`: ahora imprime los comandos y espera Enter):

   ```powershell
   .\sfoltire.exe migrate
   .\sfoltire.exe serve
   ```

6. Abrí `http://127.0.0.1:8083`.
7. Opcional: doble clic en **`sfoltire-tray.exe`** para modo silencioso en segundo plano. Muestra un ícono de bandeja con estado en vivo (verde = online + DB OK, ámbar = arrancando/degradado, rojo = detenido), supervisa `sfoltire.exe serve` sin dejar procesos huérfanos, y su menú contextual ofrece `Open Web UI`, `Run Doctor`, logs/`.env`, instalar/quitar accesos del Menú Inicio y el toggle **Start with Windows**.

`ffmpeg` en el `PATH` solo hace falta para entradas de video. Si PostgreSQL, el LLM o el embedder están en otra máquina, apuntá las tres URLs a ese host y abrí los puertos `5433`, `8080` y `8082` en su firewall.

## Imagen Docker precompilada y primer arranque

`docker compose up -d` baja `ghcr.io/jonidimo/sfoltire:latest` (publicada en cada release `v*`) en lugar de compilar Rust en tu máquina. Para compilar desde este checkout, comentá `image:` y descomentá `build: .` en `docker-compose.yml`.

```bash
sfoltire doctor   # solo lectura: DB + pgvector/pg_trgm, embedder, upstream, docker/ffmpeg
sfoltire init     # asistente interactivo, escribe .env (solo con TTY)
sfoltire integrate # conecta MCP + Agent Skill en los harnesses detectados
```

`doctor` sale con `0` si está todo listo, `1` con advertencias (por ejemplo falta `ffmpeg` o el embedder es opcional) y `2` si PostgreSQL no es alcanzable. Nunca imprime claves: la URL de la base se muestra enmascarada.

`init` detecta los puertos locales de Postgres, embedder y LLM, y ofrece cuatro topologías:

| # | Topología | Qué corre dónde |
| --- | --- | --- |
| 1 | Todo local | Postgres + embedder + LLM en esta máquina |
| 2 | Memoria local + LLM en LAN | Postgres y embedder locales, LLM en la LAN |
| 3 | Cliente liviano LAN | Postgres + embedder + LLM en un host de la LAN (cliente sin instalación) |
| 4 | Mínimo / sin embedder | Postgres y LLM locales, `SFOLTIRE_EMBED_DISABLED=true` |

La topología 3 es el camino sin instalación: una laptop usa un servidor de la LAN sin instalar PostgreSQL, embedder ni modelo localmente. `init` se niega a correr sin TTY; `serve` y `mcp` nunca piden input.

### Conectar tu harness de código: `sfoltire integrate`

```bash
sfoltire integrate                          # menú numerado de harnesses detectados
sfoltire integrate --all                     # todos los detectados
sfoltire integrate --harness opencode --dry-run
sfoltire integrate --uninstall               # quita solo las entradas de sfoltire
```

Detecta OpenCode, Claude Code, Pi, Hermes, Antigravity, Cursor, LM Studio y un MinAgent local al proyecto (`.minagent/mcp.json`) en sus directorios de configuración estándar, instala el Agent Skill portable en `~/.agents/skills/sfoltire/SKILL.md` para pi/opencode (el mismo `skills/sfoltire/SKILL.md` del repo, embebido en el binario; `--no-skill` lo omite) y fusiona el servidor MCP de sfoltire (`sfoltire mcp`, con `cwd` fijado al directorio del binario) en la configuración de cada harness sin pisar otros providers ni servidores MCP. Todo archivo modificado se respalda antes a `<archivo>.bak`; la edición es quirúrgica — solo se agrega o refresca la entrada `sfoltire`, así que los comentarios, las claves ajenas, el formato y cualquier campo extra que ya tuviera esa entrada (`environment`, `timeout`, ...) se conservan. Para Pi imprime el snippet de provider `http://127.0.0.1:8083/v1` (más el fallback CLI `sfoltire query`). Para OpenCode imprime un bloque de provider `sfoltire` listo para copiar con esa misma URL y advierte que no se debe tocar el provider nativo `ollama`. Para Hermes imprime un snippet YAML no destructivo que lo enruta por sfoltire y sube/desactiva la compactación interna de Hermes para que los dos compresores no peleen. `--dry-run` muestra lo que cambiaría, `--uninstall` quita solo las entradas de sfoltire, y nunca pregunta si stdin no es una TTY.

> **Windows 10 LTSC + Docker:** Docker Desktop no se instala en LTSC 2021. Usá WSL2 con Docker Engine dentro de la distro (corré `docker compose up -d` desde el repo montado), o el camino nativo `.exe` de arriba. La opción `[4]` de `scripts/install.ps1` automatiza WSL2 + Ubuntu 24.04 + Docker Engine.

## Comparación con el ecosistema

| Capa | Ejemplos | Cómo funciona | Relación |
| --- | --- | --- | --- |
| Filtro CLI | `RTK` | Filtra la salida de comandos antes de que llegue al agente | Complementario |
| Plugins MCP | `Context Mode`, `LeanCTX` | Herramientas/hooks del lado del agente que este debe adoptar | Otra capa |
| Gateway HTTP transparente | `Headroom` | Proxy compatible con OpenAI sin plugins | Misma capa |
| Gateway HTTP transparente | **`sfoltire`** | Mismo modelo de proxy, afinado para GPUs locales de 24 GB: preservación del prefijo KV bajo el watermark, rescate multimedia local, pizarra epistémica en PostgreSQL 17 | — |

## Limitaciones honestas y hoja de ruta v0.2

- **Top-K, no conteo global:** la búsqueda híbrida devuelve los fragmentos más relevantes; el conteo/agregación exhaustivo (SQL / map-reduce) está previsto para v0.2.
- **Registro de eventos anti-bucle** para detectar y cortar bucles de agentes.
- **Benchmarks externos:** `LongMemEval`, `NoLiMa`, `RULER`.
- **Plegado de audio opcional.**
- Requiere PostgreSQL 17 + `pgvector` y un endpoint de embeddings compatible con OpenAI. El resultado `B4` es una sola corrida (`n=1`).

## Capas de la arquitectura

1. **Transporte y decodificación restringida:** passthrough HTTP/SSE byte a byte; respeta `response_format`, `tools` y gramáticas GBNF.
2. **ReFold con estado y memoria:** plegado priorizado por errores sobre el watermark, normalización de imágenes 4K y keyframes de video, recuperación RRF de 4 patas + Personalized PageRank.
3. **Validación de esquemas en la app:** Pydantic / Zod / Serde viven en tu aplicación; el proxy no inyecta rechazos 4xx.
4. **Ejecución y verdad epistémica:** tests, diagnósticos `tree-sitter` y un libro bitemporal (`VERIFIED_TRUE` / `FALSIFIED` / `CLAIMED` / `STALE`).

## Resiliencia de streaming

`SFOLTIRE_STREAM_IDLE_TIMEOUT_SECS` (`120`, `0` = desactivado) es el watchdog de inactividad por chunk del SSE: si el upstream se detiene, el stream se cierra con un chunk sintético `finish_reason: "length"` y `[DONE]`, nunca con `stop`. `SFOLTIRE_LOOP_MAX_REASONING_CHARS` (`32000`, `0` = ilimitado) limita el razonamiento desbocado cuando `loop_break` está activo; en Ollama/LM Studio de un solo puerto se usa el detector léxico puro (sin embedder) para evitar contención.

## Servidor MCP (8 herramientas)

`sfoltire mcp` (stdio): `recall_memory`, `search_hybrid`, `list_projects`, `upsert_project`, `truth_query`, `report_fact`, `blackboard_stats`, `code_inspect`.

## Pruebas

```bash
cargo fmt --all -- --check
cargo test --workspace -- --test-threads=8
```

## Más información

La referencia técnica completa (API, MCP, variables de entorno, tablas de benchmark detalladas) está en [README.md](README.md) (inglés) y en el [dossier interactivo](https://jonidimo.github.io/sfoltire/), que es trilingüe.
