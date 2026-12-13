#!/usr/bin/env bash
# Helper de acceso a la DB de sfoltire SIN escribir secretos en disco.
# Deriva DATABASE_URL del entorno del proceso gateway en ejecución.
# Uso:
#   scripts/db.sh                 # psql interactivo
#   scripts/db.sh -c "SELECT 1"   # query puntual
set -euo pipefail

PID="$(pgrep -f 'sfoltire serve' | head -1 || true)"
if [[ -z "$PID" ]]; then
  echo "error: no hay proceso 'sfoltire serve' corriendo" >&2
  exit 1
fi

URL="$(tr '\0' '\n' < "/proc/$PID/environ" | grep '^DATABASE_URL=' | cut -d= -f2-)"
if [[ -z "$URL" ]]; then
  echo "error: DATABASE_URL no está en el entorno del gateway (PID $PID)" >&2
  exit 1
fi

export PGPASSWORD
PGPASSWORD="$(sed -E 's#^postgres://[^:]+:([^@]+)@.*#\1#' <<<"$URL")"

HOST="$(sed -E 's#^postgres://[^@]+@([^:/]+).*#\1#' <<<"$URL")"
PORT="$(sed -E 's#^postgres://[^@]+@[^:]+:([0-9]+).*#\1#' <<<"$URL")"
USER="$(sed -E 's#^postgres://([^:]+):.*#\1#' <<<"$URL")"
DB="$(sed -E 's#^postgres://[^@]+@[^/]+/([^?]+).*#\1#' <<<"$URL")"

exec psql -h "$HOST" -p "$PORT" -U "$USER" -d "$DB" "$@"