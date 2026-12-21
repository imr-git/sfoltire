#!/usr/bin/env bash
# Unit tests for the pure helpers of scripts/install.sh (no bats dependency).
# Sources install.sh with SFOLTIRE_NO_MAIN=1. Exit 1 on any failure.
set -u
FAILURES=0

check() { # check NAME CONDITION(0/1 via $@ as string result of test)
  local name=$1 result=$2
  if [ "$result" = "ok" ]; then
    printf '[ok] %s\n' "$name"
  else
    printf '[fail] %s\n' "$name"
    FAILURES=$((FAILURES + 1))
  fi
}

TMP_HOME="$(mktemp -d "${TMPDIR:-/tmp}/sfoltire-install-sh-tests.XXXXXX")"
trap 'rm -rf "$TMP_HOME"' EXIT
export HOME="$TMP_HOME"
export SFOLTIRE_NO_MAIN=1

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
. "$SCRIPT_DIR/../install.sh"
set +e

# pg_major_of / pg_is_17
[ "$(pg_major_of 'psql (PostgreSQL) 17.4 (Debian 17.4-1.pgdg12+1)')" = "17" ] && check "pg_major_of extracts 17" ok || check "pg_major_of extracts 17" fail
[ "$(pg_major_of 'psql (PostgreSQL) 16.2')" = "16" ] && check "pg_major_of extracts 16" ok || check "pg_major_of extracts 16" fail
[ -z "$(pg_major_of 'nonsense')" ] && check "pg_major_of garbage is empty" ok || check "pg_major_of garbage is empty" fail
pg_is_17 'psql (PostgreSQL) 17.12' && check "pg_is_17 true for 17" ok || check "pg_is_17 true for 17" fail
pg_is_17 'psql (PostgreSQL) 16.9' && check "pg_is_17 false for 16" fail || check "pg_is_17 false for 16" ok

# pgdg_repo_line
pgdg_repo_line noble | grep -q 'noble-pgdg main' && check "pgdg noble" ok || check "pgdg noble" fail
pgdg_repo_line jammy | grep -q 'jammy-pgdg main' && check "pgdg jammy" ok || check "pgdg jammy" fail
pgdg_repo_line bookworm | grep -q 'bookworm-pgdg main' && check "pgdg bookworm" ok || check "pgdg bookworm" fail
pgdg_repo_line trixie | grep -q 'trixie-pgdg main' && check "pgdg trixie" ok || check "pgdg trixie" fail
[ -z "$(pgdg_repo_line unknown-distro)" ] && check "pgdg unknown is empty" ok || check "pgdg unknown is empty" fail

# generate_pg_password
GEN_PW="$(generate_pg_password || true)"
case "$GEN_PW" in
  *[!A-Za-z0-9]*|"") check "generate_pg_password 24 alnum" fail ;;
  *) [ "${#GEN_PW}" -eq 24 ] && check "generate_pg_password 24 alnum" ok || check "generate_pg_password 24 alnum" fail ;;
esac

# pg_port_from_url
[ "$(pg_port_from_url 'postgres://sfoltire:pw@127.0.0.1:5433/sfoltire' 5432)" = "5433" ] && check "port from url" ok || check "port from url" fail
[ "$(pg_port_from_url 'postgres://sfoltire:pw@127.0.0.1/sfoltire' 5432)" = "5432" ] && check "port default when absent" ok || check "port default when absent" fail
[ "$(pg_port_from_url 'postgres://sfoltire:pw@[::1]:5433/sfoltire' 5432)" = "5433" ] && check "port from ipv6 url" ok || check "port from ipv6 url" fail
[ "$(pg_port_from_url 'nonsense' 5433)" = "5433" ] && check "port default on garbage" ok || check "port default on garbage" fail

# pg_password_from_url
[ "$(pg_password_from_url 'postgres://sfoltire:p%40ss@127.0.0.1:5433/sfoltire')" = 'p@ss' ] && check "password url-decoded" ok || check "password url-decoded" fail
[ -z "$(pg_password_from_url 'postgres://sfoltire@127.0.0.1/sfoltire')" ] && check "password empty when absent" ok || check "password empty when absent" fail

# urlencode_component / sql_literal
[ "$(urlencode_component 'a@b:c/d e')" = 'a%40b%3Ac%2Fd%20e' ] && check "urlencode_component" ok || check "urlencode_component" fail
[ "$(sql_literal "o'brien")" = "'o''brien'" ] && check "sql_literal doubles quotes" ok || check "sql_literal doubles quotes" fail

# env_value_of (last wins, quotes stripped)
ENV_FILE="$TMP_HOME/.env"
printf '%s\n' 'DATABASE_URL=postgres://old:old@127.0.0.1:5432/old' 'DATABASE_URL="postgres://sfoltire:pw@127.0.0.1:5433/sfoltire"' >"$ENV_FILE"
[ "$(env_value_of "$ENV_FILE" DATABASE_URL)" = 'postgres://sfoltire:pw@127.0.0.1:5433/sfoltire' ] && check "env_value_of last wins unquoted" ok || check "env_value_of last wins unquoted" fail
[ -z "$(env_value_of "$ENV_FILE" MISSING_KEY)" ] && check "env_value_of missing is empty" ok || check "env_value_of missing is empty" fail
[ -z "$(env_value_of "$TMP_HOME/nope.env" DATABASE_URL)" ] && check "env_value_of missing file is empty" ok || check "env_value_of missing file is empty" fail

# tool_group / optional-tools grouping (LLM runtimes are alternatives)
[ "$(tool_group llama)" = "LLM runtime (pick ONE)" ] && check "tool_group llama" ok || check "tool_group llama" fail
[ "$(tool_group ollama)" = "LLM runtime (pick ONE)" ] && check "tool_group ollama" ok || check "tool_group ollama" fail
[ "$(tool_group ffmpeg)" = "Media" ] && check "tool_group ffmpeg" ok || check "tool_group ffmpeg" fail
[ "$(tool_group docker)" = "Container" ] && check "tool_group docker" ok || check "tool_group docker" fail

# record_external_tool: persists ids, dedupes, valid two-entry array shape
RECORDED_TOOLS_FILE="$TMP_HOME/.local/state/sfoltire/installed-by-sfoltire.json"
record_external_tool docker "Docker Desktop" >/dev/null
record_external_tool docker "Docker Desktop" >/dev/null
record_external_tool ffmpeg "FFmpeg" >/dev/null
REC_COUNT="$(grep -c '"id":' "$RECORDED_TOOLS_FILE" || true)"
[ "$REC_COUNT" = "2" ] && check "record_external_tool dedupes by id" ok || check "record_external_tool dedupes by id" fail
grep -Fq '"id": "docker"' "$RECORDED_TOOLS_FILE" && check "recorded file contains docker id" ok || check "recorded file contains docker id" fail
grep -Fq '"name": "FFmpeg"' "$RECORDED_TOOLS_FILE" && check "recorded file contains FFmpeg name" ok || check "recorded file contains FFmpeg name" fail


# verify_sha: valid space & binary `*` mode, rejects malformed/mismatch, deletes file on failure, no regex `.` confusion
SHA_DIR="$TMP_HOME/sha-tests"
mkdir -p "$SHA_DIR"
printf 'hello sfoltire\n' >"$SHA_DIR/sfoltire-linux-x86_64.tar.gz"
VALID_HASH="$(sha256_of "$SHA_DIR/sfoltire-linux-x86_64.tar.gz")"
printf '%s  sfoltire-linux-x86_64.tar.gz\n' "$VALID_HASH" >"$SHA_DIR/SHA256SUMS.space"
verify_sha "$SHA_DIR/sfoltire-linux-x86_64.tar.gz" "$SHA_DIR/SHA256SUMS.space" >/dev/null   && check "verify_sha accepts valid 64-hex (space)" ok || check "verify_sha accepts valid 64-hex (space)" fail

printf '%s *sfoltire-linux-x86_64.tar.gz\r\n' "$(printf '%s' "$VALID_HASH" | tr '[:lower:]' '[:upper:]')" >"$SHA_DIR/SHA256SUMS.star"
verify_sha "$SHA_DIR/sfoltire-linux-x86_64.tar.gz" "$SHA_DIR/SHA256SUMS.star" >/dev/null   && check "verify_sha accepts valid 64-hex (* binary + CRLF + uppercase)" ok || check "verify_sha accepts valid 64-hex (* binary + CRLF + uppercase)" fail

# Regex dot-confusion guard: `sfoltire-linux-x86_64Xtar.gz` must NOT match `sfoltire-linux-x86_64.tar.gz`
cp "$SHA_DIR/sfoltire-linux-x86_64.tar.gz" "$SHA_DIR/dot-test.tar.gz"
printf '%s  sfoltire-linux-x86_64Xtar.gz\n' "$VALID_HASH" >"$SHA_DIR/SHA256SUMS.dot"
cp "$SHA_DIR/dot-test.tar.gz" "$SHA_DIR/sfoltire-linux-x86_64.tar.gz"
if verify_sha "$SHA_DIR/sfoltire-linux-x86_64.tar.gz" "$SHA_DIR/SHA256SUMS.dot" >/dev/null 2>&1; then
  check "verify_sha rejects regex dot-confused name" fail
else
  [ ! -e "$SHA_DIR/sfoltire-linux-x86_64.tar.gz" ]     && check "verify_sha rejects regex dot-confused name and deletes file" ok     || check "verify_sha rejects regex dot-confused name and deletes file" fail
fi

# Mismatch deletes file
printf 'tampered' >"$SHA_DIR/sfoltire-linux-x86_64.tar.gz"
if verify_sha "$SHA_DIR/sfoltire-linux-x86_64.tar.gz" "$SHA_DIR/SHA256SUMS.space" >/dev/null 2>&1; then
  check "verify_sha rejects mismatch" fail
else
  [ ! -e "$SHA_DIR/sfoltire-linux-x86_64.tar.gz" ]     && check "verify_sha deletes file on mismatch" ok     || check "verify_sha deletes file on mismatch" fail
fi

# Malformed checksum (not 64 hex) deletes file
printf 'hello' >"$SHA_DIR/sfoltire-linux-x86_64.tar.gz"
printf 'not-a-valid-sha  sfoltire-linux-x86_64.tar.gz\n' >"$SHA_DIR/SHA256SUMS.bad"
if verify_sha "$SHA_DIR/sfoltire-linux-x86_64.tar.gz" "$SHA_DIR/SHA256SUMS.bad" >/dev/null 2>&1; then
  check "verify_sha rejects malformed hash" fail
else
  [ ! -e "$SHA_DIR/sfoltire-linux-x86_64.tar.gz" ]     && check "verify_sha deletes file on malformed hash" ok     || check "verify_sha deletes file on malformed hash" fail
fi

# update_sfoltire: valid SHA-256 replaces binary & preserves .env; invalid SHA-256 leaves binary untouched
UPD_ROOT="$TMP_HOME/update-test"
BIN_DIR="$UPD_ROOT/bin"
DATA_DIR="$UPD_ROOT/data"
ASSET="sfoltire-linux-x86_64.tar.gz"
mkdir -p "$BIN_DIR" "$DATA_DIR" "$UPD_ROOT/server"
printf '#!/usr/bin/env bash\necho old-version\n' >"$BIN_DIR/sfoltire"
chmod +x "$BIN_DIR/sfoltire"
printf 'DATABASE_URL=postgres://keep:me@127.0.0.1:5433/sfoltire\n' >"$BIN_DIR/.env"

# Build release tarball for new version
mkdir -p "$UPD_ROOT/pkg"
printf '#!/usr/bin/env bash\nif [ "${1:-}" = "migrate" ]; then exit 0; fi\necho new-version\n' >"$UPD_ROOT/pkg/sfoltire"
chmod +x "$UPD_ROOT/pkg/sfoltire"
tar -czf "$UPD_ROOT/server/$ASSET" -C "$UPD_ROOT/pkg" sfoltire
NEW_TAR_SHA="$(sha256_of "$UPD_ROOT/server/$ASSET")"
printf '%s  %s\n' "$NEW_TAR_SHA" "$ASSET" >"$UPD_ROOT/server/SHA256SUMS.txt"

latest_tag() { printf '%s' "v9.9.9"; }
db_ready() { return 1; }
fetch() {
  local url="$1" out="$2"
  case "$url" in
    *"/$ASSET") cp "$UPD_ROOT/server/$ASSET" "$out" ;;
    *"/SHA256SUMS.txt") cp "$UPD_ROOT/server/SHA256SUMS.txt" "$out" ;;
    *) return 1 ;;
  esac
}

# First: invalid SHA-256 must fail without touching existing binary or .env
printf '0000000000000000000000000000000000000000000000000000000000000000  %s\n' "$ASSET" >"$UPD_ROOT/server/SHA256SUMS.txt"
if update_sfoltire >/dev/null 2>&1; then
  check "update_sfoltire rejects bad SHA-256" fail
else
  [ "$("$BIN_DIR/sfoltire")" = "old-version" ]     && grep -Fq "keep:me" "$BIN_DIR/.env"     && check "update_sfoltire rejects bad SHA-256 without touching binary or .env" ok     || check "update_sfoltire rejects bad SHA-256 without touching binary or .env" fail
fi

# Second: valid SHA-256 replaces binary and keeps .env intact
printf '%s  %s\n' "$NEW_TAR_SHA" "$ASSET" >"$UPD_ROOT/server/SHA256SUMS.txt"
if update_sfoltire >/dev/null 2>&1; then
  [ "$("$BIN_DIR/sfoltire")" = "new-version" ]     && grep -Fq "keep:me" "$BIN_DIR/.env"     && check "update_sfoltire upgrades binary on valid SHA-256 and preserves .env" ok     || check "update_sfoltire upgrades binary on valid SHA-256 and preserves .env" fail
else
  check "update_sfoltire upgrades binary on valid SHA-256 and preserves .env" fail
fi

if [ "$FAILURES" -ne 0 ]; then
  printf 'FAILURES: %s\n' "$FAILURES"
  exit 1
fi
printf 'all install-sh tests passed\n'
