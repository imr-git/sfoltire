#!/usr/bin/env bash
# sfoltire installer for Linux and macOS.
#
# One line (inspect first if you prefer):
#   curl -fsSL https://raw.githubusercontent.com/jonidimo/sfoltire/main/scripts/install.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/jonidimo/sfoltire/main/scripts/install.sh -o install.sh
#   less install.sh && bash install.sh
#
# The binary goes to ~/.local/bin (no sudo). Docker/Postgres package installs
# are only suggested; the script prints the exact commands instead of running
# sudo behind your back.
set -euo pipefail

REPO="jonidimo/sfoltire"
RAW="https://raw.githubusercontent.com/${REPO}/main"
API="https://api.github.com/repos/${REPO}/releases/latest"
BIN_DIR="${HOME}/.local/bin"
DATA_DIR="${HOME}/.sfoltire"

# ── output ────────────────────────────────────────────────────────────────
say()  { printf '%s\n' "$*"; }
step() { printf '\n== %s ==\n' "$*"; }
ok()   { printf '  [ok] %s\n' "$*"; }
warn() { printf '  [!!] %s\n' "$*"; }
info() { printf '  --  %s\n' "$*"; }
die()  { printf 'error: %s\n' "$*" >&2; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

# ── input (works under `curl | bash`) ─────────────────────────────────────
INPUT=""
if [ -t 0 ]; then
  INPUT=/dev/stdin
elif [ -r /dev/tty ] && { : </dev/tty; } 2>/dev/null; then
  INPUT=/dev/tty
fi
REPLY=""

ask() { # ask PROMPT [DEFAULT] -> REPLY
  REPLY="${2:-}"
  [ -n "$INPUT" ] || return 0
  printf '%s' "$1"
  local line=""
  IFS= read -r line <"$INPUT" || true
  [ -n "$line" ] && REPLY="$line"
  return 0
}

confirm() { # confirm PROMPT
  ask "$1 [y/N] " "n"
  case "$REPLY" in [yY]|[yY][eE][sS]) return 0 ;; *) return 1 ;; esac
}

pause() {
  [ -n "$INPUT" ] || return 0
  ask "press Enter to continue (q to quit): " ""
  case "$REPLY" in [qQ]) exit 0 ;; esac
}

# ── platform ─────────────────────────────────────────────────────────────
OS=""
ARCH=""
ASSET=""
DISTRO=""
DISTRO_VERSION=""

detect_platform() {
  case "$(uname -s)" in
    Linux)  OS=linux ;;
    Darwin) OS=macos ;;
    *) die "unsupported OS: $(uname -s). Use Docker Compose or the Windows installer." ;;
  esac
  case "$(uname -m)" in
    x86_64|amd64) ARCH=x86_64 ;;
    arm64|aarch64) ARCH=arm64 ;;
    *) ARCH="$(uname -m)" ;;
  esac
  if [ "$OS" = linux ] && [ "$ARCH" = x86_64 ]; then
    ASSET="sfoltire-linux-x86_64.tar.gz"
  elif [ "$OS" = macos ] && [ "$ARCH" = arm64 ]; then
    ASSET="sfoltire-macos-arm64.tar.gz"
  fi
  if [ "$OS" = linux ] && [ -r /etc/os-release ]; then
    # shellcheck disable=SC1091
    . /etc/os-release
    DISTRO="${ID:-linux}"
    DISTRO_VERSION="${VERSION_ID:-}"
  fi
}

port_open() { # port_open HOST PORT
  if have nc; then
    nc -z -w 1 "$1" "$2" >/dev/null 2>&1 && return 0
  fi
  # bash's /dev/tcp works without nc (and covers nc variants lacking -z).
  (exec 3<>"/dev/tcp/$1/$2") 2>/dev/null
}

llm_ports() {
  local found="" port
  for port in 8080 1234 11434 5000; do
    if port_open 127.0.0.1 "$port"; then found="$found $port"; fi
  done
  printf '%s' "${found# }"
}

harness_list() {
  local found=""
  if [ -f "$HOME/.config/opencode/opencode.json" ] || [ -f "$HOME/.config/opencode/opencode.jsonc" ] || have opencode; then
    found="$found opencode"
  fi
  if [ -f "$HOME/.claude.json" ] || [ -d "$HOME/.claude" ] || have claude; then
    found="$found claude"
  fi
  if [ -d "$HOME/.pi/agent" ] || have pi; then found="$found pi"; fi
  if [ -f "$HOME/.hermes/config.yaml" ]; then found="$found hermes"; fi
  if [ -f "$HOME/.cursor/mcp.json" ] || [ -d "$HOME/.cursor" ]; then found="$found cursor"; fi
  if [ -d "$HOME/.gemini/antigravity" ]; then found="$found antigravity"; fi
  printf '%s' "${found# }"
}

header() {
  say "sfoltire installer"
  say "  os:     $OS $ARCH${DISTRO:+ ($DISTRO $DISTRO_VERSION)}"
  if have docker; then
    ok "docker: $(docker --version 2>/dev/null | head -1)"
  else
    info "docker: not found"
  fi
  local pg=""
  port_open 127.0.0.1 5432 && pg="$pg :5432"
  port_open 127.0.0.1 5433 && pg="$pg :5433"
  if [ -n "$pg" ]; then info "postgres: listening on$pg"; else info "postgres: not listening on :5432/:5433"; fi
  local llm
  llm="$(llm_ports)"
  if [ -n "$llm" ]; then info "local LLM: :${llm// /, :}"; else info "local LLM: none of :8080 :1234 :11434 :5000"; fi
  local harnesses
  harnesses="$(harness_list)"
  if [ -n "$harnesses" ]; then info "harnesses: $harnesses"; else info "harnesses: none detected"; fi
}

# ── download / verify ────────────────────────────────────────────────────
fetch() { # fetch URL OUT
  if have curl; then
    curl -fsSL "$1" -o "$2"
  elif have wget; then
    wget -qO "$2" "$1"
  else
    warn "need curl or wget"
    return 1
  fi
}

fetch_with_backup() { # fetch_with_backup URL OUT (keeps the first copy in OUT.bak)
  if [ -f "$2" ]; then
    [ -f "$2.bak" ] || cp "$2" "$2.bak"
    warn "updating $2 (backup: $2.bak)"
  fi
  fetch "$1" "$2"
}

set_env_value() { # set_env_value FILE KEY VALUE (creates FILE.bak once)
  local file=$1 key=$2 value=$3
  [ -f "$file" ] || return 1
  [ -f "$file.bak" ] || cp "$file" "$file.bak"
  if SFOLTIRE_ENV_KEY="$key" SFOLTIRE_ENV_VALUE="$value" awk '
    BEGIN { key = ENVIRON["SFOLTIRE_ENV_KEY"]; value = ENVIRON["SFOLTIRE_ENV_VALUE"]; done = 0 }
    index($0, key "=") == 1 { print key "=" value; done = 1; next }
    { print }
    END { if (!done) print key "=" value }
  ' "$file" >"$file.tmp" && mv "$file.tmp" "$file"; then
    return 0
  fi
  rm -f "$file.tmp"
  return 1
}

latest_tag() {
  local tmp
  tmp="$(mktemp)"
  fetch "$API" "$tmp" || { rm -f "$tmp"; return 1; }
  sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$tmp" | head -1
  rm -f "$tmp"
}

sha256_of() {
  if have sha256sum; then
    sha256sum "$1" | awk '{print $1}'
  elif have shasum; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    warn "need sha256sum or shasum"
    return 1
  fi
}

verify_sha() { # verify_sha FILE SHA256SUMS
  local name want got
  name="$(basename "$1")"
  want="$(grep "  *${name}\$" "$2" | awk '{print $1}' | head -1 || true)"
  [ -n "$want" ] || { warn "no checksum for $name in SHA256SUMS.txt"; return 1; }
  got="$(sha256_of "$1")" || return 1
  [ "$want" = "$got" ] || { warn "SHA-256 mismatch for $name (expected $want, got $got)"; return 1; }
  ok "SHA-256 verified: $name"
}

# ── PostgreSQL hints ────────────────────────────────────────────────────
postgres_hints() {
  step "PostgreSQL 17 + pgvector"
  if have psql; then
    ok "$(psql --version 2>/dev/null | head -1)"
  fi
  if port_open 127.0.0.1 5433; then ok "a server is already listening on :5433"; return 0; fi
  if port_open 127.0.0.1 5432; then ok "a server is already listening on :5432"; return 0; fi

  case "$OS" in
    macos)
      if have brew; then
        info "native path: brew install postgresql@17 pgvector"
        if confirm "run it now with Homebrew?"; then
          brew install postgresql@17 pgvector || warn "brew failed; install manually"
        fi
      else
        info "install Homebrew, then: brew install postgresql@17 pgvector"
      fi
      ;;
    linux)
      case "$DISTRO" in
        debian|ubuntu|linuxmint|pop)
          local major=""
          if have psql; then
            major="$(psql --version | sed -n 's/.* \([0-9][0-9]*\)\..*/\1/p')"
          fi
          if [ -n "$major" ] && [ "$major" -ge 17 ] 2>/dev/null; then
            ok "PostgreSQL $major is already installed (needs pgvector: apt install postgresql-17-pgvector)"
          else
            info "distro PostgreSQL is ${major:-not installed}; pgvector needs PostgreSQL 17 from PGDG:"
            say "    sudo install -d /usr/share/postgresql-common/pgdg"
            say "    sudo curl -fsSL https://www.postgresql.org/media/keys/ACCC4CF8.asc -o /usr/share/postgresql-common/pgdg/apt.postgresql.org.asc"
            say "    . /etc/os-release"
            say "    echo \"deb [signed-by=/usr/share/postgresql-common/pgdg/apt.postgresql.org.asc] https://apt.postgresql.org/pub/repos/apt \$VERSION_CODENAME-pgdg main\" | sudo tee /etc/apt/sources.list.d/pgdg.list"
            say "    sudo apt update && sudo apt install postgresql-17 postgresql-17-pgvector"
          fi
          ;;
        fedora|rhel|centos|rocky|almalinux)
          info "PGDG: sudo dnf install postgresql17-server postgresql17-pgvector"
          ;;
        arch|manjaro)
          info "sudo pacman -S postgresql pgvector"
          ;;
        *)
          info "install PostgreSQL 17 + pgvector with your package manager, or use option [2] (Docker)"
          ;;
      esac
      ;;
  esac
}

# ── menu 1: native binary ────────────────────────────────────────────────
install_binary() {
  step "Native binary"
  if [ -z "$ASSET" ]; then
    warn "no prebuilt archive for $OS/$ARCH"
    info "build from source: cargo build --release -p sfoltire-gateway"
    info "or use option [2] (Docker Compose)"
    return 1
  fi
  local tag tmp
  tag="$(latest_tag)" || { warn "could not read the latest release from GitHub"; return 1; }
  [ -n "$tag" ] || { warn "GitHub returned no release tag"; return 1; }
  ok "latest release: $tag"
  tmp="$(mktemp -d)"
  fetch "https://github.com/${REPO}/releases/download/${tag}/${ASSET}" "$tmp/${ASSET}" \
    || { warn "download failed: $ASSET"; rm -rf "$tmp"; return 1; }
  fetch "https://github.com/${REPO}/releases/download/${tag}/SHA256SUMS.txt" "$tmp/SHA256SUMS.txt" \
    || { warn "download failed: SHA256SUMS.txt"; rm -rf "$tmp"; return 1; }
  verify_sha "$tmp/${ASSET}" "$tmp/SHA256SUMS.txt" \
    || { rm -rf "$tmp"; return 1; }
  tar -xzf "$tmp/${ASSET}" -C "$tmp" \
    || { warn "could not extract $ASSET"; rm -rf "$tmp"; return 1; }
  mkdir -p "$BIN_DIR"
  cp "$tmp/sfoltire" "$BIN_DIR/sfoltire" \
    || { warn "could not copy sfoltire to $BIN_DIR"; rm -rf "$tmp"; return 1; }
  chmod 0755 "$BIN_DIR/sfoltire"
  rm -rf "$tmp"
  ok "installed $BIN_DIR/sfoltire"

  case ":${PATH}:" in
    *":${BIN_DIR}:"*) ;;
    *) warn "$BIN_DIR is not on PATH; add this to your shell profile:"
       say "    export PATH=\"\$HOME/.local/bin:\$PATH\"" ;;
  esac

  postgres_hints

  if [ -n "$INPUT" ]; then
    info "running: sfoltire init (config: $BIN_DIR/.env)"
    ( cd "$BIN_DIR" && "$BIN_DIR/sfoltire" init <"$INPUT" ) || warn "init did not finish; re-run it later"
  else
    info "no terminal available: run '$BIN_DIR/sfoltire init' when you have one"
  fi

  if [ -n "$INPUT" ] && confirm "connect detected coding harnesses (MCP + Agent Skill) now?"; then
    "$BIN_DIR/sfoltire" integrate <"$INPUT" || warn "integrate did not finish"
  fi

  if confirm "start the gateway in the background and open the Web UI?"; then
    mkdir -p "$DATA_DIR"
    (
      cd "$BIN_DIR"
      nohup "$BIN_DIR/sfoltire" serve >"$DATA_DIR/sfoltire.log" 2>&1 &
      echo $! >"$DATA_DIR/sfoltire.pid"
    )
    ok "started pid $(cat "$DATA_DIR/sfoltire.pid" 2>/dev/null) (log: $DATA_DIR/sfoltire.log)"
    open_url "http://127.0.0.1:8083"
  fi
}

open_url() {
  if [ "$OS" = macos ]; then open "$1" >/dev/null 2>&1 || true
  elif have xdg-open; then xdg-open "$1" >/dev/null 2>&1 || true
  else info "open $1 in your browser"; fi
}

# ── menu 2: Docker Compose ──────────────────────────────────────────────
install_docker_stack() {
  step "Docker Compose stack"
  if ! have docker; then
    warn "docker is not installed"
    case "$OS" in
      macos) info "install Docker Desktop for macOS, or: brew install docker docker-compose colima" ;;
      linux)
        case "$DISTRO" in
          debian|ubuntu|linuxmint|pop) info "sudo apt install docker.io docker-compose-v2 && sudo usermod -aG docker \$USER" ;;
          fedora|rhel|centos|rocky|almalinux) info "sudo dnf install docker docker-compose-plugin && sudo systemctl enable --now docker" ;;
          arch|manjaro) info "sudo pacman -S docker docker-compose && sudo systemctl enable --now docker" ;;
          *) info "install Docker Engine + the compose plugin for your distro" ;;
        esac
        ;;
    esac
    return 1
  fi
  if ! docker compose version >/dev/null 2>&1; then
    warn "the Docker Compose plugin is missing (docker compose version failed)"
    info "install docker-compose-plugin, or use 'docker-compose' if your distro ships the v1 shim"
    return 1
  fi

  mkdir -p "$DATA_DIR"
  fetch_with_backup "$RAW/docker-compose.yml" "$DATA_DIR/docker-compose.yml" \
    || { warn "could not download docker-compose.yml"; return 1; }
  mkdir -p "$DATA_DIR/docker"
  fetch_with_backup "$RAW/docker/init.sql" "$DATA_DIR/docker/init.sql" \
    || { warn "could not download docker/init.sql"; return 1; }
  ok "saved $DATA_DIR/docker-compose.yml (+ docker/init.sql)"
  if [ -f "$DATA_DIR/.env" ]; then
    warn "$DATA_DIR/.env already exists; keeping it (edit it manually if needed)"
  else
    fetch "$RAW/.env.example" "$DATA_DIR/.env" \
      || { warn "could not download .env.example"; return 1; }
    ok "saved $DATA_DIR/.env"
  fi

  local port suggestion
  suggestion=""
  port="$(llm_ports | awk '{print $1}')"
  if [ -n "$port" ]; then suggestion="http://host.docker.internal:${port}/v1"; fi
  ask "SFOLTIRE_UPSTREAM [${suggestion:-http://host.docker.internal:8080/v1}]: " "${suggestion:-http://host.docker.internal:8080/v1}"
  if [ -n "$REPLY" ]; then
    if set_env_value "$DATA_DIR/.env" SFOLTIRE_UPSTREAM "$REPLY"; then
      ok "SFOLTIRE_UPSTREAM=$REPLY (backup: .env.bak)"
    else
      warn "could not update $DATA_DIR/.env"
    fi
  fi

  info "pulling images (first boot downloads ~2.3 GB of bge-m3 weights)"
  (cd "$DATA_DIR" && docker compose up -d) || { warn "docker compose failed"; return 1; }
  ok "stack is up: http://127.0.0.1:8083"
  open_url "http://127.0.0.1:8083"
}

# ── menu 3: harnesses only ──────────────────────────────────────────────
integrate_only() {
  step "Connect coding harnesses"
  local bin="$BIN_DIR/sfoltire"
  if [ ! -x "$bin" ]; then
    if have sfoltire; then bin="$(command -v sfoltire)"; else
      warn "sfoltire is not installed; run option [1] first"
      return 1
    fi
  fi
  if [ -n "$INPUT" ]; then
    "$bin" integrate <"$INPUT"
  else
    "$bin" integrate --all
  fi
}

# ── main ────────────────────────────────────────────────────────────────
main() {
  detect_platform
  header
  if [ -z "$INPUT" ]; then
    say ""
    info "non-interactive stdin: nothing to ask. Re-run in a terminal, or use:"
    info "  bash install.sh            (interactive menu)"
    info "  sfoltire init / sfoltire integrate --all   (after installing the binary)"
    return 0
  fi
  while :; do
    say ""
    say "  1) Install & configure the native binary (~/.local/bin) + init + integrate"
    say "  2) Docker Compose stack (PostgreSQL 17 + pgvector + embedder + sfoltire)"
    say "  3) Connect coding harnesses only (MCP + Agent Skill)"
    say "  0) Exit"
    ask "choose [0-3]: " "0"
    case "$REPLY" in
      1) install_binary || warn "option 1 did not finish" ;;
      2) install_docker_stack || warn "option 2 did not finish" ;;
      3) integrate_only || warn "option 3 did not finish" ;;
      0|q|Q) return 0 ;;
      *) warn "choose 0-3" ;;
    esac
    pause
  done
}

main "$@"
