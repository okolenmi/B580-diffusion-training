#!/bin/bash
# The first-run install for real: a copy of the project, a virtualenv with none of the server's packages, and
# `python -m backend.first_run`. It has to build a temporary environment, install requirements.txt and bring the server up.
#
#   bash scripts/test_bootstrap_install.sh
#
# backend/tests/test_bootstrap.py cannot enter the install path, because the venv it runs in has the packages. This one needs
# network access for pip, takes about a minute, writes only under the temp directory and removes what it wrote.

set -u
export DISTILLATION_NO_BROWSER=1

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_PYTHON="${BASE_PYTHON:-python3}"
PORT=8799
WORK="$(mktemp -d "${TMPDIR:-/tmp}/bootstrap-install-test-XXXXXX")"
# Its own temp directory, so the bootstrap's pid-named venv is told apart from anyone else's.
export TMPDIR="$WORK/tmp"
mkdir -p "$TMPDIR" "$WORK/project"
FAILURES=0

check() {
    if [ "$2" = "1" ]; then
        echo "  ok    $1"
    else
        echo "  FAIL  $1"
        FAILURES=$((FAILURES + 1))
    fi
}
yes_if() { if "$@" >/dev/null 2>&1; then echo 1; else echo 0; fi; }
temporary_venvs() { find "$TMPDIR" -maxdepth 1 -type d -name 'distillation-bootstrap-*'; }

SERVER_PID=""
cleanup() {
    [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null
    cd /
    rm -rf "$WORK"
}
trap cleanup EXIT

echo "== a copy of the project, and a venv that has nothing =="
# The files of the checkout (not the archive), so nothing is helped by the real tree being on sys.path.
(cd "$REPO" && git ls-files -z --cached --others --exclude-standard -- . ':!archive' | tar --null -cf - -T -) \
    | tar -xf - -C "$WORK/project"
"$BASE_PYTHON" -m venv "$WORK/bare"
BARE="$WORK/bare/bin/python"
cd "$WORK/project"
PACKAGES="$(grep -v '^\s*\(#\|-\|$\)' requirements.txt | wc -l)"

echo
echo "== --check reports and installs nothing =="
REPORT="$("$BARE" -m backend.first_run --check 2>&1)"
CODE=$?
echo "$REPORT" | sed 's/^/    | /'
check "it names all $PACKAGES packages as not installed" "$([ "$(echo "$REPORT" | grep -c ': not installed')" -eq "$PACKAGES" ] && echo 1 || echo 0)"
check "it exits 1 for 'something is missing'" "$([ "$CODE" -eq 1 ] && echo 1 || echo 0)"
check "and builds no environment" "$([ -z "$(temporary_venvs)" ] && echo 1 || echo 0)"

echo
echo "== the install, the restart and a server that answers =="
# The bootstrap replaces itself with the server, so it runs in the background and keeps its pid.
"$BARE" -m backend.first_run --port "$PORT" > "$WORK/bootstrap.log" 2>&1 &
SERVER_PID=$!
UP=0
for _ in $(seq 1 150); do
    if curl -s -m 2 "http://127.0.0.1:$PORT/api/v1/health" 2>/dev/null | grep -q '"ok"'; then UP=1; break; fi
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 2
done
tail -30 "$WORK/bootstrap.log" | sed 's/^/    | /'

VENV="$(temporary_venvs)"
check "the server came up on port $PORT" "$UP"
check "the /setup link was printed" "$(yes_if grep -q "localhost:$PORT/setup" "$WORK/bootstrap.log")"
check "no browser was opened, and it says so" "$(yes_if grep -q 'no browser opened' "$WORK/bootstrap.log")"
check "exactly one temporary environment was built" "$([ "$(echo "$VENV" | grep -c .)" -eq 1 ] && echo 1 || echo 0)"
check "with the packages in it" "$(yes_if ls -d "$VENV"/lib/python*/site-packages/fastapi)"
check "and the bare venv still has none" "$([ "$("$BARE" -m backend.first_run --check 2>&1 | grep -c ': not installed')" -eq "$PACKAGES" ] && echo 1 || echo 0)"

echo
if [ "$FAILURES" -eq 0 ]; then echo "BOOTSTRAP INSTALL: all checks passed"; exit 0; fi
echo "BOOTSTRAP INSTALL: $FAILURES check(s) failed"
exit 1
