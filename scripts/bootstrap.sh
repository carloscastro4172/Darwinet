#!/usr/bin/env bash
# Configura Git para Darwinet. Seguro de reejecutar; no borra ni sobrescribe datos.
set -euo pipefail
cd "$(dirname "$0")/.."

[ -d .git ] || git init -b main
git config user.name "Carlos Castro"
git config user.email "davidcastro417@gmail.com"
git config core.hooksPath .githooks
chmod +x .githooks/commit-msg

if ! git remote get-url origin >/dev/null 2>&1; then
  git remote add origin https://github.com/carloscastro4172/Darwinet.git
fi

echo "Autor:  $(git config user.name) <$(git config user.email)>"
echo "Hooks:  $(git config core.hooksPath)"
echo "Remoto: $(git remote get-url origin)"
