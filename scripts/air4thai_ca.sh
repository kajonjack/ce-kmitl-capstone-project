#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p .cache
temp="$(mktemp -d .cache/air4thai-ca.XXXXXX)"
trap 'rm -rf -- "$temp"' EXIT
certs="$("${PYTHON_BIN:-.venv/bin/python}" -c 'import requests; print(requests.certs.where())')"
curl --fail --silent --show-error --location --max-time 30 \
  https://letsencrypt.org/certs/gen-y/int-yr1.pem -o "$temp/int.pem"
curl --fail --silent --show-error --location --max-time 30 \
  https://letsencrypt.org/certs/gen-y/root-yr-by-x1.pem -o "$temp/root.pem"
cat "$certs" "$temp/int.pem" "$temp/root.pem" > "$temp/bundle.pem"
mv -f -- "$temp/bundle.pem" .cache/air4thai-ca.pem
printf '%s\n' "$PWD/.cache/air4thai-ca.pem"
