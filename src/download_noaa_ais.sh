#!/usr/bin/env bash
# Download NOAA MarineCadastre daily AIS zips (second corpus for Paper B).
# Resumable (curl -C -), skips complete files, verifies size + zip integrity.
# Needs the VPN/proxy on this machine (https_proxy is honored by curl).
# Usage: src/download_noaa_ais.sh [YEAR] [MONTH] [OUTDIR]
#   default: 2023 01 data/noaa_ais/raw   (31 daily files, ~10 GB)
set -u
YEAR=${1:-2023}
MONTH=${2:-01}
OUT=${3:-data/noaa_ais/raw}
BASE="https://coast.noaa.gov/htdata/CMSP/AISDataHandler/${YEAR}"
mkdir -p "$OUT"

# days in month (handles leap years)
NDAYS=$(python3 -c "import calendar;print(calendar.monthrange($YEAR,int('$MONTH'))[1])")
fail=0
for d in $(seq -w 1 "$NDAYS"); do
  f="AIS_${YEAR}_${MONTH}_${d}.zip"
  url="$BASE/$f"
  want=$(curl -sSI -m 30 --retry 3 "$url" | tr -d '\r' | awk 'tolower($1)=="content-length:"{print $2}' | tail -1)
  if [ -z "$want" ]; then echo "[FAIL] $f: no Content-Length (missing file or blocked)"; fail=1; continue; fi
  have=$(stat -c %s "$OUT/$f" 2>/dev/null || echo 0)
  if [ "$have" = "$want" ]; then echo "[skip] $f ($want B)"; continue; fi
  echo "[get ] $f ($have/$want B)"
  # retry loop: the proxy drops long transfers now and then
  for try in 1 2 3 4 5; do
    curl -sS --http1.1 -C - --retry 3 --retry-delay 5 -o "$OUT/$f" "$url" && break
    echo "  retry $try"; sleep 10
  done
  have=$(stat -c %s "$OUT/$f" 2>/dev/null || echo 0)
  if [ "$have" != "$want" ]; then echo "[FAIL] $f size $have != $want"; fail=1; continue; fi
  python3 -c "import zipfile,sys;z=zipfile.ZipFile(sys.argv[1]);bad=z.testzip();sys.exit(1 if bad else 0)" "$OUT/$f" \
    || { echo "[FAIL] $f corrupt zip"; rm -f "$OUT/$f"; fail=1; }
done

# manifest for reproducibility (name, bytes, sha256)
( cd "$OUT" && sha256sum AIS_${YEAR}_${MONTH}_*.zip > SHA256SUMS 2>/dev/null )
echo "done, fail=$fail; manifest: $OUT/SHA256SUMS"
exit $fail
