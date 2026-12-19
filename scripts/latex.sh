set -euo pipefail
source scripts/texenv.sh
export TEXMFOUTPUT="$root/docs/latex"
export DVIPDFMXINPUTS="$TEXMFDIST/dvipdfmx//:"
export TEXMFCNF="$tex/config:$TEXMFDIST/web2c"
cat "$TEXMFDIST"/fonts/map/dvips/amsfonts/*.map "$TEXMFDIST"/fonts/map/dvips/tetex/pdftex35.map > "$tex/config/pdftex.map"
cp "$tex/config/pdftex.map" "$tex/config/psfonts.map"
cd "$root/docs"
mkdir -p latex
for k in paper design;do
 xelatex -no-shell-escape -halt-on-error -file-line-error -interaction=nonstopmode -output-directory=latex "$k.tex" >"../logs/$k-xe.log" 2>&1 || { tail -22 "../logs/$k-xe.log";exit 1; }
 tail -3 "../logs/$k-xe.log"
done
