set -e
root=$PWD
tex="$root/sources/tex"
export PATH="$tex/usr/bin:$PATH"
export LD_LIBRARY_PATH="$tex/usr/lib/x86_64-linux-gnu:$root/sources/ui-deps/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export TEXMFDIST="$tex/usr/share/texlive/texmf-dist"
export TEXMFCNF="$tex/config:$TEXMFDIST/web2c"
export TEXMFVAR="$tex/config"
export TEXMFSYSVAR="$tex/config"
export TEXMFLOCAL="$tex/usr/share/texmf"
export TEXMF="$tex/config:$tex/usr/share/texmf:$TEXMFDIST"
export TEXMFHOME="$tex/config"
export TEXINPUTS=".:$tex/config:$TEXMFDIST/tex//:$tex/usr/share/texmf/tex//:"
export TEXFORMATS="$tex/config:"
export TEXFONTMAPS="$tex/config:$TEXMFDIST/fonts/map//:$tex/usr/share/texmf/fonts/map//:"
export OPENTYPEFONTS="$tex/usr/share/texmf/fonts/opentype//:$TEXMFDIST/fonts/opentype//:$root/sources:"
export TFMFONTS="$tex/usr/share/texmf/fonts/tfm//:$TEXMFDIST/fonts/tfm//:"
export T1FONTS="$tex/usr/share/texmf/fonts/type1//:$TEXMFDIST/fonts/type1//:"
export ENCFONTS="$tex/usr/share/texmf/fonts/enc//:$TEXMFDIST/fonts/enc//:"
export XDVIFONTS="$TEXMFDIST//:"
export TEXMFCACHE="$tex/config"
export TEXCONFIG="$TEXMFDIST/dvips//:"
mkdir -p "$tex/config"
if [ ! -e "$tex/config/xelatex.fmt" ]; then
 (
  cd "$tex/config"
  printf '%s\n' 'english hyphen.tex' >language.dat
  xetex -ini -halt-on-error -jobname=xelatex -progname=xelatex -no-shell-escape -interaction=nonstopmode '*xelatex.ini' >build.log 2>&1
 )
fi
