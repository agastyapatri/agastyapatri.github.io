#!/usr/bin/env bash
# Builds the web fonts the site actually loads: Newsreader cut down to Latin text, punctuation,
# arrows and math operators. Roughly halves each file (~41-48 KB -> ~24-27 KB).
#
#   in:  static/fonts/Newsreader_14pt-{Regular,Italic,SemiBold,SemiBoldItalic}.woff2   (full fonts)
#   out: static/fonts/Newsreader_14pt-<style>.latin.woff2                               (used by assets/css/main.css)
#
# Needs pyftsubset with brotli (pip install fonttools brotli). Point PYFTSUBSET at it if it isn't on PATH.
# If a post needs a character outside UNICODES (say Greek letters in running text), add its range and re-run.
# Then rename the outputs (e.g. .latin2.woff2) and update main.css and head.html: /fonts/* is served with a
# one-year immutable cache (static/_headers), so browsers won't refetch a changed file under the same name.
set -euo pipefail
cd "$(dirname "$0")/.."
PYFTSUBSET="${PYFTSUBSET:-pyftsubset}"

# Google Fonts' "latin" range, plus arrows (U+2190-21FF) and math operators (U+2200-22FF).
UNICODES="U+0000-00FF,U+0131,U+0152-0153,U+02BB-02BC,U+02C6,U+02DA,U+02DC,U+0304,U+0308,U+0329,U+2000-206F,U+20AC,U+2122,U+2190-21FF,U+2200-22FF,U+FEFF,U+FFFD"

for style in Regular Italic SemiBold SemiBoldItalic; do
  in="static/fonts/Newsreader_14pt-${style}.woff2"
  out="static/fonts/Newsreader_14pt-${style}.latin.woff2"
  # --layout-features='*' keeps every OpenType feature (kerning, ligatures, tabular figures, ...).
  "$PYFTSUBSET" "$in" --unicodes="$UNICODES" --layout-features='*' --flavor=woff2 --output-file="$out"
  printf '%-48s %6d -> %6d bytes\n' "$in" "$(stat -c%s "$in")" "$(stat -c%s "$out")"
done
