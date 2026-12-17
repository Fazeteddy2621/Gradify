#!/usr/bin/env bash
# Downloads open-licensed (SIL OFL) handwriting-style fonts used ONLY to render
# synthetic test worksheets. They are not used for training any model.
set -euo pipefail
cd "$(dirname "$0")/fonts"
base=https://raw.githubusercontent.com/google/fonts/main/ofl
get() { [ -f "$2" ] || curl -sfL -o "$2" "$base/$1"; }
get "caveat/Caveat%5Bwght%5D.ttf" Caveat.ttf
get "indieflower/IndieFlower-Regular.ttf" IndieFlower.ttf
get "patrickhand/PatrickHand-Regular.ttf" PatrickHand.ttf
get "kalam/Kalam-Regular.ttf" Kalam.ttf
get "shadowsintolight/ShadowsIntoLight.ttf" ShadowsIntoLight.ttf
get "nothingyoucoulddo/NothingYouCouldDo.ttf" NothingYouCouldDo.ttf
echo "fonts ready"
