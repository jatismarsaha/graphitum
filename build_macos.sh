#!/usr/bin/env bash
# Build Graphitum.app and a .dmg on a Mac. Usage: ./build_macos.sh
set -euo pipefail
cd "$(dirname "$0")"
python3 -m pip install --upgrade ".[test]" pyinstaller
QT_QPA_PLATFORM=offscreen python3 -m pytest -q
pyinstaller --windowed --noconfirm --name Graphitum --icon graphitum/ui/icon.png --osx-bundle-identifier io.github.graphitum \
  --collect-all lmfit --collect-submodules statsmodels --collect-data matplotlib --collect-data graphitum run_graphitum.py
arch=$(uname -m)
hdiutil create -volname Graphitum -srcfolder dist/Graphitum.app -ov -format UDZO "Graphitum-${arch}.dmg"
echo "Built dist/Graphitum.app and Graphitum-${arch}.dmg"
