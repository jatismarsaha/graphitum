#!/usr/bin/env bash
# Build Plotwise.app and a .dmg on a Mac. Usage: ./build_macos.sh
set -euo pipefail
cd "$(dirname "$0")"
python3 -m pip install --upgrade ".[test]" pyinstaller
QT_QPA_PLATFORM=offscreen python3 -m pytest -q
pyinstaller --windowed --noconfirm --name Plotwise --osx-bundle-identifier io.github.plotwise \
  --collect-all lmfit --collect-submodules statsmodels --collect-data matplotlib --collect-data plotwise run_plotwise.py
arch=$(uname -m)
hdiutil create -volname Plotwise -srcfolder dist/Plotwise.app -ov -format UDZO "Plotwise-${arch}.dmg"
echo "Built dist/Plotwise.app and Plotwise-${arch}.dmg"
