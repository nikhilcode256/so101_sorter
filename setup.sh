#!/bin/bash
# Makes the Python environments in this folder. Changes nothing else on this Mac.   bash setup.sh      bash setup.sh sam   (also SAM 3, about 4 GB)
cd "$(dirname "$0")" || exit 1
export PATH="$HOME/.local/bin:/opt/homebrew/bin:$PATH"
[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] || { echo "This needs a Mac with an Apple chip."; exit 1; }
command -v uv >/dev/null || { echo "uv is missing. Install it:  brew install uv     (or see https://docs.astral.sh/uv/)"; exit 1; }
command -v clang >/dev/null && xcode-select -p >/dev/null 2>&1 || { echo "Apple's compiler is missing:  xcode-select --install"; exit 1; }
command -v adb >/dev/null || echo "NOTE: adb is missing, the phone's pictures need it:  brew install android-platform-tools"
[ -x .venv/bin/python ] || uv venv -q --python 3.12 .venv || exit 1
uv pip install -q --python .venv/bin/python -r requirements.txt || { echo "SETUP FAILED: a package could not be installed"; exit 1; }
.venv/bin/python -W ignore -c "import sys; sys.path.insert(0, '.'); from live.ahead import library; sys.exit(library() is None)" || { echo "SETUP FAILED: live/ahead.c could not be compiled"; exit 1; }
if [ "$1" = sam ]; then
  [ -x .venv_sam/bin/python ] || uv venv -q --python 3.12 .venv_sam || exit 1
  uv pip install -q --python .venv_sam/bin/python -r requirements_sam.txt || { echo "SETUP FAILED: a package for SAM could not be installed"; exit 1; }
  .venv/bin/python tool.py sam || .venv_sam/bin/python -c "from huggingface_hub import snapshot_download as d; d('facebook/sam3', allow_patterns=['*.json', '*.txt', 'model.safetensors'])" || { echo; echo "SAM's weights could not be loaded. Meta gives them only to people who accepted its licence:"; echo "  1. sign in at https://huggingface.co/facebook/sam3 and accept it"; echo "  2. .venv_sam/bin/hf auth login"; echo "  3. bash setup.sh sam"; exit 1; }
fi
echo "SETUP: OK"
