#!/usr/bin/env bash
set -e  # esce subito se un comando fallisce

# ============================================================
# Setup venv Python 3.11 + TensorFlow + GPU (NVIDIA CUDA)
# Progetto: FF pills anomaly detection
# ============================================================

PROJECT_DIR="/home/virgil/Downloads/v-project"
PYTHON_VERSION="3.11.9"

echo "==> Vado nella cartella del progetto"
cd "$PROJECT_DIR"

echo "==> Disattivo eventuale venv attivo"
deactivate 2>/dev/null || true

echo "==> Rimuovo il vecchio venv (se esiste)"
rm -rf venv

echo "==> Imposto pyenv local su $PYTHON_VERSION"
pyenv local "$PYTHON_VERSION"

echo "==> Verifico versione Python"
python3 --version

echo "==> Creo il nuovo venv"
python3 -m venv venv

echo "==> Attivo il venv"
source venv/bin/activate

echo "==> Verifico versione Python nel venv"
python3 --version

echo "==> Verifico che ctypes funzioni correttamente"
python3 -c "import ctypes; print('ctypes OK')"

echo "==> Aggiorno pip"
pip install --upgrade pip

echo "==> Reindirizzo TMPDIR sulla home (disco vero) per evitare 'Disk quota exceeded' su /tmp (tmpfs limitata)"
mkdir -p "$HOME/tmp_pip"
export TMPDIR="$HOME/tmp_pip"
if ! grep -q "TMPDIR=\$HOME/tmp_pip" ~/.bashrc 2>/dev/null; then
    echo 'export TMPDIR=$HOME/tmp_pip' >> ~/.bashrc
fi

echo "==> Installo i pacchetti da requirements.txt (potrebbe richiedere qualche minuto)"
pip install --no-cache-dir -r requirements.txt

echo "==> Aggiungo il fix permanente per LD_LIBRARY_PATH (librerie NVIDIA)"
cat >> venv/bin/activate << 'EOF'

# Auto-add NVIDIA libraries to LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$(python3 -c "
import nvidia, os, glob
base = os.path.dirname(nvidia.__file__)
libs = glob.glob(os.path.join(base, '*', 'lib'))
print(':'.join(libs))
" 2>/dev/null):$LD_LIBRARY_PATH
EOF

echo "==> Riattivo il venv per applicare il fix"
deactivate
source venv/bin/activate

echo "==> LD_LIBRARY_PATH impostato:"
echo "$LD_LIBRARY_PATH"

echo "==> Verifico che TensorFlow rilevi la GPU"
python3 -c "import tensorflow as tf; print('TF version:', tf.__version__); print('GPU devices:', tf.config.list_physical_devices('GPU'))"

echo "==> Pulizia file temporanei e cache pip (non più necessari dopo l'installazione)"
pip cache purge 2>/dev/null || true
rm -rf "$HOME/tmp_pip"/*

echo ""
echo "============================================================"
echo "Setup completato. Per lavorare nel progetto, in futuro basta:"
echo "  cd \"$PROJECT_DIR\""
echo "  source venv/bin/activate"
echo "============================================================"
