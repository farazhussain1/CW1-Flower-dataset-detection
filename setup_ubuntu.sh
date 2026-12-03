#!/usr/bin/env bash
# One-shot setup for Ubuntu (WSL or an OpenStack VM).
# Run from inside the code folder:   bash setup_ubuntu.sh
set -e

sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip unzip curl

python3 -m venv ~/venvs/cantaloupe
source ~/venvs/cantaloupe/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

echo
echo "Setup done. Next:"
echo "  source ~/venvs/cantaloupe/bin/activate"
echo "  python explore.py"
echo "  python detect.py --limit 10"
echo "  uvicorn app:app --host 0.0.0.0 --port 8000"
