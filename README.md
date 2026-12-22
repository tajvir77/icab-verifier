# ICAB / ICMAB Certificate of Practice Verifier

Reads certificates with PaddleOCR-VL 1.6 and verifies them against the ICAB API (CA) or the Practising Firms list (CMA).

## Setup (WSL Ubuntu, NVIDIA GPU, Python 3.10-3.12)
    sudo apt install -y python3-venv python3-pip libgl1 libglib2.0-0
    python3 -m venv .venv && source .venv/bin/activate
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
    pip install -r requirements.txt

## Run
    python icab_verifier.py test
    python icab_verifier.py full

Put certificates in `certificates/` and the CMA list PDF in `cma_list/`.

## Author
[Md. Tanvirul Islam](https://github.com/tajvir77)
