"""Šifrira podatke lozinkom iz varijable LOZINKA, jer su repozitorij i stranica javni.

python zakljucaj.py otkljucaj   povijest.enc -> upad_povijest.json (prvi put nema što otključati)
python zakljucaj.py zakljucaj   upad_povijest.json -> povijest.enc, podaci i karta -> stranica/podaci.enc
"""
import base64
import gzip
import io
import json
import os
import sys
from pathlib import Path

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

MAPA = Path(__file__).parent
KRUGOVA = 600_000  # isti broj je u stranica/index.html


def kljuc(lozinka, sol):
    return AESGCM(PBKDF2HMAC(SHA256(), 32, sol, KRUGOVA).derive(lozinka.encode()))


def sifriraj(podaci, lozinka):
    sol, iv = os.urandom(16), os.urandom(12)
    return sol + iv + kljuc(lozinka, sol).encrypt(iv, gzip.compress(podaci), None)


def desifriraj(paket, lozinka):
    return gzip.decompress(kljuc(lozinka, paket[:16]).decrypt(paket[16:28], paket[28:], None))


def main():
    lozinka = os.getenv("LOZINKA", "")
    if len(lozinka) < 12:
        # šifrirana datoteka je javna, pa se kratka lozinka može pogoditi isprobavanjem
        sys.exit("Tajna LOZINKA nije postavljena ili je kraća od 12 znakova.")
    povijest, zakljucana = MAPA / "upad_povijest.json", MAPA / "povijest.enc"
    if sys.argv[1] == "otkljucaj":
        if zakljucana.exists():
            try:
                povijest.write_bytes(desifriraj(zakljucana.read_bytes(), lozinka))
            except InvalidTag:
                sys.exit("LOZINKA ne odgovara postojećoj povijesti. Vrati staru lozinku ili obriši povijest.enc.")
    else:
        from PIL import Image
        slika = io.BytesIO()
        Image.open(MAPA / "upad_karta.png").convert("RGB").save(slika, "WEBP", quality=80)
        podaci = json.loads((MAPA / "podaci.json").read_text(encoding="utf-8"))
        # token za gumb "Provjeri sada" vidi samo tko zna lozinku
        if os.getenv("POKRETAC"):
            podaci["pokretac"] = {"token": os.environ["POKRETAC"].strip(), "repo": os.environ["GITHUB_REPOSITORY"]}
        podaci["karta"] = base64.b64encode(slika.getvalue()).decode()
        (MAPA / "stranica" / "podaci.enc").write_bytes(sifriraj(json.dumps(podaci).encode(), lozinka))
        zakljucana.write_bytes(sifriraj(povijest.read_bytes(), lozinka))


if __name__ == "__main__":
    main()
