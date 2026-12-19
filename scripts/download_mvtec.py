"""Télécharge et extrait MVTec AD (licence CC BY-NC-SA 4.0 : non redistribuée ici).

Source officielle : https://www.mvtec.com/company/research/datasets/mvtec-ad
Le serveur officiel (mydrive.ch) étant injoignable lors de nos essais, le script
essaie l'URL officielle puis un miroir Hugging Face de l'archive originale, et
VÉRIFIE l'empreinte SHA-256 de l'archive officielle avant extraction.
"""

import hashlib
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import CFG, DATA  # noqa: E402

SHA256 = "cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d"
URLS = [
    "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420938113-1629952094/mvtec_anomaly_detection.tar.xz",
    "https://huggingface.co/datasets/ProgrammerGnome/MVTecAD/resolve/main/mvtec_anomaly_detection.tar.xz",
]
ARCHIVE = ROOT / "data" / "mvtec_anomaly_detection.tar.xz"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    cats = CFG["data"]["categories"]
    if all((DATA / c / "train" / "good").exists() for c in cats):
        print("MVTec AD déjà présent :", DATA)
        return
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        for url in URLS:
            try:
                print("Téléchargement :", url)
                urllib.request.urlretrieve(url, ARCHIVE)
                break
            except Exception as e:  # noqa: BLE001
                print("  échec :", e)
    digest = sha256(ARCHIVE)
    if digest != SHA256:
        raise SystemExit(f"Empreinte SHA-256 inattendue : {digest}")
    print("SHA-256 vérifiée. Extraction de", cats)
    DATA.mkdir(parents=True, exist_ok=True)
    with tarfile.open(ARCHIVE) as t:
        members = [m for m in t.getmembers() if m.name.split("/")[0] in set(cats) | {"license.txt", "readme.txt"}]
        t.extractall(DATA, members=members, filter="data")
    print("OK :", DATA)


if __name__ == "__main__":
    main()
