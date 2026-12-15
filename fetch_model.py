"""Download the fine-tuned model (GitHub Release asset) and verify its checksum."""
import hashlib, sys, urllib.request, zipfile
from pathlib import Path

URL = "https://github.com/naiksidhuu-collab/intent-routing-app/releases/download/v1/model.zip"
root = Path(__file__).parent
if (root / "model" / "threshold.json").exists():
    sys.exit("model/ already present")
zp = root / "model.zip"
urllib.request.urlretrieve(URL, zp)
want = (root / "MODEL.sha256").read_text().split()[0]
got = hashlib.sha256(zp.read_bytes()).hexdigest()
if got != want:
    zp.unlink(); sys.exit(f"checksum mismatch: {got} != {want}")
zipfile.ZipFile(zp).extractall(root)
zp.unlink(); print("model ready")
