import gzip
import shutil
from pathlib import Path

import pandas as pd
import requests

url = "https://www.data.gouv.fr/api/1/datasets/r/d7933994-2c66-4131-a4da-cf7cd18040a4"
dossier = Path("data")
fichier_gz = dossier / "dvf_france.csv.gz"
fichier_csv = dossier / "dvf_france.csv"

dossier.mkdir(parents=True, exist_ok=True)

if fichier_csv.exists():
    print(f"Déjà décompressé : {fichier_csv}")
else:
    print("Téléchargement en cours...")
    with requests.get(url, stream=True, timeout=30) as r:
        r.raise_for_status()
        with open(fichier_gz, "wb") as f:
            f.writelines(r.iter_content(chunk_size=1024 * 1024))
    print(f"Terminé : {fichier_gz}")
    print("Décompression en cours...")
    with gzip.open(fichier_gz, "rb") as f_in, open(fichier_csv, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    fichier_gz.unlink()
    print(f"Terminé : {fichier_csv}")

print("Lecture du fichier CSV...")
morceaux = []
for chunk in pd.read_csv(fichier_csv, chunksize=100_000, dtype=str):
    filtre = chunk[(chunk["code_departement"] == "69") & (chunk["type_local"] == "Appartement")]
    morceaux.append(filtre)
df = pd.concat(morceaux)
df.to_csv(dossier / "dvf_lyon.csv", index=False)
print(f"Lyon : {len(df)} ventes d'appartements")
