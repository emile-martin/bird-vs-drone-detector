"""
On teste NOTRE modèle entraîné (best.pt) sur les images du début.
Objectif : voir s'il détecte maintenant "drone" et "bird" correctement.
"""

import glob
from ultralytics import YOLO

# ===== On charge NOTRE modèle entraîné (pas le générique) =====
modele = YOLO("runs/detect/runs_drone/essai_inter/weights/best.pt")

# ===== On teste sur les images du début =====
images = sorted(glob.glob("images/*.jpg"))
print(len(images), "images à tester\n")

import os
os.makedirs("resultats_mon_modele", exist_ok=True)

for chemin in images:
    resultats = modele(chemin, verbose=False)
    if len(resultats) == 0:
        continue
    resultat = resultats[0]

    nom = chemin.split("/")[-1]
    resultat.save(filename="resultats_mon_modele/" + nom)

    print("===", nom, "===")
    if len(resultat.boxes) == 0:
        print("   (rien détecté)")
    else:
        for boite in resultat.boxes:
            classe_id = int(boite.cls[0])
            nom_classe = modele.names[classe_id]
            confiance = float(boite.conf[0])
            print("   -", nom_classe, ":", round(confiance * 100, 1), "%")
    print()

print("Images annotées dans resultats_mon_modele/")