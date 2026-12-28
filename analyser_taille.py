"""
Analyse de la distribution des tailles d'objets dans le dataset YOLO.

Pour chaque annotation (une ligne = un objet), on lit largeur et hauteur
normalisees (entre 0 et 1). La surface relative de l'objet = largeur * hauteur,
exprimee en % de la surface de l'image.

On separe par classe (0 = drone, 1 = bird) pour comparer.
"""

import glob
import os
import numpy as np

# --- A ADAPTER : chemin vers les labels du dataset complet ---
# On analyse le dataset complet (train), pas le sous-ensemble.
DOSSIER_LABELS = "dataset/train/labels"

NOMS_CLASSES = {0: "drone", 1: "bird"}

# On stocke les surfaces (en %) separement par classe
surfaces = {0: [], 1: []}
# On compte aussi le nombre d'objets par classe
nb_objets = {0: 0, 1: 0}

fichiers = glob.glob(os.path.join(DOSSIER_LABELS, "*.txt"))
print(f"Nombre de fichiers d'annotations lus : {len(fichiers)}\n")

for chemin in fichiers:
    with open(chemin) as f:
        for ligne in f:
            ligne = ligne.strip()
            if not ligne:
                continue
            parts = ligne.split()
            classe = int(parts[0])
            largeur = float(parts[3])   # largeur normalisee
            hauteur = float(parts[4])   # hauteur normalisee
            surface_pct = largeur * hauteur * 100  # en % de l'image
            if classe in surfaces:
                surfaces[classe].append(surface_pct)
                nb_objets[classe] += 1

print("=" * 55)
print("DISTRIBUTION DES CLASSES")
print("=" * 55)
total = nb_objets[0] + nb_objets[1]
for c in (0, 1):
    pct = 100 * nb_objets[c] / total if total else 0
    print(f"  {NOMS_CLASSES[c]:6} : {nb_objets[c]:7} objets  ({pct:.1f} %)")
print(f"  {'TOTAL':6} : {total:7} objets")

print("\n" + "=" * 55)
print("TAILLE DES OBJETS (surface en % de l'image)")
print("=" * 55)
for c in (0, 1):
    arr = np.array(surfaces[c])
    if len(arr) == 0:
        continue
    print(f"\n  --- {NOMS_CLASSES[c].upper()} ---")
    print(f"    mediane      : {np.median(arr):.3f} %")
    print(f"    moyenne      : {np.mean(arr):.3f} %")
    print(f"    1er quartile : {np.percentile(arr, 25):.3f} %")
    print(f"    3e quartile  : {np.percentile(arr, 75):.3f} %")
    print(f"    min / max    : {arr.min():.4f} % / {arr.max():.2f} %")
    # Proportion de "tres petits objets" (< 0.1 % de l'image)
    tres_petits = 100 * np.mean(arr < 0.1)
    petits = 100 * np.mean(arr < 1.0)
    print(f"    objets < 0.1 % de l'image : {tres_petits:.1f} %")
    print(f"    objets < 1.0 % de l'image : {petits:.1f} %")