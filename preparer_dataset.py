"""
Réorganise le dataset Drone-vs-Bird (structure par catégorie)
vers la structure YOLO (train/valid), et crée le data.yaml.
"""

import os
import glob
import shutil
import random

# ===== Réglages =====
SOURCE = "Data"          # le dossier qui contient images_birds, images_drones, etc.
DEST = "dataset"         # le dossier YOLO qu'on va créer
PROPORTION_TRAIN = 0.8   # 80% entraînement, 20% validation
random.seed(42)


def creer_dossiers():
    """Crée l'arborescence YOLO."""
    for split in ["train", "valid"]:
        os.makedirs(os.path.join(DEST, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(DEST, split, "labels"), exist_ok=True)


def rassembler_paires():
    """Rassemble toutes les paires (image, label) des deux catégories."""
    paires = []

    for categorie in ["birds", "drones"]:
        dossier_images = os.path.join(SOURCE, "images_" + categorie)
        dossier_labels = os.path.join(SOURCE, "labels_" + categorie)

        images = glob.glob(os.path.join(dossier_images, "*.png"))
        for chemin_image in images:
            nom = os.path.basename(chemin_image)              # ex: bird_image_000000.png
            nom_label = nom.replace(".png", ".txt")           # ex: bird_image_000000.txt
            chemin_label = os.path.join(dossier_labels, nom_label)

            # on ne garde que si le label existe vraiment
            if os.path.exists(chemin_label):
                paires.append((chemin_image, chemin_label))
            else:
                print("  Label manquant pour :", nom)

    return paires


def repartir_et_copier(paires):
    """Mélange les paires et les copie dans train/ et valid/."""
    random.shuffle(paires)
    coupe = int(len(paires) * PROPORTION_TRAIN)

    for i in range(len(paires)):
        chemin_image, chemin_label = paires[i]
        split = "train" if i < coupe else "valid"

        # copie de l'image
        nom_image = os.path.basename(chemin_image)
        shutil.copy(chemin_image, os.path.join(DEST, split, "images", nom_image))

        # copie du label
        nom_label = os.path.basename(chemin_label)
        shutil.copy(chemin_label, os.path.join(DEST, split, "labels", nom_label))

    print("  Train :", coupe, "paires")
    print("  Valid :", len(paires) - coupe, "paires")


def creer_yaml():
    """Crée le fichier data.yaml que YOLO va lire."""
    contenu = (
        "path: " + os.path.abspath(DEST) + "\n"
        "train: train/images\n"
        "val: valid/images\n"
        "\n"
        "nc: 2\n"
        "names: ['drone', 'bird']\n"
    )
    chemin_yaml = os.path.join(DEST, "data.yaml")
    fichier = open(chemin_yaml, "w")
    fichier.write(contenu)
    fichier.close()
    print("  data.yaml créé.")


# ===== Programme =====
print("Création des dossiers...")
creer_dossiers()

print("Rassemblement des paires image/label...")
paires = rassembler_paires()
print("  Total :", len(paires), "paires trouvées")

print("Répartition train/valid et copie...")
repartir_et_copier(paires)

print("Création du data.yaml...")
creer_yaml()

print("\nTerminé. Dataset prêt dans le dossier", DEST + "/")