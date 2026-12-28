"""
Entraînement léger d'un détecteur YOLO drone vs bird.
"""

from ultralytics import YOLO

# ===== 1. Charger le modèle pré-entraîné (transfer learning) =====
# On part de yolov8n (nano) déjà entraîné sur COCO.
modele = YOLO("yolov8n.pt")

# ===== 2. Lancer l'entraînement (fine-tuning) sur NOS données =====
modele.train(
    data="dataset_leger/data.yaml",  # notre config (chemins + classes)
    epochs=15,                       # nombre de passages sur les données
    imgsz=640,                       # taille des images (640x640)
    batch=16,                        # images traitées ensemble
    device="mps",                    # GPU du Mac (mettre "cpu" si souci)
    project="runs_drone",            # dossier où sont sauvés les résultats
    name="essai1",                   # nom de cet entraînement
)

print("\nEntraînement terminé.")
print("Résultats dans runs_drone/essai1/")
print("Meilleur modèle : runs_drone/essai1/weights/best.pt")