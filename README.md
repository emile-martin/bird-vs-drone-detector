# Détection drone / oiseau : étude d'un biais de distribution en vision par ordinateur

Fine-tuning d'un détecteur YOLOv8 pour distinguer **drones** et **oiseaux** dans le ciel,
puis **analyse de sa défaillance** sur des images réelles. L'intérêt de ce projet n'est pas
d'avoir entraîné un détecteur : c'est d'avoir **diagnostiqué pourquoi il se trompe**, chiffres
à l'appui, et d'en avoir tiré les bonnes conclusions de futur ingénieur.

> **Résumé en une phrase :** un modèle qui atteint 0,88 de mAP50 sur sa validation échoue
> sur des photos externes, et l'enquête révèle un **biais de taille** dans les données
> d'entraînement : un cas d'école de *shortcut learning* que plus de données n'aurait pas corrigé.

---

## 1. Contexte et objectif

La détection anti-drone est un vrai problème : distinguer un drone d'un oiseau à distance, en
temps réel. J'ai voulu construire ce détecteur **en comprenant chaque étape**, puis le confronter
à des images du monde réel plutôt que de me contenter du score de validation.

- **Tâche :** détection d'objets (localisation + classification) à deux classes : `drone`, `bird`.
- **Modèle :** YOLOv8 nano, pré-entraîné sur COCO, puis *fine-tuné* sur un dataset drone/oiseau.
- **Matériel :** entraînement local sur Mac (puce Apple Silicon, backend MPS).

## 2. Démarche

### Étape 1 — Point de départ : le modèle pré-entraîné ne connaît pas les drones
Testé tel quel, YOLOv8-COCO classe systématiquement les drones en `airplane` ou `kite` : la
classe « drone » n'existe pas dans COCO. Cela justifie le **fine-tuning** : spécialiser le modèle
sur mes deux classes.

### Étape 2 — Préparation du dataset
Dataset Kaggle « drone vs bird » (~17 900 paires image/annotation), réorganisé au format YOLO
(`train`/`valid`, split 80/20), avec vérification visuelle des annotations (conversion des
coordonnées normalisées en pixels, tracé des boîtes). Classes : `0 = drone`, `1 = bird`.

### Étape 3 — Entraînements progressifs
Entraînements successifs sur des sous-ensembles croissants, pour **mesurer l'effet du volume de
données** plutôt que de lancer un gros run à l'aveugle :

| Entraînement | Images | Époques | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Léger | 2 000 | 15 | 0,830 | 0,617 |
| Intermédiaire | 6 000 | 30 | **0,879** | **0,706** |

Sur la validation, tout progresse avec le volume. Le mAP50-95 **montait encore** à la dernière
époque (early stopping non déclenché) : signe qu'un entraînement plus gros aurait encore amélioré
les métriques de validation.

### Étape 4 — Le test qui compte : des images externes
Testé sur mes propres photos (drones et oiseaux récupérés ailleurs que dans le dataset), le modèle
**échoue** malgré ses bons scores de validation :
- des oiseaux lointains (petits points dans le ciel) sont classés `drone` ;
- un drone vu de près est classé `bird`.

**Le bon score de validation cachait un modèle qui ne généralise pas.**

## 3. Le diagnostic (le cœur du projet)

Plutôt que de conclure « il faut plus de données », j'ai **analysé la distribution du dataset**.
Script d'analyse de la taille des objets (surface de la boîte en % de l'image) par classe :

| | drone | oiseau | écart |
|---|---|---|---|
| Taille médiane | 0,24 % | 5,49 % | **× 23** |
| Objets < 0,1 % de l'image | 34,8 % | 3,1 % | — |
| Objets < 1 % de l'image | 84,1 % | 20,4 % | — |

La répartition des classes est saine (43 % / 57 %) — **ce n'est pas un déséquilibre de classes.**
En revanche, **les drones du dataset sont en moyenne 23× plus petits que les oiseaux.**

### Ce que le modèle a réellement appris
Le réseau a trouvé un raccourci quasi parfait sur ces données : **« petit = drone, gros = oiseau »**.
La taille, fortement corrélée à la classe dans le dataset, est devenue un indice dominant — au lieu
de la vraie différence de forme (hélices, ailes, silhouette). C'est du **shortcut learning**.

Tant que la corrélation taille↔classe tient (sur la validation, même distribution), les métriques
sont excellentes. Dès qu'elle casse (photos externes : drones gros, oiseaux lointains minuscules),
le modèle s'effondre. C'est un **décalage de distribution (domain shift)**.

### Une nuance vérifiée image par image
Le biais ne s'exprime **que quand la forme est ambiguë** (objet flou, en contre-jour, lointain).
Sur un drone net et bien visible, la forme l'emporte et la classification est correcte ; sur un
petit point sans forme lisible, le modèle se rabat sur la taille — et se trompe. Chaque erreur de
mes photos s'explique ainsi, sans exception.

## 4. Conclusions d'ingénieur

- **Un score de validation élevé ne prouve pas la généralisation.** Il faut tester sur une
  distribution différente de l'entraînement.
- **En présence d'un biais de raccourci, augmenter le volume de données de même distribution
  renforce le biais** au lieu de le corriger. L'hypothèse initiale « il suffit d'un plus gros
  entraînement » a été **invalidée par les données**.
- **La qualité et la représentativité des données priment sur la quantité.** Un dataset dont les
  tailles d'objets ne recouvrent pas celles du terrain visé ne produira pas un modèle robuste.
- Corriger ce biais demande d'agir sur les **données** (recouvrir les distributions de tailles,
  augmentation ciblée) ou de **changer de dataset** pour un dont les échelles sont réalistes et
  comparables entre classes — pas simplement d'entraîner plus longtemps.

## 5. Notions mises en œuvre

Détection d'objets (boîtes, IoU, mAP50 / mAP50-95, precision / recall) · fine-tuning et oubli
catastrophique · métriques par classe · analyse de distribution d'un dataset · biais de raccourci
(*shortcut learning*) · décalage de distribution (*domain shift*) · early stopping / sur-apprentissage
· contrainte temps réel et inférence (CPU vs GPU, FPS).

## 6. Structure du dépôt

```
.
├── preparer_dataset.py      # réorganisation Kaggle -> format YOLO (train/valid, data.yaml)
├── voir_annotations.py      # vérification visuelle des annotations (boîtes sur images)
├── creer_sous_ensemble.py   # création de sous-ensembles pour entraînements progressifs
├── entrainer.py             # entraînement YOLOv8 (fine-tuning)
├── analyser_tailles.py      # ANALYSE : distribution des tailles d'objets par classe
├── tester_mon_modele.py     # test du modèle sur des images externes
└── README.md
```

## 7. Reproduire

```bash
python3 -m venv venv && source venv/bin/activate
pip install ultralytics
# 1. préparer le dataset au format YOLO
python3 preparer_dataset.py
# 2. (recommandé) vérifier les annotations
python3 voir_annotations.py
# 3. entraîner
python3 entrainer.py
# 4. analyser la distribution des tailles (le diagnostic)
python3 analyser_tailles.py
# 5. tester sur des images externes
python3 tester_mon_modele.py
```

## 8. Limites et suites

- Dataset unique : le biais de taille identifié est propre à ce dataset. L'étape suivante naturelle
  est de rechercher un dataset aux échelles réalistes (type *Drone-vs-Bird Challenge*) et de
  **vérifier sa distribution avec `analyser_tailles.py` avant tout entraînement**.
- Piste embarquée : comparaison nano / small (précision vs latence) pour un usage temps réel sur
  cible à ressources limitées.

---

*Projet mené dans une démarche d'apprentissage approfondi de la vision par ordinateur :
comprendre chaque étape, tester honnêtement, et diagnostiquer les défaillances plutôt que de
les masquer.*
