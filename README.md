# YOLO Object Detection

Application Python de detection d'objets dans une image avec YOLO, OpenCV et Streamlit.

Le projet detecte automatiquement plusieurs objets dans une image, affiche les classes reconnues, la probabilite associee a chaque detection et le nombre total d'objets par categorie.

## Fonctionnalites

- detection d'objets sur image
- affichage des boites englobantes
- affichage de la probabilite par objet
- comptage par categorie
- telechargement de l'image annotee
- parametrage du seuil de confiance
- parametrage du seuil IoU

## Exemples d'objets detectables

- personnes
- voitures
- chiens
- velos
- et toutes les classes supportees par le modele YOLO utilise

## Stack technique

- Python
- Ultralytics YOLO
- OpenCV
- NumPy
- Pillow
- Streamlit

## Structure du projet

```text
object-detection-app/
├── app.py
├── detector.py
├── requirements.txt
├── README.md
└── tests/
    └── test_detector.py
```

## Installation

```bash
pip install -r requirements.txt
```

## Lancer l'application

```bash
streamlit run app.py
```

## Modele YOLO

Par defaut, l'application utilise `yolov8n.pt`.

Deux possibilites :

- laisser Ultralytics telecharger automatiquement le modele au premier lancement
- placer manuellement un modele YOLO compatible dans le dossier du projet

## Tests

```bash
python -m unittest discover -s tests -v
```

## Notes

- une connexion Internet peut etre necessaire au premier lancement si le modele n'est pas deja present
- les performances dependent du modele choisi et de la machine
- le projet est pense pour des images statiques, pas pour la video en temps reel

## Ameliorations possibles

- support webcam
- export JSON des detections
- filtrage par classe
- traitement d'un dossier complet d'images
