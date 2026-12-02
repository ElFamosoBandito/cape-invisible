# Cape invisible

Un effet de cape d’invisibilité en temps réel avec Python, OpenCV et NumPy.
Le tissu d’une couleur choisie est remplacé par une image du fond capturée au démarrage.

## Installation

Prérequis : Python 3.10 ou plus récent, une webcam et une session graphique locale.
Téléchargez ou clonez ce dépôt, puis ouvrez un terminal dans son dossier.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python invisibility_cloak.py
```

Sous Windows, utilisez `py` à la place de `python3` pour créer l’environnement,
puis `.venv\Scripts\activate` pour l’activer depuis l’invite de commandes.

Sortez du champ pendant le compte à rebours et la capture du fond. Revenez ensuite
avec un tissu rouge, vert ou bleu. Gardez la caméra fixe et un éclairage stable ;
tout objet de la couleur cible peut être remplacé, y compris les vêtements.

## Commandes

Cliquez dans la fenêtre vidéo pour lui donner le focus.

| Touche / action | Effet |
| --- | --- |
| `B` | Recapturer le fond |
| `P` | Choisir le rouge, le vert ou le bleu |
| Clic gauche sur le tissu | Calibrer la couleur avec la pipette |
| `M` | Afficher le résultat, le masque, les canaux HSV ou la comparaison |
| `T` | Afficher ou masquer les curseurs de réglage |
| `Q` / Échap | Quitter |

## Options

```bash
python invisibility_cloak.py --camera 1 --preset vert
python invisibility_cloak.py --help
```

| Option | Défaut | Description |
| --- | --- | --- |
| `--camera` | `0` | Index de la webcam ; essayez `1` si nécessaire |
| `--preset` | `rouge` | Couleur initiale : `rouge`, `vert` ou `bleu` |
| `--width` / `--height` | `1280` / `720` | Résolution demandée, selon les capacités de la caméra |
| `--frames` | `30` | Nombre d’images pour calculer la médiane du fond |
| `--countdown` | `3.0` | Attente avant capture, en secondes |
| `--no-mirror` | — | Désactiver le miroir horizontal |

## Fonctionnement

Le fond est calculé par médiane de plusieurs images. Chaque image de la webcam
est ensuite convertie en HSV pour isoler la couleur du tissu. Des opérations
morphologiques nettoient le masque, un dégradé extérieur adoucit les contours, puis une fusion
alpha remplace la zone détectée par le fond.

## Dépannage

- **Caméra inaccessible :** fermez les applications qui l’utilisent et essayez
  un autre index avec `--camera`. Sur macOS, autorisez le terminal dans
  *Réglages Système → Confidentialité et sécurité → Appareil photo*.
- **Contours ou détection imprécis :** utilisez la pipette et les réglages (`T`).
  Préférez un tissu uni bien éclairé et recapturez le fond (`B`) si la scène change.
  Dans les réglages, `Expansion` étend la zone remplacée pour couvrir le liseré
  coloré ; `Feather` adoucit sa bordure extérieure sans rendre le tissu transparent.
  Augmentez légèrement `Expansion` si un liseré persiste, ou réduisez-la si des
  détails voisins disparaissent.
- **Affichage lent :** essayez `--width 640 --height 480`.
- **Fenêtre indisponible :** l’application nécessite un bureau graphique et
  `opencv-python` avec affichage, pas la variante `opencv-python-headless`.

## Tests

Les tests du traitement d’image s’exécutent sans webcam ni fenêtre :

```bash
python -m unittest discover -s tests
```

## Licence

[MIT](LICENSE).
