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

Le lancement privilégie la fluidité en demandant du 720p à 60 FPS. Si le pilote fournit directement un mode
inférieur compatible, il est conservé. Si aucune image exploitable n’arrive,
l’application essaie 30 FPS, puis le 720p et le 640 × 480. La résolution des
images reçues et la cadence déclarée par le pilote sont affichées dans le terminal.
La cadence affichée à l’écran peut être plus basse selon le coût du traitement.
La caméra est lue en continu et seule son image la plus récente est traitée pour
éviter d’accumuler du retard. Le masque de sélection est réutilisé au sein de
chaque image, puis recalculé pour l’image suivante.

Pour mesurer les FPS traités et l’âge de l’image depuis sa réception :

```bash
python invisibility_cloak.py --stats
```

Cet âge inclut le traitement Python, mais pas le délai interne du capteur ou du pilote.

Le fond est calculé par médiane de plusieurs images. La pipette sélectionne une
région de tissu et apprend ses rapports de couleur, avec une tolérance aux plis,
aux ombres et aux arrondis HSV. Les zones de couleur compatible sont reliées aux
zones détectées avec certitude, puis suivies d’une image à l’autre. Cela évite de
traiter chaque nuance du tissu comme une couleur différente ou de sélectionner
une tache rouge isolée sur le visage.

Le masque est nettoyé par ouverture puis fermeture morphologique, avec un noyau
elliptique. Les couleurs de premier plan observées à proximité servent à
reconstruire le bord, puis un flou gaussien adoucit le masque alpha. La fusion utilise
`premier_plan_nettoyé * (1 - alpha) + fond * alpha`. Le nettoyage des couleurs
évite de réintroduire du rouge lorsque le flou rend le bord partiellement transparent.
Une restauration des couleurs limitée à deux pixels autour du contour atténue
les liserés résiduels. Elle mélange des couleurs observées, sans soustraire un
canal, pour éviter de transformer un liseré coloré en bord noir.

## Dépannage

- **Caméra inaccessible :** fermez les applications qui l’utilisent et essayez
  un autre index avec `--camera`. Sur macOS, autorisez le terminal dans
  *Réglages Système → Confidentialité et sécurité → Appareil photo*.
- **Contours ou détection imprécis :** utilisez la pipette et les réglages (`T`).
  Cliquez au centre du tissu, loin des doigts et de la bordure, pour recalibrer
  la teinte, sa tolérance et les seuils de saturation et de luminosité.
  Préférez un tissu uni bien éclairé et recapturez le fond (`B`) si la scène change.
  `Cleanup` règle l’ouverture et la fermeture du masque ; des valeurs élevées
  peuvent supprimer les petits détails. `Feather` règle le rayon du flou gaussien
  en pixels (`2` donne un noyau de `5 × 5` ; `0` désactive le lissage).
  `Expansion` étend la recherche des couleurs voisines pour corriger les bords.
  Commencez avec leurs valeurs par défaut (`1`, `2` et `1`). Évitez les valeurs
  trop grandes près des doigts.
  Si la peau et le tissu ont une couleur proche, un tissu vert ou bleu facilite
  leur séparation.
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
