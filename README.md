# Cape invisible

Remplace un tissu coloré par le fond de la webcam, en temps réel avec Python et OpenCV.

## Lancer

Python 3.10+, une webcam et un bureau graphique sont nécessaires.

```bash
git clone https://github.com/ElFamosoBandito/cape-invisible.git
cd cape-invisible
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python invisibility_cloak.py
```

Sous Windows (cmd), utilise `py` à la place de `python3`, puis
`.venv\Scripts\activate.bat` pour activer l’environnement.

1. Sors du champ pendant le compte à rebours et la capture du fond.
2. Reviens avec un tissu rouge, vert ou bleu.
3. Clique au centre du tissu pour calibrer la couleur.

Garde la caméra fixe et un éclairage stable.

## Commandes

| Action | Effet |
| --- | --- |
| Clic sur le tissu | Calibrer la couleur |
| `B` | Recapturer le fond |
| `P` | Changer de couleur prédéfinie |
| `T` | Afficher les réglages |
| `M` | Changer de vue : résultat, masque, HSV, comparaison |
| `Q` / Échap | Quitter |

## Options utiles

```bash
python invisibility_cloak.py --camera 1 --preset vert
python invisibility_cloak.py --stats
python invisibility_cloak.py --width 640 --height 480
python invisibility_cloak.py --frames 5 --countdown 2
python invisibility_cloak.py --help
```

Par défaut : 720p, miroir activé, fond calculé sur 30 images.
La caméra reçoit une demande de 60 FPS ; le pilote peut fournir une cadence inférieure.
`--stats` affiche les FPS traités. Réduis la résolution si l’affichage est lent.

Caméra inaccessible ? Ferme les autres applications qui l’utilisent. Sur macOS,
autorise le terminal dans **Réglages Système → Confidentialité et sécurité → Appareil photo**.
Pour corriger la détection, utilise la pipette puis les réglages (`T`). Un lissage
élevé peut effacer les petits détails ; commence avec `Cleanup = 1`, `Feather = 2`.

## Tests

```bash
python -m unittest discover -s tests
```

## Licence

[MIT](LICENSE).
