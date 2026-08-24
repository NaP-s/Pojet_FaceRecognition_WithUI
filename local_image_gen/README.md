# Generateur d'images local

Generation d'images texte -> image qui tourne entierement sur votre machine :
les poids sont sur votre disque, rien n'est envoye a un service tiers, et aucun
filtre n'est applique ni sur le prompt ni sur l'image produite.

Concretement, « non censure » veut dire ici :

- le *safety checker* et le watermarker invisible sont retires du pipeline
  apres chargement (`engine._strip_filters`) ;
- le prompt est transmis mot pour mot au modele, sans reecriture ni liste de
  mots interdits ;
- avec `--offline`, `HF_HUB_OFFLINE` et la telemetrie sont coupes : plus aucune
  requete reseau, meme au chargement.

Le resultat depend surtout du **checkpoint** que vous chargez : les modeles de
base (SDXL, SD 1.5) restent orientes par leurs donnees d'entrainement. Les
fine-tunes communautaires se chargent via `--model chemin/vers/fichier.safetensors`.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate   # Windows : .venv\Scripts\activate
pip install -r local_image_gen/requirements.txt
```

Pour une carte NVIDIA, installez torch avec CUDA avant le reste :

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Verifiez ce qui est detecte :

```bash
python -m local_image_gen.cli --info
```

## Recuperer un modele

Une seule fois, puis tout peut tourner hors ligne :

```bash
python -m local_image_gen.download_models sdxl
```

| Preset         | VRAM indicative | Remarque                                    |
| -------------- | --------------- | ------------------------------------------- |
| `sd15`         | ~4 Go           | leger, immense ecosysteme de fine-tunes     |
| `sdxl`         | ~10 Go          | bon compromis par defaut                    |
| `sdxl-turbo`   | ~8 Go           | 1 a 4 pas, guidance 0, iteration rapide     |
| `sd35-medium`  | ~12 Go          | licence a accepter sur HF                   |
| `flux-schnell` | ~24 Go          | Apache 2.0, 4 pas suffisent                 |

Sous les 10 Go de VRAM, l'offload CPU s'active tout seul : plus lent, mais ca passe.
Sans GPU, le CPU fonctionne aussi (comptez plusieurs minutes par image en 512x512).

## Ligne de commande

```bash
python -m local_image_gen.cli "un phare dans la tempete, peinture a l'huile" \
    --model sdxl --steps 30 --guidance 6.5 --seed 1234 --batch 4 --offline
```

Options utiles :

| Option              | Effet                                                      |
| ------------------- | ---------------------------------------------------------- |
| `-n, --negative`    | prompt negatif                                             |
| `--seed`            | graine ; `-1` = aleatoire, le batch incremente la graine   |
| `--scheduler`       | `euler`, `euler_a`, `dpmpp_2m`, `dpmpp_sde`, `unipc`, ...  |
| `--clip-skip`       | `0` laisse le defaut du modele                             |
| `--lora f.safetensors:0.8` | LoRA + poids, repetable                             |
| `--init img.png --strength 0.6` | img2img                                        |
| `--offline`         | interdit tout acces reseau                                 |

## Interface web

```bash
python -m local_image_gen.app --offline
```

Puis http://127.0.0.1:7860. Le serveur n'ecoute que sur la boucle locale et ne
cree aucun tunnel public (`share=False`).

## Sorties

Les PNG partent dans `outputs/`, avec les parametres inscrits dans les
metadonnees du fichier (bloc `parameters` au format habituel + JSON complet).
Une image se rejoue donc a l'identique a partir de son propre fichier.

## Tests

Ils tournent sans torch ni diffusers (les dependances lourdes sont simulees) :

```bash
python -m local_image_gen.tests.test_engine
```

## Architecture

| Fichier               | Role                                                        |
| --------------------- | ----------------------------------------------------------- |
| `config.py`           | presets, chemins, detection GPU/precision, mode hors ligne  |
| `engine.py`           | chargement des pipelines, retrait des filtres, generation   |
| `cli.py`              | interface ligne de commande                                 |
| `app.py`              | interface web Gradio                                        |
| `download_models.py`  | recuperation explicite des poids                            |

`engine.py` filtre les parametres d'appel sur la signature reelle du pipeline :
c'est ce qui permet de servir SD 1.5, SDXL, SD 3.5 et FLUX avec le meme code,
sans planter sur les parametres que tel ou tel modele n'accepte pas.

## Perimetre

Cet outil fait du texte -> image (et img2img). Il n'est pas relie a la partie
reconnaissance faciale du depot et ne fait pas d'insertion de visage : pas de
face-swap, pas de generation a partir de l'identite d'une personne reelle.

Vous restez responsable de ce que vous produisez : les images de personnes
reelles sans leur accord et, evidemment, tout contenu sexuel impliquant des
mineurs sont interdits par la loi, quel que soit l'outil utilise. Verifiez
aussi la licence du checkpoint que vous chargez, elles ne se valent pas toutes.
