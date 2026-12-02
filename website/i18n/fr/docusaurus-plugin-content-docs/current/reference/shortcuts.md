# Raccourcis clavier

Référence complète des raccourcis clavier dans Rayforge.

<!-- prettier-ignore-start -->
:::note[Conventions de plateforme]
- **Linux/Windows :** touche `Ctrl`
- **macOS :** touche `Command`
- La documentation utilise `Ctrl` - les utilisateurs macOS remplacent par `Command`
:::
<!-- prettier-ignore-end -->

---

## Opérations sur les fichiers

| Raccourci      | Action           | Description                                   |
| -------------- | ---------------- | --------------------------------------------- |
| `Ctrl+N`       | Nouveau croquis  | Créer un nouveau croquis                      |
| `Ctrl+O`       | Ouvrir           | Ouvrir un projet existant                     |
| `Ctrl+S`       | Enregistrer      | Enregistrer le projet actuel                  |
| `Ctrl+Shift+S` | Enregistrer sous | Enregistrer le projet sous un nouveau fichier |
| `Ctrl+I`       | Importer         | Ouvrir la boîte de dialogue d'importation     |
| `Ctrl+E`       | Exporter         | Exporter le G-code                            |
| `Ctrl+Q`       | Quitter          | Quitter Rayforge                              |
| `Ctrl+,`       | Préférences      | Ouvrir la boîte de dialogue des préférences   |

---

## Édition et presse-papiers

| Raccourci          | Action                | Description                                |
| ------------------ | --------------------- | ------------------------------------------ |
| `Ctrl+Z`           | Annuler               | Annuler la dernière action                 |
| `Ctrl+Y`           | Rétablir              | Rétablir la dernière action annulée        |
| `Ctrl+Shift+Z`     | Rétablir (alternatif) | Raccourci de rétablissement alternatif     |
| `Ctrl+X`           | Couper                | Couper la sélection vers le presse-papiers |
| `Ctrl+C`           | Copier                | Copier la sélection vers le presse-papiers |
| `Ctrl+V`           | Coller                | Coller depuis le presse-papiers            |
| `Ctrl+A`           | Tout sélectionner     | Sélectionner tous les éléments du canevas  |
| `Ctrl+D`           | Dupliquer             | Dupliquer les éléments sélectionnés        |
| `Suppr`            | Supprimer             | Supprimer les éléments sélectionnés        |
| `Ctrl+Shift+Suppr` | Effacer               | Effacer tous les éléments du document      |

---

## Affichage et affichage

| Raccourci      | Action               | Description                                |
| -------------- | -------------------- | ------------------------------------------ |
| `H`            | Basculer les pièces  | Afficher/masquer la visibilité des pièces  |
| `T`            | Basculer les onglets | Afficher/masquer les onglets de maintien   |
| `Ctrl+Alt+C`   | Basculer la caméra   | Afficher/masquer la superposition caméra   |
| `F12`          | Vue 3D               | Basculer la fenêtre de prévisualisation 3D |
| `F11`          | Mode simulation      | Basculer le mode simulation                |
| `Ctrl+Shift+T` | Vue trajets          | Basculer la vue des trajets                |
| `Ctrl+Alt+W`   | Scinder la pièce     | Scinder la pièce en parties                |

### Contrôles de la vue 3D

| Raccourci | Action               | Description                                  |
| --------- | -------------------- | -------------------------------------------- |
| `1`       | Vue de dessus        | Passer à la vue de dessus                    |
| `2`       | Vue de face          | Passer à la vue de face                      |
| `3`       | Vue de droite        | Passer à la vue côté droit                   |
| `4`       | Vue de gauche        | Passer à la vue côté gauche                  |
| `5`       | Vue arrière          | Passer à la vue arrière                      |
| `7`       | Vue isométrique      | Passer à la vue isométrique                  |
| `P`       | Basculer perspective | Basculer entre perspective et orthographique |

---

## Pièces et organisation

| Raccourci    | Action                 | Description                                                                                               |
| ------------ | ---------------------- | --------------------------------------------------------------------------------------------------------- |
| `Ctrl+G`     | Grouper                | Grouper les éléments sélectionnés                                                                         |
| `Ctrl+U`     | Dissocier              | Dissocier le groupe sélectionné                                                                           |
| `Ctrl+Alt+S` | Ajouter du matériel    | Ajouter un élément de stock/matériau                                                                      |
| `Espace`     | Basculer la visibilité | Afficher/masquer les éléments sélectionnés dans la barre latérale (pièces, groupes, matière et workflows) |

Le raccourci `Espace` s'applique lorsque la barre latérale du document a le focus. Sur le canevas,
maintenez `Espace` et faites glisser pour panoramiquer.

Les workflows et les pièces se réorganisent par glisser-déposer dans la barre latérale.

---

## Onglets (onglets de maintien)

| Raccourci    | Action                             | Description                                   |
| ------------ | ---------------------------------- | --------------------------------------------- |
| `Ctrl+Alt+T` | Ajouter des onglets (équidistants) | Ajouter des onglets régulièrement espacés     |
| `T`          | Basculer la visibilité des onglets | Afficher/masquer la superposition des onglets |

---

## Alignement et distribution

### Alignement

| Raccourci      | Action           | Description                                                 |
| -------------- | ---------------- | ----------------------------------------------------------- |
| `Shift+Gauche` | Aligner à gauche | Aligner les éléments sélectionnés à gauche                  |
| `Shift+Droite` | Aligner à droite | Aligner les éléments sélectionnés à droite                  |
| `Shift+Haut`   | Aligner en haut  | Aligner les éléments sélectionnés en haut                   |
| `Shift+Bas`    | Aligner en bas   | Aligner les éléments sélectionnés en bas                    |
| `Shift+Orig`   | Aligner H-Centre | Aligner les éléments sélectionnés au centre horizontalement |
| `Shift+Fin`    | Aligner V-Centre | Aligner les éléments sélectionnés au centre verticalement   |

### Distribution

| Raccourci      | Action                  | Description                                          |
| -------------- | ----------------------- | ---------------------------------------------------- |
| `Ctrl+Shift+H` | Espacer horizontalement | Distribuer les éléments uniformément horizontalement |
| `Ctrl+Shift+V` | Espacer verticalement   | Distribuer les éléments uniformément verticalement   |

### Disposition

| Raccourci    | Action        | Description                     |
| ------------ | ------------- | ------------------------------- |
| `Ctrl+Alt+A` | Pixel parfait | Aligner sur la grille de pixels |

---

## Transformation

| Raccourci | Action            | Description                                        |
| --------- | ----------------- | -------------------------------------------------- |
| `Shift+H` | Miroir horizontal | Inverser les éléments sélectionnés horizontalement |
| `Shift+V` | Miroir vertical   | Inverser les éléments sélectionnés verticalement   |

---

## Contrôle de la machine

| Raccourci   | Action             | Description                                           |
| ----------- | ------------------ | ----------------------------------------------------- |
| `Ctrl+L`    | Panneau inférieur  | Basculer la visibilité du panneau inférieur           |
| `Ctrl+M`    | Mode déplacer tête | Activer « Clic sur le canevas pour déplacer la tête » |
| `Ctrl+&lt;` | Paramètres machine | Ouvrir la boîte de dialogue des paramètres machine    |
| `F1`        | À propos           | Afficher la boîte de dialogue À propos                |

<!-- prettier-ignore-start -->
:::note[Opérations machine]
Les opérations de contrôle de la machine (Origine, Cadrer, Envoyer, etc.)
n'ont actuellement pas de raccourcis par défaut mais sont accessibles via les boutons de la barre
d'outils ou les menus.
:::
<!-- prettier-ignore-end -->

---

## Navigation dans le canevas

### Contrôles de la souris

| Entrée                       | Action              | Description                        |
| ---------------------------- | ------------------- | ---------------------------------- |
| **Clic gauche**              | Sélectionner        | Sélectionner un élément            |
| **Glisser clic gauche**      | Déplacer            | Déplacer les éléments sélectionnés |
| **Ctrl+Glisser clic gauche** | Sélection par cadre | Sélectionner plusieurs éléments    |
| **Glisser clic milieu**      | Panoramique         | Déplacer le canevas                |
| **Molette de défilement**    | Zoom                | Zoomer avant/arrière               |
| **Ctrl+Molette**             | Zoom de précision   | Contrôle de zoom plus fin          |

### Touches fléchées

| Raccourci      | Action      | Description                                     |
| -------------- | ----------- | ----------------------------------------------- |
| `Flèches`      | Nudge       | Déplacer les éléments sélectionnés de 1 unité   |
| `Shift+Flèche` | Grand nudge | Déplacer les éléments sélectionnés de 10 unités |

---

## Éditeur de texte (éditeur G-code)

Lors de l'édition de G-code ou de champs de texte :

| Raccourci | Action            | Description                             |
| --------- | ----------------- | --------------------------------------- |
| `Ctrl+Z`  | Annuler           | Annuler l'édition de texte              |
| `Ctrl+Y`  | Rétablir          | Rétablir l'édition de texte             |
| `Ctrl+A`  | Tout sélectionner | Sélectionner tout le texte              |
| `Ctrl+X`  | Couper            | Couper le texte sélectionné             |
| `Ctrl+C`  | Copier            | Copier le texte sélectionné             |
| `Ctrl+V`  | Coller            | Coller le texte                         |
| `Ctrl+F`  | Rechercher        | Rechercher du texte (si pris en charge) |

---

## Référence rapide par catégorie

### Les plus utilisés (Top 10)

1. `Ctrl+Z` / `Ctrl+Y` - Annuler/Rétablir
2. `Ctrl+C` / `Ctrl+V` - Copier/Coller
3. `Ctrl+D` - Dupliquer
4. `Suppr` - Supprimer
5. `Ctrl+A` - Tout sélectionner
6. `Ctrl+N` - Nouveau croquis
7. `Ctrl+O` - Ouvrir
8. `Ctrl+S` - Enregistrer
9. `H` - Basculer les pièces
10. `F12` - Vue 3D

### Affichage et visualisation

- `H` - Masquer/afficher les pièces
- `T` - Masquer/afficher les onglets
- `Ctrl+Alt+C` - Basculer la caméra
- `F12` - Vue 3D
- `F11` - Mode simulation
- `Ctrl+Shift+T` - Vue trajets
- `1`, `2`, `3`, `4`, `5`, `7` - Présélections de vue 3D
- `P` - Basculer perspective

### Édition et transformation

- `Ctrl+Z` / `Ctrl+Y` - Annuler/Rétablir
- `Ctrl+X` / `Ctrl+C` / `Ctrl+V` - Couper/Copier/Coller
- `Ctrl+D` - Dupliquer
- `Suppr` - Supprimer
- `Shift+H` / `Shift+V` - Miroir H/V
- `Ctrl+G` / `Ctrl+U` - Grouper/Dissocier

### Alignement

- `Shift+Touches fléchées` - Aligner sur les bords
- `Shift+Orig` / `Shift+Fin` - Aligner au centre
- `Ctrl+Shift+H` / `Ctrl+Shift+V` - Distribuer
- `Ctrl+Alt+A` - Pixel parfait

---

## Personnaliser les raccourcis

<!-- prettier-ignore-start -->
:::note[Raccourcis personnalisés]
Les raccourcis clavier sont actuellement codés en dur. La
configuration de raccourcis personnalisés pourrait être ajoutée dans les futures versions.
:::
<!-- prettier-ignore-end -->

**Limitations actuelles :**

- Les raccourcis ne peuvent pas être modifiés sans modifier le code source
- Pas d'interface graphique pour la personnalisation des raccourcis
- Certaines actions peuvent ne pas avoir de raccourcis attribués

**Demande de fonctionnalité :** Si tu as besoin de raccourcis personnalisés, ouvre un ticket sur
GitHub.

---

## Trucs et astuces

### Conseils d'efficacité

1. **Apprends d'abord les raccourcis d'édition** - `Ctrl+Z/Y/C/V/D` sont utilisés constamment
2. **Utilise les bascules à touche unique** - `H`, `T`, `P` pour des changements de vue rapides
3. **Raccourcis de vue 3D** - `1`, `2`, `7` pour un changement de vue instantané
4. **Raccourcis d'alignement** - `Shift+Flèche` plus rapide que de cliquer sur les boutons
   d'alignement
5. **Mode simulation** - `F11` pour vérifier rapidement l'exécution

### Raccourcis de flux de travail

**Cycle d'édition rapide :**

```
1. Nouveau croquis (Ctrl+N) ou Ouvrir (Ctrl+O)
2. Disposer les éléments (touches fléchées, Shift+Flèche pour l'alignement)
3. Dupliquer les pièces (Ctrl+D)
4. Vérifier en 3D (F12)
5. Simuler (F11)
6. Enregistrer (Ctrl+S) ou Exporter (Ctrl+E)
```

**Positionnement de précision :**

```
1. Sélectionner l'élément
2. Touches fléchées pour des ajustements de 1mm
3. Shift+Flèche pour des sauts de 10mm
4. Shift+Orig/Fin pour le centrage
```

### Raccourcis cachés

Certains raccourcis moins connus :

- `Ctrl+,` - Accès rapide aux préférences (standard sur macOS, fonctionne ici aussi)
- `Ctrl+Shift+Z` - Rétablissement alternatif (pour les utilisateurs qui préfèrent cela à Ctrl+Y)
- `Ctrl+Alt+A` - Alignement pixel parfait pour un placement précis
- `Ctrl+Alt+T` - Placement rapide d'onglets équidistants

---

## Différences de plateforme

### Linux

- Utilise le modificateur `Ctrl` standard
- Tous les raccourcis fonctionnent comme documenté
- Les raccourcis standard GTK s'appliquent dans les champs de texte

### Windows

- Utilise le modificateur `Ctrl` standard
- Identique aux raccourcis Linux
- Les touches spécifiques Windows (touche Win) ne sont pas utilisées

### macOS

- `Ctrl` correspond à `⌘ (Command)`
- `Alt` correspond à `⌥ (Option)`
- Les conventions standard macOS s'appliquent
- `Cmd+Q` pour quitter (au lieu de Ctrl+Q)

---

## Résolution des problèmes de raccourcis

### Raccourci ne fonctionnant pas

**Problèmes courants :**

1. **Focus sur le mauvais élément** - Assure-toi que le canevas ou la fenêtre principale a le focus,
   pas un champ de texte
2. **Application conflictuelle** - Une autre application peut intercepter le raccourci
3. **Raccourci de l'environnement de bureau** - Les raccourcis système peuvent remplacer (par
   exemple, Alt+F4)
4. **Pavé numérique vs rangée de chiffres** - Utilise la rangée de chiffres pour les raccourcis de
   vue 3D, pas le pavé numérique

**Solutions :**

- Clique sur le canevas pour t'assurer qu'il a le focus
- Vérifie les raccourcis clavier du système pour les conflits
- Essaye l'action du menu à la place pour vérifier la fonctionnalité

### Touches de modification

**Si Ctrl ne fonctionne pas :**

- Vérifie que Verr. Maj est désactivé (peut interférer sur certains systèmes)
- Essaye Ctrl des deux côtés du clavier
- Vérifie les paramètres de disposition du clavier

**Si Alt ne fonctionne pas :**

- Certains gestionnaires de fenêtres capturent Alt pour le déplacement de fenêtres
- Essaye de désactiver les raccourcis Alt du gestionnaire de fenêtres
- Utilise les éléments de menu comme alternative

---

## Aide-mémoire des raccourcis

**Imprime cette référence rapide :**

| Catégorie       | Raccourci    | Action               |
| --------------- | ------------ | -------------------- |
| **Fichier**     | Ctrl+N       | Nouveau croquis      |
|                 | Ctrl+O       | Ouvrir               |
|                 | Ctrl+S       | Enregistrer          |
|                 | Ctrl+Shift+S | Enregistrer sous     |
|                 | Ctrl+I       | Importer             |
|                 | Ctrl+E       | Exporter             |
|                 | Ctrl+Q       | Quitter              |
|                 | Ctrl+,       | Préférences          |
| **Édition**     | Ctrl+Z       | Annuler              |
|                 | Ctrl+Y       | Rétablir             |
|                 | Ctrl+C       | Copier               |
|                 | Ctrl+V       | Coller               |
|                 | Ctrl+D       | Dupliquer            |
|                 | Suppr        | Supprimer            |
| **Affichage**   | H            | Pièces               |
|                 | T            | Onglets              |
|                 | Ctrl+Alt+C   | Caméra               |
|                 | F12          | Vue 3D               |
|                 | 1/2/3/4/5/7  | Présélections de vue |
|                 | P            | Perspective          |
| **Aligner**     | Shift+Gauche | Aligner à gauche     |
|                 | Shift+Droite | Aligner à droite     |
|                 | Shift+Haut   | Aligner en haut      |
|                 | Shift+Bas    | Aligner en bas       |
|                 | Shift+Orig   | H-Centre             |
|                 | Shift+Fin    | V-Centre             |
| **Simuler**     | F11          | Mode                 |
| **Transformer** | Shift+H      | Miroir H             |
|                 | Shift+V      | Miroir V             |
|                 | Ctrl+G       | Grouper              |
|                 | Ctrl+U       | Dissocier            |
| **Machine**     | Ctrl+L       | Panneau inférieur    |
|                 | Ctrl+M       | Mode déplacer tête   |
|                 | Ctrl+&lt;    | Paramètres machine   |
|                 | F1           | À propos             |

---

## Pages connexes

- [Fenêtre principale](../ui/main-window.md) - Aperçu de l'interface
- [Outils du canevas](../ui/canvas-tools.md) - Interaction avec le canevas
- [Prévisualisation 3D](../ui/3d-preview.md) - Contrôles de la vue 3D
