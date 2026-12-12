# Importer des fichiers

Rayforge prend en charge l'importation de divers formats de fichiers, tant vectoriels que
matriciels. Cette page explique comment importer des fichiers et les optimiser pour obtenir les
meilleurs résultats.

## Formats de fichiers pris en charge

### Formats vectoriels

| Format          | Extension         | Méthode d'importation                                     | Idéal pour                                   |
| --------------- | ----------------- | --------------------------------------------------------- | -------------------------------------------- |
| **SVG**         | `.svg`, `.svgz`   | Vecteurs directs ou vectorisation                         | Graphiques vectoriels, logos, dessins        |
| **DXF**         | `.dxf`            | Vecteurs directs                                          | Dessins CAO, plans techniques                |
| **CorelDRAW**   | `.cdr`            | Vecteurs directs                                          | Dessins CorelDRAW                            |
| **PDF**         | `.pdf`            | Vecteurs directs ou vectorisation                         | Documents avec contenu vectoriel             |
| **LightBurn**   | `.lbrn`, `.lbrn2` | Vecteurs directs                                          | Projets LightBurn                            |
| **Ruida**       | `.rd`             | Vecteurs directs                                          | Fichiers de tâches contrôleur Ruida          |
| **Illustrator** | `.ai`             | Vecteurs directs ou vectorisation                         | Logos issus d'Illustrator                    |
| **EPS**         | `.eps`, `.ps`     | Vecteurs directs ou vectorisation (nécessite Ghostscript) | Logos, fichiers d'impression                 |
| **HPGL**        | `.plt`, `.hpgl`   | Vecteurs directs                                          | Fichiers de traceur et de plotter de découpe |
| **G-code**      | `.gcode`, `.nc`   | Vecteurs directs                                          | Sortie G-code de FAO et laser                |

### Formats matriciels

| Format   | Extension       | Méthode d'importation | Idéal pour                           |
| -------- | --------------- | --------------------- | ------------------------------------ |
| **PNG**  | `.png`          | Vectorisation         | Photos, images avec transparence     |
| **JPEG** | `.jpg`, `.jpeg` | Vectorisation         | Photos, images à tons continus       |
| **BMP**  | `.bmp`          | Vectorisation         | Graphiques simples, captures d'écran |
| **GIF**  | `.gif`          | Vectorisation         | Graphiques simples, animations       |
| **TIFF** | `.tif`, `.tiff` | Vectorisation         | Numérisations, fichiers d'impression |
| **WebP** | `.webp`         | Vectorisation         | Images web                           |

<!-- prettier-ignore-start -->
:::note[Importation d'images matricielles]
Toutes les images matricielles sont **vectorisées** pour créer des tracés vectoriels utilisables
pour les opérations laser. La qualité dépend de la configuration de la vectorisation.
:::
<!-- prettier-ignore-end -->

---

## Importer des fichiers

### La boîte de dialogue d'importation

Rayforge dispose d'une boîte de dialogue d'importation unifiée offrant un aperçu en direct et des
options de configuration pour tous les types de fichiers pris en charge. La boîte de dialogue permet
de :

- **Prévisualiser l'importation** avant de l'ajouter au document
- **Configurer les paramètres de vectorisation** pour les images matricielles
- **Choisir la méthode d'importation** pour les fichiers SVG (vecteurs directs ou vectorisation)
- **Ajuster les paramètres** comme le seuil, l'inversion et le seuil automatique

![Boîte de dialogue d'importation](/screenshots/import-dialog-svg.webp)

**Mode d'importation** propose les façons de lire un format, et n'apparaît que lorsqu'il y en a
plusieurs :

- **Utiliser les vecteurs originaux** importe la géométrie stockée dans le fichier.
- **Importer l'image entière** apporte l'image comme une seule image.
- **Vectoriser l'image** convertit un bitmap en vecteurs ; les réglages de vectorisation
  apparaissent en dessous.

Les formats qui n'ont qu'une façon d'être lus masquent le choix, et le groupe ne contient que les
réglages de cette façon.

### Source des calques

**Source des calques** décide ce en quoi l'import divise le fichier, et c'est de là que viennent les
workflows et les étapes. Cela ne change ni les groupes ni les pièces : ils sont toujours la
structure que le fichier possède.

Tous les formats proposent **Import à plat**, qui met tout dans un seul workflow. Les formats qui
peuvent exprimer davantage proposent aussi les calques du fichier, et certains **Couleurs**, une
unité par couleur. Choisir **Import à plat** masque la liste des calques, car il n'y a rien à
sélectionner.

Un fichier avec un seul calque le liste quand même. Le dernier calque restant ne peut pas être
désactivé, de sorte qu'un import apporte toujours quelque chose.

### Workflows

**Workflow** décide où vont les pièces importées. **Nouveau workflow** est la valeur par défaut :
l’importation crée son propre workflow avec une étape par calque source, de sorte que le contenu
importé reste séparé du reste du document. Chaque étape est nommée d’après son opération et son
calque, par exemple **Contour Inside** ; avec une source de couleurs, d’après l’opération et la
couleur, par exemple **Contour #ff0000**. Choisir un workflow existant y ajoute toutes les pièces
importées.

**Ordre d'exécution** apparaît tant que **Nouveau flux de travail** est choisi, car il décrit le
flux que l'importation crée ; un flux existant s'exécute déjà dans son propre ordre. Il décide si
les calques s'exécutent l'un après l'autre (**Étape par étape**) ou si chaque pièce est terminée sur
tous ses calques avant de commencer la suivante (**Pièce par pièce**). Étape par étape convient à un
fichier dont les calques sont des étapes d'un même travail, comme découper puis graver le même
dessin. Pièce par pièce convient à un fichier dont les groupes réunissent les calques de chaque
pièce.

Lorsque les groupes d'un fichier réunissent les calques d'une pièce, l'étape de chaque calque cible
le groupe, avec une portée limitée à ce calque. La ligne de la cible sous l'étape indique quel
calque elle exécute, par exemple **block1 · Inside**, de sorte qu'un bloc peut être la cible de
plusieurs opérations tandis que chacune s'en tient à sa propre géométrie.

La boîte de dialogue est la même pour tous les formats. Ce qui change, c'est ce qu'un format peut
exprimer : un fichier vectoriel propose ses calques, un bitmap propose les réglages de tracé, et un
format sans choix propre masque entièrement le groupe de réglages.

Les fichiers qui portent leurs propres groupes, comme les blocs DXF et les fichiers LightBurn, sont
importés avec cette structure : l'arborescence du document montre les groupes imbriqués comme dans
le fichier, et chaque pièce figure sous le groupe auquel elle appartient. Déplacer ou mettre à
l'échelle un groupe déplace tout ce qu'il contient. Recharger le fichier après une modification
conserve les groupes et associe chaque pièce à son homologue dans la nouvelle version.

### Méthode 1 : Menu Fichier

1. **Importer un fichier** (ou Ctrl+I)
2. **Sélectionner ton fichier** dans le sélecteur de fichiers
3. **Configurer les paramètres d'importation** dans la boîte de dialogue
4. **Prévisualiser** le résultat avant l'importation
5. **Cliquer sur Importer** pour ajouter au canevas et à l'arborescence du document

### Méthode 2 : Glisser-déposer

1. **Faire glisser le fichier** depuis le gestionnaire de fichiers
2. **Déposer sur** le canevas de Rayforge
3. **Configurer les paramètres d'importation** dans la boîte de dialogue
4. **Prévisualiser** le résultat avant l'importation
5. **Cliquer sur Importer** pour ajouter au canevas et à l'arborescence du document

Rayforge enregistre aussi ses formats d'importation auprès du système d'exploitation : un
double-clic sur un fichier pris en charge, ou **Ouvrir avec → Rayforge**, ouvre donc directement la
boîte de dialogue d'importation.

### Méthode 3 : Ligne de commande

```bash
# Ouvrir Rayforge avec un fichier
rayforge myfile.svg

# Plusieurs fichiers
rayforge file1.svg file2.dxf
```

### Redimensionnement automatique à l'importation

Lors de l'importation de fichiers plus grands que la zone de travail de ta machine, Rayforge
effectuera automatiquement les actions suivantes :

1. **Réduire** le contenu importé pour qu'il tienne dans les limites de la machine
2. **Préserver les proportions** lors de la mise à l'échelle
3. **Centrer** le contenu mis à l'échelle dans l'espace de travail
4. **Afficher une notification** avec la possibilité d'annuler le redimensionnement

La notification de redimensionnement apparaît sous forme de message toast :

- ⚠️ « L'élément importé était plus grand que la zone de travail et a été réduit pour s'ajuster. »
- Inclut un bouton **« Réinitialiser »** pour annuler le redimensionnement automatique
- Le toast reste visible jusqu'à ce qu'il soit ignoré ou que l'action de réinitialisation soit
  effectuée

Cela garantit que tes dessins s'adaptent toujours aux capacités de ta machine tout en t'offrant la
flexibilité de restaurer la taille d'origine si nécessaire.

### Garder les fichiers importés synchronisés

Lors de l'importation, Rayforge conserve un lien vers le fichier sur le disque. Si le fichier change
plus tard — par exemple après l'avoir modifié et réenregistré dans Inkscape ou dans ton logiciel de
CAO — Rayforge propose de recharger le contenu importé, afin que ton projet ne conserve pas une
géométrie obsolète.

![La boîte de dialogue « Fichier importé modifié »](/screenshots/source-changed-dialog.webp)

Cette fonction est contrôlée par l'option **Surveiller les fichiers importés** dans Paramètres →
Général. Lorsqu'elle est activée (valeur par défaut), Rayforge vérifie les fichiers liés tant que le
projet est ouvert — y compris juste après son ouverture — et affiche une boîte de dialogue pour
chaque fichier modifié sur le disque :

- **Recharger** remplace le contenu importé par la nouvelle version. La position, la taille et les
  réglages des pièces concernées sont conservés, et l'ensemble du rechargement constitue une seule
  étape d'annulation.
- **Ignorer** conserve le contenu actuel. Tu seras à nouveau consulté la prochaine fois que le
  fichier changera.
- Active **Toujours recharger ce fichier sans demander** pour recharger ce fichier automatiquement à
  partir de maintenant. Les fichiers ainsi marqués sont rechargés sans demander.

Lorsque plusieurs fichiers liés ont changé en même temps, la boîte de dialogue les liste et te
permet de choisir ceux à recharger.

<!-- prettier-ignore-start -->
:::note[Le rechargement ajuste le document]
Le rechargement remet le document en accord avec le fichier : les éléments qui y ont été ajoutés
apparaissent dans le projet, les éléments qui n'en font plus partie sont supprimés, et les ponts de
maintien qui se retrouvent à plus de 1 mm du nouveau contour sont abandonnés. Les éléments que tu
as modifiés dans Rayforge restent inchangés. Une notification résume ce que le rechargement a
modifié.
:::
<!-- prettier-ignore-end -->

### Rechargement et reliaison manuels

Tu peux aussi recharger ou relier manuellement à tout moment via **Fichier → Recharger depuis le
disque** et **Fichier → Relier le fichier source…**, ou via le menu contextuel de la sélection sur
le canevas, de la barre latérale ou du navigateur d'actifs. **Recharger depuis le disque** relit les
fichiers derrière les pièces sélectionnées. Lorsque le fichier lié est introuvable, Rayforge propose
de le relier à la place.

**Relier le fichier source…** fait pointer une source importée vers un autre fichier. C'est utile
lorsqu'un fichier a été déplacé ou renommé, ou lorsqu'un projet est ouvert sur un autre ordinateur
et que le fichier lié est absent. Les pièces conservent leur position et leurs réglages et affichent
le contenu du nouveau fichier.

---

## Importation SVG

SVG (Scalable Vector Graphics) est le **format recommandé** pour les dessins vectoriels.

<!-- prettier-ignore-start -->
:::tip[Automatiser l'affectation des étapes]
Tu peux configurer
[Règles de couleur](../application-settings/color-rules.md) pour affecter automatiquement les types
d'étape (Contour, Gravure, etc.) en fonction des couleurs de ton SVG. Lorsque des règles existent,
la boîte de dialogue d'importation regroupe par défaut les formes par couleur afin que les règles
prennent effet.
:::
<!-- prettier-ignore-end -->

### Options d'importation dans la boîte de dialogue

Lors de l'importation SVG, la boîte de dialogue propose un commutateur pour choisir entre deux
méthodes :

#### 1. Utiliser les vecteurs originaux (Recommandé)

Cette option est activée par défaut dans la boîte de dialogue d'importation.

**Fonctionnement :**

- Analyse le SVG et convertit les tracés directement en géométrie Rayforge
- Préservation haute fidélité des courbes et formes
- Conservation exacte des données vectorielles

**Avantages :**

- Meilleure qualité et précision
- Tracés modifiables
- Taille de fichier réduite

**Inconvénients :**

- Certaines fonctionnalités SVG avancées ne sont pas prises en charge
- Les SVG complexes peuvent poser problème

**À utiliser pour :**

- Dessins vectoriels propres depuis Inkscape, Illustrator
- Complexité simple à modérée
- Dessins sans fonctionnalités SVG avancées

#### 2. Vectoriser l'image

Désactive « Utiliser les vecteurs originaux » pour utiliser cette méthode.

**Fonctionnement :**

- Rend d'abord le SVG en image matricielle
- Vectorise l'image rendue pour créer des vecteurs
- Plus compatible mais moins précis

**Avantages :**

- Gère les fonctionnalités SVG complexes
- Méthode de repli robuste
- Prend en charge les effets et filtres

**Inconvénients :**

- Perte de qualité due à la rastérisation
- Tailles de fichier plus importantes
- Moins précis

**À utiliser pour :**

- SVG dont l'importation directe échoue
- SVG avec effets, filtres, dégradés
- Quand l'importation directe produit des erreurs

### Sélection des calques et géométrie non groupée

Avec **Utiliser les vecteurs d'origine**, la liste **Sélectionner les calques** affiche une entrée
par calque SVG nommé (ou par couleur en regroupant par couleurs). Les formes situées hors de tout
calque nommé sont proposées comme calque supplémentaire **Non groupé**, activé par défaut, afin
d'être importées et découpées comme n'importe quel autre calque. Décocher un calque exclut sa
géométrie à la fois de l'aperçu et des trajectoires d'outil générées.

### Aperçu en direct

La boîte de dialogue d'importation affiche un aperçu en direct de l'importation de ton SVG :

- Les tracés vectoriels sont affichés en surbrillance bleue
- En mode vectorisation, l'image originale est montrée avec les tracés vectorisés
- L'aperçu se met à jour en temps réel lorsque tu modifies les paramètres

### Bonnes pratiques SVG

**Prépare ton SVG pour obtenir les meilleurs résultats :**

1. **Convertir le texte en tracés :**
   - Inkscape : `Chemin → Objet en tracé`
   - Illustrator : `Texte → Vectoriser le texte`

2. **Simplifier les tracés complexes :**
   - Inkscape : `Chemin → Simplifier` (Ctrl+L)
   - Supprimer les nœuds inutiles

3. **Dégrouper les groupes imbriqués :**
   - Aplanir la hiérarchie lorsque c'est possible
   - `Objet → Dégrouper` (Ctrl+Shift+G)

4. **Supprimer les éléments masqués :**
   - Effacer les guides, grilles, lignes de construction
   - Supprimer les objets invisibles/transparentes

5. **Enregistrer en SVG simple :**
   - Inkscape : « SVG simple » ou « SVG optimisé »
   - Pas « SVG Inkscape » (contient des métadonnées supplémentaires)

6. **Vérifier les unités du document :**
   - Définir en mm ou pouces selon les besoins
   - Rayforge utilise le mm en interne

**Fonctionnalités SVG courantes pouvant ne pas être importées :**

- Dégradés (convertir en aplats ou matriciel)
- Filtres et effets (aplatir en tracés)
- Masques et tracés de détourage (étendre/aplatir)
- Images matricielles intégrées (exporter séparément)
- Texte (convertir en tracés au préalable)

### Groupes

Les groupes du dessin arrivent sous forme de groupes dans Rayforge, de sorte qu'une unité que vous
avez organisée dans votre éditeur peut être déplacée, mise à l'échelle ou supprimée comme un tout.
Les groupes imbriqués dans d'autres groupes arrivent imbriqués de la même manière, de sorte que la
structure que vous avez organisée est celle que vous modifiez.

Un calque n'est pas un groupe : il reste un calque, et les groupes qu'il contient deviennent des
groupes du document. Les formes en dehors de tout groupe restent des pièces distinctes, ou
rejoignent le calque **Non groupé** lorsqu'elles sont hors de tout calque nommé.

---

## Importation DXF

DXF (Drawing Exchange Format) est courant dans les logiciels de CAO.

### Versions DXF

Rayforge prend en charge les formats DXF standard :

- **R12/LT2** (recommandé) - Meilleure compatibilité
- **R13, R14** - Bonne prise en charge
- **R2000+** - Fonctionne généralement, mais R12 est plus sûr

**Astuce :** Exporte en DXF R12/LT2 pour une compatibilité maximale.

### Aplatissement des coordonnées Z

Certains logiciels de CAO écrivent des fichiers DXF contenant de la géométrie à différentes hauteurs
Z — par exemple un modèle 3D exporté avec les contours des faces supérieure et inférieure d'une
pièce. Rayforge est un programme 2D : sur une machine dotée d'un axe Z, ces valeurs Z deviennent de
véritables mouvements en Z dans le travail, et la tête peut plonger sous la surface du matériau et
entrer en collision.

Lorsqu'un fichier DXF contient de la géométrie à plus d'une hauteur Z, la boîte de dialogue
d'importation propose donc une option **Aplatir les coordonnées Z** (dans le groupe **Géométrie**).
Elle est activée par défaut et projette toute la géométrie importée sur le plan Z=0. Tu peux la
désactiver pour conserver les hauteurs Z d'origine — la boîte de dialogue t'avertit alors que le
parcours de l'outil se déplacera en Z, ce qui n'est sûr que si tu sais que ton fichier en a besoin
(par exemple pour recréer une hauteur de mise au point spécifique par forme).

Pour les dessins plats, l'option n'est pas affichée ; il n'y a rien à aplatir.

### Réparer les contours ouverts

Les exportateurs CAO écrivent souvent un contour sous forme de nombreuses lignes et arcs séparés
dont les extrémités ne se touchent qu'à peine. Un tel fichier s'importe comme un tas de fragments
ouverts, impossibles à décaler, à diviser en pièces ou à découper comme tracé fermé — le symptôme
typique étant que **Objet → Diviser** semble ne rien faire.

Les exportateurs sujets à ce problème proposent l'option **Réparer les contours ouverts** dans la
boîte de dialogue d'importation. Elle est désactivée par défaut et apparaît dans le groupe
**Paramètres d'importation**. Une fois activée, Rayforge joint les segments dont les extrémités se
situent dans la tolérance **Écart de jonction**, ferme les contours dont les extrémités se
rejoignent ensuite et supprime les contours en double. Aucun point existant n'est déplacé : chaque
jonction est comblée par un segment droit, la forme ne s'agrandit donc qu'au plus de la tolérance à
chaque point de jonction.

Laissez **Écart de jonction** au minimum pour que Rayforge choisisse une tolérance adaptée à la
taille du dessin. Augmentez-la s'il reste des contours ouverts après l'importation : la boîte de
dialogue indique combien. Si elle est trop élevée, des contours sans rapport risquent d'être joints.

### Blocs

Les fichiers CAO regroupent souvent les pièces répétées ou liées dans des blocs et les placent avec
des entités INSERT. Rayforge importe chaque INSERT comme un groupe, de sorte qu'une pièce utilisée
plusieurs fois arrive sous forme de groupe que tu peux déplacer, redimensionner ou supprimer en tant
qu'unité. Le contenu qui ne fait pas partie d'un bloc reste une pièce de travail distincte.

Toutes les pièces d'un bloc restent dans un seul groupe, même lorsque le contenu du bloc est réparti
sur plusieurs calques : l'étape de chaque calque cible le groupe et n'exécute que la géométrie de ce
calque, et le bloc peut toujours être déplacé, redimensionné ou supprimé en tant qu'unité.

### Conseils pour l'importation DXF

**Avant d'exporter depuis la CAO :**

1. **Simplifier le dessin :**
   - Supprimer les calques inutiles
   - Effacer les cotations et annotations
   - Supprimer les objets 3D (utiliser la projection 2D)

2. **Vérifier les unités :**
   - Confirmer les unités du dessin (mm vs pouces)
   - Rayforge utilise les mm par défaut

3. **Aplatir les calques :**
   - Envisager d'exporter uniquement les calques pertinents
   - Masquer ou supprimer les calques de construction

4. **Utiliser une précision appropriée :**
   - La précision laser est généralement de 0,1 mm
   - Ne pas sur-spécifier la précision

**Après l'importation :**

- Vérifier l'échelle (les unités DXF peuvent nécessiter un ajustement)
- Confirmer que tous les tracés ont été importés correctement
- Supprimer les éléments de construction indésirables

---

## Importation CorelDRAW

Les fichiers CorelDRAW (`.cdr`) sont lus nativement, sans que CorelDRAW soit installé. Rayforge lit
les dessins de CorelDRAW 7 à X7, aussi bien les fichiers simples que les paquets ZIP des versions
ultérieures.

**Fonctionnalités prises en charge :**

- ✓ Courbes, tracés, arcs, ellipses et rectangles arrondis
- ✓ Texte importé sous forme de contours
- ✓ Calques nommés, sélectionnables dans la boîte de dialogue d'importation
- ✓ Transformations des objets, des groupes et des calques
- ✓ Les calques et objets masqués sont ignorés

**Limites :**

- ✗ Seule la première page du dessin est importée ; les suivantes sont signalées
- ✗ Les images matricielles et les types d'objets non pris en charge sont signalés comme
  avertissements et ignorés
- ✗ Les remplissages, contours et polices incorporées sont ignorés ; le texte est dessiné avec la
  police installée la plus proche, les glyphes peuvent donc différer de CorelDRAW
- ✗ Les fichiers CMX sont reconnus mais ne peuvent pas être lus

**Quand l'utiliser :**

- Ouvrir des conceptions qui n'existent que sous forme de fichier CorelDRAW
- Transférer un flux de travail CorelDRAW vers Rayforge

---

## Importation PDF

Les fichiers PDF peuvent contenir des graphiques vectoriels, des images matricielles, ou les deux.

### Importation vectorielle directe

Lors de l'importation d'un PDF contenant des tracés vectoriels, Rayforge peut les importer
directement — tout comme les fichiers SVG ou DXF. Cela te donne une géométrie propre et
redimensionnable sans perte de qualité due à la rastérisation.

Si le PDF contient des calques, Rayforge les détecte et te permet de choisir lesquels importer.
Chaque calque devient un workflow distinct avec ses pièces dans ton document. Cela fonctionne de la
même manière que l'importation de calques SVG : active ou désactive les calques individuels dans la
boîte de dialogue d'importation avant d'importer.

Ceci est particulièrement utile pour les PDF exportés depuis des logiciels de conception comme
Illustrator ou Inkscape, où les tracés vectoriels sont propres et bien organisés.

### Texte

Le texte est importé sous forme de contours de glyphes, il se découpe et se grave donc comme le
reste du dessin. Rayforge utilise la police intégrée au PDF lorsqu'elle existe ; sinon il la
remplace par la police système la plus proche. Les polices Type3, l'écriture verticale et les
polices utilisant un CMap autre qu'Identity sont ignorées. Lorsqu'un glyphe d'une police intégrée ne
peut pas être utilisé, Rayforge le signale dans les avertissements d'importation et dessine le
substitut système.

### Repli : Rendu et vectorisation

Pour les PDF qui ne contiennent pas de données vectorielles exploitables — documents numérisés,
photos intégrées, ou PDF dont le texte n'a pas été converti en contours — Rayforge peut recourir au
rendu du PDF en image suivi d'une vectorisation. Cela fonctionne comme l'importation d'images
matricielles.

### Conseils pour l'importation PDF

**Pour de meilleurs résultats :**

1. **Utiliser des PDF vectoriels** : Les PDF créés depuis des logiciels vectoriels (Illustrator,
   Inkscape) donnent les résultats les plus propres avec l'importation directe.

2. **Vérifier les calques** : Si ton PDF comporte des calques, ils seront listés dans la boîte de
   dialogue d'importation. Sélectionne uniquement les calques dont tu as besoin.

3. **Pour les documents avec du texte** : Exporte en SVG avec les polices converties en tracés pour
   une qualité optimale, ou utilise le repli rendu et vectorisation.

4. **Utiliser l'aperçu de la boîte de dialogue** : Ajuste les paramètres de seuil et d'inversion en
   mode vectorisation. L'aperçu montre exactement comment le PDF sera vectorisé.

---

## Importation Ruida

Les fichiers Ruida (.rd) sont des fichiers de tâches binaires propriétaires utilisés par les
contrôleurs Ruida dans de nombreuses machines de découpe laser. Ces fichiers contiennent à la fois
la géométrie vectorielle et les paramètres laser organisés en calques (couleurs).

**Après l'importation :**

- **Vérifier l'échelle** - Confirmer que les dimensions correspondent à la taille attendue
- **Examiner les workflows** - S'assurer que tous les calques source ont été importés correctement
- **Valider les tracés** - Confirmer la présence de tous les tracés de découpe

### Limitations

- **Importation en lecture seule** - Les fichiers Ruida ne peuvent être qu'importés, pas exportés
- **Format binaire** - L'édition directe des fichiers .rd originaux n'est pas prise en charge
- **Fonctionnalités propriétaires** - Certaines fonctionnalités Ruida avancées peuvent ne pas être
  entièrement prises en charge

---

## Importation LightBurn

Les fichiers LightBurn (.lbrn / .lbrn2) sont des fichiers de projet propriétaires utilisés par le
logiciel de découpe laser LightBurn. Ils stockent la géométrie vectorielle organisée en calques
colorés avec des paramètres laser configurables.

**Après l'importation :**

- **Examiner les calques** — Les calques LightBurn sont mappés aux calques du document avec des noms
  correspondants
- **Vérifier les paramètres laser** — Les réglages de puissance, vitesse et passes des calques
  LightBurn sont conservés
- **Valider les tracés** — Confirmer que tous les tracés de découpe sont présents et correctement
  positionnés

### Groupes

Les groupes du projet arrivent sous forme de groupes dans Rayforge, de sorte qu'une unité que vous
avez organisée dans LightBurn peut être déplacée, mise à l'échelle ou supprimée comme un tout. Un
groupe devient un groupe dans le document qui contient une pièce pour chaque calque sur lequel le
groupe dessine ; le calque lui-même reste un objet distinct, et chaque pièce référence le calque
dont elle provient. L'étape de chaque calque cible le groupe et n'exécute que la géométrie de ce
calque, de sorte qu'un groupe couvrant plusieurs calques découpe toujours chaque calque avec ses
propres réglages.

Les groupes imbriqués dans d'autres groupes arrivent imbriqués de la même manière, de sorte que la
structure que vous avez organisée dans LightBurn est celle que vous modifiez dans Rayforge. Les
formes en dehors de tout groupe restent des pièces distinctes.

### Limitations

- **Importation en lecture seule** — les fichiers LightBurn ne peuvent être qu'importés, pas
  exportés
- **Format binaire** — L'édition directe des fichiers .lbrn originaux n'est pas prise en charge
- **Fonctionnalités propriétaires** — Certaines fonctionnalités avancées de LightBurn peuvent ne pas
  être entièrement prises en charge

---

## Importation de G-code

Le G-code (`.gcode`, `.ngc`, `.nc`, `.tap`, `.gc`) est importé uniquement comme géométrie. Rayforge
lit les mouvements G0/G1/G2/G3, les unités G20/G21 et les modes de distance G90/G91, y compris les
arcs I/J et R. Les mouvements rapides et les mouvements d'avance à vitesse de broche nulle sont
traités comme des déplacements, afin que les passes de remplissage et le surbalayage de LightBurn ne
deviennent pas des lignes de découpe. L'avance, la puissance, la broche et le liquide de
refroidissement sont ignorés et le fichier arrive sous forme d'un calque unique.

**Après l'importation :**

- **Attribuer les opérations** — Choisissez vous-même les réglages de découpe ou de gravure ; ils ne
  sont pas lus dans le fichier
- **Vérifier l'échelle** — Vérifiez que les dimensions correspondent au système de coordonnées de la
  machine
- **Examiner les instructions ignorées** — Une notification liste les instructions que Rayforge n'a
  pas pu appliquer

### Limitations

- **Aucun réglage laser** — La vitesse et la puissance ne sont pas importées
- **Déplacements exclus** — Seuls les mouvements de découpe deviennent de la géométrie
- **Instructions non prises en charge** — Les cycles fixes, la compensation d'outil, les
  sous-programmes et les plans autres que XY sont ignorés

---

## Importation d'Illustrator et d'EPS

Les fichiers Illustrator enregistrés avec la compatibilité PDF, le réglage par défaut depuis
Illustrator 9, s'importent exactement comme des fichiers PDF, avec la même sélection de calques et
les mêmes options de vectorisation.

Les fichiers EPS, PostScript et Illustrator plus anciens sont d'abord convertis en PDF avec
Ghostscript. Installez Ghostscript si la boîte de dialogue d'importation indique qu'il manque. Si
vous ne pouvez pas l'installer, exportez le dessin en PDF ou en SVG depuis le logiciel qui l'a créé.

---

## Importation d'images matricielles (PNG, JPG, BMP, GIF, TIFF, WebP)

Les images matricielles sont **vectorisées** pour créer des tracés vectoriels via la boîte de
dialogue d'importation.

### Processus de vectorisation dans la boîte de dialogue

**Fonctionnement :**

1. **Image chargée** dans la boîte de dialogue d'importation
2. **Aperçu en direct** affiche le résultat de la vectorisation
3. **Paramètres de vectorisation** ajustables en temps réel
4. **Tracés vectoriels créés** à partir des contours vectorisés
5. **Tracés ajoutés** au document comme pièces lors de l'importation

### Configuration de la vectorisation dans la boîte de dialogue

La boîte de dialogue d'importation fournit les paramètres ajustables suivants :

| Paramètre             | Description           | Effet                                               |
| --------------------- | --------------------- | --------------------------------------------------- |
| **Seuil automatique** | Détection automatique | Activé, trouve automatiquement le seuil optimal     |
| **Seuil**             | Coupure noir/blanc    | Plus bas = plus de détails, plus haut = plus simple |
| **Inverser**          | Inverser les couleurs | Vectorise les objets clairs sur fond sombre         |

**Les paramètres par défaut** fonctionnent bien pour la plupart des images. La boîte de dialogue
affiche un aperçu en direct qui se met à jour lorsque tu ajustes ces paramètres, te permettant
d'affiner la vectorisation avant l'importation.

### Préparer les images pour la vectorisation

**Pour de meilleurs résultats :**

1. **Contraste élevé :**
   - Ajuster la luminosité/le contraste dans un éditeur d'images
   - Distinction nette entre le premier plan et l'arrière-plan

2. **Arrière-plan propre :**
   - Supprimer le bruit et les artefacts
   - Arrière-plan blanc uni ou transparent

3. **Résolution appropriée :**
   - 300-500 PPP pour les photos
   - Trop élevée = vectorisation lente, trop basse = mauvaise qualité

4. **Recadrer au contenu :**
   - Supprimer les bordures inutiles
   - Se concentrer sur la zone à graver/découper

5. **Convertir en noir et blanc :**
   - Pour la découpe : noir et blanc pur
   - Pour la gravure : les niveaux de gris sont acceptables

**Outils d'édition d'images :**

- GIMP (gratuit)
- Photoshop
- Krita (gratuit)
- Paint.NET (gratuit, Windows)

### Qualité de la vectorisation

**Bons candidats pour la vectorisation :**

- Logos avec des bords nets
- Images à contraste élevé
- Dessins au trait et illustrations
- Texte (bien que le vectoriel soit préférable)

**Mauvais candidats pour la vectorisation :**

- Images basse résolution
- Photos aux bords doux
- Images avec des dégradés
- Photos très détaillées ou complexes

---

## Pages connexes

- [Formats pris en charge](formats) - Spécifications détaillées des formats
- [Exporter du G-code](exporting) - Options de sortie
- [Démarrage rapide](../getting-started/quick-start.md) - Tutoriel de première importation
- [Règles de couleur](../application-settings/color-rules.md) - Faire correspondre les couleurs SVG
  aux types d'étape à l'importation
