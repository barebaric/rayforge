# Fenêtre principale

La fenêtre principale de Rayforge est votre espace de travail principal pour créer et gérer les
travaux laser.

## Disposition de la fenêtre

![Fenêtre principale](/screenshots/main-standard.webp)

### 1. Barre de menu

Accédez à toutes les fonctions Rayforge via des menus organisés :

- **Fichier** : Ouvrir, enregistrer, importer, exporter et fichiers récents
- **Édition** : Annuler, rétablir, copier, coller, préférences
- **Affichage** : Zoom, grille, règles, panneaux et modes d'affichage
- **Opérations** : Ajouter, modifier et gérer les opérations
- **Machine** : Sélectionner et gérer les machines ; connecter, déplacer, mettre à l'origine,
  démarrer/arrêter les travaux
- **Aide** : À propos, Don, Enregistrer le journal de débogage

**Aide → À propos** (aussi <kbd>F1</kbd>) affiche la version de l'application, la licence et des
liens vers le projet. Sa ligne **Dossier des journaux de session** ouvre dans votre gestionnaire de
fichiers le dossier qui contient les journaux des sessions précédentes, ce qui est pratique quand un
mainteneur vous demande le journal d'une exécution précédente.

![Boîte de dialogue À propos](/screenshots/about-dialog.webp)

### 2. Barre d'outils

Accès rapide aux contrôles fréquemment utilisés :

- **Liste déroulante Machine** : Sélectionne ta machine, affiche l'état de connexion et montre le
  temps restant estimé pendant les travaux
- **Liste déroulante WCS** : Sélectionne le système de coordonnées de travail actif (G53-G59)
- **Basculer la simulation** : Active/désactive le mode simulation
- **Focus laser** : Active/désactive le mode de mise au point du laser
- **Contrôles de travail** : Boutons Origine, Cadrer, Envoyer, Pause et Annuler

La liste déroulante Machine affiche l'état de connexion de ta machine et son état actuel (p. ex.
Inactif, En cours) directement dans la barre d'outils. Pendant l'exécution d'un travail, elle
affiche aussi une estimation du temps restant.

La liste déroulante WCS te permet de basculer rapidement entre les systèmes de coordonnées. Voir
[Systèmes de coordonnées de travail](../general-info/coordinate-systems.md) pour plus
d'informations.

Les bascules de visibilité ont été déplacées vers des boutons superposés sur le canevas lui-même,
pour qu'ils soient toujours à portée de main pendant que tu travailles. Sur le canevas 2D, elles
basculent les images de base des pièces, les onglets, le flux caméra (lorsqu'une caméra est
activée), les déplacements rapides et les zones interdites. La [vue 3D](3d-preview) possède ses
propres bascules pour l'image de la pièce, le modèle de la machine, la grille, la sous-couche
d'opérations, le brut, les déplacements rapides et les zones interdites. La bascule des zones
interdites n'apparaît que lorsque ta machine a au moins une zone interdite configurée.

### 3. Canevas

L'espace de travail principal où tu peux :

- Importer et organiser des conceptions
- Prévisualiser les trajets d'outil
- Positionner des objets par rapport à l'origine machine
- Tester les limites de cadrage

**Contrôles du canevas :**

- **Panoramique** : Glisser clic milieu ou <kbd>espace</kbd> + glisser
- **Zoom** : Molette de souris ou <kbd>ctrl+"+"</kbd> / <kbd>ctrl+"-"</kbd>
- **Réinitialiser la vue** : <kbd>ctrl+0</kbd> ou Affichage → Réinitialiser le zoom

### 4. Barre latérale du document

La barre latérale gauche affiche un seul arbre pour tout le document, avec quatre sections
principales :

- **Matière** : tous les stocks du document.
- **Pièces** : toutes les pièces et tous les groupes du document. Les pièces sont globales et
  n’appartiennent à aucune configuration.
- **Configurations** : configurations de la machine. Chaque configuration stocke son WCS, ses
  réglages de rotation et la matière qu’elle peut usiner. Les workflows référencent une
  configuration ; les configurations n’affectent pas l’ordre d’exécution. Le bouton de coche d’une
  configuration en fait la configuration active ; le canevas et le cadre suivent son mode et son
  WCS.
- **Opérations** : tous les workflows dans l’ordre global d’exécution, avec leurs étapes et les
  pièces sur lesquelles chaque étape agit.

Chaque en-tête de section indique le nombre d’éléments qu’elle contient et un bouton **+** qui
ajoute directement ce type d’élément : matière, pièces importées, configuration ou workflow.
Double-cliquez sur une matière pour modifier ses propriétés ; l’ajout d’une configuration ouvre sa
boîte de dialogue de réglages, et l’ajout d’un workflow ouvre également la sienne. Une configuration
utilisée par un workflow ne peut pas être supprimée ; supprimez d’abord ce workflow. Les sections
vides affichent une courte indication au lieu de lignes enfants. Cliquez sur l’en-tête d’une section
pour la replier ou la déplier. Les workflows et leurs étapes sont dépliés par défaut, afin que les
pièces sur lesquelles agit chaque étape soient visibles immédiatement ; cliquez sur l’en-tête d’un
workflow ou d’une étape pour le replier ou le déplier. Faites glisser une pièce sur un workflow pour
l’ajouter à toutes ses étapes, ou sur une étape pour l’ajouter uniquement à celle-ci. Faites glisser
une pièce qui appartient déjà à une étape sur une autre étape pour la déplacer : sur une pièce de
cette étape elle prend sa position, sur l’en-tête de l’étape elle est ajoutée à la fin. Déposez-la
sur une autre pièce de la même liste pour les réordonner, ou sur un groupe pour la placer dans ce
groupe. Une ligne indique où la pièce va atterrir, et son retrait montre à quelle liste elle se
joint. Les groupes et les workflows se glissent de la même façon pour les réordonner. Cliquez avec
le bouton droit sur une pièce pour la retirer de son étape ou la supprimer du document. Cliquez sur
une pièce pour la sélectionner, faites <kbd>shift</kbd>-clic sur une autre ligne pour étendre la
sélection aux lignes intermédiaires, et <kbd>ctrl</kbd>-clic sur une ligne pour l’ajouter ou la
retirer. Un <kbd>ctrl</kbd>+<kbd>shift</kbd>-clic ajoute l’intervalle à la sélection actuelle. La
sélection est reflétée sur le canevas et dans le panneau des propriétés, de sorte que plusieurs
pièces peuvent être déplacées, alignées, réparties ou groupées ensemble. Appuyez sur
<kbd>espace</kbd> pendant que la barre latérale a le focus pour afficher ou masquer les éléments
sélectionnés. Masquer une pièce ou un groupe ne retire que son image du canevas ; les trajectoires
des étapes qui la ciblent restent visibles. Chaque étape stocke sa propre liste de pièces ; une
étape sans pièce ne s’exécute pour aucune pièce. Le canevas affiche toutes les pièces et matières du
document.

La cible d'une étape peut aussi être un groupe plutôt qu'une pièce isolée. Si vous déposez un groupe
sur une étape ou un flux de travail, le groupe est affecté comme une seule cible au lieu d'être
décomposé en ses pièces, si bien qu'une réorganisation ultérieure conserve l'affectation. Le groupe
apparaît sous l'étape comme une seule ligne indiquant le nombre de pièces qu'il couvre ; ses pièces
n'y sont pas listées séparément, car l'affectation est le groupe, et retirer la ligne retire tout le
groupe de cette étape. Une cible peut aussi être limitée à un seul calque source ; la ligne montre
alors quel calque du groupe l'étape exécute, par exemple **block1** avec **Inside**, de sorte qu'un
bloc peut être une seule cible pour plusieurs opérations. Une pièce est considérée comme couverte
lorsqu'une étape la nomme directement ou lorsqu'elle se trouve dans un groupe qu'une étape cible ;
c'est ce qui détermine sur le canevas et dans l'aperçu 3D quel flux de travail colore une pièce.

Les flux de travail et les étapes sont tous deux colorés, et la couleur apparaît sous forme de barre
sur le bord droit de la ligne. Les nouvelles étapes reçoivent une couleur, les nouveaux flux de
travail non : ce sont les étapes qui portent la couleur, afin que deux opérations d'un même flux se
distinguent sans aucun réglage. La couleur d'une étape l'emporte pour sa trajectoire ; sans elle,
elle reprend celle de son flux de travail, et sans l'une ni l'autre, la couleur laser de la tête
active s'applique. Définissez ou retirez une couleur avec l'échantillon et son bouton d'effacement
dans les réglages d'une étape ou d'un flux de travail. Tant que rien n'est défini, l'échantillon
montre la couleur laser, celle avec laquelle la trajectoire sera réellement dessinée. La préférence
**Couleurs d'opération** décide de la provenance des couleurs : avec les couleurs laser, celles des
étapes et des flux de travail sont ignorées.

### 5. Propriétés de l'élément

Le panneau à droite du canevas affiche les propriétés de l'élément sélectionné dans la barre
latérale. Lorsque vous sélectionnez un flux de travail dans la section **Opérations**, le panneau
liste ses étapes. Chaque étape affiche son nom, un résumé (p. ex. puissance et vitesse), et un
commutateur **Activée**, ainsi que des boutons pour les paramètres et la suppression. Utilisez le
bouton **+** dans le titre du panneau pour ajouter une étape. Les étapes peuvent être réorganisées
par glisser-déposer et s'exécutent de haut en bas. Le bouton des paramètres du workflow ouvre une
boîte de dialogue à onglets pour le nom, la couleur, la configuration, l’état d’activation, les
étapes et le post-traitement du workflow.

#### Masquer ou désactiver

Le bouton en forme d’œil et le commutateur d’activation répondent à des questions différentes :

- **Bouton en forme d’œil (visibilité)** masque un élément du canevas et de l’aperçu 3D. Pour une
  pièce ou un groupe, seule l’image de la pièce est masquée : les trajectoires des étapes qui la
  ciblent restent sur le canevas, ce qui permet d’inspecter une opération sans l’image en dessous.
  L’œil de la barre superposée du canevas affiche ou masque toutes les images de pièces d’un coup et
  laisse les yeux individuels intacts. Un workflow, une pièce ou une étape masquée est toujours
  traité, et sa trajectoire apparaît toujours dans la visionneuse de G-code. Utilisez-le pour
  inspecter une opération à la fois sans changer ce que fera la machine.
- **Commutateur d’activation** décide si un élément produit une sortie. Une étape désactivée est
  traitée comme absente : sa trajectoire quitte le travail et le G-code, et elle cesse d’être
  dessinée puisqu’il ne reste rien à dessiner. Un workflow désactivé est entièrement ignoré. Cliquez
  avec le bouton droit sur une étape pour le même réglage sous **Désactiver l’étape**.

Une étape masquée continue de s’exécuter ; une étape désactivée non. Les deux retirent la
trajectoire du canevas, c’est pourquoi la barre latérale grise le nom d’une étape désactivée.

Le stock suit la même règle. Cliquez avec le bouton droit sur un stock et choisissez **Désactiver le
stock** : un stock masqué reste modélisé dans le travail et délimite toujours la zone sur laquelle
une étape de découpe rogne, tandis qu’un stock désactivé disparaît des deux. Masquer est le moyen de
regarder les pièces sans que le rectangle de stock gêne.

![Paramètres du workflow](/screenshots/workflow-settings.webp)

En cliquant sur le bouton des paramètres d'une étape, une boîte de dialogue s'ouvre vous permettant
de configurer le type d'opération, la puissance du laser, la vitesse de coupe, l'assistance par air,
la largeur du faisceau et les options de post-traitement. Les valeurs des curseurs sont modifiables
— cliquez sur une valeur à côté d'un curseur et tapez le nombre exact que vous souhaitez.

La sélection d'une pièce, d'un brut ou d'un groupe affiche ses propres propriétés, comme son nom et
sa position. Le panneau peut être déplacé lorsqu'il n'est pas nécessaire.

### 6. Panneau inférieur

Le panneau inférieur fournit des onglets ancrables qui peuvent être réorganisés par glisser-déposer
et divisés en plusieurs colonnes. Les onglets disponibles sont :

- **Actifs** : Liste les éléments de stock et les croquis de votre document.
- **Console** : Terminal interactif pour envoyer du G-code et surveiller la communication de la
  machine.
- **Visualiseur G-code** : Affiche le G-code généré avec coloration syntaxique.
- **Contrôles** : Contrôles de déplacement pour le positionnement manuel et la gestion du WCS.
- **Laser** : Contrôles de mise au point et de puissance pour la tête laser active.

Le temps estimé du travail est affiché en superposition dans le coin inférieur droit du canevas.

Voir [Panneau inférieur](bottom-panel) pour des informations détaillées.

## Gestion des fenêtres

### Panneaux

Afficher/masquer les panneaux selon les besoins :

- **Panneau inférieur** : Affichage → Panneau inférieur (<kbd>ctrl+l</kbd>)

### Mode plein écran

Concentrez-vous sur votre travail en plein écran :

- Entrer : <kbd>f11</kbd> ou Affichage → Plein écran
- Quitter : <kbd>f11</kbd> ou <kbd>échappe</kbd>

## Personnalisation

Personnalisez l'interface dans **Édition → Paramètres** :

- **Thème** : Clair, sombre ou système
- **Unités** : Millimètres ou pouces
- **Grille** : Afficher/masquer et configurer l'espacement de la grille
- **Règles** : Afficher/masquer les règles sur le canevas

---

**Pages connexes :**

- [Systèmes de coordonnées de travail](../general-info/coordinate-systems.md) - WCS
- [Outils du canevas](canvas-tools) - Outils pour manipuler les conceptions
- [Panneau inférieur](bottom-panel) - Contrôle manuel de la machine, état et journaux
- [Prévisualisation 3D](3d-preview) - Visualiser les trajets d'outil en 3D
