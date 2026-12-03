---
description:
  "Organisez un document Rayforge en pièces, configurations et workflows. Contrôlez l’ordre
  d’exécution, la configuration de la machine et les pièces sur lesquelles chaque étape agit."
---

# Workflows et configurations

![Barre latérale du document](/screenshots/main-standard.webp)

Rayforge organise un document en trois types d’éléments :

- **Pièces** : la géométrie que vous importez ou dessinez. Elles sont globales au document et
  n’appartiennent à aucune configuration.
- **Configurations** : une configuration physique de la machine (système de coordonnées de travail,
  accessoire rotatif, matière et stock qu’elle peut usiner).
- **Workflows** : des listes ordonnées d’étapes d’opération. Chaque workflow référence une
  configuration, et chaque étape stocke les pièces sur lesquelles elle agit.

La barre latérale gauche les affiche toutes dans un seul arbre. Le panneau de droite montre les
propriétés de l’élément sélectionné dans cet arbre.

## Pièces

La section **Pièces** liste chaque pièce et groupe du document. L’import d’un fichier ajoute son
contenu ici. La position d’une pièce est indépendante de son workflow et de sa configuration ; vous
pouvez donc la déplacer sur le canevas sans toucher aux réglages des opérations.

Pour exécuter une étape sur une pièce, affectez la pièce à l’étape. Chaque étape garde sa propre
liste de pièces, si bien qu’un workflow peut graver un ensemble de pièces et en découper un autre :

- Faites glisser une pièce sur un workflow dans la section **Opérations** pour l’ajouter à toutes
  les étapes de ce workflow.
- Faites glisser une pièce sur une seule étape pour l’ajouter uniquement à celle-ci.
- Cliquez avec le bouton droit sur une pièce dans l’arbre et choisissez **Retirer de l’étape** pour
  la sortir de l’étape sous laquelle elle figure, ou **Supprimer** pour la retirer du document.

Une étape sans pièces ne s’exécute pas. Le canevas affiche toujours toutes les pièces et matières du
document, quel que soit le workflow sélectionné.

## Configurations

Une configuration est une configuration physique de la machine. Chaque configuration stocke :

- **Système de coordonnées (WCS)** — l’origine du système de coordonnées de travail utilisée par ses
  workflows. À l’exécution d’un workflow, la machine bascule sur ce WCS. Laissez la valeur par
  défaut pour suivre le WCS sélectionné dans la barre d’outils.
- **Accessoire rotatif** — si la configuration utilise un module rotatif, lequel, et le diamètre de
  l’objet. C’est ainsi que vous mélangez travail plat et cylindrique dans un même projet.
- **Matière** — la matière affectée au stock de la configuration.
- **Stock** — les éléments de stock que cette configuration peut usiner. La configuration référence
  des éléments qui vivent dans le document.

Le bouton de coche d’une ligne de configuration en fait la **configuration active**. Le canevas, le
cadre et la vue 3D suivent le mode et le WCS de la configuration active. Une configuration utilisée
par un workflow ne peut pas être supprimée ; supprimez ou réaffectez d’abord ce workflow.

Les configurations n’affectent pas l’ordre d’exécution. Elles choisissent seulement la configuration
de machine utilisée par un workflow.

## Workflows

Un workflow est une liste ordonnée d’étapes qui s’exécute de haut en bas. Il porte :

- **Nom et couleur** — la couleur identifie ses trajectoires sur le canevas et dans l’arbre.
- **Configuration** — la configuration de machine avec laquelle le workflow s’exécute.
- **Activé** — si le workflow fait partie du travail généré. Un workflow désactivé est barré dans
  l’arbre, masqué du canevas et de la simulation, et son G-code est écarté.
- **Visibilité** — si ses trajectoires sont dessinées sur le canevas. Un workflow masqué s’exécute
  quand même.
- **Étapes** — les opérations, dans l’ordre d’exécution.
- **Post-traitement** — les transformateurs appliqués à la trajectoire d’outil fusionnée du workflow
  en coordonnées machine.

La section **Opérations** liste les workflows dans l’ordre global d’exécution. Faites glisser un
workflow pour le déplacer dans cet ordre, et utilisez le menu contextuel pour le renommer, ouvrir
ses paramètres, l’activer ou le désactiver, ou le supprimer. Le bouton **+** de l’en-tête de section
ajoute un workflow avec la couleur suivante de la palette ; la pastille de couleur à côté permet
d’abord de choisir une couleur personnalisée.

### Structures de workflow

Chaque workflow possède l’une des quatre structures. Les nouveaux workflows sont pas à pas ; changez
la structure dans les **Paramètres du workflow** et confirmez la conversion. L’arborescence affiche
directement la structure.

- **Pas à pas** — les étapes sont listées dans l’ordre, et chaque étape cible sa propre liste
  ordonnée de groupes ou de pièces. C’est la structure générale orientée étapes.
- **Pièce par pièce** — les cibles (groupes ou pièces) sont listées dans l’ordre, et chaque cible
  possède sa propre liste ordonnée d’étapes. Chaque étape listée s’exécute pour toutes les pièces de
  cette cible.
- **Pas à pas simple** — toutes les cibles partagent une liste d’étapes. Chaque pièce parcourt
  chaque étape avant que l’étape suivante commence.
- **Pièce par pièce simple** — toutes les cibles partagent une liste d’étapes. Chaque pièce parcourt
  toutes les étapes avant que la pièce suivante commence.

Dans les structures simples, une étape n’est pas liée à une pièce : si vous déposez une pièce sur
une étape, elle est ajoutée à la liste de pièces partagée du workflow, car chaque étape s’exécute
pour toutes les pièces.

Une cible de groupe englobe tous ses enfants ; ils ne sont pas listés séparément. Une cible d’étape
peut aussi être un groupe. La conversion peut cloner des étapes et élargir les affectations,
examinez donc l’aperçu de conversion puis l’arborescence. La structure actuelle s’affiche sous forme
d’étiquette sur la ligne du workflow.

### Paramètres du workflow

Sélectionnez un workflow et ouvrez **Paramètres du workflow…** depuis son menu contextuel, ou
cliquez sur le bouton des paramètres dans le panneau des propriétés de l’élément. La boîte de
dialogue a deux onglets :

- **Workflow** — nom, configuration, couleur, état d’activation, structure et liste des étapes.
  Ajoutez, réorganisez, renommez et supprimez les étapes ici, ou ouvrez les paramètres d’une étape.
- **Post-traitement** — les transformateurs appliqués à la trajectoire d’outil fusionnée de ce
  workflow.

![Paramètres du workflow](/screenshots/workflow-settings.webp)

La boîte de dialogue de chaque étape contient le type d’opération, la puissance du laser, la
vitesse, l’assistance par air, la largeur du faisceau et le post-traitement de l’étape. Les valeurs
des curseurs sont modifiables : cliquez sur une valeur à côté d’un curseur et saisissez le nombre
exact.

## Mappage à l’import

Lors de l’import d’un fichier vectoriel avec des calques nommés, la boîte de dialogue propose trois
façons d’affecter les calques source au document :

- **Mapper à l’existant** — affecte les calques source aux workflows existants par position. Le
  premier calque source va au premier workflow, le deuxième au deuxième, et ainsi de suite.
- **Nouveaux workflows** — crée un workflow pour chaque calque source.
- **Aplatir** — importe tout dans un seul workflow.

Avec **Mapper à l’existant** et **Nouveaux workflows**, la boîte de dialogue liste les calques
source avec un interrupteur pour chacun. Toutes les pièces d’un calque source restent dans le même
workflow. Un workflow réutilisé conserve sa couleur existante.

Active **Grouper les calques importés** dans la boîte de dialogue pour conserver ces workflows par
calque tout en réunissant toutes les pièces importées dans un groupe. Le groupe peut être déplacé,
mis à l’échelle, aligné et retourné comme une unité ; après l’avoir dégroupé, chaque pièce reste sur
son workflow.

## Ordre d’exécution et hooks

Les workflows s’exécutent dans l’ordre affiché dans la section **Opérations**. Un hook **Début de
calque** s’exécute avant le premier workflow d’une série contiguë qui partage une configuration, et
**Fin de calque** s’exécute après le dernier workflow de cette série. **Début de workflow** et **Fin
de workflow** s’exécutent autour de chaque workflow. Voir
[Macros et hooks](../machine/hooks-macros.md) pour les déclencheurs et leurs variables.

## Migrer les anciens projets

Les documents enregistrés par une ancienne version de Rayforge sont convertis à l’ouverture. Chaque
ancien calque devient une configuration, ses workflows passent au niveau du document, et chaque
étape conserve les pièces du calque d’origine. L’ancien calque actif devient la configuration
active. Le document converti est enregistré dans le schéma actuel ; un document écrit par une
version plus récente de Rayforge s’ouvre avec un avertissement au lieu d’échouer silencieusement.

## Pages associées

- [Fenêtre principale](../ui/main-window.md) - La barre latérale et le panneau de propriétés
- [Opérations](./operations/contour.md) - Types d’opération pour les étapes
- [Macros et hooks](../machine/hooks-macros.md) - Déclencheurs de workflow et de calque
- [Rotatif](../machine/rotary.md) - Mode rotatif par configuration
- [Systèmes de coordonnées](../general-info/coordinate-systems.md) - WCS par configuration
- [Aperçu 3D](../ui/3d-preview.md) - Visualiser le travail
