# Macros & Hooks

Rayforge fournit deux puissantes fonctionnalités d'automatisation pour personnaliser votre flux de
travail : **Macros** et **Hooks**. Les deux vous permettent d'injecter du G-code personnalisé dans
vos travaux, mais ils servent des objectifs différents.

![Paramètres Hooks & Macros](/screenshots/machine-settings-hooks-macros.webp)

---

## Aperçu

| Fonctionnalité | Objectif                         | Déclencheur                           | Cas d'Utilisation                                          |
| -------------- | -------------------------------- | ------------------------------------- | ---------------------------------------------------------- |
| **Macros**     | Extraits de G-code réutilisables | Exécution manuelle                    | Commandes rapides, motifs de test, routines personnalisées |
| **Hooks**      | Injection automatique de G-code  | Événements du cycle de vie du travail | Séquences de démarrage, changements de calque, nettoyage   |

---

## Macros

Les macros sont des **scripts G-code nommés et réutilisables** que vous pouvez exécuter manuellement
à tout moment.

### À quoi Servent les Macros ?

Cas d'utilisation courants des macros :

- **Mettre la machine à l'origine** - Envoyer `$H` rapidement
- **Définir les décalages de travail** - Stocker et rappeler les positions G54/G55
- **Contrôle de l'assistance air** - Activer/désactiver l'assistance air
- **Test de mise au point** - Exécuter un motif de test de mise au point rapide
- **Changements d'outil personnalisés** - Pour les configurations multi-lasers
- **Routines d'urgence** - Arrêt rapide ou effacement d'alarme
- **Sondage de matériau** - Autofocus ou mesure de hauteur

### Créer une Macro

1. **Ouvrir les Paramètres Machine :**
   - Naviguez vers **Paramètres → Machine → Macros**

2. **Ajouter une nouvelle macro :**
   - Cliquez sur le bouton **"+"**
   - Entrez un nom descriptif (ex : "Mettre Machine à l'Origine", "Activer Assistance Air")

3. **Écrivez votre G-code :**
   - Chaque ligne est une commande G-code séparée
   - Les commentaires commencent par `;` ou `(`
   - Des variables peuvent être utilisées (voir Substitution de Variables ci-dessous)
   - Utilisez la barre d'outils au-dessus de l'éditeur pour insérer un espace réservé de variable ou
     une référence `@include(...)` vers une autre macro

![Éditeur de macros](/screenshots/machine-settings-hooks-macros-editor.webp)

Le menu contextuel des espaces réservés de variables répertorie toutes les variables disponibles
dans le contexte actuel :

![Espaces réservés de variables](/screenshots/machine-settings-hooks-macros-editor-variables.webp)

4. **Sauvegardez la macro**

5. **Exécutez la macro :**
   - Depuis la liste des macros, cliquez sur la macro
   - Ou assignez un raccourci clavier (si supporté)

### Exemples de Macros

#### Simple : Mettre la Machine à l'Origine

**Nom :** Mettre Machine à l'Origine **Code :**

```gcode
$H
; Attend que le homing soit terminé
```

**Utilisation :** Mettre rapidement la machine à l'origine avant de commencer le travail.

---

#### Moyen : Définir le Décalage de Travail

**Nom :** Définir G54 à la Position Actuelle **Code :**

```gcode
G10 L20 P1 X0 Y0
; Définit l'origine du système de coordonnées de travail G54 à la position actuelle
```

**Utilisation :** Marquer la position actuelle du laser comme origine du travail.

---

#### Avancé : Grille de Test de Mise au Point

**Nom :** Test de Mise au Point 9 Points **Code :**

```gcode
; Grille 9 points pour trouver la mise au point optimale
G21  ; Millimètres
G90  ; Positionnement absolu
G0 X10 Y10
M3 S1000
G4 P0.1
M5
G0 X20 Y10
M3 S1000
G4 P0.1
M5
; ... (répéter pour les points restants)
```

**Utilisation :** Tester rapidement la mise au point à différentes positions sur le lit.

---

## Hooks

Les hooks sont des **injections automatiques de G-code** déclenchées par des événements spécifiques
pendant l'exécution du travail.

### Déclencheurs de Hooks

Rayforge supporte ces déclencheurs de hooks :

| Déclencheur           | Quand il S'exécute                                     | Utilisations Courantes                                |
| --------------------- | ------------------------------------------------------ | ----------------------------------------------------- |
| **Début de Calque**   | Avant le premier workflow d’une série de configuration | Changement d'outil, vérification du WCS, commentaires |
| **Fin de Calque**     | Après le dernier workflow d’une série de configuration | Notification de progression, pause                    |
| **Début de Workflow** | Avant le traitement de chaque workflow                 | Ajustement de puissance, commentaires                 |
| **Fin de Workflow**   | Après le traitement de chaque workflow                 | Notification de progression, pause                    |
| **Début de Pièce**    | Avant le traitement de chaque pièce                    | Numérotation des pièces, marques d'alignement         |
| **Fin de Pièce**      | Après le traitement de chaque pièce                    | Refroidissement, pause d'inspection                   |

Un **calque** est une série contiguë de workflows qui partagent une configuration (matière,
placement des pièces, WCS, rotatif). Les hooks de calque s’exécutent une fois autour de cette série
; les hooks de workflow s’exécutent pour chaque workflow. Voir
[Workflows et configurations](../features/multi-layer.md) pour le regroupement par configuration.

<!-- prettier-ignore-start -->
:::note[G-code au Niveau du Travail]
Le G-code de début et fin de travail est configuré via les
paramètres de préambule et postscript du dialecte, pas via les hooks. Voir
[Paramètres G-code](gcode) pour plus de détails.
:::
<!-- prettier-ignore-end -->

### Créer un Hook

1. **Ouvrir les Paramètres Machine :**
   - Naviguez vers **Paramètres → Machine → Hooks**

2. **Sélectionner un déclencheur :**
   - Choisissez l'événement quand ce hook doit s'exécuter

3. **Écrivez votre G-code :**
   - Le code du hook est injecté au point de déclenchement
   - Utilisez des variables pour des valeurs dynamiques (voir ci-dessous)

4. **Activer/désactiver :**
   - Activez/désactivez les hooks sans les supprimer

### Exemples de Hooks

#### Début de Calque : Ajouter un Commentaire

**Déclencheur :** Début de Calque **Code :**

```gcode
; Démarrage de la série de configuration : {layer.name}
```

**Objectif :** Rend le G-code plus lisible pour le débogage.

---

#### Début de Workflow : Ajouter un Commentaire

**Déclencheur :** Début de Workflow **Code :**

```gcode
; Configuration {layer.name} : workflow {workflow.name}
```

**Objectif :** Sépare les workflows d’une série de configuration dans le G-code.

---

#### Début de Pièce : Numérotation des Pièces

**Déclencheur :** Début de Pièce **Code :**

```gcode
; Pièce : {workpiece.name}
; Compteur : {workpiece.counter}
```

**Objectif :** Suivre la progression dans les travaux multi-pièces.

---

### Ordre d'Exécution des Hooks

Pour un travail avec deux séries de configuration (calques) ; la première contient deux workflows,
la seconde un :

```
  [Hook Début de Calque] (Calque 1)
    [Hook Début de Workflow] (Découpe)
      [Hook Début de Pièce] (Pièce 1)
         ... G-code de la pièce 1 ...
      [Hook Fin de Pièce] (Pièce 1)
      [Hook Début de Pièce] (Pièce 2)
         ... G-code de la pièce 2 ...
      [Hook Fin de Pièce] (Pièce 2)
    [Hook Fin de Workflow] (Découpe)
    [Hook Début de Workflow] (Gravure)
      [Hook Début de Pièce] (Pièce 1)
         ... G-code de la pièce 1 ...
      [Hook Fin de Pièce] (Pièce 1)
    [Hook Fin de Workflow] (Gravure)
  [Hook Fin de Calque] (Calque 1)
  [Hook Début de Calque] (Calque 2)
    [Hook Début de Workflow] (Workflow du calque 2)
      [Hook Début de Pièce] (Pièce 3)
         ... G-code de la pièce 3 ...
      [Hook Fin de Pièce] (Pièce 3)
    [Hook Fin de Workflow] (Workflow du calque 2)
  [Hook Fin de Calque] (Calque 2)
```

---

## Substitution de Variables

Les macros et hooks supportent la **substitution de variables** pour injecter des valeurs
dynamiques.

### Variables Disponibles

Les variables utilisent la syntaxe `{nom}` avec des chemins pointés et sont remplacées pendant la
génération du G-code. Les noms que Rayforge ne connaît pas restent inchangés dans la sortie, de
sorte qu’une faute de frappe est visible dans le G-code généré.

**Variables au niveau du travail :**

| Variable           | Description                        | Exemple de Valeur |
| ------------------ | ---------------------------------- | ----------------- |
| `{doc.name}`       | Nom du document actuel             | "test-job"        |
| `{counter}`        | Valeur du compteur pour ce travail | 7                 |
| `{job.counter}`    | Alias de `{counter}`               | 7                 |
| `{job.extents[0]}` | X minimum de tout le travail       | -50.0             |
| `{job.extents[1]}` | Y minimum de tout le travail       | -30.0             |
| `{job.extents[2]}` | X maximum de tout le travail       | 50.0              |
| `{job.extents[3]}` | Y maximum de tout le travail       | 30.0              |

**Variables de configuration et de workflow :**

| Variable          | Description                                       | Exemple de Valeur  |
| ----------------- | ------------------------------------------------- | ------------------ |
| `{layer.name}`    | Nom de la configuration dont la série est traitée | "Config. rotative" |
| `{workflow.name}` | Nom du workflow actuel                            | "Coupe"            |
| `{wcs_offset[0]}` | Décalage X du WCS effectif du workflow            | 10.0               |
| `{wcs_offset[1]}` | Décalage Y du WCS effectif du workflow            | 0.0                |
| `{wcs_offset[2]}` | Décalage Z du WCS effectif du workflow            | 0.0                |

**Variables au niveau de la pièce :**

| Variable              | Description                         | Exemple de Valeur |
| --------------------- | ----------------------------------- | ----------------- |
| `{workpiece.name}`    | Nom de la pièce                     | "Cercle 1"        |
| `{workpiece.counter}` | Valeur du compteur pour cette pièce | 7                 |
| `{workpiece.pos[0]}`  | Position X de la pièce              | 10.0              |
| `{workpiece.pos[1]}`  | Position Y de la pièce              | 20.0              |
| `{workpiece.size[0]}` | Largeur de la pièce                 | 40.0              |
| `{workpiece.size[1]}` | Hauteur de la pièce                 | 25.0              |

**Variables machine :**

| Variable                    | Description                        | Exemple de Valeur |
| --------------------------- | ---------------------------------- | ----------------- |
| `{machine.name}`            | Nom du profil de machine           | "Ma K40"          |
| `{machine.active_wcs}`      | Système de coordonnées actif       | "G54"             |
| `{machine.axis_extents[0]}` | Largeur de la zone de travail (mm) | 300               |
| `{machine.axis_extents[1]}` | Hauteur de la zone de travail (mm) | 200               |

### Exemple : Notification de Progression

**Hook :** Début de Workflow **Code :**

```gcode
; ========================================
; Configuration {layer.name} : {workflow.name}
; Travail : {doc.name}
; ========================================
```

**Résultat dans le G-code :**

```gcode
; ========================================
; Configuration Config. de coupe : Coupe
; Travail : test-project
; ========================================
```

---

## Cas d'Utilisation Avancés

### Configuration Multi-Outils

Pour les machines avec plusieurs lasers ou outils :

**Hook :** Début de Pièce **Code :**

```gcode
; Sélectionner l'outil pour la pièce {workpiece.name}
T{tool_number}  ; Commande de changement d'outil (si supporté)
G4 P1           ; Attendre le changement d'outil
```

### Pauses Conditionnelles

Ajoutez des pauses optionnelles pour l'inspection :

**Hook :** Fin de Calque **Code :**

```gcode
; M0  ; Décommenter pour mettre en pause après chaque calque pour inspection
```

### Assistance air aux limites des workflows

Début et Fin de Workflow s’exécutent pour chaque workflow, tandis que Début et Fin de Calque
s’exécutent une fois autour d’une série de configuration. Utilisez Début et Fin de Workflow lorsque
l’assistance air doit suivre chaque workflow, par exemple :

**Hook :** Début de Workflow **Code :**

```gcode
M8  ; Assistance air ACTIVÉE pour ce workflow
```

**Hook :** Fin de Workflow **Code :**

```gcode
M9  ; Assistance air ÉTEINTE après ce workflow
```

<!-- prettier-ignore-start -->
:::note[Un bloc de code par déclencheur]
Un déclencheur de hook possède un bloc de code par profil de machine ; le même code de Début de
Workflow s’exécute donc pour tous les workflows. Utilisez le G-code conditionnel de votre firmware
ou un profil de machine séparé lorsque le code doit différer entre les workflows.
:::
<!-- prettier-ignore-end -->

---

## Considérations de Sécurité

<!-- prettier-ignore-start -->
:::danger[Testez Avant Production]
Testez toujours les macros et hooks en **mode simulation** ou avec
le laser **désactivé** avant de les exécuter sur de vrais travaux. Un G-code mal configuré peut :

- Faire planter la machine contre les limites
- Déclencher le laser de manière inattendue
- Endommager les matériaux ou équipements
:::
<!-- prettier-ignore-end -->

**Liste de contrôle de sécurité :**

- [ ] Les macros incluent des limites de vitesse d'avance (paramètre `F`)
- [ ] Les macros vérifient les limites de position
- [ ] Testé en simulation ou avec laser désactivé

---

## Pages Connexes

- [Paramètres de l'Appareil](device) - Référence des commandes GRBL
- [Dialectes G-code](../reference/gcode-dialects.md) - Compatibilité G-code
- [Paramètres Généraux](general) - Configuration de la machine
- [Workflows et configurations](../features/multi-layer.md) - Utiliser les hooks avec les workflows

## Variables du compteur de travaux

En plus des variables ci-dessus, le compteur de travaux et le compteur de la pièce courante sont
disponibles :

| Variable              | Description                               | Exemple |
| --------------------- | ----------------------------------------- | ------- |
| `{counter}`           | Valeur avec laquelle le travail commence  | 7       |
| `{workpiece.counter}` | Valeur du compteur pour la pièce courante | 7       |

Les spécifications de format fonctionnent aussi : `{counter:04d}` donne `0007`. Voir
[Compteur de travaux](../features/job-counter.md).
