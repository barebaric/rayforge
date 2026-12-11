---
description:
  "Transformez une photo en carte de profondeur en niveaux de gris pour la gravure à puissance
  variable."
---

# Carte de profondeur

Le service Carte de profondeur transforme une photographie en carte de hauteur en niveaux de gris,
gravable avec une puissance laser variable. Les zones claires et sombres du résultat déterminent la
profondeur de gravure dans le matériau.

![La boîte de dialogue Générer une carte de profondeur](/screenshots/addon-cloud-depthmap.webp)

## Avant de commencer

- Activez **Rayforge Cloud** dans **Paramètres - Modules**.
- Importez la photo à convertir.
- Sélectionnez exactement une pièce sur le canevas.

Aucune configuration de clé d'API séparée n'est nécessaire : la première conversion émet
automatiquement une clé gratuite.

## Convertir une photo

1. Sélectionnez la pièce image sur le canevas.
2. Ouvrez **Outils - Générer une carte de profondeur...**
3. Ajustez les paramètres de conversion à droite.
4. Cliquez sur **Aperçu** pour lancer la conversion et examiner le résultat.
5. Cliquez sur **Ajouter au document** pour conserver le résultat.

Les retouches d'image existantes, comme Inverser ou Ajuster, sont appliquées à la source avant son
envoi au service. La nouvelle pièce conserve la taille physique de la source et est placée à côté
d'elle en une seule étape d'annulation.

## Paramètres

- **Améliorer le relief** fait ressortir les détails de surface. Désactivez-le pour conserver la
  plage de profondeur du modèle, plus plate mais strictement fidèle.
- **Inverser** fait des zones claires les coupes les plus profondes.
- **Force de l'amélioration** contrôle l'amplitude du relief. Les valeurs élevées accentuent aussi
  le bruit.
- **Résolution** est le nombre de pixels utilisés par le modèle. Les valeurs élevées conservent plus
  de détails et prennent plus de temps.

## Limites et licence

La boîte de dialogue indique le nombre de conversions restantes aujourd'hui. Le niveau gratuit est
limité ; une clé de licence dans la
[configuration du fournisseur Rayforge Cloud](../../application-settings/ai-provider.md) active le
niveau payant et augmente la limite. Un démarrage à froid peut prendre du temps, car le serveur
charge le modèle de profondeur à la première utilisation.
