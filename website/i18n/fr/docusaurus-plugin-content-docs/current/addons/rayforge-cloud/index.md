---
description: "Connectez Rayforge aux services hébergés de Rayforge Cloud."
---

# Rayforge Cloud

Rayforge Cloud connecte Rayforge à des services hébergés. Le module est un connecteur générique :
chaque service est autonome, et d'autres services apparaîtront ici au fur et à mesure.

## Services

- [Carte de profondeur](depthmap.md) : transforme une photo en carte de hauteur en niveaux de gris
  pour la gravure à puissance variable.
- [Assistant](assistant.md) : répond aux questions sur les fonctions, les paramètres et les flux de
  travail de Rayforge.
- [Problèmes](issues.md) : envoie un rapport de problème et, facultativement, un paquet de débogage.
  Prévu.
- [Confidentialité](privacy.md) : quelles données Rayforge Cloud reçoit et comment elles sont

## Configuration

Activez **Rayforge Cloud** dans **Paramètres - Modules**. Aucun compte n'est nécessaire : la
première requête à un service configure automatiquement Rayforge Cloud et émet une clé d'API
gratuite.

Une clé de licence dans la [paramètres Rayforge Cloud](../../application-settings/addons.md) active
le niveau payant et augmente les limites côté serveur. Le serveur vérifie la clé, et Rayforge ne la
conserve que dans le fichier de configuration du module, lisible uniquement par son propriétaire.

## Serveur

Par défaut, le module utilise le serveur Rayforge Cloud à l'adresse `https://ai.barebaric.com`. Une
instance auto-hébergée peut être configurée avec la variable d'environnement `RAYFORGE_CLOUD_URL` ou
en modifiant l'URL du serveur.
