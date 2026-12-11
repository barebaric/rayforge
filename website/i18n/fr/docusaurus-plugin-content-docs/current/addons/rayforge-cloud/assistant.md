---
description:
  "Posez des questions sur les fonctions, les paramètres et les flux de travail de Rayforge."
---

# Assistant

L'assistant répond aux questions sur Rayforge en s'appuyant sur la documentation et le comportement
de l'application. Il peut rechercher les informations avant de répondre.

![L'assistant Ask Rayforge dans le panneau inférieur](/screenshots/addon-cloud-assistant.webp)

## Avant de commencer

- Activez **Rayforge Cloud** dans **Paramètres - Modules**.
- La première question émet automatiquement une clé d'API gratuite.
- Une clé de licence sur la
  [page de paramètres Rayforge Cloud](../../application-settings/addons.md) augmente la limite côté
  serveur.

## Poser une question

1. Ouvrez **Outils - Ask Rayforge...** ou sélectionnez **Assistant** dans le panneau inférieur.
2. Saisissez votre question et appuyez sur Entrée ou sur le bouton étincelle.
3. Lisez la réponse. Dépliez **Réflexion** pour voir les étapes de recherche.
4. Utilisez le bouton d'effacement en haut à droite pour démarrer une nouvelle conversation.
5. Pendant une réponse, appuyez sur **Échap** ou sur le bouton d'arrêt pour l'annuler.

L'assistant connaît Rayforge lui-même, pas le contenu de votre document ou sélection actuel. Il
répond à partir de la documentation et du comportement de l'application. Pour répondre avec
précision, il reçoit aussi votre version de Rayforge, la configuration actuelle et les 100 derniers
messages du journal. Les clés d'API et de licence sont supprimées avant l'envoi.

## Limites

Le niveau gratuit est limité. La pied de la transcription indique l'utilisation du jour ; une clé de
licence sur la page de paramètres Rayforge Cloud augmente la limite.
