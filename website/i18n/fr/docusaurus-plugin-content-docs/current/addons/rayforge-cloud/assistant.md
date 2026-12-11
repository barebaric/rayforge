---
description:
  "Posez des questions sur Rayforge, avec des réponses fondées sur le code source et la
  documentation."
---

# Assistant

L'assistant répond aux questions sur Rayforge en s'appuyant sur le code source de l'application et
la documentation du site. Il affiche les sources de chaque réponse et peut rechercher dans le code
avant de répondre.

![L'assistant Ask Rayforge dans le panneau inférieur](/screenshots/addon-cloud-assistant.webp)

## Avant de commencer

- Activez **Rayforge Cloud** dans **Paramètres - Modules**.
- La première question émet automatiquement une clé d'API gratuite.
- Une clé de licence sur la
  [page de paramètres Rayforge Cloud](../../application-settings/addons.md) augmente la limite côté
  serveur.

## Poser une question

1. Ouvrez **Outils - Ask Rayforge...** ou sélectionnez **Assistant** dans le panneau inférieur.
2. Saisissez votre question et appuyez sur **Envoyer**.
3. Lisez la réponse et cliquez sur un lien de source pour ouvrir le fichier cité.
4. Utilisez le bouton d'effacement en haut à droite pour démarrer une nouvelle conversation.

L'assistant connaît Rayforge lui-même, pas le contenu de votre document ou sélection actuel. Il
répond à partir de la copie synchronisée du code principal et affiche le commit source dans la pied
de la transcription.

## Limites

Le niveau gratuit est limité. La pied de la transcription indique l'utilisation du jour ; une clé de
licence sur la page de paramètres Rayforge Cloud augmente la limite.
