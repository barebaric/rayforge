# Dépannage et signalement de problèmes

Si vous rencontrez des problèmes avec Rayforge, en particulier pour vous connecter ou contrôler
votre machine, nous sommes là pour vous aider. La meilleure façon d'obtenir du support est de
fournir un rapport de débogage détaillé. Rayforge dispose d'un outil intégré qui facilite cette
tâche.

## Comment créer un rapport de débogage

Suivez ces étapes simples pour générer et partager un rapport :

#### 1. Sauvegarder le rapport

Allez dans **Aide → Sauvegarder le journal de débogage** dans la barre de menu. Cela regroupera
toutes les informations de diagnostic nécessaires dans un seul fichier `.zip`. Sauvegardez ce
fichier à un endroit mémorable, comme votre Bureau.

![Boîte de dialogue Sauvegarder le journal de débogage avec le lien vers le dossier des journaux de session](/screenshots/debug-log-dialog.webp)

Si vous avez besoin du journal d'une session précédente, cliquez sur le lien **Ouvrir le dossier des
journaux de session** dans cette boîte de dialogue. Le rapport contient uniquement le journal de la
session en cours ; le lien ouvre dans votre gestionnaire de fichiers le dossier qui contient les
journaux de vos sessions précédentes, afin que vous puissiez choisir le journal de la session où le
problème s'est produit.

#### 2. Créer un ticket GitHub

Allez sur notre [page des tickets GitHub](https://github.com/rayforge-org/rayforge/issues/new/choose)
et créez un nouveau ticket. Veuillez fournir un titre clair et une description détaillée du problème
:

- **Qu'avez-vous fait ?** (par exemple, "J'ai essayé de me connecter à mon laser après avoir démarré
  l'application.")
- **Que vous attendiez-vous à ce qui se passe ?** (par exemple, "Je m'attendais à ce qu'il se
  connecte avec succès.")
- **Que s'est-il réellement passé ?** (par exemple, "Il est resté déconnecté et le journal a montré
  des erreurs de timeout.")

#### 3. Joindre le rapport

**Faites glisser et déposez le fichier `.zip`** que vous avez sauvegardé dans la boîte de
description du ticket GitHub. Cela le téléchargera et l'attachera à votre rapport.

## Que contient le rapport de débogage ?

Le fichier `.zip` généré contient des informations techniques qui nous aident à diagnostiquer le
problème rapidement. Il inclut :

- **Paramètres machine et application :** Vos configurations machine sauvegardées et préférences
  d'application, ce qui nous aide à reproduire votre configuration.
- **Dialectes personnalisés :** Tous les dialectes G-code personnalisés que vous avez créés ou
  modifiés.
- **Configuration des addons :** La liste des addons activés/désactivés.
- **Journaux de communication :** Un enregistrement détaillé des données envoyées entre Rayforge et
  votre laser.
- **Informations système :** Votre système d'exploitation et les versions de Rayforge et des
  bibliothèques clés installées.
- **État de l'application :** D'autres informations internes qui peuvent aider à localiser la source
  d'une erreur.
- **Projet actuel (optionnel) :** Votre fichier de projet, qui contient votre conception, si vous
  laissez l'option **Inclure le projet actuel** activée lors de la sauvegarde du rapport.

> **Note de confidentialité :** Si l'option **Inclure le projet actuel** est activée (elle l'est par
> défaut), le rapport **inclut** votre fichier de projet, qui contient votre conception. À part
> cela, il ne contient aucune donnée personnelle du système d'exploitation — uniquement les
> informations directement liées à l'application Rayforge et sa connexion à votre laser.

Merci de nous aider à améliorer Rayforge
