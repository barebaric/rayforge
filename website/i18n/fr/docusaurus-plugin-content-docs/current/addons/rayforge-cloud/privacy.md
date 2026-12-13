---
description: "Quelles données Rayforge Cloud reçoit et comment elles sont utilisées."
---

# Politique de confidentialité

Rayforge Cloud est exploité pour le projet Rayforge par Samuel Abels.

## Données reçues par Rayforge Cloud

### Assistant

Lorsque vous posez une question à l'assistant, Rayforge envoie :

- votre message et les messages récents de la conversation en cours
- votre version de Rayforge
- la configuration de l'application et le profil de la machine actuelle
- les 100 dernières entrées du journal

Rayforge supprime les clés d'API, clés de licence, mots de passe, jetons et autres secrets connus
avant l'envoi d'une requête. Cette suppression ne peut pas garantir que chaque valeur sensible est
trouvée. Le journal et la configuration peuvent néanmoins contenir des noms de fichiers, des détails
sur l'appareil ou d'autres informations sur votre installation. N'incluez pas d'informations
personnelles ou confidentielles dans un message.

L'assistant ne reçoit ni votre projet actuel ni le contenu de votre dessin. Le serveur ne conserve
pas l'historique des conversations ; il utilise les messages de chaque requête pour produire la
réponse et n'enregistre que le nombre de requêtes pour votre limite quotidienne.

Le serveur peut également conserver des informations dérivées d'une requête, par exemple si la
question a révélé un bug ou une lacune dans la documentation. Ces informations dérivées peuvent être
conservées même si le message d'origine ne l'est pas.

### Carte de profondeur

Lorsque vous générez une carte de profondeur, Rayforge envoie l'image sélectionnée au serveur. Le
serveur renvoie la carte de hauteur générée et comptabilise la requête dans votre limite
quotidienne.

### Signalements de bugs

Lorsque vous signalez un bug, Rayforge envoie la description saisie, une adresse e-mail facultative,
votre version de Rayforge et le vidage de débogage affiché dans la boîte de dialogue. Le vidage
contient la configuration de l'application, les profils des machines, les informations système et
sur les dépendances, le journal de la session en cours et les informations d'identification des
appareils. Par défaut, il ne contient pas le projet actuel ; si vous activez **Inclure le projet
actuel**, le fichier du projet est ajouté au vidage.

L'archive de débogage est stockée sur le serveur Rayforge Cloud et liée depuis le ticket.

Les signalements sont publiés comme tickets GitHub dans le
[dépôt Rayforge](https://github.com/rayforge-org/rayforge/issues) ; tout ce que vous incluez dans la
description ou le vidage devient donc public.

## Utilisation des données

Les données servent à répondre à votre question, générer l'image demandée, créer le signalement
demandé, appliquer les limites d'utilisation et diagnostiquer les problèmes. Les messages de
l'assistant et les signalements peuvent être analysés, y compris avec des outils d'IA, afin
d'améliorer les futures versions de Rayforge.

## Prestataires de services

Le service public Rayforge Cloud fonctionne sur une infrastructure exploitée pour le projet
Rayforge. GitHub stocke les signalements et les publie publiquement. Rayforge Cloud ne vend pas de
données personnelles et ne les utilise pas à des fins publicitaires.

## Vos choix

Vous pouvez cesser d'utiliser les services à tout moment et désactiver l'extension dans
**Paramètres - Extensions**. Une extension désactivée n'envoie plus de requêtes. Vous pouvez
demander la suppression d'un signalement via le
[dépôt Rayforge](https://github.com/rayforge-org/rayforge/issues).

## Modifications

Cette politique peut être mise à jour lorsque les services changent. La version actuelle est
toujours publiée sur cette page.

Cette traduction est fournie à titre informatif ; la version anglaise fait foi.
