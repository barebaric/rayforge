---
description:
  "Laissez un assistant IA ou tout client MCP modifier le document Rayforge ouvert. Le serveur MCP
  intégré s'exécute localement, rend chaque modification annulable et ne peut ni déplacer ni
  démarrer la machine."
---

# Serveur MCP

L'extension Serveur MCP permet à un client [MCP](https://modelcontextprotocol.io) tel que Claude
Code, Claude Desktop ou Cursor de lire et de modifier le document ouvert dans Rayforge. Vous
décrivez ce que vous voulez, l'assistant importe le dessin, le positionne et règle la puissance, la
vitesse et les passes. Vous vérifiez le résultat dans Rayforge et lancez le travail vous-même.

L'extension est intégrée : rien à installer et aucune extension tierce à maintenir compatible avec
les nouvelles versions de Rayforge. Elle est désactivée par défaut ; activez-la dans **Paramètres →
Extensions** lorsque vous voulez utiliser un client MCP.

## Connecter un client

Le serveur écoute sur `http://127.0.0.1:9877/mcp` avec le transport Streamable HTTP. Utilisez cette
URL comme serveur MCP distant. Pour Claude Code :

```sh
claude mcp add --transport http rayforge http://127.0.0.1:9877/mcp
```

La plupart des clients acceptent la même URL dans leur configuration MCP :

```json
{
  "mcpServers": {
    "rayforge": {
      "type": "http",
      "url": "http://127.0.0.1:9877/mcp"
    }
  }
}
```

Rayforge doit être en cours d'exécution avant que le client ne se connecte. Par défaut, le serveur
n'accepte que les connexions depuis le même ordinateur. Pour écouter sur une autre adresse ou un
autre port, ouvrez **Paramètres → Serveur MCP**, modifiez **Adresse d'écoute** ou **Port**, puis
cliquez sur **Enregistrer**. L'endpoint redémarre immédiatement ; mettez donc à jour l'URL dans
votre client MCP.

![La page de paramètres du Serveur MCP](/screenshots/app-settings-mcp.webp)

Pour les configurations scriptées ou empaquetées, `RAYFORGE_MCP_HOST` et `RAYFORGE_MCP_PORT`
remplacent les valeurs enregistrées :

```sh
RAYFORGE_MCP_PORT=9999 rayforge
```

## Outils

| Outil                          | Ce qu'il fait                                                                                                        |
| ------------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| `get_document`                 | Machine et zone de travail, configurations, pièces et groupes avec position et taille, workflows et leurs étapes     |
| `import_file`                  | Importe SVG, DXF, PDF, PNG, JPG et autres fichiers pris en charge, éventuellement à une position ou taille           |
| `transform_items`              | Déplace, redimensionne ou fait pivoter pièces et groupes                                                             |
| `delete_items`                 | Supprime pièces et groupes                                                                                           |
| `add_workflow`, `set_workflow` | Crée des workflows, choisit leur ordre d'exécution, les renomme, les active ou les désactive et définit leur couleur |
| `list_workflow_types`          | Liste les ordres d'exécution qu'un workflow peut utiliser : étape par étape ou pièce par pièce                       |
| `list_step_types`              | Liste les types d'opération qu'une étape peut utiliser                                                               |
| `add_step`, `remove_step`      | Ajoute et supprime des opérations dans un workflow                                                                   |
| `describe_step`, `set_step`    | Lit et modifie les réglages d'une étape : puissance, vitesse, cibles et passes                                       |
| `list_recipes`, `apply_recipe` | Lit les recettes de matière enregistrées et en applique une à une étape                                              |
| `preview`                      | Convertit le canevas visible en PNG                                                                                  |
| `save_project`                 | Enregistre le document comme projet `.ryp`                                                                           |
| `undo`, `redo`                 | Parcourt l'historique du document                                                                                    |

Les positions sont des coordonnées machine en millimètres, les mêmes valeurs que celles affichées
par le panneau des propriétés. La puissance est une fraction de 0,0 à 1,0 et les vitesses sont en
millimètres par minute.

Chaque modification passe par les commandes de Rayforge, apparaît donc dans l'historique
d'annulation et se comporte exactement comme une modification faite à la main. Les outils ne peuvent
volontairement pas cadrer, faire un home, faire un jog ou lancer un travail : l'assistant prépare le
document et vous l'exécutez.

## Sécurité

L'endpoint est lié à `127.0.0.1` par défaut, il n'est donc pas accessible depuis le réseau. Tout
processus local peut néanmoins s'y connecter et modifier le document ouvert ; ne connectez donc que
des clients de confiance. Changer l'adresse d'écoute expose l'endpoint à tout ordinateur pouvant
atteindre cette adresse ; ne le faites que sur un réseau que vous contrôlez. Désactivez l'extension
dans **Paramètres → Extensions** pour arrêter le serveur ; le port n'est également ouvert que tant
que l'extension est activée.
