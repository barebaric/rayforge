# Hooks d'extension

Les hooks sont les points de connexion entre votre extension et Rayforge. Quand quelque chose se
produit dans l'application — une étape est créée, une boîte de dialogue s'ouvre, ou la fenêtre
s'initialise — Rayforge appelle tous les hooks enregistrés pour que votre extension puisse réagir.

## Fonctionnement des hooks

Rayforge utilise [pluggy](https://pluggy.readthedocs.io/) pour son système de hooks. Pour
implémenter un hook, décorez une fonction avec `@pluggy.HookimplMarker("rayforge")` :

```python
import pluggy

hookimpl = pluggy.HookimplMarker("rayforge")

@hookimpl
def rayforge_init(context):
    # Your code runs when Rayforge finishes initializing
    pass
```

Vous n'avez pas à implémenter tous les hooks — seulement ceux dont vous avez besoin. Tous les hooks
sont optionnels.

## Hooks de cycle de vie

Ces hooks gèrent le cycle de vie global de votre extension.

### `rayforge_init(context)`

C'est votre point d'entrée principal. Rayforge appelle ce hook après que le contexte de
l'application est entièrement initialisé, ce qui signifie que tous les gestionnaires, configurations
et matériels sont prêts. Utilisez-le pour la configuration générale, la journalisation ou
l'injection d'éléments UI.

Le paramètre `context` est une instance de `RayforgeContext` qui vous donne accès à tout dans
Rayforge. Consultez
[Accéder aux données de Rayforge](./addon-overview.md#accéder-aux-données-de-rayforge) pour plus de
détails.

```python
@hookimpl
def rayforge_init(context):
    logger.info("My addon is starting up!")
    machine = context.machine
    if machine:
        logger.info(f"Running on machine: {machine.id}")
```

### `register_unloads(unload_registry)`

Enregistre un rappel exécuté lorsque votre extension est désactivée ou déchargée. Seule cette
extension est nettoyée ; les autres ne sont pas affectées. Le rappel s'exécute sur le thread
principal.

```python
@hookimpl
def register_unloads(unload_registry):
    unload_registry.register("my_addon", _teardown)


def _teardown():
    logger.info("My addon is shutting down")
    # Fermer les connexions, détruire les fenêtres, désabonner les gestionnaires
```

Cela remplace l'ancien hook `on_unload`, qui était diffusé à toutes les extensions. Une extension en
`api_version: 25` qui définit encore `on_unload` continue de charger, mais la fonction n'est plus
appelée ; migrez-la et utilisez `api_version: 26`.

### `register_activations(activation_registry)`

Enregistre un rappel exécuté lorsque votre extension entre en vigueur : au démarrage si elle est
déjà activée, et de nouveau quand l'utilisateur l'active dans le gestionnaire d'extensions. Une
extension activée plus tard peut ainsi demander une clé API ou ouvrir ses réglages ; `rayforge_init`
et `main_window_ready` ne s'exécutent qu'une fois au démarrage.

```python
@hookimpl
def register_activations(activation_registry):
    activation_registry.register("my_addon", on_activate)


def on_activate(context):
    # context.reason vaut STARTUP ou ENABLED.
    if context.reason is ActivationReason.ENABLED:
        settings_page = ...
        show_setup_dialog(settings_page)
```

Gardez le rappel court et affichez une boîte de dialogue plutôt que de bloquer en attendant une
saisie. Une erreur est journalisée et l'extension reste chargée.

### `main_window_ready(main_window)`

Ce hook se déclenche quand la fenêtre principale est entièrement initialisée. Il est utile pour
enregistrer des pages UI, des commandes ou d'autres composants qui ont besoin que la fenêtre
principale existe d'abord.

Le paramètre `main_window` est l'instance de `MainWindow`.

```python
@hookimpl
def main_window_ready(main_window):
    # Add a custom page to the main window
    from .my_page import MyCustomPage
    main_window.add_page("my-page", MyCustomPage())
```

## Hooks de suivi des travaux

Ces hooks signalent le cycle de vie et la progression des travaux exécutés sur une machine, afin que
les addons puissent réagir quand un travail démarre, progresse, se met en pause, reprend ou se
termine — par exemple pour exécuter des commandes externes ou mettre à jour un système domotique.

Tous reçoivent un instantané `JobStatus` (`rayforge.machine.job_status.JobStatus`), un objet
immuable doté des champs suivants :

- `machine_id` et `machine_name` : identifient la machine qui exécute le travail
- `kind` : `JobKind.SEND` pour les travaux de gravure, `JobKind.FRAME` pour les tracés de contour
- `phase` : `JobPhase.RUNNING` ou `JobPhase.PAUSED`
- `started_at` : heure horloge (secondes depuis l'époque) du démarrage du travail
- `elapsed_seconds` : secondes écoulées depuis le démarrage du travail
- `total_distance` et `traveled_distance` : longueur totale et parcourue du tracé, en millimètres
- `progress_fraction` : fraction du travail réalisée, de `0.0` à `1.0`
- `eta_seconds` : secondes restantes estimées, ou `None` si inconnu
- `estimated_seconds` : durée totale modélisée du travail en secondes, ou `None` si inconnu

Les handlers s'exécutent dans le thread principal et doivent rendre la main rapidement ; confiez les
traitements longs (lancement de sous-processus, appels réseau…) à un thread d'arrière-plan.

### `on_job_started(status)`

Appelé quand un travail commence à s'exécuter sur une machine.

```python
@hookimpl
def on_job_started(status):
    logger.info(f"Job on {status.machine_name} started")
```

### `on_job_updated(status)`

Appelé avec des mises à jour de progression pendant l'exécution d'un travail, au plus environ une
fois par seconde.

```python
@hookimpl
def on_job_updated(status):
    print(
        f"Progress: {status.progress_fraction:.0%}, "
        f"ETA {status.eta_seconds}s"
    )
```

### `on_job_paused(status)` / `on_job_resumed(status)`

Appelé quand le travail en cours entre dans une pause d'alimentation (feed hold) ou en sort.

### `on_job_finished(status, outcome, message="")`

Appelé quand un travail se termine, quelle que soit la manière. L'argument `outcome` est un membre
de `JobOutcome` — `COMPLETED`, `CANCELLED` ou `FAILED` — et `message` contient les détails de
l'erreur quand le résultat est `FAILED`. Pour les travaux terminés, le `progress_fraction` de
l'instantané vaut `1.0`.

```python
@hookimpl
def on_job_finished(status, outcome, message=""):
    if outcome == JobOutcome.FAILED:
        notify(f"Job failed: {message}")
    else:
        notify(f"Job {outcome.name.lower()} on {status.machine_name}")
```

L'instantané le plus récent peut aussi être interrogé entre les événements : pendant l'exécution
d'un travail, `machine.current_job` renvoie son `JobStatus`, ou `None` quand aucun travail n'est en
cours.

Voici un addon complet qui exécute une commande shell à chaque changement d'état d'un travail :

```python
import subprocess

import pluggy

from rayforge.machine.job_status import JobOutcome

hookimpl = pluggy.HookimplMarker("rayforge")


@hookimpl
def on_job_started(status):
    subprocess.Popen(["/usr/local/bin/notify-ha", "started"])


@hookimpl
def on_job_paused(status):
    subprocess.Popen(["/usr/local/bin/notify-ha", "paused"])


@hookimpl
def on_job_resumed(status):
    subprocess.Popen(["/usr/local/bin/notify-ha", "resumed"])


@hookimpl
def on_job_finished(status, outcome, message=""):
    subprocess.Popen(["/usr/local/bin/notify-ha", outcome.name.lower()])
```

## Hooks d'enregistrement

Ces hooks vous permettent d'enregistrer des composants personnalisés auprès des différents registres
de Rayforge.

### `register_machines(machine_manager)`

Utilisez ce hook pour enregistrer de nouveaux pilotes de machine. Le `machine_manager` est une
instance de `MachineManager` qui gère toutes les configurations de machines.

```python
@hookimpl
def register_machines(machine_manager):
    from .my_driver import MyCustomMachine
    machine_manager.register("my_custom_machine", MyCustomMachine)
```

### `register_steps(step_registry)`

Enregistrez des types d'étapes personnalisés qui apparaissent dans le panneau des opérations. Le
`step_registry` est une instance de `StepRegistry`.

```python
@hookimpl
def register_steps(step_registry):
    from .my_step import MyCustomStep
    step_registry.register(MyCustomStep)
```

### `register_producers(producer_registry)`

Enregistrez des producteurs d'ops personnalisés qui génèrent des parcours d'outils. Le
`producer_registry` est une instance de `ProducerRegistry`.

```python
@hookimpl
def register_producers(producer_registry):
    from .my_producer import MyProducer
    producer_registry.register(MyProducer)
```

### `register_transformers(transformer_registry)`

Enregistrez des transformateurs d'ops personnalisés pour le post-traitement des opérations. Les
transformateurs modifient les opérations après que les producteurs les ont générées. Le
`transformer_registry` est une instance de `TransformerRegistry`.

```python
@hookimpl
def register_transformers(transformer_registry):
    from .my_transformer import MyTransformer
    transformer_registry.register(MyTransformer)
```

### `register_commands(command_registry)`

Enregistrez des commandes d'éditeur qui étendent les fonctionnalités de l'éditeur de documents. Le
`command_registry` est une instance de `CommandRegistry`.

```python
@hookimpl
def register_commands(command_registry):
    from .commands import MyCustomCommand
    command_registry.register("my_command", MyCustomCommand)
```

### `register_actions(action_registry)`

Enregistrez des actions de fenêtre avec placement optionnel dans les menus et barres d'outils. Les
actions sont la façon d'ajouter des boutons, des éléments de menu et des raccourcis clavier. Le
`action_registry` est une instance de `ActionRegistry`.

```python
from gi.repository import Gio
from rayforge.ui_gtk.action_registry import MenuPlacement, ToolbarPlacement

@hookimpl
def register_actions(action_registry):
    action = Gio.SimpleAction.new("my-action", None)
    action.connect("activate", on_my_action_activated)

    action_registry.register(
        action_name="my-action",
        action=action,
        addon_name="my_addon",
        label="My Action",
        icon_name="document-new-symbolic",
        shortcut="<Ctrl><Alt>m",
        menu=MenuPlacement(menu_id="tools", priority=50),
        toolbar=ToolbarPlacement(group="main", priority=50),
    )
```

### `register_layout_strategies(layout_registry)`

Enregistrez des stratégies de disposition personnalisées pour arranger le contenu dans le document.
Le `layout_registry` est une instance de `LayoutStrategyRegistry`. Notez que les métadonnées UI
comme les labels et raccourcis doivent être enregistrées via `register_actions`, pas ici.

```python
@hookimpl
def register_layout_strategies(layout_registry):
    from .my_layout import MyLayoutStrategy
    layout_registry.register(MyLayoutStrategy, name="my_layout")
```

### `register_asset_types(asset_type_registry)`

Enregistrez des types de ressources personnalisés qui peuvent être stockés dans les documents. Cela
permet la désérialisation dynamique des ressources fournies par les extensions. Le
`asset_type_registry` est une instance de `AssetTypeRegistry`.

```python
@hookimpl
def register_asset_types(asset_type_registry):
    from .my_asset import MyCustomAsset
    asset_type_registry.register(MyCustomAsset, type_name="my_asset")
```

### `register_renderers(renderer_registry)`

Enregistrez des rendereurs personnalisés pour afficher vos types de ressources dans l'interface. Le
`renderer_registry` est une instance de `RendererRegistry`.

```python
@hookimpl
def register_renderers(renderer_registry):
    from .my_renderer import MyAssetRenderer
    renderer_registry.register(MyAssetRenderer())
```

### `register_exporters(exporter_registry)`

Enregistrez des exportateurs de fichiers pour des formats d'export personnalisés. Le
`exporter_registry` est une instance de `ExporterRegistry`.

```python
@hookimpl
def register_exporters(exporter_registry):
    from .my_exporter import MyCustomExporter
    exporter_registry.register(MyCustomExporter)
```

### `register_importers(importer_registry)`

Enregistrez des importateurs de fichiers pour des formats d'import personnalisés. Le
`importer_registry` est une instance de `ImporterRegistry`.

```python
@hookimpl
def register_importers(importer_registry):
    from .my_importer import MyCustomImporter
    importer_registry.register(MyCustomImporter)
```

### `register_material_libraries(library_manager)`

Enregistrez des bibliothèques de matériaux supplémentaires. Appelez
`library_manager.add_library_from_path(path)` pour enregistrer des répertoires contenant des
fichiers YAML de matériaux. Par défaut, les bibliothèques enregistrées sont en lecture seule.

```python
@hookimpl
def register_material_libraries(library_manager):
    from pathlib import Path
    lib_path = Path(__file__).parent / "materials"
    library_manager.add_library_from_path(lib_path)
```

### `register_ai_provider_kinds(ai_provider_kind_registry)`

Enregistre un nouveau type de fournisseur IA. Le type indique à la page des réglages IA comment
présenter le fournisseur (libellé et champs de configuration supplémentaires) et comment construire
l'objet fournisseur à partir des valeurs enregistrées. Le type intégré compatible OpenAI est
enregistré de la même manière.

```python
from rayforge.core.ai import AICapability, AIProviderKind, FieldSpec


@hookimpl
def register_ai_provider_kinds(ai_provider_kind_registry):
    ai_provider_kind_registry.register(
        AIProviderKind(
            id="my_ai",
            label="My AI Service",
            factory=MyProvider.from_config,
            capabilities={AICapability.CHAT},
            extra_fields=[
                FieldSpec(key="endpoint", label="Endpoint"),
            ],
        )
    )
```

Les fournisseurs déclarent leurs capacités via `capabilities` ; les consommateurs demandent un
fournisseur par capacité plutôt que par type, donc un fournisseur fourni par une extension s'utilise
comme un fournisseur intégré.

## Hooks d'extension UI

Ces hooks vous permettent d'étendre les composants UI existants.

### `step_settings_loaded(dialog, step, producer)`

Rayforge appelle ceci quand une boîte de dialogue de paramètres d'étape est en cours de remplissage.
Vous pouvez ajouter des widgets personnalisés à la boîte de dialogue en fonction du type de
producteur de l'étape.

Le paramètre `dialog` est une instance de `GeneralStepSettingsView`. Le paramètre `step` est
l'instance `Step` en cours de configuration. Le paramètre `producer` est l'instance `OpsProducer`,
ou `None` si non disponible.

```python
@hookimpl
def step_settings_loaded(dialog, step, producer):
    # Only add widgets for specific producer types
    if producer and producer.__class__.__name__ == "MyCustomProducer":
        from .my_widget import create_custom_widget
        dialog.add_widget(create_custom_widget(step))
```

### `transformer_settings_loaded(dialog, step, transformer)`

Appelé quand les paramètres de post-traitement sont en cours de remplissage. Ajoutez des widgets
personnalisés pour vos transformateurs ici.

Le paramètre `dialog` est une instance de `PostProcessingSettingsView`. Le paramètre `step` est
l'instance `Step` en cours de configuration. Le paramètre `transformer` est l'instance
`OpsTransformer`.

```python
@hookimpl
def transformer_settings_loaded(dialog, step, transformer):
    if transformer.__class__.__name__ == "MyCustomTransformer":
        from .my_widget import create_transformer_widget
        dialog.add_widget(create_transformer_widget(transformer))
```

## Historique des versions de l'API

Les hooks sont versionnés pour maintenir la compatibilité ascendante. Quand de nouveaux hooks sont
ajoutés ou que des hooks existants changent, la version de l'API est incrémentée. Le champ
`api_version` de votre extension doit être au moins égal à la version minimale supportée.

La version actuelle de l'API est 24. Voici ce qui a changé dans les versions récentes :

**La version 24** a ajouté les hooks de suivi des travaux `on_job_started`, `on_job_updated`,
`on_job_paused`, `on_job_resumed` et `on_job_finished`, ainsi que l'API de consultation
`Machine.current_job`.

**La version 9** a ajouté `main_window_ready`, `register_exporters`, `register_importers` et
`register_renderers`.

**La version 8** a ajouté `register_asset_types` pour les types de ressources personnalisés.

**La version 7** a ajouté `register_material_libraries`.

**La version 6** a ajouté `register_transformers`.

**La version 5** a remplacé `register_step_widgets` par `step_settings_loaded` et
`transformer_settings_loaded`.

**La version 4** a supprimé `register_menu_items` et consolidé l'enregistrement des actions dans
`register_actions`.

**La version 2** a ajouté `register_layout_strategies`.

**La version 1** était la version initiale avec les hooks principaux pour le cycle de vie des
extensions, l'enregistrement des ressources et l'intégration UI.
