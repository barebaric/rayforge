from collections.abc import Callable
from typing import TYPE_CHECKING

from .registration import RegistryEntry, register_registry

if TYPE_CHECKING:
    from .capability import MachineCapability
    from .step import Step


class StepRegistry:
    """
    Registry for Step classes.

    Allows explicit registration of step types for lookup by name.
    Supports polymorphic deserialization and provides access to
    step factory methods for UI menus.
    """

    def __init__(self):
        self._steps: dict[str, type[Step]] = {}
        self._addon_items: dict[str, set[str]] = {}

    def register(
        self, step_class: type["Step"], addon_name: str | None = None
    ) -> None:
        """
        Register a step class.

        Args:
            step_class: The Step subclass to register.
                        The class name is used as the registry key.
            addon_name: Optional name of the addon registering this step.
                        Used for cleanup when addon is unloaded.
        """
        name = step_class.__name__
        self._steps[name] = step_class
        if addon_name:
            if addon_name not in self._addon_items:
                self._addon_items[addon_name] = set()
            self._addon_items[addon_name].add(name)

    def unregister(self, name: str) -> bool:
        """
        Unregister a step class by name.

        Args:
            name: The class name of the step to unregister.

        Returns:
            True if the step was unregistered, False if not found.
        """
        if name in self._steps:
            del self._steps[name]
            for items in self._addon_items.values():
                items.discard(name)
            return True
        return False

    def unregister_all_from_addon(self, addon_name: str) -> int:
        """
        Unregister all steps registered by a specific addon.

        Args:
            addon_name: The name of the addon.

        Returns:
            The number of steps unregistered.
        """
        if addon_name not in self._addon_items:
            return 0
        items = self._addon_items.pop(addon_name)
        count = 0
        for name in items:
            if name in self._steps:
                del self._steps[name]
                count += 1
        return count

    def get(self, name: str) -> type["Step"] | None:
        """
        Look up a step class by name.

        Args:
            name: The class name of the step.

        Returns:
            The step class, or None if not found.
        """
        return self._steps.get(name)

    def progress_label(self, assembler_name: str) -> str | None:
        """
        Look up the UI label for a raygeo assembler progress name.

        The label is the ``TYPELABEL`` of the registered step whose
        ``ASSEMBLER_NAME`` matches.

        Args:
            assembler_name: A raygeo assembler name (the prefix of the
                ``"{name}: assemble"`` batch progress message).

        Returns:
            The UI label, or None when no registered step declares that
            assembler name.
        """
        for step_class in self._steps.values():
            if step_class.ASSEMBLER_NAME != assembler_name:
                continue
            if step_class.TYPELABEL:
                return step_class.TYPELABEL
        return None

    def get_by_label(self, label: str | None) -> type["Step"] | None:
        """Look up a step class by its declared ``TYPELABEL``.

        Only for files written before ``step_type`` existed, where the
        label was the only identity stored. The comparison is against
        the class attribute, which is untranslated source text; an
        instance's ``typelabel`` is translated and must never be used as
        a lookup key.
        """
        if not label:
            return None
        for step_class in self._steps.values():
            if step_class.TYPELABEL == label:
                return step_class
        return None

    def get_factories(
        self,
        machine_caps: frozenset["MachineCapability"] | None = None,
    ) -> list[Callable]:
        """
        Return all registered step factory methods.

        Args:
            machine_caps: Optional set of machine capabilities. When
                given, only steps whose REQUIRED_MACHINE_CAPS are a
                subset of the machine capabilities are included.
                When None, no filtering is applied.

        Returns:
            List of callable `create` class methods from registered
            step classes, excluding hidden steps.
        """
        factories: list[Callable] = []
        for cls in self._steps.values():
            if cls.HIDDEN:
                continue
            if (
                machine_caps is not None
                and not cls.REQUIRED_MACHINE_CAPS.issubset(machine_caps)
            ):
                continue
            factories.append(cls.create)
        return factories

    def all_steps(self) -> dict[str, type["Step"]]:
        """
        Return a copy of all registered steps.

        Returns:
            Dictionary mapping step names to classes.
        """
        return self._steps.copy()


step_registry = StepRegistry()

register_registry(
    RegistryEntry(
        "register_steps",
        "step_registry",
        step_registry,
        worker_ok=True,
        needs_window=False,
    )
)
