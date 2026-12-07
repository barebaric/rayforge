import logging
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from .ai_service import AIService

logger = logging.getLogger(__name__)


class AIConfigManager:
    """Manages AI configuration persistence."""

    def __init__(self, filepath: Path, ai_service: "AIService"):
        self.filepath = filepath
        self.ai_service = ai_service
        self._saving = False
        self.ai_service.changed.connect(self._on_service_changed)

    def _on_service_changed(self, sender):
        self.save()

    def save(self):
        """Save AI configuration to file.

        The file holds API keys in plaintext, so it is written
        owner-only. Anything that can read it can spend the user's
        credit with the provider.
        """
        if self._saving:
            return

        self._saving = True
        try:
            self.filepath.parent.mkdir(parents=True, exist_ok=True)
            data = self.ai_service.to_dict()
            with open(self.filepath, "w") as f:
                yaml.safe_dump(data, f, default_flow_style=False)
            self._restrict_permissions()
            logger.debug(f"Saved AI config to {self.filepath}")
        except OSError as e:
            logger.error(f"Failed to save AI config: {e}")
        finally:
            self._saving = False

    def _restrict_permissions(self) -> None:
        """Making the file owner-only is best-effort.

        A filesystem without POSIX permissions (or a config dir shared
        on purpose) must not stop the save from succeeding.
        """
        try:
            self.filepath.chmod(0o600)
        except OSError:
            logger.debug(
                "Could not restrict permissions on %s",
                self.filepath,
                exc_info=True,
            )

    def load(self):
        """Load AI configuration from file."""
        if not self.filepath.exists():
            logger.debug("AI config file not found, using defaults")
            return

        try:
            with open(self.filepath, "r") as f:
                data = yaml.safe_load(f)
            if data:
                self.ai_service.load_from_config(data)
                logger.info(f"Loaded AI config from {self.filepath}")
        except (OSError, yaml.YAMLError) as e:
            logger.error(f"Failed to load AI config: {e}")
