import os
import sys
from pathlib import Path

# GTK test defaults. These must be set before GTK is imported so every
# platform runs with the same headless-safe, deterministic configuration:
# no accessibility bus, no desktop portal dialogs, and the cairo
# renderer. Windows additionally needs the simple input-method module,
# matching rayforge/app.py.
os.environ.setdefault("GTK_A11Y", "none")
os.environ.setdefault("GTK_USE_PORTAL", "0")
os.environ.setdefault("GSK_RENDERER", "cairo")
if sys.platform == "win32":
    os.environ.setdefault("GTK_IM_MODULE", "simple")

_root_dir = Path(__file__).parent
_builtin_addons = _root_dir / "rayforge" / "builtin_addons"
_private_addons = _root_dir / "rayforge" / "private_addons"

for _addon_dir in [_builtin_addons, _private_addons]:
    if not _addon_dir.exists():
        continue
    for _addon_path in _addon_dir.iterdir():
        if _addon_path.is_dir():
            _resolved = _addon_path.resolve()
            if str(_resolved) not in sys.path:
                sys.path.insert(0, str(_resolved))
