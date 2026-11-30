#!/bin/bash
set -e

REQUIREMENTS_FILE="requirements.txt"

# Retry helper: attempts a command up to MAX_RETRIES times with
# exponential back-off (5s, 10s, 20s).  Returns the exit code of
# the last attempt.
MAX_RETRIES=3
retry() {
    local attempt=1
    local delay=5
    local rc
    while true; do
        rc=0
        "$@" || rc=$?
        if [ "$rc" -eq 0 ]; then
            return 0
        fi
        if [ "$attempt" -ge "$MAX_RETRIES" ]; then
            echo "❌ Command failed after $MAX_RETRIES attempts: $*"
            return "$rc"
        fi
        echo "⚠️  Attempt $attempt/$MAX_RETRIES failed (exit $rc), " \
             "retrying in ${delay}s..."
        sleep "$delay"
        attempt=$((attempt + 1))
        delay=$((delay * 2))
    done
}

# Read the version spec for a package from requirements.txt.
# Handles "pkg==ver", "pkg>=ver", "pkg~=ver", and bare "pkg".
# Usage:  pkg_ver=$(req_version raygeo)
# Output: "==0.14.0"  or  ">=3.5"  or  ""  (empty if no pin)
req_version() {
    local pkg="$1"
    local line
    line=$(grep -i "^${pkg}[>=<!~]" "$REQUIREMENTS_FILE" 2>/dev/null | head -1)
    if [ -n "$line" ]; then
        # Strip the package name and keep the version comparator
        echo "$line" | sed "s/^${pkg}//I"
    else
        # Bare entry with no version pin
        echo ""
    fi
}

# This logic handles both CI/CD environments (where MSYS2_PATH may be pre-set)
# and local development (where it needs to be auto-detected).

# Priority 1: Check if MSYS2_PATH is already set AND is a valid UCRT64 environment.
# This is the most reliable method and correctly handles properly configured CI runners.
if [ -n "$MSYS2_PATH" ] && [ -d "$MSYS2_PATH/ucrt64/bin" ]; then
    echo "--- Using pre-set and validated MSYS2 Path: $MSYS2_PATH"
else
    # Priority 2: If the variable is not set or points to an invalid location,
    # attempt auto-detection. This provides the "just works" local experience.
    if [ -n "$MSYS2_PATH" ]; then
        # This message is helpful for debugging CI issues.
        echo "--- Pre-set MSYS2_PATH '$MSYS2_PATH' is invalid. Attempting auto-detection..."
    else
        echo "--- MSYS2_PATH not set. Attempting auto-detection..."
    fi

    # Use the original auto-detection method. Redirect stderr to suppress noise.
    WIN_MSYS2_PATH=$(cd / && pwd -W 2>/dev/null)

    if [ -n "$WIN_MSYS2_PATH" ]; then
        # Convert the Windows path (e.g., C:\msys64) to a POSIX path (/c/msys64)
        DETECTED_PATH="/$(echo "$WIN_MSYS2_PATH" | sed 's/\\/\//g' | sed 's/://')"
        
        # CRITICAL: Validate the auto-detected path to ensure it's correct.
        if [ -d "$DETECTED_PATH/ucrt64/bin" ]; then
            echo "--- Auto-detected and validated MSYS2 Path: $DETECTED_PATH"
            MSYS2_PATH="$DETECTED_PATH" # Set the variable for the rest of the script
        else
            echo "FATAL: Auto-detected path '$DETECTED_PATH' is not a valid MSYS2 UCRT64 installation."
            exit 1
        fi
    else
        echo "FATAL: Could not auto-detect MSYS2 installation path."
        echo "Please run this script from within an MSYS2 UCRT64 shell."
        exit 1
    fi
fi

# --- Stage 1: Install System (Pacman) Dependencies ---
if [[ "$1" == "pacman" || -z "$1" ]]; then
    echo "--- STAGE 1: Installing System Dependencies (Pacman) ---"
    
    # --- Create Environment File (.msys2_env) ---
    echo "Writing environment variables to .msys2_env..."
    # Note: We use 'export' in the env file so it's ready to be sourced by subsequent scripts (like win_build.sh)
    echo "export MSYS2_PATH=$MSYS2_PATH" > .msys2_env
    echo "export PKG_CONFIG_PATH=$MSYS2_PATH/ucrt64/lib/pkgconfig" >> .msys2_env
    echo "export GI_TYPELIB_PATH=$MSYS2_PATH/ucrt64/lib/girepository-1.0" >> .msys2_env
    echo "export LD_LIBRARY_PATH=$MSYS2_PATH/ucrt64/lib" >> .msys2_env
    echo "export PIP_CACHE_DIR=$PWD/.cache/pip" >> .msys2_env
    echo "export CARGO_HOME=$PWD/.cache/cargo" >> .msys2_env
    
    # --- Permissions Check ---
    # We skip this check in CI because the runner user usually has sufficient privileges.
    if [[ -z "${CI}" ]]; then
        if ! touch "/var/lib/pacman/sync/permission_test" 2>/dev/null; then
            echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            echo "!!! PERMISSION ERROR: This script requires Administrator privileges."
            echo "!!! Please run setup.bat using 'Run as administrator' (if applicable)."
            echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
            exit 1
        fi
        rm -f "/var/lib/pacman/sync/permission_test"
    fi

    PACKAGES=(
      # --- Core Build Toolchain ---
      mingw-w64-ucrt-x86_64-toolchain
      mingw-w64-ucrt-x86_64-cmake
      mingw-w64-ucrt-x86_64-gdb
      mingw-w64-ucrt-x86_64-rust
      mingw-w64-ucrt-x86_64-meson
      mingw-w64-ucrt-x86_64-pkgconf
      mingw-w64-ucrt-x86_64-gettext
      mingw-w64-ucrt-x86_64-ntldd
      
      # These tools are in the base MSYS repository, not UCRT64
      autoconf
      automake
      libtool
      git

      # Installer Tools
      mingw-w64-ucrt-x86_64-nsis

      # Base Python Environment and Bindings
      mingw-w64-ucrt-x86_64-python
      mingw-w64-ucrt-x86_64-python-pip
      mingw-w64-ucrt-x86_64-python-cffi
      mingw-w64-ucrt-x86_64-python-gobject
      mingw-w64-ucrt-x86_64-python-cairo
      
      # GTK4 and related C-level dependencies
      mingw-w64-ucrt-x86_64-adwaita-icon-theme
      mingw-w64-ucrt-x86_64-gtk4
      mingw-w64-ucrt-x86_64-glib2
      mingw-w64-ucrt-x86_64-libadwaita
      mingw-w64-ucrt-x86_64-gobject-introspection
      mingw-w64-ucrt-x86_64-cairo
      mingw-w64-ucrt-x86_64-librsvg
      mingw-w64-ucrt-x86_64-poppler
      mingw-w64-ucrt-x86_64-libvips
      mingw-w64-ucrt-x86_64-openslide
      mingw-w64-ucrt-x86_64-angleproject

      # Python C-extension packages and build tools
      mingw-w64-ucrt-x86_64-cython
      mingw-w64-ucrt-x86_64-python-maturin
      mingw-w64-ucrt-x86_64-python-numpy
      mingw-w64-ucrt-x86_64-python-pillow
      mingw-w64-ucrt-x86_64-python-pymupdf
      mingw-w64-ucrt-x86_64-python-pyopengl
      mingw-w64-ucrt-x86_64-python-pyopengl-accelerate
      mingw-w64-ucrt-x86_64-pyinstaller 

      # Pure Python dependencies needed for environment
      mingw-w64-ucrt-x86_64-python-aiohttp
      mingw-w64-ucrt-x86_64-python-blinker
      mingw-w64-ucrt-x86_64-python-platformdirs
      mingw-w64-ucrt-x86_64-python-pluggy
      mingw-w64-ucrt-x86_64-python-poetry-core
      mingw-w64-ucrt-x86_64-python-pytest-asyncio
      mingw-w64-ucrt-x86_64-python-pytest-cov
      mingw-w64-ucrt-x86_64-python-pytest-mock
      mingw-w64-ucrt-x86_64-python-yaml
    )

    echo "Refreshing MSYS2 database..."
    retry pacman -Sy --noconfirm

    # The current UCRT64 db offers two providers for the fc-libs virtual, and
    # pacman's default pick (gcc-libgfortran 16.2.0-3) is currently
    # unresolvable, which makes pacman silently skip python-opencv and friends
    # under --noconfirm. Installing libgfortran up front pins the provider.
    # This workaround can be dropped once gcc-libgfortran is removed from the
    # repositories (see https://github.com/msys2/MINGW-packages/issues/31811).
    echo "Pre-installing libgfortran to pin the fc-libs provider..."
    retry pacman -S --needed --noconfirm mingw-w64-ucrt-x86_64-libgfortran

    echo "Installing required system packages..."
    retry pacman -S --needed --noconfirm "${PACKAGES[@]}"

    # cairo 1.18.6-1 aborts inside Pango's glyph rendering on Windows: its
    # DirectWrite A8 mask changes crash pango_cairo_show_layout() when
    # building the text atlas, killing the UI test suite. Hold the last
    # known-good version until the regression is fixed upstream. The pixi
    # environment pins the same 1.18.4 release.
    echo "Downgrading cairo to the last known-good 1.18.4-4..."
    retry pacman -U --noconfirm \
      "https://repo.msys2.org/mingw/ucrt64/mingw-w64-ucrt-x86_64-cairo-1.18.4-4-any.pkg.tar.zst"

    echo "✅ Pacman setup complete."
fi

# --- Stage 2: Install Python (Pip) Dependencies ---
if [[ "$1" == "pip" || -z "$1" ]]; then
    echo "--- STAGE 2: Installing Python Dependencies (Pip) ---"
    
    if [ ! -f .msys2_env ]; then
        echo "FATAL: .msys2_env not found. Please run the 'pacman' stage first."
        exit 1
    fi
    source .msys2_env

    # Add Python site-packages path, now that we know Python is installed
    PYTHON_BIN_PATH="$MSYS2_PATH/ucrt64/bin/python"
    PYTHON_VERSION=$("$PYTHON_BIN_PATH" -c "import sys; print(f'python{sys.version_info.major}.{sys.version_info.minor}')")
    echo "export PYTHONPATH=$MSYS2_PATH/ucrt64/lib/$PYTHON_VERSION/site-packages:\$PYTHONPATH" >> .msys2_env
    # pyo3 >= 0.29 links abi3 extensions directly against python3.dll via
    # raw-dylib, but MSYS2's mingw Python only provides libpython3.dll.
    # Raw-dylib off restores import-library resolution (mingw maps
    # python3 to libpython3.dll.a); the variable predates pyo3 0.29, so
    # older pyo3 builds like vtracer's are unaffected.
    echo "export PYO3_USE_RAW_DYLIB=0" >> .msys2_env
    source .msys2_env

        export CARGO_BUILD_TARGET=x86_64-pc-windows-gnu

    echo "Installing/updating pip packages..."
    retry $PYTHON_BIN_PATH -m pip install --upgrade pip --break-system-packages

    retry $PYTHON_BIN_PATH -m pip install --no-build-isolation \
        "asyncudp$(req_version asyncudp)" \
        "semver$(req_version semver)" \
        "vtracer$(req_version vtracer)" \
        "GitPython$(req_version GitPython)" \
        --break-system-packages

    retry $PYTHON_BIN_PATH -m pip install pygobject-stubs --break-system-packages
    retry $PYTHON_BIN_PATH -m pip install --no-build-isolation --no-deps \
        "pyvips$(req_version pyvips)" \
        --break-system-packages

    # MSYS2's mingw Python carries wheel tags that PyPI's win_amd64 wheels
    # do not match, so --platform overrides the tag check. pip only accepts
    # platform overrides together with --target, which therefore must point
    # at the real site-packages so cv2 stays importable.
    echo "Installing pinned OpenCV wheel for Windows..."
    retry $PYTHON_BIN_PATH -m pip install \
        --only-binary=:all: --platform win_amd64 --no-deps \
        --target="$MSYS2_PATH/ucrt64/lib/$PYTHON_VERSION/site-packages" \
        "opencv-python==4.10.0.84" \
        --break-system-packages

    # PyPI's OpenCV wheels are built for MSVC CPython: cv2.pyd links the
    # stable-ABI forwarder DLL python3.dll, which mingw Python does not
    # ship. libpython3.dll is itself a pure forwarder DLL whose exports
    # resolve into the libpython3.14.dll instance the interpreter loads,
    # so a renamed copy of it lets the wheel bind to the same runtime.
    echo "Generating python3.dll forwarder for MSVC abi3 wheels..."
    cp "$MSYS2_PATH/ucrt64/bin/libpython3.dll" \
        "$MSYS2_PATH/ucrt64/bin/python3.dll"
    $PYTHON_BIN_PATH - "$MSYS2_PATH/ucrt64/bin/python3.dll" <<'EOF'
import sys

path = sys.argv[1]
data = bytearray(open(path, "rb").read())
old = b"libpython3.dll\x00"
new = b"python3.dll\x00\x00\x00\x00"
open(path, "wb").write(bytes(data.replace(old, new)))
EOF

    # Prefer a native MSYS2 wheel when raygeo publishes one. Otherwise
    # PyPI's abi3 win_amd64 wheel is compatible, but MSYS2's mingw
    # Python carries wheel tags that do not match it, so pip needs the
    # same platform override as for OpenCV. Only compile from source as
    # a last resort; that takes several minutes.
    echo "Installing raygeo wheel..."
    if $PYTHON_BIN_PATH -m pip install --only-binary=:all: --no-deps \
        "raygeo$(req_version raygeo)" \
        --break-system-packages; then
        echo "Installed native raygeo wheel."
    elif retry $PYTHON_BIN_PATH -m pip install \
        --only-binary=:all: --platform win_amd64 --no-deps \
        --target="$MSYS2_PATH/ucrt64/lib/$PYTHON_VERSION/site-packages" \
        "raygeo$(req_version raygeo)" \
        --break-system-packages; then
        echo "Installed PyPI win_amd64 raygeo wheel."
    else
        echo "No compatible raygeo wheel; building from source."
        retry $PYTHON_BIN_PATH -m pip install \
            "raygeo$(req_version raygeo)" \
            --break-system-packages
    fi
    $PYTHON_BIN_PATH -c "import raygeo; from raygeo.geo import Matrix"

    retry $PYTHON_BIN_PATH -m pip install \
        "pyserial$(req_version pyserial)" \
        "trimesh$(req_version trimesh)" \
        "ruida-pa$(req_version ruida-pa)" \
        "pytest-xdist==3.8.0" \
        --break-system-packages

    echo "✅ Windows MSYS2 dependency setup complete."
fi
