#!/usr/bin/env bash
# Build a private Mesa OSMesa runtime. The prefix is never added globally.
set -euo pipefail

MESA_VERSION="${MESA_VERSION:-24.3.4}"
MESA_SHA256="${MESA_SHA256:-e641ae27191d387599219694560d221b7feaa91c900bcec46bf444218ed66025}"
PREFIX="${1:-${PARC_OSMESA_PREFIX:-/opt/parc-osmesa}}"
WORK_ROOT="${PARC_MESA_BUILD_ROOT:-/tmp/parc-mesa-build}"
ARCHIVE="$WORK_ROOT/mesa-$MESA_VERSION.tar.xz"
SOURCE="$WORK_ROOT/mesa-$MESA_VERSION"
BUILD="$WORK_ROOT/build"

if [ "$(uname -s)" != "Linux" ]; then
    echo "Modern OSMesa is built inside the Linux evaluation container." >&2
    exit 2
fi

if [ -f "$PREFIX/lib/libOSMesa.so" ]; then
    echo "OSMesa already installed: $PREFIX/lib/libOSMesa.so"
    exit 0
fi

mkdir -p "$WORK_ROOT" "$PREFIX"
curl -fsSL "https://archive.mesa3d.org/mesa-$MESA_VERSION.tar.xz" -o "$ARCHIVE"
echo "$MESA_SHA256  $ARCHIVE" | sha256sum --check --status

tar -xf "$ARCHIVE" -C "$WORK_ROOT"
meson setup "$BUILD" "$SOURCE" \
    --prefix="$PREFIX" \
    --libdir=lib \
    --buildtype=release \
    -Dosmesa=true \
    -Dgallium-drivers=swrast \
    -Dvulkan-drivers=[] \
    -Dplatforms=[] \
    -Dglx=disabled \
    -Degl=disabled \
    -Dgbm=disabled \
    -Dllvm=enabled \
    -Dshared-glapi=enabled \
    -Dvideo-codecs=[] \
    -Dvalgrind=disabled \
    -Dbuild-tests=false
ninja -C "$BUILD"
ninja -C "$BUILD" install

test -f "$PREFIX/lib/libOSMesa.so"
echo "Installed Mesa $MESA_VERSION OSMesa in $PREFIX"
