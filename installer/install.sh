#!/usr/bin/env bash
# install.sh: installs Immersa on macOS (Apple Silicon) or Linux for the user running it, or updates it to the latest
# release. Paste into Terminal:
#   curl -fsSL https://raw.githubusercontent.com/aldob/immersa/main/installer/install.sh | bash
# It needs internet, but no administrator rights (no sudo). To remove Immersa again:
#   curl -fsSL https://raw.githubusercontent.com/aldob/immersa/main/installer/install.sh | bash -s uninstall
# (or: bash ~/.immersa/install.sh uninstall). The Windows installer is Install Immersa.bat, which does the same.
#
#   install / update (no argument): installs uv (Astral's Python installer, if missing), finds Immersa's latest release
#     on GitHub, and installs it with uv in an environment of its own, with its own Python and the dependency versions
#     pinned for that release (installer/requirements-macos.txt or requirements-linux.txt at the release's tag), on a
#     computer they are made for: a Mac with Apple Silicon and macOS 14 or newer, or 64-bit Intel / AMD Linux with
#     glibc 2.34 or newer. Other Macs and Linux get the newest versions with ready-made builds for them, unpinned (not
#     tested). Then makes the launcher: Immersa.app in ~/Applications (macOS), or Immersa in the applications menu and
#     on the desktop (Linux). Running it again updates Immersa to the latest release (and its pinned dependencies).
#   uninstall: removes Immersa, its launchers and its folder (~/.immersa); uv itself is left installed.
# Intel Macs are refused: numba, which the analysis is compiled with, has no builds for them in the pinned version.
# Everything runs in main(), called on the last line, so a download cut short runs nothing. Questions read the
# keyboard (/dev/tty): run as curl ... | bash, the script itself is standard input. Written for bash 3.2 (macOS's own).
# For testing a release before it is published: IMMERSA_TAG (the release tag), IMMERSA_SOURCE (what uv installs, e.g.
# a local folder) and IMMERSA_PINS (a local pins file) replace what would be fetched from GitHub.

set -euo pipefail

REPO="aldob/immersa"
PYTHON="3.12"  # the Python version the pinned requirements were made for
APP_FOLDER="$HOME/.immersa"  # the app's log (__main__.py's log_path), a copy of this installer, the Linux icon
MAC_APP="$HOME/Applications/Immersa.app"
LINUX_ENTRY="$HOME/.local/share/applications/immersa.desktop"
# no source builds of these: with the pins they all have builds, and unpinned uv then picks versions that do
NO_BUILD="numpy scipy numba llvmlite pyqt6 pyqt6-qt6 imagecodecs"
export UV_PYTHON_PREFERENCE="only-managed"  # uv's own Python, never one already on the computer

if [ -t 1 ]; then BLUE=$'\033[36m'; GREEN=$'\033[32m'; YELLOW=$'\033[33m'; RED=$'\033[31m'; PLAIN=$'\033[0m'
else BLUE=""; GREEN=""; YELLOW=""; RED=""; PLAIN=""; fi

say() { printf '%s\n' "$*"; }  # a line of output
step() { printf '\n%s%s%s\n' "$BLUE" "$*" "$PLAIN"; }  # a step's heading
warn() { printf '%s%s%s\n' "$YELLOW" "$*" "$PLAIN"; }  # a warning: the install goes on
fail() {  # the install stops, with the reason, and what to try
    printf '\n%sImmersa wasn'"'"'t installed: %s%s\n' "$RED" "$*" "$PLAIN"
    say "Check the internet connection and try again. If it keeps failing, send a copy of this Terminal's text to"
    say "whoever gave you Immersa."
    exit 1
}

refuse() {  # the install stops: Immersa can't be installed on this computer (or not like this), with the reason
    printf '\n%sImmersa wasn'"'"'t installed: %s%s\n' "$RED" "$*" "$PLAIN"
    exit 1
}

find_uv() {  # uv's path (empty if it isn't installed)
    if command -v uv >/dev/null 2>&1; then command -v uv; return; fi
    # uv's installer puts it in one of these, and adds it to the PATH of new terminals only
    for folder in "${UV_INSTALL_DIR:-}" "${XDG_BIN_HOME:-}" "$HOME/.local/bin" "$HOME/.cargo/bin"; do
        if [ -n "$folder" ] && [ -x "$folder/uv" ]; then printf '%s\n' "$folder/uv"; return; fi
    done
}

stop_if_running() {  # Immersa can't be replaced while it runs: asks for it to be closed first
    while pgrep -f "bin/immersa" >/dev/null 2>&1; do
        warn "Immersa is open. Close it, then press Enter to carry on."
        if ! read -r _ </dev/tty; then refuse "Immersa is open: close it and run the installer again."; fi
    done
}

check_computer() {  # sets PINS ('macos', 'linux', or '' for unpinned); refuses an Intel Mac; warns of missing libraries
    PINS=""
    case "$(uname -s)" in
    Darwin)
        if [ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" != "1" ]; then
            refuse "this is an Intel Mac. Immersa needs a Mac with Apple Silicon (M1 or newer): numba, which its
analysis is compiled with, has no builds for Intel Macs in the version Immersa uses."
        fi
        if [ "$(uname -m)" != "arm64" ]; then  # an Apple Silicon Mac, but this Terminal runs under Rosetta
            refuse "Terminal is running under Rosetta (as an Intel program). Quit it, untick 'Open using Rosetta' in
Terminal's Get Info window, and run the installer again."
        fi
        local version major
        version="$(sw_vers -productVersion)"
        major="${version%%.*}"
        if [ "$major" -ge 14 ]; then
            PINS="macos"
        else
            warn "macOS $version: Immersa's tested versions need macOS 14 or newer, so the newest versions with builds"
            warn "for macOS $version are installed instead. This combination isn't tested."
        fi
        ;;
    Linux)
        local glibc
        glibc="$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')" || glibc=""
        if [ "$(uname -m)" = "x86_64" ] && [ -n "$glibc" ] &&
           [ "$(printf '%s\n2.34\n' "$glibc" | sort -t. -k1,1n -k2,2n | head -n1)" = "2.34" ]; then
            PINS="linux"
        else
            warn "This Linux ($(uname -m), glibc ${glibc:-unknown}) isn't one Immersa's tested versions are made for (64-bit"
            warn "Intel / AMD with glibc 2.34 or newer), so the newest versions with builds for it are installed instead."
            warn "This combination isn't tested."
        fi
        # Qt opens windows on X11 with libxcb-cursor, which some Linux leaves out: without it Immersa can't start.
        # The library list is read whole first: grep -q stopping early would break ldconfig's pipe (a false 'missing')
        local libraries
        libraries="$(ldconfig -p 2>/dev/null || /sbin/ldconfig -p 2>/dev/null || true)"
        if [ -n "$libraries" ]; then
            case "$libraries" in
            *libxcb-cursor.so.0*) ;;
            *)
                warn "The library libxcb-cursor isn't installed, and Immersa's windows need it. Install it with your"
                warn "system's package manager (it needs an administrator), e.g.:"
                warn "  Ubuntu / Debian:  sudo apt install libxcb-cursor0"
                warn "  Fedora / RHEL:    sudo dnf install xcb-util-cursor"
                warn "  Arch:             sudo pacman -S xcb-util-cursor"
                ;;
            esac
        fi
        ;;
    *)
        refuse "this installer is for macOS and Linux (on Windows, use Install Immersa.bat)."
        ;;
    esac
}

package_file() {  # the path of a file in the installed immersa package (empty if missing); $1: uv, $2: file name
    local path
    for path in "$("$1" tool dir)"/immersa/lib/python3*/site-packages/immersa/"$2"; do
        if [ -f "$path" ]; then printf '%s\n' "$path"; return; fi
    done
}

make_mac_app() {  # ~/Applications/Immersa.app: starts immersa-app; $1: immersa-app's path, $2: the icon (or empty)
    rm -rf "$MAC_APP"
    mkdir -p "$MAC_APP/Contents/MacOS" "$MAC_APP/Contents/Resources"
    cat >"$MAC_APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key><string>Immersa</string>
    <key>CFBundleDisplayName</key><string>Immersa</string>
    <key>CFBundleIdentifier</key><string>io.github.aldob.immersa</string>
    <key>CFBundleVersion</key><string>${TAG#v}</string>
    <key>CFBundleShortVersionString</key><string>${TAG#v}</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleExecutable</key><string>Immersa</string>
    <key>CFBundleIconFile</key><string>immersa</string>
    <key>NSHighResolutionCapable</key><true/>
</dict>
</plist>
EOF
    # the app's program: a script, so the app needs no signing (made on this Mac, it isn't quarantined either)
    cat >"$MAC_APP/Contents/MacOS/Immersa" <<EOF
#!/bin/bash
# Immersa.app's program, made by Immersa's install.sh (and remade by each update): starts Immersa in the home folder
cd "\$HOME" && exec "$1" "\$@"
EOF
    chmod +x "$MAC_APP/Contents/MacOS/Immersa"
    if [ -n "$2" ]; then cp "$2" "$MAC_APP/Contents/Resources/immersa.icns"; fi
    touch "$MAC_APP"  # Finder shows the new icon
    local lsregister="/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"
    if [ -x "$lsregister" ]; then "$lsregister" -f "$MAC_APP" >/dev/null 2>&1 || true; fi  # Spotlight and Launchpad
}

make_linux_entry() {  # Immersa in the applications menu, and on the desktop; $1: immersa-app's path, $2: icon (or empty)
    mkdir -p "$(dirname "$LINUX_ENTRY")"
    local icon="$APP_FOLDER/immersa.png"
    if [ -n "$2" ]; then cp "$2" "$icon"; fi
    cat >"$LINUX_ENTRY" <<EOF
[Desktop Entry]
Type=Application
Name=Immersa
Comment=Nuclei and DNA damage foci in 3D confocal images, in napari
Exec="$1" %F
Path=$HOME
Icon=$icon
Terminal=false
Categories=Science;Biology;Graphics;
MimeType=image/tiff;
EOF
    chmod +x "$LINUX_ENTRY"
    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database "$(dirname "$LINUX_ENTRY")" >/dev/null 2>&1 || true
    fi
    local desktop
    desktop="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
    if [ -n "$desktop" ] && [ "$desktop" != "$HOME" ] && [ -d "$desktop" ]; then
        cp "$LINUX_ENTRY" "$desktop/immersa.desktop"
        chmod +x "$desktop/immersa.desktop"
        # GNOME runs a desktop file only once it is marked trusted (else it asks to 'Allow Launching')
        if command -v gio >/dev/null 2>&1; then gio set "$desktop/immersa.desktop" metadata::trusted true 2>/dev/null || true; fi
    fi
}

uninstall() {  # removes Immersa, its launchers and ~/.immersa; uv stays
    say "${GREEN}Uninstalling Immersa${PLAIN}"
    stop_if_running
    local uv desktop
    uv="$(find_uv)"
    if [ -n "$uv" ]; then "$uv" tool uninstall immersa || true; fi  # (an error here just means it wasn't installed)
    rm -rf "$MAC_APP"
    rm -f "$LINUX_ENTRY"
    desktop="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
    if [ -n "$desktop" ]; then rm -f "$desktop/immersa.desktop"; fi
    rm -rf "$APP_FOLDER"  # (this may hold the script running now: bash already has it open, so it carries on)
    say ""
    say "${GREEN}Immersa is uninstalled.${PLAIN} (uv, the tool that installed it, is still installed: it is small and harmless,"
    say "and other programs may use it.)"
}

main() {  # install or update (no argument), or uninstall
    if [ "${1:-}" = "uninstall" ]; then uninstall; return; fi

    say "${GREEN}Installing Immersa (or updating it to the latest release). This needs internet; the first time it downloads"
    say "about 1 GB and takes a few minutes.${PLAIN}"
    check_computer
    stop_if_running

    step "1/4  uv, the tool that installs Python and Immersa"
    local uv
    uv="$(find_uv)"
    if [ -z "$uv" ]; then
        command -v curl >/dev/null 2>&1 || fail "curl is needed to download uv: install curl and try again."
        curl -LsSf https://astral.sh/uv/install.sh | sh  # Astral's official installer
        uv="$(find_uv)"
        [ -n "$uv" ] || fail "uv could not be installed (see the messages above)."
    fi
    say "uv: $uv"

    step "2/4  The latest release of Immersa"
    TAG="${IMMERSA_TAG:-}"
    if [ -z "$TAG" ]; then
        TAG="$(curl -fsSL -H "User-Agent: Immersa-installer" "https://api.github.com/repos/$REPO/releases/latest" |
               sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p' | head -n1)" || TAG=""
        [ -n "$TAG" ] || fail "the latest release couldn't be found on GitHub."
    fi
    say "Latest release: $TAG"
    local pins="" constraints=""
    if [ -n "$PINS" ]; then  # the dependency versions pinned for that release, if it has them
        if [ -n "${IMMERSA_PINS:-}" ]; then
            pins="$IMMERSA_PINS"
        else
            pins="${TMPDIR:-/tmp}/immersa-requirements-$TAG-$PINS.txt"
            curl -fsSL -o "$pins" "https://raw.githubusercontent.com/$REPO/$TAG/installer/requirements-$PINS.txt" ||
                pins=""
        fi
        if [ -n "$pins" ]; then
            constraints="--constraints"
            say "Dependency versions: as pinned for this release"
        else
            warn "This release has no pinned dependency versions for this computer: the newest ones with builds are used."
        fi
    fi

    step "3/4  Installing Immersa $TAG, with Python $PYTHON and its dependencies"
    local source="${IMMERSA_SOURCE:-immersa[pyqt6] @ https://github.com/$REPO/archive/refs/tags/$TAG.zip}"
    local package no_build=""
    for package in $NO_BUILD; do no_build="$no_build --no-build-package $package"; done
    # (constraints and no_build are split into words on purpose: bash 3.2 has no safe empty arrays under set -u)
    # shellcheck disable=SC2086
    "$uv" tool install --force --reinstall-package immersa --python "$PYTHON" $no_build \
        ${constraints:+$constraints "$pins"} "$source" ||
        fail "uv could not install Immersa (see the messages above)."

    step "4/4  Launcher"
    local bin app
    bin="$("$uv" tool dir --bin)"
    app="$bin/immersa-app"
    [ -x "$app" ] || fail "Immersa was installed, but $app is missing."
    mkdir -p "$APP_FOLDER"
    # a copy of this installer, for 'bash ~/.immersa/install.sh uninstall' (the release's own: this one may be stdin)
    curl -fsSL -o "$APP_FOLDER/install.sh" "https://raw.githubusercontent.com/$REPO/$TAG/installer/install.sh" \
        2>/dev/null || rm -f "$APP_FOLDER/install.sh"
    if [ "$(uname -s)" = "Darwin" ]; then
        make_mac_app "$app" "$(package_file "$uv" immersa.icns)"
        say "Made $MAC_APP"
    else
        make_linux_entry "$app" "$(package_file "$uv" splash.png)"
        say "Made $LINUX_ENTRY"
    fi

    say ""
    say "${GREEN}Immersa $TAG is installed.${PLAIN}"
    if [ "$(uname -s)" = "Darwin" ]; then
        say "Start it from Immersa in your Applications folder (in Finder: Go > Home > Applications), Launchpad or"
        say "Spotlight. Its first start takes a minute or two (it prepares its analysis code); later starts are quicker."
    else
        say "Start it from Immersa in the applications menu or on the desktop. Its first start takes a minute or two (it"
        say "prepares its analysis code); later starts are quicker."
    fi
    say "To update later, run the same Terminal line again."
}

main "$@"; exit $?
