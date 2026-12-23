#!/usr/bin/env bash
# Install the built dmg over the newest published release, the way a teacher does, and walk
# through the installed app.
#
# Usage (from the repo root, on macOS):
#   bash tools/packaging/test_macos_install.sh <new.dmg> <old.dmg> <smoke.json> [<results folder>]
#
# CAUTION: it replaces /Applications/teachers-teammate.app. Run it on a CI runner or a
# throwaway Mac, not on a machine where the app is in use.
#
# The newest release is installed first, so the replacement is what this script tests (Finder's
# "Replace" removes the old bundle and copies the new one, which is what the second step does).
# The old bundle walks its own window, with the walkthrough of its tag (read from git), so the
# new one has real data to open. This tests the dmg, not Gatekeeper: a downloaded artifact
# carries no quarantine flag, so the "cannot be verified" dialog never appears here (that stays
# on the VM list).
#
# CI runs this script (build_artifacts.yml, job install-macos).

set -euo pipefail

NEW_DMG="${1:?usage: test_macos_install.sh <new.dmg> <old.dmg> <smoke.json> [<results folder>]}"
OLD_DMG="${2:?usage: test_macos_install.sh <new.dmg> <old.dmg> <smoke.json> [<results folder>]}"
SMOKE_OUT="${3:?usage: test_macos_install.sh <new.dmg> <old.dmg> <smoke.json> [<results folder>]}"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
APP="/Applications/teachers-teammate.app"
# Where the walks write their results and their pictures; all are uploaded by CI. One file per
# journey (e2e-<journey>.json), and the old version's own walk beside them: a release from before
# the journeys still writes the one file it knows.
RESULTS="${4:-$(pwd)}"
E2E_OUT="${RESULTS}/e2e-teacher.json"
E2E_SHOTS="${RESULTS}/e2e-teacher-shots"
KEYS_OUT="${RESULTS}/e2e-keys.json"
KEYS_SHOTS="${RESULTS}/e2e-keys-shots"
E2E_OLD_OUT="${RESULTS}/e2e-old.json"
E2E_OLD_SHOTS="${RESULTS}/e2e-old-shots"
E2E_UPGRADE_OUT="${RESULTS}/e2e-upgrade.json"
E2E_UPGRADE_SHOTS="${RESULTS}/e2e-upgrade-shots"

WORK="$(mktemp -d)"
MOUNT=""
cleanup() {
    if [[ -n "${MOUNT}" && -d "${MOUNT}" ]]; then
        hdiutil detach "${MOUNT}" >/dev/null 2>&1 || true
    fi
    rm -rf "${WORK}"
}
trap cleanup EXIT

# ── M2: a teacher who already has the app drags the new one over it ──
OLD_MOUNT="${WORK}/old-dmg"
mkdir -p "${OLD_MOUNT}"
hdiutil attach "${OLD_DMG}" -nobrowse -mountpoint "${OLD_MOUNT}"
old_app="$(find "${OLD_MOUNT}" -maxdepth 1 -name "*.app" | head -n 1)"
rm -rf "${APP}"
cp -R "${old_app}" "${APP}"
hdiutil detach "${OLD_MOUNT}"

# ── The old version walks its own window and leaves its data for the upgrade walk at the end ──
OLD_DATA="${WORK}/old-data"
old_version="$(basename "${OLD_DMG}" | sed -e 's/^teachers-teammate-//' -e 's/-macos\.dmg$//')"
python3 "${ROOT}/tools/packaging/latest_release.py" walkthrough \
    --tag "v${old_version}" --dir "${WORK}/old-walk"
if ! "${APP}/Contents/MacOS/teachers-teammate" --_run_script "${WORK}/old-walk/walkthrough.py" \
    "${E2E_OLD_OUT}" --root "${OLD_DATA}" --keep --screenshots "${E2E_OLD_SHOTS}"; then
    cat "${E2E_OLD_OUT}" || true
    exit 1
fi
cat "${E2E_OLD_OUT}"
# The folder the old version installed add-on packages into: a start of the new one removes it.
OLD_ADDONS="${HOME}/Library/Application Support/teachers_teammate/packages"
mkdir -p "${OLD_ADDONS}/spacy"

# ── The new dmg: its licenses, and the app replaced in /Applications ──
MOUNT="${WORK}/dmg"
mkdir -p "${MOUNT}"
hdiutil attach "${NEW_DMG}" -nobrowse -mountpoint "${MOUNT}"
# Our own license, and the LGPL's notice and license texts, in every download.
test -s "${MOUNT}/Licenses/LICENSE.txt"
test -s "${MOUNT}/Licenses/NOTICE.txt"
test -s "${MOUNT}/Licenses/third_party_license.txt"
# Finder replaces the bundle rather than merging into it. What stands in /Applications
# afterwards must be the dmg's bundle and nothing else. The lists are of paths (symlinks
# included, not followed), so a dropped file or link shows.
rm -rf "${APP}"
cp -R "${MOUNT}/teachers-teammate.app" /Applications/
diff <(cd "${MOUNT}/teachers-teammate.app" && find . | sort) \
     <(cd "${APP}" && find . | sort)

# ── M1: the version the build was stamped with, the bundle identifier, the floor
#        (MACOS_MINIMUM, the same number the Mach-O check uses) and the icon the plist names ──
version="$(basename "${NEW_DMG}" | sed -e 's/^teachers-teammate-//' -e 's/-macos\.dmg$//')"
python3 "${ROOT}/tools/build/check_macos_bundle.py" --plist --version "${version}" "${APP}"

# ── The installed app starts ──
"${APP}/Contents/MacOS/teachers-teammate" --_smoke_test "${SMOKE_OUT}"

# ── A normal start stays up and removes the old add-on folder. A walk is a helper mode, which
#    leaves the folder alone ──
mkdir -p "${WORK}/start-data"
printf 'check_for_updates = false\n' > "${WORK}/start-data/ocr.toml"
TEACHERS_TEAMMATE_TMPDIR="${WORK}/start-data" "${APP}/Contents/MacOS/teachers-teammate" &
start_pid=$!
for _ in $(seq 1 60); do
    [ -e "${OLD_ADDONS}" ] || break
    sleep 1
done
kill -0 "${start_pid}"
kill "${start_pid}"
wait "${start_pid}" || true
test ! -e "${OLD_ADDONS}"

# ── The installed app does what a teacher does, in the real window and with the bundle's own
#    models. The script sits outside the .app, so this cannot change anything in the bundle;
#    the build job verifies the signature of the one the dmg carries. ──
if ! "${APP}/Contents/MacOS/teachers-teammate" --_run_script "${ROOT}/tests/e2e/walkthrough.py" \
    "${E2E_OUT}" --journey teacher --screenshots "${E2E_SHOTS}"; then
    cat "${E2E_OUT}" || true
    exit 1
fi
cat "${E2E_OUT}"

# ── The key of an online service: saved, found after a start, and removed. The login keychain
#    is what the app keeps it in on a Mac, and the walk asks the machine's own store which it was. ──
if ! "${APP}/Contents/MacOS/teachers-teammate" --_run_script "${ROOT}/tests/e2e/walkthrough.py" \
    "${KEYS_OUT}" --journey keys --screenshots "${KEYS_SHOTS}"; then
    cat "${KEYS_OUT}" || true
    exit 1
fi
cat "${KEYS_OUT}"

# ── The new app opens what the old version left: its settings and its documents ──
if ! "${APP}/Contents/MacOS/teachers-teammate" --_run_script "${ROOT}/tests/e2e/walkthrough.py" \
    "${E2E_UPGRADE_OUT}" --after-upgrade "${OLD_DATA}" --screenshots "${E2E_UPGRADE_SHOTS}"; then
    cat "${E2E_UPGRADE_OUT}" || true
    exit 1
fi
cat "${E2E_UPGRADE_OUT}"
