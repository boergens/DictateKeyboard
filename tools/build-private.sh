#!/usr/bin/env bash
#
# Builds the next private APK: a signed release for arm64, with the libraries for Qualcomm's Hexagon and
# with typing recorded from the start. It ends up as ../releases/keyboard-<version>-private.<number>.apk, and
# on GitHub in a draft of a release, which nobody sees who may not write to the repository: the link it prints
# at the end opens on the phone, in a browser that is signed in there.
#
# The number stands small on the key to the symbols (?123), to see on the phone which build is running.
#
# These are for one's own phone. The public ones are built by .github/workflows/fork-build.yml, without
# the Hexagon's libraries (see app/build.gradle.kts) and without the recording.
#
# Usage:  tools/build-private.sh [--no-recording] [--no-upload] [number]
#
# The number is by default one more than that of the last private APK in the releases folder, and at least
# 1000. The version code is 1000 more than it, for the public ones too, which are numbered by GitHub's runs
# from 1. Android installs no update with a lower version code than what is there, so a phone with a
# private build stays with those, and goes back to the public ones only by uninstalling the app first.
#
# If there is a mailbox for it, typing "popsicle" on the phone reports what has just happened (SituationReport.kt).
# --no-recording leaves that out as well: such a build is for somebody else, whose typing is none of our business.
#
# RELEASES  where the APKs are                      (default: releases, next to this repository)
# SIGNING   the folder with the keystore.properties (default: ~/.config/android-keyboard-signing)
# REPORTING the file that says where the mailbox is (default: ~/.config/android-keyboard-reports/report.properties)
#
set -euo pipefail

# The key every APK of the fork is signed with. Android refuses an update signed with another one.
CERT_SHA256="5bbdbd91fe30d8c8a23a36a7e28a876ac44d696ef519189cf9993ead6c7593fd"

# Where the draft is, and the tag it has.
REPOSITORY="boergens/DictateKeyboard"
DRAFT="private-hexagon-1"

# Smaller numbers are the public builds'.
FIRST=1000

die() { echo "$*" >&2; exit 1; }

cd "$(dirname "${BASH_SOURCE[0]}")/.."
releases="${RELEASES:-../releases}"
signing="${SIGNING:-$HOME/.config/android-keyboard-signing}"
reporting="${REPORTING:-$HOME/.config/android-keyboard-reports/report.properties}"

recording=true
upload=true
number=""
for arg in "$@"; do
    case "$arg" in
        --no-recording) recording=false ;;
        --no-upload) upload=false ;;
        *[!0-9]* | "") die "Usage: tools/build-private.sh [--no-recording] [--no-upload] [number]" ;;
        *) number="$arg" ;;
    esac
done

# The app names the commit it was built from, which has to be true.
[ -z "$(git status --porcelain)" ] || die "There are uncommitted changes. Commit or stash them first."

# Neither is committed, and without them the build succeeds but the app lacks what they do.
for lib in main/jniLibs/arm64-v8a/libfold_llm.so main/jniLibs/arm64-v8a/libdictate_bergamot.so \
    main/jniLibs/arm64-v8a/libsherpa-onnx-jni.so hexagon/jniLibs/arm64-v8a/libggml-hexagon.so; do
    [ -f "app/src/$lib" ] || die "app/src/$lib is missing. See tools/llm, tools/bergamot and tools/fetch-sherpa-onnx.sh."
done

if [ -z "$number" ]; then
    last=$(find "$releases" -maxdepth 1 -name 'keyboard-*.apk' |
        sed -nE 's/.*-private\.([0-9]+)(\..*)?\.apk$/\1/p' | sort -n | tail -1)
    [ -n "$last" ] || die "No earlier private APK in $releases to count on from. Give the number yourself."
    number=$((last + 1 > FIRST ? last + 1 : FIRST))
fi
[ "$number" -ge "$FIRST" ] || die "$number is a number for a public build. Private ones begin at $FIRST."
version="$(sed -n 's/^projectVersionName=//p' gradle.properties)-private.$number"
apk="$releases/keyboard-$version.apk"
[ ! -e "$apk" ] || die "$apk exists already."

# Gradle reads the key from the repository's root. It is there only while building.
if [ ! -e keystore.properties ]; then
    [ -f "$signing/keystore.properties" ] || die "No keystore.properties in $signing."
    trap 'rm -f keystore.properties' EXIT
    ln -sfn "$signing/keystore.properties" keystore.properties
fi

extra=()
if [ "$recording" = false ]; then
    :
elif [ -f "$reporting" ]; then
    extra+=("-PprojectReporting=$reporting")
else
    echo "Without reports: there is no $reporting."
fi

echo "Building $version from $(git log -1 --format='%h %s')"
./gradlew --console=plain :app:assembleRelease \
    -PprojectAbis=arm64-v8a \
    -PprojectHexagon=true \
    -PprojectRecording="$recording" \
    -PprojectModelAlone=true \
    ${extra[@]+"${extra[@]}"} \
    -PprojectVersionCode=$((1000 + number)) \
    -PprojectVersionName="$version"

built=app/build/outputs/apk/release/app-release.apk
sdk="${ANDROID_HOME:-$(sed -n 's/^sdk.dir=//p' local.properties)}"
tools="$sdk/build-tools/$(sed -nE 's/^buildTools *= *"(.*)"/\1/p' gradle/tools.versions.toml)"
"$tools/apksigner" verify --print-certs "$built" 2>/dev/null | grep "SHA-256 digest: $CERT_SHA256" >/dev/null ||
    die "$built is not signed with the fork's key."
"$tools/aapt2" dump badging "$built" | grep "versionCode='$((1000 + number))' versionName='$version'" >/dev/null ||
    die "$built is not $version."

cp "$built" "$apk"
echo
realpath "$apk"
[ "$recording" = false ] || echo "It records typing from the start: for your own phone only (--no-recording leaves that out)."
[ "$upload" = true ] || exit 0

# Published, everybody could have it, so it has to be a draft before and after.
is_draft() { [ "$(gh release view "$DRAFT" --repo "$REPOSITORY" --json isDraft --jq .isDraft)" = true ]; }
not_there="The APK is built, but not on GitHub"
is_draft || die "$not_there: $DRAFT is no draft there, or cannot be asked for."
gh release upload "$DRAFT" "$apk" --repo "$REPOSITORY" || die "$not_there."
is_draft || die "LOOK AT $DRAFT: it may be no draft any more, and then everybody can have what is in it."
echo "For the phone, signed in to GitHub:"
gh release view "$DRAFT" --repo "$REPOSITORY" --json assets --jq ".assets[] | select(.name == \"$(basename "$apk")\") | .url"
