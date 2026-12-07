#!/usr/bin/env bash
set -euo pipefail

SDK=/usr/lib/android-sdk
ANDROID_JAR="$SDK/platforms/android-23/android.jar"
DX="$SDK/build-tools/debian/dx"
ZIPALIGN="$SDK/build-tools/debian/zipalign"

rm -rf build && mkdir -p build/obj build/apk

echo "[1/5] Packaging resources with aapt..."
aapt package -f -m -J build/obj -M AndroidManifest.xml -I "$ANDROID_JAR" -F build/unaligned.apk

echo "[2/5] Compiling Java sources..."
javac --release 8 -cp "$ANDROID_JAR" -d build/obj \
  src/com/nisac/txbeacon/BeaconService.java \
  src/com/nisac/txbeacon/MainActivity.java

echo "[3/5] Converting classes to DEX..."
"$DX" --dex --output=build/classes.dex build/obj

echo "[4/5] Adding classes.dex, aligning & signing APK..."
(cd build && aapt add unaligned.apk classes.dex >/dev/null)
"$ZIPALIGN" -f 4 build/unaligned.apk build/nisac-tx-beacon.apk

if [ ! -f debug.keystore ]; then
  keytool -genkeypair -v -keystore debug.keystore -storepass android -alias androiddebugkey \
    -keypass android -keyalg RSA -keysize 2048 -validity 10000 \
    -dname "CN=WiSAC,O=WiSAC,C=EG" >/dev/null 2>&1
fi
apksigner sign --ks debug.keystore --ks-pass pass:android --key-pass pass:android build/nisac-tx-beacon.apk

echo "[5/5] Installing on connected Android device via adb..."
adb install -r build/nisac-tx-beacon.apk
echo "DONE: build/nisac-tx-beacon.apk installed!"
