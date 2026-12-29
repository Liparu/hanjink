# Google ML Kit Digital Ink

It runs only on a phone or in the emulator, so a small app reads the same drawings there. ML Kit downloads its model from Google by itself; the drawings stay on the device.

```sh
./gradlew assembleDebug                                   # needs the Android SDK
adb install app/build/outputs/apk/debug/app-debug.apk
python convert.py out samples ink.jsonl
adb push ink.jsonl /data/local/tmp/ && adb shell run-as org.inkbench mkdir -p files && adb shell run-as org.inkbench cp /data/local/tmp/ink.jsonl files/
adb shell am start -n org.inkbench/inkbench.Main --es lang zh-Hani-CN     # ja for Japanese
adb logcat -s inkbench                                    # until DONE
adb shell run-as org.inkbench cat files/answers.jsonl > answers.jsonl
python convert.py in samples mlkit answers.jsonl
```
