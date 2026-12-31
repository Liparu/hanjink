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

The stored answers were made this way on 29 December 2026 with ML Kit 19.0.0 in an emulator: strokes in the order they were written, no time stamps, no preceding text, no writing area; the traditional drawings on 31 December. The answers with `-area` in their name are from 31 December 2026, with `--ez area true`, which tells ML Kit the size of the writing area too: a square with its side equal to the drawing's longer one. That day the same model gave the same answers without the area as before.

On a busy computer `adb` can lose bytes on the way back: compare `md5sum` of the file on both sides.
