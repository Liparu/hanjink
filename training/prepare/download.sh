#!/bin/bash
# Downloads all sources into one folder (about 2.5 GB): bash prepare/download.sh raw
set -e
mkdir -p "$1/fonts"; cd "$1"
get() { [ -s "$2" ] || { curl -fL --retry 8 -C - -o "$2.part" "$1" && mv "$2.part" "$2"; }; }
C=https://nlpr.ia.ac.cn/databases/Download/Online/CharData
for v in 1.0 1.1 1.2; do get $C/Pot${v}Train.zip Pot${v}Train.zip; get $C/Pot${v}Test.zip Pot${v}Test.zip; done
for f in character document; do get http://www.iapr-tc11.org/dataset/OR3C_DAS2010/v1.1/OR3C/online/$f.rar $f.rar; done
for i in $(seq -w 1 12); do get https://raw.githubusercontent.com/chenkenanalytic/handwritting_data_all/master/all_data.zip.0$i all_data.zip.0$i; done
get https://github.com/KanjiVG/kanjivg/releases/download/r20260714/kanjivg-20260714.xml.gz kanjivg.xml.gz
get https://raw.githubusercontent.com/skishore/makemeahanzi/master/graphics.txt graphics.txt
get https://github.com/brendenlake/omniglot/raw/master/python/strokes_background.zip strokes_background.zip
get https://codeload.github.com/tegaki/tegaki/zip/refs/heads/master tegaki-master.zip
F=https://raw.githubusercontent.com/google/fonts/main/ofl
for f in darumadropone/DarumadropOne hachimarupop/HachiMaruPop kiwimaru/KiwiMaru kleeone/KleeOne newtegomin/NewTegomin slacksideone/SlacksideOne \
         yomogi/Yomogi yujiboku/YujiBoku yujimai/YujiMai yujisyuku/YujiSyuku yuseimagic/YuseiMagic zenkurenaido/ZenKurenaido; do
  get $F/$f-Regular.ttf fonts/$(basename $f)-Regular.ttf
done
