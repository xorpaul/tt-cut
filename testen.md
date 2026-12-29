# Testen: Spielstand, Ball und Erkennung messen

Wie geprüft wird, ob eine Änderung an `points.py`, `ball.py` oder den Modellen (`points.model.json`, `ball.model.json`, `detector.*.json`) wirklich besser ist, und wie ein neu korrigiertes Spiel ausgewertet wird. Ohne Namen und Spieldaten: Die konkreten Spiele, bekannten Stellen, Skripte und Ergebnisse liegen auf dem Entwicklungsrechner in `~/incoming/tt-cut-tests/` (dort zuerst `README.md` lesen).

## Grundregeln

1. **Nur auf Spielen messen, die das Modell nicht kennt.** Für jedes Spiel wird ein eigenes Modell aus allen anderen gelernt (ein Spiel weglassen, nicht einen Satz: Spieler, Trikots und Kamera sind innerhalb eines Spiels gleich). Das Modell im Repo kennt die meisten Spiele und sieht dort zu gut aus.
2. **Vorher und nachher mit denselben Skripten und denselben Spielen.** Als „vorher“ dient ein Modell, das genauso gelernt wurde, nur ohne die neuen Spiele. Sonst misst man auch Änderungen am Lernen mit.
3. **Nur eine Sache ändern.** Punktemodell, Detektor und Ballmodell getrennt vergleichen; ein anderer Detektor verschiebt Anfang und Ende der Ballwechsel und damit auch die Gewinner.
4. **Ein neues Modell nur übernehmen, wenn es am Ende klar besser ist**, also bei Satzergebnissen und Gewinnern, nicht nur bei einer Teilgröße. Zwei oder drei Sätze Unterschied von 30 sind Zufall. Bei gepaarten Treffern (gleiche Ballwechsel, zwei Modelle) hilft ein Vorzeichentest: wie viele wurden richtig, wie viele falsch?
5. **Stille Fehler zählen am meisten.** Eine falsche Punktzahl mit Hinweis ist halb so schlimm wie eine ohne.
6. **Die Wahrheit ist auch nur korrigiert.** Vor dem Schluss „das Programm irrt“ die Stelle ansehen: In korrigierten Listen fehlen echte Ballwechsel, und Gewinner sind vertauscht.

## Was gemessen wird

| Größe | Bedeutung |
|---|---|
| Sätze richtig | Zahl der Punkte je Satz stimmt; die wichtigste Zahl |
| still falsch | Zahl der Punkte falsch, ohne einen Hinweis zu diesem Satz |
| Gewinner | Ballwechsel, nach der Zeit zugeordnet, mit dem richtigen Gewinner; Nenner immer alle bekannten, auch die nicht gefundenen |
| Aufschlag | Seite des Aufschlags aus den Posen gegen die Seite nach den Regeln |
| Log-Loss | wie gut die Sicherheit stimmt, nicht nur das Vorzeichen; Raten ist 0,693 |
| Start-AUC | trennt das Startmodell den Beginn eines Ballwechsels von anderen Bildern? |
| verpasst, Fehlalarm, mehrere in einem Block | Erkennung gegen die korrigierten Ballwechsel, Überlappung von mehr als 1 s |

Jedes Spiel läuft in vier Fassungen: Ballwechsel **korrigiert** oder **automatisch**, jeweils **blind** (ohne Satzergebnis) und **mit Spielbericht** (Satzergebnisse und erster Aufschläger).

- „Korrigiert, blind“ prüft die Rechnung und das Aufschlagmodell.
- „Automatisch, blind“ prüft die ganze Kette, dort zeigen sich Unterschiede am ehesten.
- „Mit Spielbericht“ richtet sich nach dem Ergebnis und ist fast immer richtig, taugt also kaum zum Vergleichen.

## Die Wahrheit aus einem korrigierten Spiel

Aus den Dateien neben dem Video, das Video selbst wird nicht gebraucht:

- `<video>.ttcut.review.json`: Ballwechsel und Netzangaben (drittes Feld `true`), wie von Hand korrigiert.
- `<video>.ttcut.winners.json`: `winners` von Hand gesetzt; `scores` eingetippte Stände; `seen` Stände, die der Benutzer beim Durchschauen gesehen und stehen gelassen hat. Stände gelten für den Spieler, der in diesem Satz **vorne** beginnt, zuerst.
- `<video>.ttcut.poses.json`, `.csv`, `.looks.json`, `.ball.json`: Posen, Regel je Keyframe, Trikots, Aufsprünge. Damit läuft alles ohne Video. `ttcut.probe_video` und `ttcut.keyframe_times` durch Länge und Zeiten aus der CSV ersetzen.

Daraus:

- **Aufschläger** folgt aus den Regeln und dem Spielverlauf mit allen Korrekturen (`points.guess(..., **points.by_hand(videos))`), im Entscheidungssatz nach 5 Punkten vertauscht.
- **Gewinner** gilt nur als bekannt, wenn er von Hand gesetzt ist oder vor einem Stand aus `seen` liegt. Der Rest ist die stehen gelassene Schätzung des Programms und als Wahrheit wertlos.
- Achtung: Von Hand gesetzt wird vor allem dort, wo das Programm falsch lag. Auf den bekannten Gewinnern eines nur teilweise geprüften Spiels sieht es deshalb schlechter aus, als es ist. Nur Vorher und Nachher vergleichen, nicht die Quote selbst.
- **Netzangaben** sind kein Punkt, gelten beim Lernen aber als Ballwechsel.

## Ein neues Spiel auswerten

1. ZIP in einen neuen, leeren Ordner entpacken; `~/incoming` nicht verändern. Bei einem abgebrochenen Upload fehlt das Inhaltsverzeichnis (`unzip -t` meldet das), einzelne Dateien am Anfang lassen sich trotzdem lesen.
2. Spielstand mit allen Korrekturen ausrechnen und den Benutzer fragen, ob er stimmt. Erst dann ist er die Wahrheit, vorher vergleicht man das Programm mit sich selbst. Bis dahin das Spiel aus den Summen herauslassen.
3. Dieselbe Rechnung nur mit den korrigierten Ballwechseln und ganz automatisch. Unterschiede zeigen, welche Stufe irrt.
4. Punkte ohne Ballwechsel („Hier fehlt …“) neben die Fehlalarme des Detektors legen: Liegt einer genau in derselben Lücke, nicht nur in der Nähe, und passt die Aufschlagseite, ist es meist ein echter Ballwechsel, der in der Korrektur fehlt. Im Video nachsehen (Bilderbogen mit 2 Bildern/s).
5. `<ausgabe>.debug.log` und `.debug.jsonl` lesen, falls dabei. Das Ereignis `guess` enthält den ganzen geschätzten Verlauf, `ball` die Zahl der verfolgten Blöcke. Aus dem Protokoll lässt sich auch nachrechnen, was das eingebrannte Scoreboard an jeder Stelle zeigt.
6. Prüfen, ob der Ball fertig verfolgt wurde: `ball.missing()` leer, kein `"left": true` in der `.ball.json`. Bricht der Benutzer in „Schnitt prüfen…“ ab, bleiben die übrigen Gewinner aus den Posen geschätzt und sind kaum besser als geraten.
7. Spiel in die Testdaten aufnehmen, Vergleich mit und ohne dieses Spiel lernen, Ergebnis mit Datum festhalten, auch wenn nichts übernommen wird.

## Modelle neu lernen und vergleichen

1. Je Spiel ein Modell ohne dieses Spiel lernen, einmal mit und einmal ohne die neuen Spiele. Im Punktemodell braucht der Teil `piece` innen noch einmal dasselbe Weglassen: Was er zu sehen bekommt, muss von einem Detektor und Startmodell stammen, das das Spiel nicht kennt.
2. Teilgrößen ansehen (Aufschlag, Log-Loss, Start-AUC, Keyframes).
3. Ganze Kette in allen vier Fassungen laufen lassen, einmal mit den jeweils eigenen Detektoren und einmal mit denselben für alle.
4. Beim Ball lassen sich ohne Video nur die Gewichte für den Gewinner neu lernen (`winner`), aus den Aufsprüngen in `.ball.json`. Woran ein Ball zu erkennen ist (`mean`, `std`, `ball`), braucht die Videos.
5. Erst wenn die Kette besser ist: Modell aus allen Spielen lernen, ins Repo legen, Zahlen im README und im CHANGELOG anpassen.

## Änderungen am Code

- Vor der Änderung den alten Stand sichern (`git archive HEAD | tar -x -C ORDNER`) und dieselben Tests gegen beide laufen lassen.
- Nach Änderungen an `plans_from_guess`, `split_sets` oder der Satzeinteilung prüfen: Jeder gezählte Ballwechsel, der im Schnitt ist, liegt in einem Clip seines Satzes, kein Clip fehlt oder ist doppelt. Wichtig sind Spiele, bei denen Pausen und Seitenwechsel verschieden einteilen, vor allem mit **gleicher Zahl** von Sätzen.
- Anzeigetafel (`board.py`): nicht nur mit genau markierten Ziffern prüfen, sondern auch mit einem Rahmen um die ganze Tafel, so wie Benutzer sie markieren. Dazu Gegenproben ohne lesbare Tafel, die verworfen werden müssen. Eine Lesung, die „irgendwie geht“, ist gefährlicher als keine. Immer alle Bauarten aus `KINDS` prüfen, mit und **ohne** Spielbericht: Mit Bericht fällt eine falsche Stelle auf und die Suche rettet sie, ohne wäre sie ein stiller Fehler. Nicht nur Endstände vergleichen, sondern jeden Stand mit dem, was man im Bild sieht (ein Bilderbogen genügt): Ein richtiges 11:6 kann aus falschen Zwischenständen kommen. Ecken um 1 bis 2 Pixel verschieben, das Ergebnis darf sich nicht ändern. Dieselbe Bauart steht in jeder Halle anders: Bilder auch gestaucht (Breite mal 0,7, wie eine schräg stehende Tafel) und vergrößert prüfen. Eine Suche, die an einer Tafel besser wird, kann an einer anderen, oft verdeckten schlechter werden, deshalb immer alle Videos laufen lassen.
- Rangfolge beim Spielstand (`points.py`): getippter Stand vor Tafel, Tafel vor gesetztem Gewinner, gesehene Stände zählen neben einer Tafel nicht. Alle vier Fälle durchspielen, auch einen getippten Stand, der mehreren Ständen der Tafel widerspricht.
- Hochladen (`youtube.py`): gegen einen eigenen kleinen Server auf `127.0.0.1` testen, der Fehler wie 403, 404 und 503 liefert, nie gegen einen echten Kanal.
- Für die Oberfläche reicht das nicht: GUI und „Schnitt prüfen…“ selbst öffnen.

## Umgebung

`numpy` und `opencv-python-headless` reichen, solange Posen, Trikots und Ball schon gespeichert sind; `ultralytics` und ffmpeg nur für neue Videos. Mit mehreren Prozessen vorher `OMP_NUM_THREADS` und `OPENBLAS_NUM_THREADS` klein setzen, sonst bremsen sie sich gegenseitig.
