# tt-cut

Schneidet Tischtennis-Videos einer statischen Kamera automatisch auf die Ballwechsel zusammen. Konzept und Hintergründe stehen in [projektkonzept_tischtennis_auto_cut.md](projektkonzept_tischtennis_auto_cut.md).

## Funktionsweise

1. Nur die Keyframes des Videos werden dekodiert (bei der Canon R5 C alle 0,5 s) und auf 960px Breite skaliert.
2. `yolov8n-pose` erkennt die Personen. Eine Person zählt, wenn ihr Fußpunkt in einer der Zonen aus `zones.json` liegt; sie gilt als spielbereit, wenn ihr Kniewinkel unter `crouch_knee_angle` liegt.
3. Ein Keyframe ist „aktiv“, wenn auf jeder Seite mindestens ein Spieler in der Zone und spielbereit ist.
4. Aktive Phasen werden geglättet (Lücken zusammenführen, Kurzes verwerfen, Puffer davor und danach), auf Keyframes gerundet und mit `ffmpeg -c copy` ohne Neukodieren ausgeschnitten und zusammengefügt.

## Voraussetzungen

- `ffmpeg` und `ffprobe` mit H.264-Decoder (unter EL aus RPM Fusion, nicht `ffmpeg-free`)
- Python 3.10+

```bash
python3 -m venv .venv
```

```bash
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
```

```bash
.venv/bin/pip install -r requirements.txt
```

Das Pose-Modell `yolov8n-pose.pt` lädt ultralytics beim ersten Aufruf herunter.

## GUI

`gui.py` ist ein kleines Fenster für alle Einstellungen (tkinter, unter Windows in Python enthalten). Start unter Windows per Doppelklick auf `start_gui.bat`, sonst:

```bash
.venv/bin/python gui.py
```

- **Oben:** FFmpeg-Ordner (leer = ffmpeg aus PATH oder aus einer winget-Installation; der Ordner gilt auch für ttcut) und Umschalter hell/dunkel. Fehlen Python-Pakete, erscheint ein Hinweis mit „Pakete jetzt installieren“ (`pip install -r requirements.txt`; für die GPU braucht torch die CUDA-Version, siehe GPU).
- **Videos:** Dateien hinzufügen, entfernen und mit ▲/▼ in Aufnahme-Reihenfolge bringen; Ausgabedatei wählen. Kommen Videos in eine leere Liste, wird die Ausgabedatei immer auf `schnitt.mp4` im Ordner des ersten Videos zurückgesetzt. „Vorschau“ (oder Doppelklick) zeigt drei Bilder bei 35, 50 und 65 % jedes Videos, mit Blättern zwischen den Videos.
- **Spiel:** Rundenspiel (Spielbericht-URL von mytischtennis.de/click-tt eintragen, „Spielbericht laden“, Spiel auswählen; Spielerfilter z. B. den eigenen Namen; oder „Runde durchsuchen…“: alle gespielten Begegnungen der Liga mit jedem Einzel und Doppel, durchsuchbar nach Verein, Spieler oder Datum; „Spieler hervorheben“ färbt die Spiele eines Spielers ein, „Nächstes Spiel ▼“ springt durch sie; Doppelklick übernimmt Spielbericht, Spiel, Namen und Satzergebnisse; die Liga-URL ist eine beliebige click-tt-Seite der Gruppe, z. B. die Tabelle; der Spielplan wird einen Tag in `~/.ttcut_league_cache.json` gehalten, „Aktualisieren“ lädt nur neue Spielberichte), Sommer Team Cup (siehe unten), Firmenrunde Karlsruhe oder Turnier / Vereinsmeisterschaft / freies Spiel (Veranstaltung und Runde frei eingeben, z. B. „Vereinsmeisterschaften Neureut 2026“). Namen und Satzergebnisse werden beim Rundenspiel und beim Sommer Team Cup aus dem Spielbericht übernommen, sonst von Hand eingetragen. Die Satzergebnisse prüfen die Zahl der erkannten Ballwechsel pro Satz.
- **Sommer Team Cup:** Verband und Jahr wählen, dann „Runde durchsuchen…“. Gesucht wird nach dem Namen aus dem Spielerfilter; gezeigt werden alle Begegnungen seiner Gruppen mit jedem Einzel und Doppel. Doppelklick übernimmt Spielbericht, Spiel, Namen und Satzergebnisse. Die Seite hat keine Spielersuche und erlaubt nur 360 Abrufe in 30 Minuten. Deshalb liest ttcut beim ersten Mal die Aufstellungen aller Gruppen des Verbands (in Baden-Württemberg rund 65 Abrufe) und merkt sie sich, danach nur noch wenig. Ist das Limit erreicht, sagt ttcut, wann es weitergeht; was schon geladen ist, bleibt. Der Name selbst wird nicht an die Seite geschickt. Die K.-o.-Spiele des Bundesfinales findet die Suche nicht. Eine Spielbericht-URL des Sommer Team Cups lässt sich auch direkt eintragen.
- **Spieldetails merken:** Bei „Schnitt prüfen…“, „Nur prüfen“ und „Analysieren + Schneiden“ speichert ttcut Spielart, Spielbericht, Veranstaltung, Namen, wer oben steht, Trikotfarben, Satzergebnisse, ersten Aufschlag, Best of und Punktfolge neben jedem Video in `<video>.ttcut.game.json`. Wird das Video später in eine leere Liste aufgenommen, steht alles wieder da.
- **YouTube…** (alle Spielarten, beim Rundenspiel und Sommer Team Cup nach „Spielbericht laden“; öffnet sich nach dem Einbrennen des Scoreboards von selbst): Bei Firmenrunde, Turnier und freiem Spiel kommen Titel und Beschreibung aus Veranstaltung, Runde und Spielernamen, z. B. „Vereinsmeisterschaft Neureut: Finale Muster (1710) - Paul (1676)“, in der Beschreibung mit vollem Namen und „(QTTR 1710)“. Die QTTR-Werte stehen im Hauptfenster neben den Spielern (Doppel: `1646 / 1216`); hier werden sie von Hand eingetragen, beim Rundenspiel und Sommer Team Cup nach „Spielbericht laden“ automatisch (dauert einige Sekunden, im Protokoll steht, woher sie sind). Ein leeres Feld lässt sie weg. ttcut merkt sie sich je Spieler bis zum nächsten Stichtag. Die letzte Zeile der Beschreibung ist das Datum: vorgeschlagen wird das Aufnahmedatum des ersten Videos, änderbar im Hauptfenster; steht in der Videodatei keines, bleibt das Feld leer. Beim Doppel stehen sie nur in der Beschreibung, weil sonst Titel und Vorschaubild zu voll werden. Beim Rundenspiel Titel und Beschreibung, z. B. „TV Neuweier - SG Renchtal II Knutas (1660) - Paul (1680)“, darunter Spieler mit QTTR, Liga und Datum, zum Kopieren oder direkt hochladen, dazu ein Vorschaubild, siehe [YouTube](#youtube). Beim Sommer Team Cup sind es die QTTR-Werte des letzten Stichtags vor dem Spiel, wie sie dort stehen. Der Spieler aus dem Spielerfilter steht hinten. Auch auf der Kommandozeile: `python report.py URL --player "Andreas Paul" --youtube 3-4`.
- **Scoreboard:** einbrennen ja/nein, erster Aufschlag im ersten Satz (Spieler auswählen), Best of, Einblenden (Ecke, in die das Scoreboard gezeichnet wird; hat nichts mit der Anzeigetafel der Halle zu tun). „Logo einblenden“ zeichnet ein Logo ins Video (Standard: `stehtischtennis.png`, unten rechts), auch ohne Scoreboard. „Vorschau im Video…“ zeigt Scoreboard und Logo auf einem Bild des markierten Videos (Stelle wählbar, zuerst die Mitte): Größe in % der Videobreite, Ecke und Trikotfarben (ins Trikot klicken) ändern sich sofort im Bild und gelten für das Einbrennen. Ist das Scoreboard aktiv, gibt es dort auch Regler für **Farbe** und **Kontrast** gegen blasse Bilder und einen Grauschleier (Vorschlag: je 15 bis 25 %); gegen einen Farbstich dazu **Wärme** (gegen Blau) und **Tönung** (gegen Grün), am einfachsten mit „Weißabgleich“ und einem Klick auf etwas Weißes oder Graues; Scoreboard und Logo selbst bleiben unverändert. Mit „automatisch aus dem Video“ neben den Trikotfarben liest ttcut die Farben nach der Analyse selbst aus dem Bild (nur Einzel); eine von Hand gewählte Farbe schaltet das ab. Die Punktfolge bleibt leer, wenn die Anzeigetafel in „Schnitt prüfen…“ gelesen wurde, sonst eine Zeile pro Satz aus T/B.
- **Hardware:** „GPU erkennen“ stellt Erkennung (CUDA), Dekodierung (NVDEC) und Kodierung (NVENC) passend ein; beim ersten Start automatisch.
- **Erweitert:** Glättungswerte, Zonendatei, Erkennungsmodell, „Aus Handschnitt lernen…“ und „Zonen zeigen“: ein Bild aus der Mitte des markierten Videos mit den Zonen (beim Modell dessen Zonen), erkannten Personen, Fußpunkten und Kniewinkeln, um zu prüfen, ob die Zonen zur Kamera passen und kein Spieler vom Nachbartisch darin steht.
- **Nur prüfen** analysiert und vergleicht mit den Satzergebnissen, ohne zu schneiden. **Analysieren + Schneiden** erzeugt das Video. Gibt es die Ausgabedatei schon, fragt ttcut vorher, ob sie überschrieben werden soll, auch wenn der Schnitt nach „Schnitt prüfen…“ von selbst beginnt. Ein Originalvideo wird nie überschrieben. Die Ausgabe von ttcut erscheint rechts im Fenster.
- **Fortschritt:** Gesamtbalken über alle Dateien und Schritte (Analyse, Schneiden, Einbrennen) und ein Balken für den aktuellen Schritt, dazu fps, Faktor zur Echtzeit und Restzeit. Während der Analyse steht darunter der aktuelle Satz mit der Zahl der erkannten Ballwechsel; mit Punktfolge (T/B) auch der daraus berechnete Stand, mit Satzergebnis zum Vergleich die erwartete Punktzahl.
- **Sätze:** Tabelle aller Sätze mit Datei, erkannten Ballwechseln, Ergebnis laut Spielbericht, Abweichung, Stand und Zeit im Video; Abweichungen rot.
- **Debug-Log:** jeder Lauf schreibt neben die Ausgabe `<name>.debug.log` (für Menschen: Konsolenausgabe mit Zeitstempel, Umgebung, ffmpeg-Fehler) und `<name>.debug.jsonl` (für Werkzeuge/KI: ein JSON-Objekt pro Zeile, mit allen Parametern, jedem Keyframe samt erkannten Personen, Sätzen, Prüfung und Fehlern mit Traceback). Am Ende beider Dateien steht eine Zusammenfassung: Größe, Länge und Bitrate der Originale und des Ergebnisses, Dauer, MB/s, fps und Echtzeitfaktor jedes Schritts (Einbrennen auch pro Satz), die Auslastung von Prozessor und NVIDIA-Karte (Video Encode/Decode) und die Gesamtdauer. Alles im Menü „Debug“. „KI-Zusammenfassung kopieren“ legt das JSON-Log ohne die Keyframe-Zeilen in die Zwischenablage (wenige KB, zum Einfügen in einen Chat); für eine Feinanalyse die ganze `.jsonl` anhängen.
- **Geschwindigkeit testen…** (bei „Hardware“ und im Menü „Debug“) misst an 15 Sekunden des markierten Videos, wie schnell Dekodierung, `h264_nvenc`, `hevc_nvenc` und das Einbrennen des Scoreboards sind, zeigt dabei die Auslastung der NVIDIA-Karte und sagt, was bremst. Oben steht, wie der letzte Lauf eingebrannt hat (Grafikkarte oder Prozessor). Auch auf der Kommandozeile: `python speedtest.py VIDEO`.

Die Einstellungen werden in `~/.ttcut_gui.json` gespeichert. Den Spielbericht gibt es auch auf der Kommandozeile:

```bash
.venv/bin/python report.py "<Spielbericht-URL>" --player "Andreas Paul"
```

## Benutzung

Zonen prüfen und anpassen (zeichnet Zonen, Skelette, Fußpunkte und Kniewinkel auf ein Bild):

```bash
.venv/bin/python ttcut.py preview /pfad/MVI_0813.MP4 --at 40 --model yolov8n-pose.pt -o preview.jpg
```

Alles in einem Schritt, mehrere Sätze werden zu einem Video zusammengefügt:

```bash
.venv/bin/python ttcut.py run /pfad/MVI_0813.MP4 /pfad/MVI_0814.MP4 /pfad/MVI_0815.MP4 -o spiel.mp4
```

Gibt es `spiel.mp4` schon, fragen `run` und `cut` vor dem Start, ob die Datei überschrieben werden soll. In Skripten (ohne Terminal) brechen sie stattdessen ab; `--force` überschreibt ohne Frage.

`run` speichert die Analyse je Video als `<name>.ttcut.csv` neben dem Video und verwendet sie beim nächsten Aufruf wieder. Die Glättung lässt sich so ohne neue Analyse nachjustieren:

```bash
.venv/bin/python ttcut.py segments /pfad/MVI_0813.MP4 --max-gap 3 --pre 1.5 --post 1.5
```

| Option | Standard | Bedeutung |
|---|---|---|
| `--max-gap` | 2,5 s | aktive Phasen mit kleinerer Lücke zusammenführen |
| `--min-len` | 1,5 s | kürzere Phasen als Fehlalarm verwerfen |
| `--pre` / `--post` | 0,5 s / 2,0 s | Puffer vor und nach einem Ballwechsel (an einem Handschnitt gemessen) |
| `--set-gap` | 40 s | eine längere Pause beginnt einen neuen Satz |
| `--min-set-rallies` | 11 | Warnung, wenn ein Satz weniger Ballwechsel hat (fehlende Ballwechsel oder unvollständiger Satz) |

## Sätze und Kapitel

Pausen länger als `--set-gap` trennen die Sätze, auch wenn mehrere Sätze in einer Datei stehen. Die Sätze werden über alle Eingabedateien durchnummeriert und im Ergebnis-Video als Kapitel „Satz 1“, „Satz 2“ … gespeichert (VLC: Wiedergabe → Kapitel). Seitenwechsel stören nicht, weil die Zonen an den Tischseiten hängen, nicht an den Spielern. Den Spielstand liest ttcut von der Anzeigetafel der Halle oder schätzt ihn, siehe [Spielstand ohne Anzeigetafel](#spielstand-ohne-anzeigetafel).

## YouTube

**QTTR am Spieltag:** Neue QTTR-Werte gelten ab 11.2., 11.5., 11.8. und 11.12. Öffentlich zeigt mytischtennis.de nur den heutigen Wert und die Mannschaftsmeldung der laufenden Saison, die TTR-Historie nur nach Anmeldung. ttcut nimmt der Reihe nach: den Wert vom Spieltag (heute noch gültig oder damals in `~/.ttcut_qttr.json` gespeichert), die Mannschaftsmeldung der Halbserie, den heutigen Wert. Neben jedem Wert steht, woher er kommt.

**Vorschaubild:** „Erstellen…“ im YouTube-Fenster macht aus einem Bild der Originalvideos (ohne Scoreboard) und den Angaben zum Spiel ein Vorschaubild mit 1280x720: oben Veranstaltung oder Mannschaften, unten Runde und Nachnamen, im Einzel und beim Rundenspiel mit QTTR. Alle drei Zeilen sind änderbar. Mit ◀ ▶ oder dem Regler den Ballwechsel wählen, dann unten im Filmstreifen auf den schönsten Moment des Aufschlags klicken; „Ausschnitt“ vergrößert, danach lässt sich das Bild mit gedrückter Maustaste in alle Richtungen verschieben. Mit „Bereich unkenntlich machen“ wird ein mit der Maus aufgezogenes Rechteck unscharf, z. B. ein Scoreboard; es bleibt auch bei anderen Bildern und Ausschnitten an seiner Stelle, mehrere sind möglich. Ist das Video noch nicht analysiert, geht es in Schritten von 10 Sekunden. Mit eingebranntem Scoreboard gelten Farbe, Kontrast und Weißabgleich auch für das Vorschaubild. Gespeichert wird `<Ausgabedatei>.thumbnail.jpg` und beim Hochladen gleich gesetzt; ist das Feld leer, nimmt YouTube selbst ein Bild (die Rückfrage vor dem Hochladen sagt es). Ob YouTube das Bild angenommen hat, steht danach im Fenster und im Protokoll. Hat es nicht geklappt: „Nur Vorschaubild setzen…“ schickt nur das Bild noch einmal, für das gerade hochgeladene oder jedes andere Video des Kanals (Link einfügen). **Kein Kontingent:** Google gibt manchen Projekten für alles außer Uploads ein Tageskontingent von 0 („Queries per day“ auf der [Kontingentseite](https://console.cloud.google.com/apis/api/youtube.googleapis.com/quotas)); dann kann ttcut weder Vorschaubild noch Playlist setzen („exceeded your quota“), und mehr gibt es nur auf Antrag bei Google. Der Upload geht trotzdem. ttcut öffnet danach YouTube Studio und den Ordner mit dem Bild und kopiert dessen Pfad: dort bei „Thumbnail“ hochladen, Playlist auswählen, speichern. **Nur das Vorschaubild**, z. B. für ein Video, das schon auf YouTube ist: „Vorschaubild…“ über bzw. neben „YouTube…“ im Hauptfenster; es braucht nur die Videos in der Liste und die Angaben zum Spiel, keine Zugangsdatei. Das Bild wird mit „Speichern unter…“ gespeichert und in YouTube Studio von Hand hochgeladen. Wird das Spiel danach über „YouTube…“ hochgeladen, steht das Bild dort schon im Feld. Sind die Originale nicht mehr da, das fertige Video in die Liste laden (ein eingebranntes Scoreboard ist dann mit im Bild und lässt sich unkenntlich machen). Eigene Vorschaubilder erlaubt YouTube nur Kanälen mit bestätigter Telefonnummer ([youtube.com/verify](https://www.youtube.com/verify)). Schrift: Exo (SIL Open Font License, `fonts/`).

**Hochladen:** Vorgeschlagen wird die Ausgabedatei; mit „…“ lässt sich jedes andere Video wählen, z. B. eines, dem das Scoreboard erst in OBS hinzugefügt wurde. Das Fenster geht auch später und nach einem Neustart wieder auf, ohne neu zu schneiden; es nimmt das zuletzt gewählte Spiel. „Hochladen“ lädt das Video mit Titel und Beschreibung als **privates** Video hoch und öffnet es in YouTube Studio; Zielgruppe und Veröffentlichung stellst du dort ein. Als **Entwurf** geht es nicht: Die Schnittstelle von YouTube kennt nur öffentlich, nicht gelistet und privat. Einen Entwurf gibt es nur, wenn man die Datei selbst in YouTube Studio zieht; Titel und Beschreibung lassen sich dafür im Fenster kopieren. **Playlist:** „Laden“ holt die Playlisten des Kanals; das Video wird nach dem Hochladen in die gewählte eingetragen. Beim ersten Mal fragt Google im Browser nach der Erlaubnis, den YouTube-Account zu verwalten (eine kleinere gibt es für Playlisten nicht); ttcut liest damit nur die Playlisten und trägt das Video ein. Wer keine Playlisten lädt, bleibt bei der Erlaubnis nur zum Hochladen. Bricht die Verbindung kurz ab, geht es an derselben Stelle weiter. **Tempo:** Unter dem Balken steht, wie viel gerade hochgeladen wird (MB/s, Mittel der letzten 5 Sekunden), daneben das Feld „Limit“, z. B. `2,5`; leer heißt unbegrenzt. Es gilt sofort, auch während des Uploads, und bleibt gespeichert. 1 MB/s sind 8 Mbit/s. Auf der Kommandozeile: `youtube.py --limit 2.5`. Einmalig einrichten in der [Google Cloud Console](https://console.cloud.google.com/):

1. Projekt anlegen und unter „APIs und Dienste“ die **YouTube Data API v3** aktivieren.
2. Zustimmungsbildschirm (OAuth) einrichten: extern, eigene E-Mail-Adresse. Danach die App auf „In Produktion“ stellen; im Status „Test“ verfällt die Anmeldung nach 7 Tagen.
3. Anmeldedaten → OAuth-Client-ID → Typ **Desktop-App**, die JSON-Datei herunterladen und in ttcut als Zugangsdatei wählen.
4. Beim ersten Upload im Browser anmelden, den Kanal wählen und den Hinweis auf die nicht überprüfte App bestätigen (es ist die eigene).

Die Zugangsdatei und `~/.ttcut_youtube.json` (Erlaubnis zum Hochladen, mit Playlisten für den ganzen YouTube-Account) nicht weitergeben und nicht ins Git-Repo legen.

## Scoreboard einbrennen (optional)

Fehlt `sets` in der Match-Datei, kommt der Spielstand von der Anzeigetafel in der Halle (`<video>.ttcut.board.json`, entsteht in `review` mit „Tafel markieren…“). Es dürfen auch mehrere Sätze in einem Video sein. Wer links auf der Tafel steht, ergibt sich aus den Satzergebnissen, sonst fragt die Prüfseite danach. Bei mehreren Sätzen in einem Video ergibt es sich auch aus den Gewinnern der Ballwechsel; ohne Satzergebnisse kann das im Entscheidungssatz unklar bleiben, dann steht ein Hinweis bei den „Stellen zum Anschauen“ und ein Ballwechsel mit Gewinner reicht. Weicht der Spielbericht von der Tafel ab, gilt die Tafel; Prüfseite und Log weisen darauf hin. Stimmt die Zahl der Ballwechsel nicht mit den Punkten überein, bricht `cut` vor dem Schneiden ab und nennt den Satz; mit `--guess-points` gilt trotzdem die Tafel: Ein Punkt ohne Ballwechsel erscheint zusammen mit dem davor, ein Ballwechsel ohne Punkt zählt nicht, und das Log nennt die Zahl der Abweichungen.

Mit `--scoreboard MATCH.json` bei `cut` oder `run` wird ein Scoreboard im Stil von `tabletennis_scoreboard_obs` ins Video gezeichnet: Namen, Farbe, Aufschlag-Pfeil, Sätze (orange), Punkte, GAME POINT / MATCH POINT. Mit `h264_nvenc` oder `hevc_nvenc` läuft das Einbrennen ganz auf der Grafikkarte; geht das nicht, steht der Grund im Log und das Scoreboard wird auf dem Prozessor eingezeichnet (langsamer). Jeder erkannte Ballwechsel ist ein Punkt; wer ihn gewonnen hat, steht in der Match-Datei (Vorlage: [match.example.json](match.example.json)):

- `sets`: ein String pro Satz in Aufnahme-Reihenfolge, `T` = oben hat den Punkt gewonnen, `B` = unten. Leerzeichen sind erlaubt (z. B. in Fünfergruppen).
- `first_server`: wer im ersten Satz zuerst aufschlägt (`top`/`bottom`); in jedem weiteren Satz schlägt der andere zuerst auf.
- `best_of`: 3, 5 oder 7. Doppel: Namen als `"A / B"`.
- `top_color` / `bottom_color`: Haupttrikotfarbe als `#rrggbb`; das Quadrat vor dem Namen läuft von dieser Farbe ins Schwarze. In der GUI: Farbfeld „Trikot“ neben dem Namen, oder in der Scoreboard-Vorschau im Videobild ins Trikot klicken.

Regeln: Satzgewinn mit 11 Punkten und 2 Punkten Vorsprung, Aufschlagwechsel alle 2 Punkte, ab 10:10 nach jedem Punkt. Ein Satz, der laut Match-Datei nicht regelkonform endet, wird gemeldet. Stimmt die Zahl der erkannten Sätze oder Ballwechsel pro Satz nicht mit der Match-Datei überein, bricht `cut` mit einer Meldung ab: dann erst die Erkennung prüfen (`segments`, `eval`) oder die Punktfolge korrigieren.

Das Einbrennen kodiert das Video neu. Auf der CPU (`libx264`) dauert das in 4K etwa so lange wie das Video selbst mal 1,5; mit NVIDIA-Karte deutlich schneller:

```bash
.venv/bin/python ttcut.py cut /pfad/MVI_0813.MP4 -o satz1.mp4 --scoreboard match.json --encoder h264_nvenc --hwaccel cuda
```

| Option | Standard | Bedeutung |
|---|---|---|
| `--encoder` | `libx264` | `h264_nvenc` / `hevc_nvenc` für NVIDIA |
| `--audio` | `keep` | Ton (die Ton-Optionen gehen auch ohne Scoreboard): unverändert, `mono` (beide Kanäle mischen), `left` / `right` (nur dieser Kanal auf beiden Seiten) |
| `--volume` | `keep` | Lautheit: `low` −24, `medium` −20, `high` −16 LUFS |
| `--dehum` | aus | Brummen entfernen (Hochpass bei 80 Hz, z. B. gegen Lüftung oder Motoren); Stimmen und Ballgeräusche bleiben, wie sie sind |
| `--denoise` | `keep` | Rauschen mindern, abgestimmt auf den gemessenen Rauschpegel: `light` oder `strong` (auch ohne Wert). Der Ton verliert dabei Höhen, mit `strong` klingt er dumpfer |
| `--scoreboard-width` | 0,35 | Breite als Anteil der Videobreite |
| `--scoreboard-pos` | `tl` | Ecke: `tl`, `tr`, `bl`, `br` |
| `--auto-colors` | – | Trikotfarben aus dem Video nehmen (nur Einzel; wer oben steht, folgt aus dem ersten Aufschlag). Sonst gelten die Farben der Match-Datei |
| `--saturation` | 0 | Kräftigere Farben in Prozent (0 bis 60), nur mit `--scoreboard`; Scoreboard und Logo bleiben unverändert |
| `--contrast` | 0 | Mehr Kontrast in Prozent (0 bis 60) gegen einen Grauschleier, nur mit `--scoreboard` |
| `--warmth` | 0 | Weißabgleich in Prozent (−30 bis 30): wärmer gegen einen Blaustich, negativ kälter, nur mit `--scoreboard` |
| `--tint` | 0 | Weißabgleich in Prozent (−30 bis 30): gegen einen Grünstich, negativ gegen Magenta, nur mit `--scoreboard` |
| `--logo` | – | Bilddatei, die eingeblendet wird, z. B. `stehtischtennis.png`; geht auch ohne `--scoreboard`. Ein durchsichtiger Rand wird abgeschnitten |
| `--logo-height` | 0,15 | Höhe als Anteil der Videohöhe |
| `--logo-pos` | `br` | Ecke des Logos, nicht dieselbe wie beim Scoreboard |
| `--font` / `--font-bold` | Helvetica-ähnliche Systemschrift | eigene Schriftdateien, z. B. `fonts/Helvetica-Bold.ttf` aus dem Scoreboard-Repo |

## Spielstand ohne Anzeigetafel

```bash
.venv/bin/python ttcut.py points MVI_1158.MP4 MVI_1159.MP4 MVI_1160.MP4 MVI_1161.MP4 MVI_1162.MP4 --detector detector.seitlich.json --expect 11:8,11:8,5:11,4:11,11:8 --first-server top
```

`points.py` sucht den Spielverlauf, der den Regeln folgt und am besten zu dem passt, was im Bild zu sehen ist:

- **Aufschlag:** von welcher Tischseite jeder Ballwechsel beginnt (Körperhaltung). Die Reihenfolge ist durch die Regeln festgelegt; eine Netzangabe, ein Fehlalarm oder ein fehlender Ballwechsel verschiebt sie und fällt dadurch auf.
- **Seitenwechsel:** welche Trikots auf welcher Seite stehen, auch im Doppel. Sie teilen das Spiel in Sätze ein. Steht die Kamera in einem späteren Video auf der anderen Seite des Tisches, wird das erkannt. Im Entscheidungssatz wird der Wechsel bei 5 Punkten mit dem Stand verglichen, der ohne ihn berechnet wurde.
- **Ballwechsel:** ein Block im Schnitt kann mehrere Punkte enthalten, wenn schnell weitergespielt wird. Für den Spielstand teilt ttcut das Spiel an jeder kurzen Pause; ein Modell sagt, ob dort aufgeschlagen wird, die Regeln entscheiden. Der Schnitt selbst ändert sich dadurch nicht. Von Hand geprüfte Ballwechsel bleiben, wie sie sind; stecken in einem Block wahrscheinlich mehrere, steht das in „Schnitt prüfen…“ als Hinweis. Er findet nicht alle, dafür kam bei 284 richtig geteilten Ballwechseln kein falscher.
- **Aufnahme beginnt mitten im Satz:** ttcut rechnet immer ab 0:0. Stimmt das nicht, in „Schnitt prüfen…“ vor den ersten Ballwechsel gehen und den Stand mit + und − eintragen.
- **Gewinner:** `ball.py` verfolgt den Ball. Wer ihn zuletzt auf der eigenen Tischhälfte hatte, hat den Ballwechsel verloren. Den Tisch findet ttcut selbst an seinen Linien und am Netz und prüft ihn mit dem Ball, der abwechselnd auf beiden Hälften aufspringen muss. Das geht mit einer Kamera schräg hinter einer Tischecke, links oder rechts, und mit etwa 60 Bildern pro Sekunde. Findet ttcut den Tisch nicht, bleibt nur die Haltung der Spieler nach dem Ballwechsel, und die sagt kaum mehr als Raten.
- **Satzergebnisse:** ohne sie ist auch geraten, wer die Sätze gewonnen hat. Deshalb den Spielbericht laden oder `--expect` angeben. Dann richtet sich die Zahl der Punkte vor allem danach; sieht es im Video deutlich anders aus, warnt ttcut.

Den Ball zu verfolgen dauert je nach Rechner und Video einige Minuten, mit `--hwaccel cuda` liest die Grafikkarte das Video. In „Schnitt prüfen…“ läuft es im Hintergrund: Man kann sofort anfangen, die Seite zeigt Prozent und Restzeit, und was man selbst einträgt, bleibt. Nach „Abbrechen“ zählt, was schon verfolgt ist, der Rest bleibt aus der Haltung der Spieler geschätzt, auch beim Schneiden; beim nächsten Öffnen von „Schnitt prüfen…“ geht es weiter. Das Ergebnis liegt in `<video>.ttcut.ball.json`, beim nächsten Mal werden nur neue oder verschobene Ballwechsel nachgeholt. Abschalten mit dem Haken in der GUI oder `--no-ball`. Zur Kontrolle zeichnet `python ball.py VIDEO` den gefundenen Tisch und die Aufsprünge in ein Bild neben dem Video.

Zum Einbrennen `--guess-points` bei `cut` / `run`, in der GUI „Ohne Anzeigetafel: Punkte … schätzen“. Punktfolge und gelesene Anzeigetafel haben Vorrang. Zeigt die Tafel mehrere Sätze eines Videos, sagt sie, wie viele Punkte es sind und wer sie gemacht hat; die Schätzung ordnet sie den Ballwechseln zu. **Die Tafel zählt dabei mehr als ein mit `G`, `1` oder `2` gesetzter Gewinner:** Widerspricht er ihr, gilt die Tafel, und die Stelle steht bei den „Stellen zum Anschauen“. Hat ttcut die Tafel falsch gelesen, den Stand mit `+` und `−` richtigstellen, das gilt immer. Ist die Tafel eine Weile verdeckt, zählt der nächste Stand, der wieder zu sehen ist; fielen in der Zeit Punkte für beide, bleibt nur ihre Reihenfolge offen, die sich dann auch mit `G` ändern lässt. In „Schnitt prüfen…“ steht dann über jedem Ballwechsel der Stand und der Gewinner, `?` ist unsicher; `G` gibt den Punkt dem anderen, danach wird neu gerechnet (`<video>.ttcut.winners.json`).

Gemessen an 23 Sätzen aus sechs Spielen (fünf Einzel, ein Doppel), die Modelle jeweils ohne das gemessene Spiel gelernt. Die Rechnung selbst wurde an denselben Spielen entwickelt. Der einzige Test an einem bis dahin ganz neuen Spiel (mit einem früheren Stand) ergab automatisch 1 von 3 Sätzen, mit geprüften Ballwechseln 3 von 3:

| Ballwechsel | Satzergebnisse | Zahl der Punkte richtig |
|---|---|---|
| in „Schnitt prüfen…“ geprüft | ohne | 23 von 23 Sätzen |
| automatisch | ohne | 19 von 23, sonst 1 Punkt daneben. Diese 4 hatten eine Warnung, 13 der richtigen aber auch |
| automatisch | mit | 20 von 20 (richtet sich nach dem Ergebnis; für ein Doppel gibt es keines) |

- Gewinner der Ballwechsel (vier Einzel, 269 Punkte, automatisch erkannt, mit Satzergebnis): 222 richtig, ohne den Ball 182.
- Ein Spiel, dessen Gewinner nie zum Lernen benutzt wurden (Doppel, abgelesen von der Klapptafel im Bild, 41 Punkte in zwei Sätzen, automatisch erkannt, ohne Satzergebnis): 36 richtig, ohne den Ball 18.
- Ein falsch eingetragenes Satzergebnis fiel in 40 von 43 Versuchen auf, wenn es 2 bis 4 Punkte daneben lag, bei nur einem Punkt in 11 von 27.
- Mit je einem absichtlich gelöschten, geteilten oder verschmolzenen Ballwechsel (144 Versuche, ohne Satzergebnisse) kam in 117 die richtige Zahl heraus, in 22 eine falsche mit Warnung, in 5 eine falsche ohne Warnung.
- Etwa jeder fünfte Gewinner ist also noch falsch. Wer es genau haben will, korrigiert mit `G`.

Doppel und andere Kamerapositionen sind weniger sicher: das Aufschlagmodell kennt nur ein Doppel (andere Kameraposition) und drei Einzel von der Seite.

## Ergebnisse messen und verbessern

Hier geht es um die Erkennung der Ballwechsel in den eigenen Videos. Wie Spielstand, Ball und Modelle an ganzen Spielen getestet werden, steht in [testen.md](testen.md).

1. Einen Vorschlag für die echten Ballwechsel aus der Erkennung erzeugen (ohne Puffer):

   ```bash
   .venv/bin/python ttcut.py label /pfad/MVI_0813.MP4
   ```

2. `/pfad/MVI_0813.truth.csv` mit dem Video daneben von Hand korrigieren: eine Zeile pro Ballwechsel, `start,ende` in `m:ss.s` oder Sekunden, Anfang beim Aufschlag, Ende wenn der Ball tot ist. Fehlende Zeilen ergänzen, Fehlalarme löschen. `label` überschreibt die Datei nur mit `--force`.

3. Erkennung und Schnitt dagegen messen:

   ```bash
   .venv/bin/python ttcut.py eval /pfad/MVI_0813.MP4
   ```

   Ausgabe: gefundene, verpasste und angeschnittene Ballwechsel, Fehlalarme, fehlende Spielzeit und mitgeschnittene Pausenzeit. Die Glättungs-Optionen wirken auch hier, so lassen sich Werte ohne neue Analyse vergleichen. Nach Änderungen an `zones.json` oder an der Erkennung zuerst `analyze` neu laufen lassen.

### Labels aus einem eigenen Schnitt

Wenn es zu den Rohvideos schon einen von Hand geschnittenen Film gibt, erzeugt `from-edit` die Labels automatisch:

```bash
.venv/bin/python ttcut.py from-edit "Handschnitt.mp4" MVI_0813.MP4 MVI_0814.MP4 MVI_0815.MP4 --top "Schneider / Horner" --bottom "Paul / Meder"
```

- Jedes Bild des Schnitts wird per Bildvergleich (kleine Graustufenbilder, Korrelation, Bereich des Scoreboards ausgeblendet) der Stelle im Rohvideo zugeordnet. Jeder zusammenhängende Ausschnitt wird eine Zeile in `<video>.truth.csv`, also mit dem Vor- und Nachlauf des Handschnitts. Die Genauigkeit liegt bei etwa 0,5 s; Auflösung, Bildrate und Farbkorrektur des Schnitts spielen keine Rolle.
- Hat der Schnitt ein eingebranntes Scoreboard im Stil von `scoreboard.py` (unten links), liest `from-edit` die Punktfolge ab: eine Änderung der oberen Punktzahl ist ein Punkt für oben (T), der unteren für unten (B), beide zugleich ein neuer Satz. Ergebnis ist `<schnitt>.match.json` mit `sets` und `set_scores`, direkt für `--scoreboard` verwendbar (erster Aufschlag und Namen prüfen). Ein Scoreboard an anderer Stelle mit `--score-box x,y,w,h` angeben, ohne Scoreboard `--no-score`.
- Danach misst `eval` jedes Rohvideo gegen die Labels. Mit mehreren Spielen als Maßstab lassen sich Parameter belastbar einstellen.

Wenn ein Ergebnis nicht passt: Zeitstempel im Original notieren (die Segmentliste von `run`/`segments` zeigt sie), mit `preview --at <Sekunde> --model yolov8n-pose.pt` die Entscheidung an diesem Bild ansehen, dann Glättung, Zonen oder Kniewinkel anpassen und mit `eval` prüfen, dass andere Sätze nicht schlechter werden.

### Gelernte Erkennung pro Kameraposition

Die Regel (Spieler in der Zone, Knie gebeugt) funktioniert, wenn von beiden Spielern die Beine zu sehen sind. Steht die Kamera seitlich hinter dem Tisch, verdeckt der Tisch die Beine des hinteren Spielers, und die Regel behält zu viel. Dann hilft ein Erkennungsmodell, das aus einem von Hand geschnittenen Satz lernt:

1. Einen Satz von Hand schneiden und daraus Labels erzeugen (`from-edit`, ohne Scoreboard mit `--no-score`).
2. Alle Videos analysieren (`run ... --dry-run`); die Analyse speichert die Posen aller Personen in `<video>.ttcut.poses.json`.
3. Lernen, optional mit den Satzergebnissen aller Videos, damit auch die Zahl der Ballwechsel in den übrigen Sätzen passt:

   ```bash
   .venv/bin/python ttcut.py learn MVI_1158.MP4 MVI_1159.MP4 MVI_1160.MP4 MVI_1161.MP4 MVI_1162.MP4 --zones zones.seitlich.json --expect 11:8,11:8,5:11,4:11,11:8 -o detector.seitlich.json
   ```

4. Mit `--detector detector.seitlich.json` schneiden (`run`, `cut`, `segments`, `eval`, `label`). Die Glättungswerte kommen dann aus dem Modell; einzelne Werte lassen sich trotzdem überschreiben, z. B. `--pre 1 --post 1` für etwas großzügigere Schnitte.

Merkmale sind Kopfhöhe, Rumpf, Knie- und Ellbogenwinkel, Handgelenk und Bewegung beider Spieler, jeweils über beide Körperseiten (Links- und Rechtshänder sehen gleich aus) und pro Video normiert. `learn` meldet eine Kreuzvalidierung (gelernt auf der einen Hälfte eines Videos, gemessen auf der anderen). Ein Modell gilt für eine Art von Kameraposition. Steht die Kamera von Spiel zu Spiel nur etwas anders, braucht es kein neues: Ein gemeinsames Modell aus mehreren Spielen ist besser als eins, das nur einen Satz des jeweiligen Spiels kennt. Bei einer ganz anderen Perspektive passt es nicht mehr: das Modell für die seitliche Kamera ist auf der Neureut-Perspektive schlechter als die Regel. Im Repo liegen `zones.seitlich.json` und `detector.seitlich.json` für die Kamera seitlich hinter dem Tisch.

In der GUI unter „Erweitert“: Erkennungsmodell wählen, oder „Aus Handschnitt lernen…“ (führt Schritte 1 bis 3 mit den Videos und Satzergebnissen aus dem Fenster aus und setzt das Modell).

Sind es genauso viele Videos wie Satzergebnisse, gilt jedes Video als ein Satz; so teilt die lange Pause beim Seitenwechsel im Entscheidungssatz den Satz nicht.

Bei Kamerapositionen, in denen die Beine des hinteren Spielers verdeckt sind, kann die Regel auch mit `"ready_sides": "any"` in der Zonendatei arbeiten: dann reicht ein Spieler in Bereitschaftsstellung.

### Schnitt prüfen und Modell verbessern

„Schnitt prüfen…“ in der GUI (oder `ttcut.py review`) öffnet das Originalvideo im Browser, mit den erkannten Ballwechseln auf einer Zeitleiste. Alles läuft lokal auf dem eigenen Rechner. Der Browser spielt direkt das Original, ohne Wartezeit. Eine kleinere Kopie in 1080p (`<video>.ttcut.proxy1080.mp4`, vom Prozessor rund 50 MB pro Minute) entsteht nur auf Knopfdruck („Kleine Kopie erstellen“, z. B. wenn 4K ruckelt oder zum Verschicken), wenn der Browser das Original nicht abspielen kann, und im Hintergrund, solange eine Anzeigetafel gesucht oder gelesen wird. Liegt eine Kopie da, wird sie gezeigt; „Original ansehen“ schaltet um. Sie darf jederzeit gelöscht werden. Ist in der GUI bei Dekodierung `cuda` oder ein NVENC-Encoder gewählt (`--hwaccel cuda`, `--encoder h264_nvenc`), macht sie die Grafikkarte mit bis zu 60 Bildern/s; geht das nicht, der Prozessor mit der halben Bildrate. Welcher Weg genommen wurde und wie lange es gedauert hat, steht im Protokoll.

- `N`/`P` springt zum nächsten/vorigen Schnitt, `A` setzt den Anfang, `E` das Ende („geht bis hier“), `I` fügt einen fehlenden Ballwechsel ein, `T` teilt einen Block (am Ende des ersten Ballwechsels `T`, am Anfang des zweiten `A`), `L` markiert eine Netzangabe, `Entf` löscht, `Strg+Z` macht rückgängig. Kanten lassen sich auch mit der Maus ziehen.
- Jede Änderung wird sofort in `<video>.ttcut.review.json` gespeichert. „Fertig, Video schneiden“ schneidet genau diese Ballwechsel (auf Keyframes nach außen gerundet, höchstens 0,5 s mehr).
- Ist „Punkte schätzen“ angekreuzt, steht unter dem Video groß der Spielstand zur aktuellen Stelle, und die Ballwechsel haben auf der Zeitleiste die Trikotfarbe des Spielers, der den Punkt bekommen hat (Feld „Trikot“ in der GUI, `--top-color`/`--bottom-color`). Dafür müssen die Satzergebnisse oder der erste Aufschläger eingetragen sein, sonst steht dort nur „vorne“ und „hinten“ in neutralen Farben. `1` und `2` geben den Punkt dem linken oder rechten Spieler, `G` dem jeweils anderen, `+` und `−` stellen den Stand richtig. Danach wird der Rest neu berechnet: Ein eingetragener Stand gilt fest, und wer der Reihe nach durchschaut, behält die schon gesehenen Ballwechsel. Passt etwas nicht zusammen, gilt die neueste Eingabe. Alles steht in `<video>.ttcut.winners.json` und gilt auch beim Schneiden.
- Sind die Sätze falsch eingeteilt, zum Beispiel weil die Aufnahme in der Satzpause kurz war: `W` oder der Knopf „Neuer Satz ab Ballwechsel …“ unter dem Video. Derselbe Knopf nimmt einen Satzanfang wieder weg. Die Zeitleiste zeigt die Satzanfänge als Striche. Von Hand gesetzte gelten auch beim Schneiden, vor Pausen, Seitenwechseln und der Regel „ein Video = ein Satz“. Am besten zuerst die Sätze einteilen und danach die Punkte richtigstellen: Stände, die hinter der Stelle schon eingetragen waren, werden verworfen, die Gewinner der Ballwechsel bleiben.
- Netzangaben fehlen im Schnitt und zählen nicht als Punkt, gelten beim Lernen aber als Ballwechsel, weil die Spieler dabei genauso stehen. Deshalb mit `L` markieren statt löschen.
- Steht eine Anzeigetafel zum Umblättern im Bild, sucht ttcut sie selbst (Haken „Anzeigetafel der Halle automatisch suchen“ in der GUI, `--find-board`). Findet es sie nicht oder die falsche Stelle: „Tafel markieren…“, auf die Tafel klicken und in der Vergrößerung die vier Ecken der Zahlenreihe setzen. ttcut liest dann den Spielstand mit (`board.py`), zeigt ihn auf der Zeitleiste und meldet Ballwechsel ohne Punkt (Netzangabe?) und Punkte ohne Ballwechsel (fehlt, oder zwei in einem Block). Geändert wird dabei nichts von selbst. Die Markierung gilt auch für die anderen Videos, bis dort neu markiert wird. Sie muss nicht genau sitzen: Ist sie zu klein, zu groß oder umrandet sie die ganze Tafel, sucht ttcut die Zahlen darin und drumherum selbst, probiert mehrere Größen aus und verwirft eine Stelle, die nicht wie Ziffern aussieht. Die Tafel darf auch schräg zur Kamera stehen, sodass die Ziffern schmaler wirken. Gemeint sind immer die beiden Zahlen der **Punkte**, nicht die Sätze. Gelesen werden drei Bauarten, ttcut erkennt selbst, welche es ist: Donic (grüne und rote Punkte außen, Sätze in Weiß dazwischen), JOOLA schwarz (weiße Punkte weit auseinander, Sätze dazwischen) und JOOLA grün (Punkte nebeneinander, Sätze außen). Andere Tafeln können gehen, wenn sie einer davon ähneln; eine neue Bauart kommt in `board.py` in die Liste `KINDS`. Wird die Tafel während des Satzes etwas verschoben, geht das Lesen weiter. Das Video muss bei 0:0 beginnen; stehen mehrere Sätze im Video, erkennt ttcut jeden neuen Satz daran, dass die Tafel wieder 0:0 zeigt. Ob die Zahlen nach dem Satz die Seite wechseln, ist egal. „Entfernen“ nimmt die Tafel heraus, dann zählt nur die Schätzung. Steht gar keine Tafel im Bild, beendet „Keine Tafel im Bild: Suche abbrechen“ die Suche sofort und für alle Videos des Spiels; beim nächsten Öffnen wird dort nicht wieder gesucht.
- „Video ist geprüft“ nur ankreuzen, wenn das ganze Video durchgesehen ist: Dann wird es zum Lernen benutzt (`training/`, nur Körperpunkte und Zeiten, keine Bilder).

„Modell verbessern“ (oder `ttcut.py improve`) lernt aus allen geprüften Videos mit denselben Zonen. Fehlende Spielzeit zählt dabei doppelt so viel wie behaltene Pause. Verglichen wird auf den neuen Videos, jedes von einem Modell bewertet, das es nicht kennt; Abweichungen bis 0,5 s zählen nicht. Zusätzlich tritt das bisherige Modell mit angepasstem Vor- und Nachlauf an, falls die Ballwechsel richtig erkannt, aber zu früh abgeschnitten werden. Nur eine bessere Fassung wird gespeichert (`detector.<name>-<Datum>.json`) und eingestellt.

```bash
.venv/bin/python ttcut.py review MVI_1158.MP4 MVI_1159.MP4 --detector detector.seitlich.json
.venv/bin/python ttcut.py run MVI_1158.MP4 MVI_1159.MP4 -o schnitt.mp4 --detector detector.seitlich.json --reviewed
.venv/bin/python ttcut.py improve --detector detector.seitlich.json -o detector.neu.json
```

### Handschlag am Spielende

`run` und `cut` behalten im letzten Video alles nach dem letzten Ballwechsel bis zum Ende der Aufnahme, damit der Handschlag drauf ist. Abschalten mit `--trim-end` oder in der GUI unter „Erweitert“.

## GPU (NVIDIA)

`analyze` und `run` kennen zwei Optionen:

| Option | Standard | Bedeutung |
|---|---|---|
| `--device` | `auto` | Gerät für das Pose-Modell: `auto` nimmt die erste CUDA-GPU, sonst die CPU. Auch `cpu`, `cuda:0`, `cuda:1`. Auf der GPU rechnet das Modell in FP16. |
| `--hwaccel` | `none` | Hardware-Dekodierung in ffmpeg: `cuda` (NVDEC), unter Windows alternativ `d3d11va`, unter Linux `vaapi`. |

Voraussetzung ist torch mit CUDA statt der CPU-Variante. Für die RTX 5070 Ti (Blackwell) muss es mindestens CUDA 12.8 sein; dieselbe Version funktioniert auch auf der RTX 3070:

```bash
.venv/bin/pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
```

Prüfen, ob torch die Karte sieht:

```bash
.venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## Windows

Python 3.10+ von python.org und ffmpeg installieren (das Build von gyan.dev enthält CUDA/NVDEC):

```powershell
winget install Python.Python.3.12 Gyan.FFmpeg
```

```powershell
py -m venv .venv
```

```powershell
.venv\Scripts\pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
```

```powershell
.venv\Scripts\pip install -r requirements.txt
```

```powershell
.venv\Scripts\python ttcut.py run D:\Videos\MVI_0813.MP4 D:\Videos\MVI_0814.MP4 -o D:\Videos\spiel.mp4 --hwaccel cuda
```
