# Projektkonzept: Automatischer Schnitt von Tischtennis-Videos

## 1. Zielsetzung
Aufgenommene Tischtennisspiele (statische Kamera, fester Bildausschnitt) sollen automatisch so geschnitten werden, dass **nur die aktiven Ballwechsel** übrig bleiben. Pausen, Satzpausen und das Aufheben des Balls sollen entfernt werden – idealerweise ohne zeitaufwendiges Neukodieren (Stream Copy).

---

## 2. Gewählter Ansatz (Architektur)

Das Projekt trennt strikt zwischen **Analyse** (Intelligenz) und **Schnitt** (Handwerk):

1. **Analyse-Pipeline in Python:**
   * **Primärsignal Video:** Statt direktem Ball-Tracking oder reiner Audio-Analyse wird das Videobild ausgewertet.
   * **Downsampling über Keyframes:** Die Kamera setzt alle 0,5 s einen Keyframe. Mit `ffmpeg -skip_frame nokey` werden nur diese I-Frames dekodiert und auf geringe Auflösung (z. B. 640–960px Breite) skaliert. Das ergibt genau **2 FPS**, spart das Dekodieren der übrigen 58 Frames pro Sekunde, und jeder Analyse-Frame liegt bereits auf einem möglichen Schnittpunkt.
   * **Region of Interest (ROI):** Zonen als **Polygone** auf dem Hallenboden je Tischseite (der Tisch liegt diagonal im Bild, Rechtecke passen nicht). Eine Person zählt nur, wenn der **Fußpunkt** ihrer Bounding-Box (Mitte der Unterkante) in einer Zone liegt. So fallen Zuschauer und Spieler der Nachbartische hinter der Bande heraus, obwohl sie im Bild hinter den Spielern stehen.
   * **Personen- und Posen-Erkennung:** Ein leichtgewichtiges Modell (`YOLOv8n-pose` statt reinem `YOLOv8n`) prüft, ob auf **jeder** Tischseite mindestens ein Spieler in **Spielhaltung** steht (gebückte Bereitschaftsstellung: Kniewinkel, Hüfthöhe). Reine Anwesenheit reicht nicht, weil in Pausen alle Spieler aufrecht am Tisch stehen bleiben. Doppel (vier Spieler) muss unterstützt werden.
2. **Zeitstempel-Glättung (State Machine):**
   * Kurze Unterbrechungen (z. B. < 2–3 Sekunden) zwischen zwei erkannten Phasen werden zusammengeführt.
   * Sehr kurze erkannte Phasen (< 1,5 Sekunden) werden als Fehlalarm verworfen.
   * Feste Puffer (z. B. 1 Sekunde vor Start und nach Ende) werden addiert.
3. **Keyframe-Snapping & Schnitt mit FFmpeg:**
   * Alle Keyframes (I-Frames) des Videos werden vorab mit `ffprobe` ausgelesen.
   * Die ermittelten Start- und Endzeiten werden auf den jeweils vorherigen bzw. nächsten Keyframe gerundet.
   * `ffmpeg` schneidet die Clips verlustfrei und extrem schnell mittels `-c copy` (Stream Copy) aus und fügt sie zusammen. Dabei nur Bild und Ton übernehmen (`-map 0:v -map 0:a`): Das Rohmaterial enthält zusätzlich eine Timecode-Spur (`tmcd`) und eine Edit-List, die beim Concat zu A/V-Versatz führen können.

---

## 2a. Erkenntnisse aus dem Rohmaterial (Testclip `MVI_0813.MP4`)

* **Kamera:** Canon EOS R5 C, statisch auf Stativ.
* **Format:** H.264 High Profile L5.2, 3840×2160, 59,94 fps, AAC Stereo 48 kHz, ca. 150 Mbit/s (≈ 67 GB pro Stunde).
* **GOP:** fest 30 Frames = **ein Keyframe alle 0,5 s**. Damit ist `-c copy` ohne Neukodieren unproblematisch, das Snapping verlängert einen Clip um höchstens 0,5 s.
* **Analyse-Geschwindigkeit:** Nur die Keyframes in 4K dekodieren dauert etwa ¼ der Laufzeit (4 min Material in ca. 60 s), also rund 15 min pro Spielstunde.
* **Werkzeuge:** Für das Dekodieren wird das volle `ffmpeg` gebraucht (RPM Fusion). `ffmpeg-free` aus EPEL dekodiert H.264 nur über openh264 und ist für High Profile in 4K ungeeignet. Zum Schneiden mit `-c copy` würde es reichen.
* **Bildaufbau:** Kamera schräg in Kopfhöhe an der vorderen Tischecke, Tisch diagonal im Bild.
  * Vordere Seite: Spieler stehen oft halb oder ganz außerhalb des linken Bildrands und verdecken sich gegenseitig. Erkennung hier am unzuverlässigsten.
  * Hintere Seite: gut sichtbar, aber direkt dahinter Zuschauer und Nachbartische vor der blauen Bande.
  * Ständige Störer: Zähler mit Zähltafel neben dem Tisch, Ecke eines Nachbartischs unten rechts, Personen, die zur Kamera laufen (Start/Stopp der Aufnahme).
* **Spielform:** Doppel (vier Spieler). Die Logik darf nicht fest von zwei Spielern ausgehen.
* **Kamera-Tipp für künftige Aufnahmen:** Kamera erhöht und mittig hinter einer Grundlinie oder seitlich auf Höhe des Netzes aufstellen, damit beide Tischseiten vollständig im Bild sind.

---

## 3. Bekannte Probleme & Schwachstellen

* **Hallenakustik & Nachbartische (Audio-Problem):**
  * Reine Audio-Erkennung (Ping-Pong-Geräusch) ist in Sporthallen extrem fehleranfällig, da harte Schläge am Nachbartisch oft lauter sind als kurze Schupfbälle am eigenen Tisch.
  * *Lösung:* Audio in Version 1 komplett weglassen und erst bei Bedarf als sekundären Filter ergänzen.
* **Reine Bewegungserkennung greift zu kurz:**
  * Einfache Pixel-Differenzen (Motion Detection) schlagen auch an, wenn ein Spieler nach dem Punkt durch das Bild läuft, um den Ball aufzuheben.
  * *Lösung:* Personen-Tracking mit Positionslogik (beide Spieler in den jeweiligen Spielzonen) statt reiner Bewegungsintensität.
* **Anwesenheit allein reicht ebenfalls nicht:**
  * Im Testclip stehen die Spieler auch in den Pausen zwischen den Ballwechseln in ihren Zonen am Tisch, nur aufrecht.
  * *Lösung:* Haltung per Pose-Schätzung auswerten (gebückte Bereitschaftsstellung) und ggf. mit der Bewegung innerhalb der Zone kombinieren.
* **Keyframe-Abstände (GOP-Länge) bei `-c copy`:**
  * Wenn die Kamera Keyframes nur alle 5 Sekunden setzt, entstehen durch das Snapping ungewollt lange Pausen vor und nach jedem Ballwechsel.
  * Beim Zusammenfügen vieler `-c copy`-Clips über den FFmpeg-Concat-Demuxer kann es zudem zu leichtem Audio-Video-Versatz oder kurzen Bildhängern an den Schnittstellen kommen.
  * *Lösung:* GOP-Länge des Rohmaterials vorab prüfen. Bei zu großen Abständen ggf. doch hardwarebeschleunigt neu kodieren (z. B. NVENC/VAAPI).
  * *Stand:* Geprüft, die R5 C setzt alle 0,5 s einen Keyframe. Neukodieren ist nicht nötig.
* **Ball-Tracking ist unnötig komplex:**
  * Ein kleiner, schneller Tischtennisball hat starke Bewegungsunschärfe (Motion Blur) und erfordert hohe Auflösungen sowie hohe Framerates für die Analyse.
  * *Lösung:* Fokus auf die Spieler statt auf den Ball.

---

## 4. Grober Umsetzungsplan

### Phase 1: Vorbereitung & Daten-Check
- [x] Testvideo vorhanden: `MVI_0813.MP4`, 4 min Doppel mit mehreren Ballwechseln und Pausen.
- [x] Keyframe-Abstände (GOP-Länge) geprüft: 0,5 s, `-c copy` ist sauber genug.
- [ ] Grundwahrheit erstellen: Ballwechsel eines Ausschnitts (z. B. 60–100 s) von Hand mit Start und Ende markieren, um den Detektor später daran zu messen.

### Phase 2: Analyse-Prototyp (Python)
- [ ] Basis-Skript schreiben, das nur die Keyframes ausliest (`ffmpeg -skip_frame nokey` per Pipe, oder OpenCV/PyAV mit Keyframe-Filter) und so 2 FPS erhält.
- [ ] Polygone für die beiden Spielerzonen auf dem Hallenboden festlegen (Tisch liegt diagonal im Bild).
- [ ] `YOLOv8n-pose` (über `ultralytics`) einbinden und testen, ob Spieler beider Seiten zuverlässig erkannt und ihre Haltung (Bereitschaftsstellung vs. aufrecht) unterschieden wird. Fußpunkt-Filter gegen Personen im Hintergrund.
- [ ] Ausgabe der erkannten Roh-Zeitstempel in der Konsole prüfen.

### Phase 3: Logik & Glättung
- [ ] State Machine implementieren (Mindestdauer für Ballwechsel, maximale Lücke zum Zusammenführen, Vor-/Nachlaufpuffer).
- [ ] Keyframe-Liste aus `ffprobe` in Python einlesen und die Snapping-Funktion (Runden auf Keyframes) implementieren.

### Phase 4: Automatischer Schnitt
- [ ] FFmpeg-Befehle aus Python heraus (via `subprocess`) generieren und ausführen.
- [ ] Einzelne Clips über den FFmpeg-Concat-Demuxer zu einem finalen Highlight-Video zusammenfügen.
- [ ] Ergebnis am Testvideo auf Schnittgenauigkeit und Audio-Synchronität prüfen.

### Phase 5: Feintuning (Optional)
- [ ] Schwellenwerte (Puffer, Mindestdauer) anhand eines kompletten Spiels optimieren.
- [ ] Falls nötig: Audio-Analyse als zweiten Indikator hinzuschalten (Hybrid-Ansatz).