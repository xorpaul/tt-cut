# Changelog

All notable changes to this project are documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `ttcut.py`: cuts static-camera table tennis recordings down to the rallies.
  - `analyze` decodes only the keyframes (every 0.5 s on the Canon EOS R5 C), runs YOLOv8n-pose and marks a keyframe as rally when every table side has a player in its zone (`zones.json`, polygons with foot point) in ready stance (knee angle).
  - `segments` smooths the phases (merge gaps, drop short ones, padding) and snaps them to keyframes; pauses longer than `--set-gap` split the sets.
  - `cut` / `run` cut with ffmpeg stream copy and join all videos into one file with one chapter per set and an optional `--title`.
  - `preview` draws zones, skeletons, foot points and knee angles on one frame for tuning.
  - `label` / `eval` write a label proposal to correct by hand and measure the cut against it.
  - `from-edit` derives labels from a hand-made edit of the same raw videos (image correlation, scoreboard area masked) and reads the point sequence from the edit's burnt-in scoreboard into a match file.
  - `--expect` checks the detected rallies per set against the real set scores; `run --dry-run` analyzes and checks without cutting.
  - `--device` / `--hwaccel` / `--encoder`: pose model, decoding and encoding on an NVIDIA GPU (CUDA, NVDEC, NVENC).
  - Progress with fps, realtime factor and ETA over all videos and the live rally count and score of the current set; `--events` prints them as JSON lines.
  - Debug logs next to the output: `<name>.debug.log` for humans and `<name>.debug.jsonl` (parameters, environment, every keyframe, sets, check, ffmpeg errors, tracebacks) for tools and AI.
- `scoreboard.py`: table tennis rules (11 points, 2 ahead, serve order, game and match point, best of) and scoreboard rendering in the style of tabletennis_scoreboard_obs, burnt in with `--scoreboard MATCH.json`.
- `report.py`: reads a click-tt Spielbericht from mytischtennis.de (teams, date, players and set scores per match).
- `gui.py` and `start_gui.bat`: tkinter window for Windows with video list, match type (league match from a click-tt report, Firmenrunde Karlsruhe, tournament / club championship / free game), names, set scores, scoreboard, hardware detection, progress bars, live score, table of all sets and buttons for the debug logs and a compact AI summary.
- `projektkonzept_tischtennis_auto_cut.md`, README, `zones.json`, `match.example.json`.
- Learned detector per camera position: `analyze` stores all poses in `<video>.ttcut.poses.json`; `learn` fits a logistic regression on pose features (head height, torso, knee, elbow, wrist, movement of each side's player, combined over both body sides) from labelled videos, picks threshold and smoothing by cross-validation and, with `--expect`, by the number of points of the other sets; `--detector` uses it in `run`, `cut`, `segments`, `eval` and `label`.
- GUI: detector file, zones file chooser and "Aus Handschnitt lernen…" (from-edit, analysis and learn in one go).
- `zones.seitlich.json` and `detector.seitlich.json` for a camera behind the side of the table, where the table hides the far player's legs (trained on one hand-cut set).
- `"ready_sides": "any"` in the zones file: one player in ready stance is enough.
- Windows: ffmpeg and other child processes no longer open console windows when ttcut is started from the GUI.
- GUI comfort features, ported and reworked from a Gemini variant: dark mode, ffmpeg folder (also used for ttcut; winget installation found automatically), banner with "Pakete jetzt installieren" when Python packages are missing, video preview (three frames per video), "Zonen zeigen" (zones of the zones file or the detector with the pose model on the middle frame), league browser ("Runde durchsuchen…": all played games of a click-tt group, searchable, cached for a day, picks report, game, names and set scores), device names with icons on Windows, version (git describe) in the window title.
- `review` and "Schnitt prüfen…" in the GUI: correct the detected rallies in the browser on the original video (local page, small video copies, timeline, keys, list of doubtful places); `--reviewed` cuts the corrected rallies.
- GUI: the window is as high as its contents but never higher than the screen; the start buttons stay visible at the bottom and the settings scroll when there is not enough room.
- Scoreboard burn-in without typing the points: an empty point sequence is taken from the scoreboard read in the hall; the first server is chosen by name and has to be chosen again for every new match.
- The scoreboard in the hall is found automatically (`review --find-board`, checkbox in the GUI, on by default): two numbers side by side that change during the video, accepted only when they read like a set.
- Scoreboard in the hall: follows a board that is pushed during the set; the board counts when the match report has another result (said on the review page and in the log); a result is no longer bent to the report. When a mark holds the whole board and not just the numbers, the numbers are searched. Readings of older versions, also "not found", are redone.
- Sound: `--audio mono|left|right` puts the same sound on both sides when one channel is much louder, `--volume low|medium|high` sets the loudness, `--denoise` reduces noise and rumble; in the GUI next to "Ton". The video is still copied.
- Scoreboard: the square next to the name fades from the main colour of the jersey to black; the GUI has a colour field per player, until now it always used the default colours.
- YouTube title and description for league matches ("YouTube…" in the GUI, `report.py --youtube`): teams, players with QTTR, league and date. The QTTR is the one of the match day when it can be known, otherwise the one from the line-up of the half season; the window says which.
- `youtube.py`: uploads the finished video as a private video with title and description (own Google Cloud project needed, see README); the GUI offers it after burning in the scoreboard of a league match, and at any time for any video file, also after a restart.
- Score without a hall scoreboard: if a recording begins in the middle of a set, the score can be typed in the browser before the first rally.
- The note about a missing rally points to the place where it was probably served.
- Jersey colours for the scoreboard are read from the video (`--auto-colors`, on by default in the GUI, singles only); a colour chosen by hand switches this off.
- More colour and contrast against a grey veil: `--saturation`, `--contrast` (percent, only while burning in the scoreboard, which itself stays unchanged); in the GUI as sliders in the preview.
- Logo: `--logo`, `--logo-height`, `--logo-pos` burn a picture into a corner of the video, with or without the scoreboard; in the GUI with size and corner in the preview. The channel logo `stehtischtennis.png` is the default.
- GUI: menu "Debug" with the debug logs and a new speed test (`speedtest.py`, also next to "GPU erkennen"): measures decoding, H.264, HEVC and the scoreboard burn-in on some seconds of the video, shows the load of the graphics card and says what is slow.
- Scoreboard: width and height are always even, whatever size is chosen.
- GUI: scoreboard preview on a frame from anywhere in the video, with the size in percent of the video width, the corner, and the jersey colours picked by clicking on the jersey.
- GUI: labels tell the burnt-in scoreboard ("Einblenden") from the scoreboard in the hall.
- GUI: progress and remaining time move again while cutting and burning in (messages were lost behind a text without line end); joining the clips and finishing the file are shown too, the remaining time follows the current speed, and the temporary file is written once instead of twice.
- Cutting checks the free disk space first, says so when the disk is full, needs a third less space for the burn-in, and the GUI removes the temporary files of a cancelled run (they stayed behind on Windows, about 30 GB each).
- Scoreboard burn-in with an NVENC encoder keeps the frames on the graphics card (NVDEC, `overlay_cuda`, NVENC) and uses the faster preset p3; tried for one second first, falls back to the overlay on the CPU. Scoreboard colours are converted with BT.709.
- Scoreboard search: the size of the numbers is fitted after the place is found, so that a set is also read without help from another one; the reported result is used only to add points that are hidden or hardly visible, and only if it fits the pictures.
- Review: moving dots while the scoreboard is searched or read.
- Review: points turned late on the scoreboard no longer cause false hints; hints the board has settled are dropped.
- Review: speed menu with 1×, 1.5×, 2×, 2.5× and 3×, opens on mouse over. GUI: corner of the burnt-in scoreboard in words.
- League browser: field for a player's name that colours all their games, with "Nächstes Spiel ▼" and "nur diese Spiele zeigen"; the name is shared with the filter in the main window and saved.
- `board.py` and "Tafel markieren…" on the review page: reads a flip scoreboard standing in the picture, also when it is hidden part of the time, shows the score on the timeline and lists rallies without a point and points without a rally.
- `improve` also tries the current detector with only its padding adjusted to the corrections, and ignores deviations up to 0.5 s when comparing.
- Review: the video copies are 1080p with up to 60 fps (was 540p, 30 fps); older copies are replaced.
- Review: key `L` marks a let serve (Netzangabe): left out of the cut and the point count, still a rally for learning.
- `improve` and "Modell verbessern": train on all checked videos of a camera position; missing play counts double, and the new detector is only kept if it beats the current one on videos it was not trained on.
- `run` and `cut` keep everything after the last rally of the last video, e.g. the handshake (`--trim-end` or the GUI checkbox turns it off).
- GUI: "Puffer oben auch mit Modell verwenden" passes the padding fields together with a detector.
- `preview --detector` shows the zones stored in a detector; without `--at` the frame is taken from the middle of the video.
- `points.py`, `ttcut.py points` and `--guess-points`: works out the score without a scoreboard in the picture from the serving side of every rally, the changes of ends (jerseys, also in doubles) and the rules; finds let serves and missed rallies, compares the change of ends at 5 points in the deciding set with the calculated score, divides blocks with several rallies (players who go on quickly) where a serve is seen, without changing the cut, and lists what does not add up, also a reported result that does not match the video. Who won a rally is only a guess.
- Review: shows the guessed score and winner of every rally, key `G` gives the point to the other player; hints at blocks in which several serves are seen. GUI: checkbox to guess the points, off by default.
- GUI: percent and remaining time of analysis, cutting, burning in and the YouTube upload in the window title, so they can be seen in the taskbar.
- Review: the score at the current moment in large figures below the video. It can be corrected there with + and -, points are given with the keys `1` and `2`; what was seen before stays as it is. Rallies have the jersey colour of the player who got the point.
- Review: button "Keine Tafel im Bild: Suche abbrechen" ends the search for a scoreboard at once, in all videos of the match.
- "Schnitt prüfen…": set where a set begins, or that none begins there (`W` or the button below the video), when pauses and changes of ends did not tell. It counts for the score, the scoreboard and the cut, and the timeline marks the starts of the sets.
- `ball.py`: follows the ball to see who won a rally, when the score is guessed: the player on whose half of the table it bounced last loses the rally. The table is found by its lines and the net, for a camera behind one of the corners of the table, and checked with the ball (it has to bounce on one half after the other). It runs in the background of "Schnitt prüfen…" and before cutting, with percent and remaining time, can be cancelled (what is done counts), and its result is kept in `<video>.ttcut.ball.json`; only rallies that were added or moved are looked at again. Decoded on the graphics card with `--hwaccel cuda`; what the card cannot read is read by the processor, and what cannot be read at all is tried again next time. Needs a video with about 60 frames per second, otherwise the winners are guessed from the poses as before. `--no-ball` or the checkbox in the GUI turns it off; `python ball.py VIDEO` draws the table and the bounces it found.
- Sound: `--dehum` or "Brummen entfernen" in the GUI takes away hum below 80 Hz (ventilation, motors) and leaves the high tones as they are.
- GUI: "YouTube…" with title, description and upload also for Firmenrunde, tournaments and free matches; the title is made of event, round and players.
- GUI: the details of a match (kind, report, event, names, sides, colours, set scores, first server, points) are kept next to its videos in `<video>.ttcut.game.json` and are there again when the video is added to an empty list.
- GUI: the progress bars are blue while something is going on and turn green when everything is done, also for the YouTube upload.
- Debug logs: a summary at the end with size, length and bit rate of the originals and the result, duration, MB/s, fps and load of processor and NVIDIA card for every step (burning in also per set), how long the sound alone takes, and the whole duration.
- White balance for the burnt-in video: sliders "Wärme" and "Tönung" in the preview, or a click on something white or grey (`--warmth`, `--tint`). It is kept with the details of the match.
- `thumbnail.py` and "Erstellen…" in the YouTube window: thumbnail in the style of the channel from a frame of the original videos, with event or teams, round and players with QTTR. The frames around the serve of every rally are offered to choose from; texts can be changed, the picture can be enlarged and moved with the mouse, and areas such as a scoreboard can be made unreadable. It is set with the upload (`youtube.py --thumbnail`). "Vorschaubild…" in the main window only makes the picture and saves it, for videos that are on YouTube already.
- YouTube upload: the video can be added to a playlist of the channel. The wider permission this needs is only asked for when the playlists are loaded for the first time.
- `testen.md`: how the score, the ball and the models are tested on whole matches.
- Match type "Sommer Team Cup" in the GUI: "Runde durchsuchen…" finds the matches of a player in the groups of an association on mytischtennis.de and takes over report, game, names and set scores; also title, description and QTTR for YouTube. `report.py` reads these reports too. The site allows 360 requests in 30 minutes, so the search loads as little as possible, keeps what it has and says when it can go on.
- YouTube: "Nur Vorschaubild setzen…" (`youtube.py --set-thumbnail LINK`) sets the thumbnail of a video that is on YouTube already, without uploading it again.
- The scoreboard in the hall may show several sets in one video. Which rally is which point and who has the left number is worked out together with the rallies and the reported result; the review page asks when it stays unclear in the deciding set.
- YouTube upload: the current speed in MB/s, and next to it a field to limit it (`youtube.py --limit`). The limit can be changed during the upload. Progress is shown twice a second instead of every 32 MB, the remaining time follows the current speed, and "Abbrechen" works at once.
- GUI: date of the match for Firmenrunde, tournaments and free matches, proposed from the recording date in the first video; it is the last line of the YouTube description.
- GUI: the QTTR values of league matches and the Sommer Team Cup are in the main window too, right after loading the report; the log says where they are from or why they are missing.
- GUI: fields for the QTTR values next to the players for Firmenrunde, tournaments and free matches. They go into title, description and thumbnail (doubles: only the description) and are remembered for each player until the next day with new values.

- Scoreboard in the hall: besides the Donic board (green and red points, the sets between them) two kinds with white digits are read, also by the automatic search: the black JOOLA board (narrow points far apart, the sets between them) and the green JOOLA board (points side by side, the sets outside, square digits). Which kind it is, ttcut finds out itself.

### Changed

- An existing output file is no longer overwritten without a word: the GUI and, in a terminal, `run` and `cut` ask first, before the analysis begins. Without a terminal they stop; `--force` overwrites without asking. One of the original videos as output file is always refused.
- YouTube title of matches without a report in the style of the channel: "Vereinsmeisterschaft Neureut: Finale Imran (1710) - Schmidt (1609)", last names only; the players of a doubles pair share one line in the description.
- Reading a scoreboard is about six times as fast.
- GUI: the output file is reset to `schnitt.mp4` in the folder of the first video whenever videos are added to an empty list, and the file chooser opens in the folder of the videos. It is no longer kept with the details of the match.
- Score without a scoreboard: the sets are divided by the changes of ends also when the last sets are in another video, and the camera may stand at the other end of the table there. Before, the names were swapped in such a video.
- Review: the browser plays the original video at once. A small copy is made only with the button "Kleine Kopie erstellen", for videos the browser cannot play, and in the background to read a scoreboard.
- Review: while the copy for the browser is made, the page shows frames per second, speed and remaining time, also for all videos together.
- Review: the copy for the browser is made on the NVIDIA card when `cuda` or an NVENC encoder is chosen (decoding, scaling and encoding), before only the decoding was. Without a card it takes about half the time for 1080p and two thirds for 4K, with 30 instead of 60 frames per second.
- When there are as many set scores as videos, every video is one set (the long pause at the change of ends in the deciding set no longer splits it).
- `run` analyses videos again whose analysis has no pose file yet.
- `from-edit` writes no label file for source videos that are not in the edit.
- Sound: noise reduction has two levels, `--denoise light` and `--denoise strong` (as before, also without a value), because it costs high tones; in the GUI "Rauschen mindern" is a choice now.
- Default padding is `--pre 0.5` / `--post 2.0` (was 1.0 / 1.0), measured against a hand-made edit: rallies there end about 2 s later than detected.

### Fixed

- Scoreboard in the hall: a board that stands at an angle to the camera was read from the upper half of its digits, because the search only knew numbers of their full width (two sets of 9:11 and 11:9 became three sets with 17 of 71 scores right, and the board was left out). The search and a mark set by hand now try several sizes and narrower numbers, fit the best ones closely and take the place where both numbers change the most. A mark may be much too small or too large. Boards read before are read again.
- Scoreboard in the hall: a set that was over could get one more point if another set of the match ended like that (11:4 became 11:5).
- Scoreboard in the hall: a video with some of the sets of a match, not one and not all, never matched the reported results, so the whole picture was searched again after every reading.
- Score on the burnt-in scoreboard: a set read from the board in the hall was estimated all the same (with `--guess-points`) when one rally was missing or too many, or when the reported result was a little different so that the player on the left was not clear. Now the board counts, and the log names the differences.
- Scoreboard in the hall: a board with white digits, or with the sets outside, was read wrongly (a doubles with 11:6, 9:11, 11:6 became 4:11 and 4:1) and the wrong score was accepted. Boards read by an older version are read again.
- Scoreboard in the hall: turning the cards back after a set could add a point that was never played. A place where only one of the two numbers changes (a set next to the points) or where the numbers go up faster than anyone can play is refused.
- Review: very rarely the score was not worked out at the start ("partially initialized module 'typing'"), because two threads loaded their modules at the same moment.
- Scoreboard in the hall: a mark around the whole board instead of only the numbers was read wrongly and not noticed, because a wrong reading was good enough to stop the search for the numbers. Now the numbers are always searched in and around the mark, and a place that does not look like digits is refused. Boards read before are read again when "Schnitt prüfen…" is opened.
- A point can no longer be decided against the scoreboard: the board counts more than winners set with `G`, `1` or `2` and more than scores that were only seen. The contradicting entry is listed, and only a score typed with `+` and `−` corrects the board. When the board was hidden while both players scored, only the order of these points is left to the estimate.
- When cutting, a scoreboard that was read but does not fit the rallies, or was read by an older version, is named in the log. Before, it was left out without a word.
- YouTube: whether the thumbnail was set is said in the window and in the log, a refusal opens a message with the reason. Errors that pass (the new video is not known yet, server errors) are tried again. The question before the upload says when there is no thumbnail. A thumbnail saved with the button in the main window is now taken over into the YouTube window; before, its field stayed empty there and the video went up without it.
- Review: a score typed in or confirmed for a rally that was deleted later was given to the rally before it and shifted the points of the set. Now it counts as the score before the next rally.
- `segments --expect` crashed.
- `from-edit` could not read the burnt-in scoreboard of 1080p videos (odd crop size).
- An analysis without decoded frames stops with a message instead of a traceback.
- Scoreboard burn-in with estimated points: when the changes of ends divided the match into as many sets as the pauses but at other places, chapters began at the wrong set, the first rally of a set showed the old score or the wrong number of sets won, and the log said for most rallies that they are missing in the cut.
- Review page: a scoreboard that was read for a video with several sets switched the estimated score and its buttons off, although it had been read as one single set, and listed dozens of places with "vielleicht fehlt hier ein Ballwechsel". A board that does not fit the rallies no longer counts and no longer asks to be marked again.
- League browser: when mytischtennis.de took no more requests, the matches not loaded yet stayed empty for a day.
- YouTube: a Google project without quota for thumbnails ("exceeded your quota") is no longer explained with an unconfirmed channel. ttcut then opens YouTube Studio and the folder of the thumbnail and copies its path, so that it can be set there by hand.
