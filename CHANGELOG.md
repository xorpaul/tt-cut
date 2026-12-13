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

### Changed

- Default padding is `--pre 0.5` / `--post 2.0` (was 1.0 / 1.0), measured against a hand-made edit: rallies there end about 2 s later than detected.
