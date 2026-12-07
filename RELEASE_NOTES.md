Local video/audio to text for Windows 10/11 (64-bit). Everything runs on your computer.

## Download

- **`tscbr.exe`**: one file, put it anywhere and double-click. Takes a few seconds to open.
- **`tscbr-win64-folder.zip`**: the same program as a folder; unzip and run `tscbr.exe` inside. Opens faster.

The program is not code-signed. If Windows shows "Windows protected your PC", choose **More info**, then **Run anyway**.

## What it does

- Drop a video or audio file on the window, or browse for one. Video is reduced to its audio track first.
- Writes plain text to `output.txt` next to the input by default; choose any other path, or an `.srt` name for subtitles.
- Progress bar with time remaining. Stop at any point, or lose power, and **Resume** continues from the last finished passage.
- Two engines: Whisper (through faster-whisper, about 99 languages) and NVIDIA Parakeet TDT v3 as a backup (25 European languages).
- The chosen model is downloaded once on first use (75 MB to 3.1 GB depending on the model), then works offline.

See the [README](https://github.com/zhachu16/tscbr#readme) for details.
