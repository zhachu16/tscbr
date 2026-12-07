# tscbr

A small Windows program that turns a video or audio file into text, entirely on your own computer. Nothing is uploaded.

![The tscbr window](docs/screenshot.png)

## Download

Get it from the [latest release](https://github.com/zhachu16/tscbr/releases/latest). Two forms of the same program:

| File | What it is |
|---|---|
| `tscbr.exe` | One file. Put it anywhere and double-click. Takes a few seconds to open, because it unpacks itself each time. |
| `tscbr-win64-folder.zip` | Unzip and run `tscbr.exe` inside the folder. Opens faster. |

Windows 10 or 11, 64-bit. No installer, no Python needed. The program is not code-signed, so the first time Windows may show "Windows protected your PC": choose **More info**, then **Run anyway**.

## Use

1. Drop a video or audio file on the window, or click the drop area to browse.
2. **Save to** is where the text goes. It defaults to `output.txt` next to the input file. Give the name an `.srt` ending to get subtitles instead of plain text.
3. Pick a **Model** and press **Start**.

The first time you use a model it is downloaded once (the progress bar shows it) and kept on the computer. After that no internet connection is needed.

Almost any format works: mp4, mkv, mov, avi, webm, mp3, wav, m4a, flac, ogg and more. For a video, only the audio track is read; it is copied to a temporary 16 kHz mono file and the picture is never decoded. Tick **Keep extracted audio** to keep that file as a `.wav` next to the transcript.

## Models

| Model | Download | Notes |
|---|---|---|
| Whisper tiny | about 75 MB | Fastest, roughest |
| Whisper base | about 145 MB | Fast |
| Whisper small (default) | about 485 MB | Good balance |
| Whisper medium | about 1.5 GB | More accurate, slow |
| Whisper large-v3-turbo | about 1.6 GB | Accurate |
| Whisper large-v3 | about 3.1 GB | Most accurate, slowest |
| Parakeet TDT v3 | about 670 MB | The backup engine |

There are two independent engines, so one can stand in for the other:

- **Whisper** (OpenAI's model, run by [faster-whisper](https://github.com/SYSTRAN/faster-whisper)). About 99 languages. Leave **Language** on **Auto-detect**, or pick the language from the list if detection guesses wrong.
- **Parakeet TDT 0.6B v3** (NVIDIA's model, run by [onnx-asr](https://github.com/istupakov/onnx-asr)). Fast and accurate, but only for these 25 languages: Bulgarian, Croatian, Czech, Danish, Dutch, English, Estonian, Finnish, French, German, Greek, Hungarian, Italian, Latvian, Lithuanian, Maltese, Polish, Portuguese, Romanian, Russian, Slovak, Slovenian, Spanish, Swedish and Ukrainian. It detects the language itself.

Everything runs on the processor; no graphics card is used.

## Stopping and resuming

Each finished passage is written to the output file straight away, and the position is recorded in a small file next to it (`output.txt.resume.json`). If you press **Stop**, close the window, or the computer loses power, open the same input and output again: the button reads **Resume** and continues from the last finished passage. **Start over** discards the saved progress instead.

You can resume with a different model, for example to finish with the backup engine. The resume file is deleted when the transcript is complete. An interrupted model download also continues where it stopped.

## Where things are kept

| What | Where |
|---|---|
| Models | `%LOCALAPPDATA%\tscbr\models`, or a `models` folder next to `tscbr.exe` if you create one |
| Settings and log | `%LOCALAPPDATA%\tscbr` |
| Temporary audio | `%TEMP%\tscbr`, removed when a transcript is finished |

To use the program on a computer without internet, run it once on a connected computer, then copy the `models` folder next to `tscbr.exe` on the other one.

If huggingface.co is not reachable from your network, set the environment variable `HF_ENDPOINT` to a mirror before starting the program.

## Command line

The same program runs without the window:

```bash
tscbr.exe --cli lecture.mp4 -o lecture.txt --model small --language en --timestamps --log run.log
```

Options: `--model`, `--language`, `--timestamps`, `--keep-audio`, `--restart` (ignore saved progress), `--log FILE`. The exit code is 0 when the transcript is complete. Because the program has no console window, messages go to the `--log` file.

## Build from source

Python 3.12 on Windows:

```bash
pip install -r requirements.txt -r requirements-build.txt
```

```bash
python main.py
```

```bash
pyinstaller --noconfirm tscbr.spec
```

The last command writes the folder version to `dist\tscbr`. Set `TSCBR_ONEFILE=1` first to get the single `dist\tscbr.exe`.

Every push is built and tested on Windows by GitHub Actions (`.github/workflows/build.yml`): unit tests, then the packaged program transcribes a spoken sample with both engines, including an interrupted and resumed run. To publish a release, open **Actions**, choose **build**, press **Run workflow** and tick **Publish as a GitHub release**: once the tests pass, the two download files are published under the version number in `tscbr/__init__.py`. Pushing a tag such as `v1.0.1` (matching that version) does the same.

## Third-party software

The download bundles faster-whisper, CTranslate2, ONNX Runtime, onnx-asr, tokenizers, NumPy and tkinterdnd2 (MIT or BSD style licences), and PyAV with its FFmpeg libraries, which include GPL-licensed components. Models are downloaded from Hugging Face: Whisper (MIT), Parakeet TDT 0.6B v3 (CC BY 4.0) and Silero VAD (MIT).
