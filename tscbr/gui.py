"""The window: choose a file, choose where the text goes, watch it happen."""

from __future__ import annotations

import json
import logging
import os
import queue
import subprocess
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Optional

from . import core, engines

log = logging.getLogger("tscbr")

TITLE = "tscbr"
MEDIA_TYPES = (
    "*.mp4 *.mkv *.mov *.avi *.webm *.m4v *.wmv *.flv *.ts *.mts *.mpg *.mpeg *.3gp "
    "*.mp3 *.wav *.m4a *.aac *.flac *.ogg *.oga *.opus *.wma *.aiff *.aif *.amr"
)
AUTO = "Auto-detect"
# Every language the Whisper models were trained on, by ISO code.
LANGUAGES = {
    "af": "Afrikaans", "am": "Amharic", "ar": "Arabic", "as": "Assamese", "az": "Azerbaijani", "ba": "Bashkir",
    "be": "Belarusian", "bg": "Bulgarian", "bn": "Bengali", "bo": "Tibetan", "br": "Breton", "bs": "Bosnian",
    "ca": "Catalan", "cs": "Czech", "cy": "Welsh", "da": "Danish", "de": "German", "el": "Greek", "en": "English",
    "es": "Spanish", "et": "Estonian", "eu": "Basque", "fa": "Persian", "fi": "Finnish", "fo": "Faroese",
    "fr": "French", "gl": "Galician", "gu": "Gujarati", "ha": "Hausa", "haw": "Hawaiian", "he": "Hebrew",
    "hi": "Hindi", "hr": "Croatian", "ht": "Haitian Creole", "hu": "Hungarian", "hy": "Armenian", "id": "Indonesian",
    "is": "Icelandic", "it": "Italian", "ja": "Japanese", "jw": "Javanese", "ka": "Georgian", "kk": "Kazakh",
    "km": "Khmer", "kn": "Kannada", "ko": "Korean", "la": "Latin", "lb": "Luxembourgish", "ln": "Lingala",
    "lo": "Lao", "lt": "Lithuanian", "lv": "Latvian", "mg": "Malagasy", "mi": "Maori", "mk": "Macedonian",
    "ml": "Malayalam", "mn": "Mongolian", "mr": "Marathi", "ms": "Malay", "mt": "Maltese", "my": "Burmese",
    "ne": "Nepali", "nl": "Dutch", "nn": "Norwegian Nynorsk", "no": "Norwegian", "oc": "Occitan", "pa": "Punjabi",
    "pl": "Polish", "ps": "Pashto", "pt": "Portuguese", "ro": "Romanian", "ru": "Russian", "sa": "Sanskrit",
    "sd": "Sindhi", "si": "Sinhala", "sk": "Slovak", "sl": "Slovenian", "sn": "Shona", "so": "Somali",
    "sq": "Albanian", "sr": "Serbian", "su": "Sundanese", "sv": "Swedish", "sw": "Swahili", "ta": "Tamil",
    "te": "Telugu", "tg": "Tajik", "th": "Thai", "tk": "Turkmen", "tl": "Tagalog", "tr": "Turkish", "tt": "Tatar",
    "uk": "Ukrainian", "ur": "Urdu", "uz": "Uzbek", "vi": "Vietnamese", "yi": "Yiddish", "yo": "Yoruba",
    "zh": "Chinese",
}


def _settings_path() -> str:
    return os.path.join(core.app_dir(), "settings.json")


def _load_settings() -> dict:
    try:
        with open(_settings_path(), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _keep_awake(on: bool) -> None:
    """Stop Windows from going to sleep in the middle of a long transcription."""
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)
        except Exception:
            pass


def _size_text(n: int) -> str:
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{max(n / 1e3, 0.1):.1f} kB"


class App:
    def __init__(self, root: tk.Tk, dnd: bool, initial_file: Optional[str] = None):
        self.root = root
        self.dnd = dnd
        self.events: queue.Queue = queue.Queue()
        self.cancel = threading.Event()
        self.worker: Optional[threading.Thread] = None
        self.engine = None  # (model key, engine) of the model currently in memory
        self.input = ""
        self.auto_output = True  # the output path still follows the input folder
        self.result: Optional[str] = None
        self._bar_mode = "determinate"
        settings = _load_settings()

        root.title(TITLE)
        scale = root.winfo_fpixels("1i") / 96
        px = lambda n: round(n * scale)  # noqa: E731
        outer = ttk.Frame(root, padding=px(14))
        outer.grid(sticky="nsew")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        outer.columnconfigure(1, weight=1)
        gap = {"pady": (px(10), 0)}

        self.drop_hint = ("Drop a video or audio file here\nor click to browse") if dnd else "Click to choose a video or audio file"
        self.drop = tk.Label(
            outer, text=self.drop_hint, justify="center", relief="groove", borderwidth=2,
            background="#f3f5f8", foreground="#2b2f36", cursor="hand2", wraplength=px(500),
        )
        self.drop.grid(row=0, column=0, columnspan=3, sticky="ew", ipady=px(22))
        self.drop.bind("<Button-1>", lambda e: self.browse_input())

        ttk.Label(outer, text="Save to").grid(row=1, column=0, sticky="w", **gap)
        self.output_var = tk.StringVar(value="output.txt")
        self.output_entry = ttk.Entry(outer, textvariable=self.output_var)
        self.output_entry.grid(row=1, column=1, sticky="ew", padx=px(8), **gap)
        self.output_entry.bind("<KeyRelease>", self._output_typed)
        self.output_button = ttk.Button(outer, text="Browse…", command=self.browse_output)
        self.output_button.grid(row=1, column=2, sticky="e", **gap)

        ttk.Label(outer, text="Model").grid(row=2, column=0, sticky="w", **gap)
        keys = [m.key for m in engines.MODELS]
        chosen = settings.get("model") if settings.get("model") in keys else engines.DEFAULT_MODEL
        self.model_box = ttk.Combobox(outer, state="readonly", values=[m.label for m in engines.MODELS])
        self.model_box.current(keys.index(chosen))
        self.model_box.grid(row=2, column=1, columnspan=2, sticky="ew", padx=(px(8), 0), **gap)
        self.model_box.bind("<<ComboboxSelected>>", lambda e: self._model_changed())

        ttk.Label(outer, text="Language").grid(row=3, column=0, sticky="w", **gap)
        options = ttk.Frame(outer)
        options.grid(row=3, column=1, columnspan=2, sticky="ew", padx=(px(8), 0), **gap)
        names = sorted(LANGUAGES.items(), key=lambda item: item[1])
        self.language_codes = [None] + [code for code, name in names]
        self.language_box = ttk.Combobox(
            options, state="readonly", width=19, values=[AUTO] + [f"{name} ({code})" for code, name in names]
        )
        saved = settings.get("language")
        self.language_box.current(self.language_codes.index(saved) if saved in LANGUAGES else 0)
        self.language_box.pack(side="left")
        self.timestamps_var = tk.BooleanVar(value=bool(settings.get("timestamps")))
        self.timestamps_box = ttk.Checkbutton(options, text="Timestamps", variable=self.timestamps_var, command=self._refresh)
        self.timestamps_box.pack(side="left", padx=(px(18), 0))
        self.keep_audio_var = tk.BooleanVar(value=bool(settings.get("keep_audio")))
        self.keep_audio_box = ttk.Checkbutton(options, text="Keep extracted audio", variable=self.keep_audio_var)
        self.keep_audio_box.pack(side="left", padx=(px(18), 0))

        self.bar = ttk.Progressbar(outer, maximum=1000)
        self.bar.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(px(16), 0))
        self.status_var = tk.StringVar(value="Ready.")
        self.status = ttk.Label(outer, textvariable=self.status_var, wraplength=px(520), justify="left")
        self.status.grid(row=5, column=0, columnspan=3, sticky="ew", pady=(px(6), 0))

        buttons = ttk.Frame(outer)
        buttons.grid(row=6, column=0, columnspan=3, sticky="e", pady=(px(12), 0))
        self.open_button = ttk.Button(buttons, text="Open output", command=self.open_output, state="disabled")
        self.open_button.pack(side="left")
        self.restart_button = ttk.Button(buttons, text="Start over", command=lambda: self.start(resume=False))
        self.start_button = ttk.Button(buttons, text="Start", command=self.start_or_stop, default="active")
        self.start_button.pack(side="right", padx=(px(8), 0))
        self._restart_pack = {"side": "right", "padx": (px(8), 0)}

        self.locked = [self.output_entry, self.output_button, self.model_box, self.language_box,
                       self.timestamps_box, self.keep_audio_box]

        if dnd:
            from tkinterdnd2 import DND_FILES

            # `outer` fills the window, so a drop anywhere lands on it or on the drop zone.
            for widget in (outer, self.drop):
                widget.drop_target_register(DND_FILES)
                widget.dnd_bind("<<Drop>>", self._dropped)

        root.protocol("WM_DELETE_WINDOW", self.close)
        root.update_idletasks()
        root.minsize(max(px(560), root.winfo_reqwidth()), root.winfo_reqheight())
        root.resizable(True, False)
        self._model_changed()
        if initial_file:
            self.set_input(initial_file)
        self.root.after(80, self._poll)

    # ------------------------------------------------------------ choosing

    def browse_input(self) -> None:
        if self.worker:
            return
        path = filedialog.askopenfilename(
            parent=self.root, title="Choose a video or audio file",
            initialdir=os.path.dirname(self.input) or None,
            filetypes=[("Video and audio", MEDIA_TYPES), ("All files", "*.*")],
        )
        if path:
            self.set_input(path)

    def _dropped(self, event):
        if not self.worker:
            paths = [p for p in self.root.tk.splitlist(event.data) if os.path.isfile(p)]
            if paths:
                self.set_input(paths[0])
                if len(paths) > 1:
                    self.status_var.set(f"One file at a time: using {os.path.basename(paths[0])}.")
            else:
                self.status_var.set("Drop a single video or audio file, not a folder.")
        return event.action

    def set_input(self, path: str) -> None:
        path = os.path.abspath(path)
        if not os.path.isfile(path):
            self.status_var.set(f"Not a file: {path}")
            return
        self.input = path
        self.drop.config(text=f"{os.path.basename(path)}\n{_size_text(os.path.getsize(path))}   ·   click or drop to change")
        if self.auto_output:
            self.output_var.set(os.path.join(os.path.dirname(path), "output.txt"))
        self.bar["value"] = 0
        self.status_var.set("Ready.")
        self._refresh()

    def browse_output(self) -> None:
        current = self._output_path()
        path = filedialog.asksaveasfilename(
            parent=self.root, title="Save transcript as", confirmoverwrite=False,
            initialdir=os.path.dirname(current) if current else None,
            initialfile=os.path.basename(current) if current else "output.txt",
            defaultextension=".txt",
            filetypes=[("Text", "*.txt"), ("Subtitles", "*.srt")],
        )
        if path:
            self.auto_output = False
            self.output_var.set(os.path.normpath(path))
            self._refresh()

    def _output_typed(self, event=None) -> None:
        self.auto_output = False
        self._refresh()

    def _output_path(self) -> str:
        out = self.output_var.get().strip().strip('"') or "output.txt"
        if not os.path.isabs(out) and self.input:
            out = os.path.join(os.path.dirname(self.input), out)
        if os.path.isdir(out):
            out = os.path.join(out, "output.txt")
        elif not os.path.splitext(out)[1]:
            out += ".txt"
        return os.path.normpath(out)

    def _model(self) -> engines.Model:
        return engines.MODELS[max(self.model_box.current(), 0)]

    def _job(self) -> Optional[core.Job]:
        if not self.input or not os.path.isfile(self.input):
            return None
        return core.Job(
            input=self.input, output=self._output_path(), model=self._model().key,
            language=self._language() if self._model().engine == "whisper" else None,
            timestamps=self.timestamps_var.get(), keep_audio=self.keep_audio_var.get(),
        )

    def _language(self) -> Optional[str]:
        return self.language_codes[max(self.language_box.current(), 0)]

    def _model_changed(self) -> None:
        # The backup engine detects the language itself.
        whisper = self._model().engine == "whisper"
        self.language_box.config(state="readonly" if whisper else "disabled")
        self._refresh()

    def _refresh(self) -> None:
        """Offer to resume when this input/output pair has saved progress."""
        if self.worker:
            return
        job = self._job()
        state = core.load_state(job) if job else None
        if state:
            self.start_button.config(text="Resume")
            self.restart_button.pack(**self._restart_pack)
            fraction = state["pos"] / state["total"]
            self._show_bar(fraction)
            self.status_var.set(f"Unfinished transcript found ({fraction:.0%} done). Resume to continue it.")
        else:
            self.start_button.config(text="Start")
            self.restart_button.pack_forget()
            if self.status_var.get().startswith("Unfinished transcript found"):
                self._show_bar(0)
                self.status_var.set("Ready.")

    # ------------------------------------------------------------- running

    def start_or_stop(self) -> None:
        if self.worker:
            self.cancel.set()
            self.start_button.config(state="disabled")
            self.status_var.set("Stopping after the current passage…")
        else:
            self.start(resume=True)

    def start(self, resume: bool) -> None:
        if self.worker:
            return
        job = self._job()
        if not job:
            messagebox.showinfo(TITLE, "Choose a video or audio file first.", parent=self.root)
            return
        if os.path.normcase(job.output) == os.path.normcase(job.input):
            messagebox.showerror(TITLE, "The output file cannot be the input file.", parent=self.root)
            return
        resuming = resume and core.load_state(job) is not None
        if not resuming and os.path.exists(job.output) and os.path.getsize(job.output) > 0:
            if not messagebox.askokcancel(TITLE, f"{job.output}\n\nalready exists. Replace it?", parent=self.root):
                return
        self.output_var.set(job.output)
        self.cancel.clear()
        self.result = None
        self._save_settings()
        for widget in self.locked:
            widget.config(state="disabled")
        self.open_button.config(state="disabled")
        self.restart_button.pack_forget()
        self.start_button.config(text="Stop", state="normal")
        self._show_bar(None)
        self.status_var.set("Starting…")
        self.worker = threading.Thread(target=self._work, args=(job, resume), daemon=True)
        self.worker.start()

    def _work(self, job: core.Job, resume: bool) -> None:
        _keep_awake(True)
        try:
            if not self.engine or self.engine[0] != job.model:
                self.engine = None  # let go of the previous model before loading another
                self.engine = (job.model, engines.create_engine(job.model))
            result = core.run_job(job, self.engine[1], self._report, self.cancel, resume=resume)
            self.events.put(("done", result))
        except core.Cancelled:
            self.events.put(("stopped", None))
        except core.TranscribeError as e:
            self.events.put(("error", str(e)))
        except Exception as e:
            log.exception("transcription failed")
            self.engine = None
            self.events.put(("error", f"{type(e).__name__}: {e}"))
        finally:
            _keep_awake(False)

    def _report(self, stage: str, fraction: Optional[float], message: str) -> None:
        self.events.put(("progress", (stage, fraction, message)))

    def _poll(self) -> None:
        latest = None
        try:
            while True:
                kind, data = self.events.get_nowait()
                if kind == "progress":
                    latest = data
                else:
                    latest = None
                    self._finished(kind, data)
        except queue.Empty:
            pass
        if latest and self.worker:
            stage, fraction, message = latest
            self._show_bar(fraction)
            if not self.cancel.is_set():
                self.status_var.set(message)
            done = f"{fraction:.0%}  ·  " if stage == "transcribe" and fraction is not None else ""
            self.root.title(done + TITLE)
        self.root.after(80, self._poll)

    def _show_bar(self, fraction: Optional[float]) -> None:
        if fraction is None:
            if self._bar_mode != "indeterminate":
                self._bar_mode = "indeterminate"
                self.bar.config(mode="indeterminate")
                self.bar.start(12)
        else:
            if self._bar_mode != "determinate":
                self._bar_mode = "determinate"
                self.bar.stop()
                self.bar.config(mode="determinate")
            self.bar["value"] = fraction * 1000

    def _finished(self, kind: str, data) -> None:
        self.worker = None
        self.root.title(TITLE)
        for widget in self.locked:
            widget.config(state="readonly" if isinstance(widget, ttk.Combobox) else "normal")
        self.start_button.config(state="normal")
        self._model_changed()  # restores the language box and the Start/Resume buttons
        if kind == "done":
            self.result = data["output"]
            self._show_bar(1.0)
            note = f"Done in {core.human_duration(data['elapsed'])}: {data['segments']} lines saved to {data['output']}"
            if data.get("audio"):
                note += f"\nAudio saved to {data['audio']}"
            self.status_var.set(note)
            self.open_button.config(state="normal")
        elif kind == "stopped":
            if self._bar_mode == "indeterminate":
                self._show_bar(0)
            if not self.status_var.get().startswith("Unfinished"):
                self.status_var.set("Stopped.")
        else:
            if self._bar_mode == "indeterminate":
                self._show_bar(0)
            saved = self.status_var.get().startswith("Unfinished")
            self.status_var.set("Stopped by an error." + ("  Progress so far is saved; Resume continues it." if saved else ""))
            messagebox.showerror(TITLE, str(data), parent=self.root)

    def open_output(self) -> None:
        if self.result and os.path.exists(self.result):
            if os.name == "nt":
                os.startfile(self.result)  # noqa: S606
            else:
                subprocess.Popen(["xdg-open", self.result])

    # ------------------------------------------------------------- closing

    def _save_settings(self) -> None:
        try:
            with open(_settings_path(), "w", encoding="utf-8") as f:
                json.dump({
                    "model": self._model().key,
                    "language": self._language(),
                    "timestamps": self.timestamps_var.get(),
                    "keep_audio": self.keep_audio_var.get(),
                }, f)
        except OSError:
            pass

    def close(self) -> None:
        if self.worker and self.worker.is_alive():
            if not messagebox.askokcancel(
                TITLE, "A transcription is running.\n\nProgress is saved, so it can be resumed next time. Quit now?",
                parent=self.root,
            ):
                return
            self._save_settings()
            os._exit(0)  # progress is committed after every segment; nothing to lose
        self._save_settings()
        self.root.destroy()


def create(initial_file: Optional[str] = None) -> App:
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.shcore.SetProcessDpiAwareness(1)  # sharp text on scaled displays
        except Exception:
            pass
    root = tk.Tk()
    if os.name == "nt":
        try:
            root.iconbitmap(default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "tscbr.ico"))
        except tk.TclError:
            pass
    dnd = True
    try:
        from tkinterdnd2 import TkinterDnD

        TkinterDnD.require(root)
    except Exception:
        log.exception("drag and drop is unavailable")
        dnd = False
    return App(root, dnd, initial_file)


def run(initial_file: Optional[str] = None) -> None:
    create(initial_file).root.mainloop()
