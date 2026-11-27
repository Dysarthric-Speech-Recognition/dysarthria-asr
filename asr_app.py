#!/usr/bin/env python3
"""
Spracherkennung (recognition app)

Run inside the project venv:
    python asr_app.py              (or double-click "start_app.bat")

- Live:   listens to the microphone, cuts speech at pauses, shows the text big.
- Dateien: transcribes WAV/MP3/M4A files (long files are split at pauses).
- Double-click a line to correct it. The speaker's takes + corrections are saved to
  data\\speaker\\live\\<date>\\ and become training data on the next prepare_data.py run.
- English translation of the speaker's German (Helsinki-NLP opus-mt-de-en).

Interview mode (questions in English, the speaker answers in German). No automatic start/end detection:
- Q / button "Frage"  : start / stop recording OUR side  (English -> stock Whisper -> German translation)
- Z / button "Antwort": start / stop recording the SPEAKER (German -> personal model -> English translation)
  (physical keys, any keyboard layout; ignored while typing in the question field)
  The second press ends the phrase. Pressing the other key ends the running phrase and starts the other side.
  Esc cancels a running recording. Questions can also be typed (Enter sends).
- Optional own microphone for our side; otherwise both sides use the speaker's microphone.
- Only the speaker's recordings are saved as training data.

OSC to TouchDesigner (host/port editable in the window). Every pair is always [german, english]:
    /answer/pair    "de" "en"    one recognised phrase of the speaker
    /answer/full    "de" "en"    the speaker's whole answer since the last question
    /question/pair  "de" "en"    our question (original English, translated German)
    /answer/active  1|0          recording the speaker   /question/active 1|0   recording our side
    /turn           "question" | "answer"
Correcting the newest question / answer re-sends it.

Keys: Space = Live start/stop (normal mode), Q / Z / Esc (interview mode). Space is ignored while typing.
"""
import collections
import csv
import json
import os
import queue
import re
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, simpledialog, ttk

import numpy as np
import sounddevice as sd
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "pipeline"))
from common import DEFAULT_BASE, SPEAKER_DIR, SR  # noqa: E402
from engine import Recognizer, Segmenter, SharedWhisper, list_models, to_16k  # noqa: E402
# import once here: transformers' lazy imports break when the model and the translator load in two threads at once
from transformers import MarianMTModel, MarianTokenizer, WhisperForConditionalGeneration  # noqa: E402,F401

OSC_IP, OSC_PORT = "127.0.0.1", 9000     # TD: /project1/speech/in_osc (OSC In DAT)
SETTINGS = os.path.join(HERE, "asr_app_settings.json")   # checkboxes, sliders, OSC, mics, model
LIVE_DIR = os.path.join(SPEAKER_DIR, "live")
TR_MODELS = {"de-en": "Helsinki-NLP/opus-mt-de-en", "en-de": "Helsinki-NLP/opus-mt-en-de"}
SAME_MIC = "— gleiches Mikrofon wie Sprecher —"
PREROLL = 0.4            # seconds kept before the key press, so the first syllable is not cut

BG, FG, MUTED = "#1e1e1e", "#f2f2f2", "#9a9a9a"
RED, GREEN, BLUE, GREY, ORANGE = "#c0392b", "#27ae60", "#2980b9", "#444444", "#e67e22"
Q_COLOR, A_COLOR = "#ffb35c", FG          # question = orange, answer = white (same idea in TD)
ROLE_LABEL = {"question": "FRAGE", "answer": "ANTWORT"}
ROLE_KEY = {"question": "Q", "answer": "Z"}
KEYCODES = {81: "question", 90: "answer"}   # physical Q / Z keys (Windows keycodes, any keyboard layout)


def input_devices():
    apis = sd.query_hostapis()
    return [(i, f'{i}: {d["name"]}  ({apis[d["hostapi"]]["name"]})')
            for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0]


def device_rate(device):
    try:
        sd.check_input_settings(device=device, channels=1, samplerate=SR, dtype="float32")
        return SR
    except Exception:
        return int(sd.query_devices(device)["default_samplerate"])


class Recorder:
    """Interview mode: an always-open microphone; records only between start() and stop()."""

    def __init__(self, device):
        self.device = device
        self.rate = device_rate(device)
        self.pre = collections.deque(maxlen=max(1, int(PREROLL / 0.03)))
        self.frames, self.recording, self.level = [], False, 0.0
        self.lock = threading.Lock()
        self.stream = sd.InputStream(device=device, channels=1, samplerate=self.rate, dtype="float32",
                                     blocksize=int(0.03 * self.rate), callback=self._cb)
        self.stream.start()

    def _cb(self, data, frames, t, status):
        block = data[:, 0].copy()
        self.level = float(np.sqrt(np.mean(block ** 2)))
        with self.lock:
            (self.frames if self.recording else self.pre).append(block)

    def start(self):
        with self.lock:
            self.frames, self.recording = list(self.pre), True

    def stop(self):
        with self.lock:
            self.recording = False
            audio = np.concatenate(self.frames) if self.frames else np.zeros(0, np.float32)
            self.frames = []
            self.pre.clear()
        return audio

    def close(self):
        try:
            self.stream.stop()
            self.stream.close()
        except Exception:
            pass


class App:
    def __init__(self, root):
        self.root = root
        self.rec = None                     # the speaker's personal model
        self.rec_en = None                  # stock Whisper, English (our side)
        self.gpu_lock = threading.Lock()    # both recognisers share one model on the GPU: one at a time
        self.translators = {}
        self.tr_lock = threading.Lock()
        self.osc = None
        self.stream = None                  # normal Live mode
        self.live = False
        self.audio_q = queue.Queue()
        self.recorders = {}                 # interview mode: role -> Recorder (same object if one mic)
        self.recording = None               # role being recorded, or None
        self.rec_t0 = 0.0
        self.ui_q = queue.Queue()
        self.entries = []                   # dicts: time, role, source, text, tr, corrected, wav, iid
        self.session_dir = os.path.join(LIVE_DIR, time.strftime("%Y-%m-%d"))
        self.busy = False
        self.turn = "answer"
        self.pub_lock = threading.Lock()
        self.answer_full = ("", "")         # the speaker's whole answer since the last question (de, en)
        self.n_saved = 0

        self._build_ui()
        self._pick_default_device()
        self.models = list_models()
        self.cmb_model["values"] = [os.path.basename(m) for m in self.models]
        self._load_settings()
        if self.models:
            if self.cmb_model.current() < 0:
                self.cmb_model.current(0)
            self.load_model()
        else:
            self.status("Kein Modell in models\\ gefunden.", RED)
        self._on_interview_toggle()
        self._tick()

    # UI
    def _build_ui(self):
        r = self.root
        r.title("Spracherkennung")
        r.geometry("1250x940")
        r.configure(bg=BG)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Treeview", background="#2b2b2b", fieldbackground="#2b2b2b", foreground=FG,
                        rowheight=28, font=("Segoe UI", 12))
        style.configure("Treeview.Heading", background=GREY, foreground=FG, font=("Segoe UI", 11, "bold"))

        def label(parent, text, bg=BG):
            return tk.Label(parent, text=text, bg=bg, fg=MUTED, font=("Segoe UI", 11))

        def check(parent, text, var):
            return tk.Checkbutton(parent, text=text, variable=var, bg=BG, fg=FG, selectcolor="#2b2b2b",
                                  activebackground=BG, activeforeground=FG, font=("Segoe UI", 11), takefocus=0)

        def mk(parent, text, cmd, color, font=("Segoe UI", 13, "bold"), **kw):
            b = tk.Button(parent, text=text, command=cmd, bg=color, fg="white", activebackground=color,
                          activeforeground="white", font=font, relief="flat", padx=12, pady=6, takefocus=0, **kw)
            b.pack(side="left", padx=5)
            return b

        top = tk.Frame(r, bg=BG)
        top.pack(fill="x", padx=16, pady=(12, 0))
        label(top, "Modell:").pack(side="left")
        self.cmb_model = ttk.Combobox(top, state="readonly", width=26)
        self.cmb_model.pack(side="left", padx=(4, 4))
        self.cmb_model.bind("<<ComboboxSelected>>", lambda e: self.load_model())
        label(top, "Mikrofon Sprecher:").pack(side="left", padx=(18, 4))
        self.devices = input_devices()
        self.cmb_dev = ttk.Combobox(top, state="readonly", width=46, values=[d[1] for d in self.devices])
        self.cmb_dev.pack(side="left")
        self.cmb_dev.bind("<<ComboboxSelected>>", lambda e: self._on_devices())

        # big display: question (orange, top) and the speaker's answer (white, below)
        self.lbl_q = tk.Label(r, text="", bg=BG, fg=Q_COLOR, font=("Segoe UI", 34, "bold"),
                              wraplength=1200, justify="center")
        self.lbl_q.pack(fill="x", padx=16, pady=(12, 0))
        self.lbl_q2 = tk.Label(r, text="", bg=BG, fg="#c98f4c", font=("Segoe UI", 15), wraplength=1200)   # English
        self.lbl_q2.pack(fill="x", padx=16)
        self.lbl_big = tk.Label(r, text="", bg=BG, fg=A_COLOR, font=("Segoe UI", 36, "bold"),
                                wraplength=1200, justify="center", height=2)
        self.lbl_big.pack(fill="x", padx=16, pady=(8, 0))
        self.lbl_en = tk.Label(r, text="", bg=BG, fg="#8ecbff", font=("Segoe UI", 22), wraplength=1200)
        self.lbl_en.pack(fill="x", padx=16)

        self.canvas = tk.Canvas(r, width=700, height=14, bg="#2b2b2b", highlightthickness=0)
        self.canvas.pack(pady=(10, 0))
        self.bar = self.canvas.create_rectangle(0, 0, 0, 14, fill=GREEN, width=0)

        # interview: two record buttons
        self.ivbar = tk.Frame(r, bg=BG)
        self.btn_q = mk(self.ivbar, "", lambda: self.press("question"), "#8a5a22", font=("Segoe UI", 15, "bold"),
                        width=30)
        self.btn_a = mk(self.ivbar, "", lambda: self.press("answer"), "#2c5d86", font=("Segoe UI", 15, "bold"),
                        width=30)
        self.btn_cancel = mk(self.ivbar, "✖ Abbrechen (Esc)", self.cancel_recording, GREY,
                             font=("Segoe UI", 11, "bold"))

        # normal mode buttons
        self.btns = tk.Frame(r, bg=BG)
        self.btn_live = mk(self.btns, "●  Live starten  (Leertaste)", self.toggle_live, RED)
        mk(self.btns, "📂  Dateien erkennen …", self.open_files, BLUE)
        self.btns_common = tk.Frame(r, bg=BG)
        mk(self.btns_common, "💾  Liste speichern …", self.export, GREY, font=("Segoe UI", 11, "bold"))
        mk(self.btns_common, "✖  Liste leeren", self.clear, GREY, font=("Segoe UI", 11, "bold"))

        opts = tk.Frame(r, bg=BG)
        opts.pack(fill="x", padx=16, side="top")
        self.opts = opts
        self.var_osc = tk.BooleanVar(value=False)
        self.var_en = tk.BooleanVar(value=True)
        self.var_save = tk.BooleanVar(value=True)
        for text, var in (("Englisch übersetzen", self.var_en),
                          ("Aufnahmen des Sprechers speichern (für Training)", self.var_save),
                          ("An TouchDesigner senden (OSC)", self.var_osc)):
            check(opts, text, var).pack(side="left", padx=(0, 6 if var is self.var_osc else 18))
        self.var_en.trace_add("write", lambda *a: self._on_en_toggle())
        self.var_osc_host = tk.StringVar(value=OSC_IP)
        self.var_osc_port = tk.StringVar(value=str(OSC_PORT))
        for var, w in ((self.var_osc_host, 14), (self.var_osc_port, 6)):
            tk.Entry(opts, textvariable=var, width=w, font=("Segoe UI", 11), bg="#2b2b2b", fg=FG,
                     insertbackground=FG, relief="flat").pack(side="left", padx=(0, 4))

        self.sl = tk.Frame(r, bg=BG)
        tk.Label(self.sl, text="Empfindlichkeit", bg=BG, fg=MUTED, font=("Segoe UI", 10)).pack(side="left")
        self.var_sens = tk.DoubleVar(value=3.0)
        tk.Scale(self.sl, from_=6.0, to=1.5, resolution=0.1, orient="horizontal", variable=self.var_sens, length=200,
                 bg=BG, fg=FG, highlightthickness=0, troughcolor="#2b2b2b", takefocus=0).pack(side="left", padx=6)
        tk.Label(self.sl, text="Pause bis Satzende (s)", bg=BG, fg=MUTED,
                 font=("Segoe UI", 10)).pack(side="left", padx=(18, 0))
        self.var_pause = tk.DoubleVar(value=1.3)      # our speaker pauses ~0.8 s between words
        tk.Scale(self.sl, from_=0.3, to=2.5, resolution=0.1, orient="horizontal", variable=self.var_pause, length=200,
                 bg=BG, fg=FG, highlightthickness=0, troughcolor="#2b2b2b", takefocus=0).pack(side="left", padx=6)

        # interview settings
        iv = tk.Frame(r, bg="#262626")
        iv.pack(fill="x", padx=16, pady=(8, 0))
        row1 = tk.Frame(iv, bg="#262626")
        row1.pack(fill="x", padx=8, pady=(6, 2))
        self.var_interview = tk.BooleanVar(value=False)
        tk.Checkbutton(row1, text="Interview-Modus (Fragen Englisch → Deutsch)", variable=self.var_interview,
                       bg="#262626", fg=Q_COLOR, selectcolor="#2b2b2b", activebackground="#262626",
                       activeforeground=Q_COLOR, font=("Segoe UI", 11, "bold"), takefocus=0).pack(side="left")
        self.var_interview.trace_add("write", lambda *a: self._on_interview_toggle())
        self.lbl_qdev = label(row1, "Mikrofon Fragen:", bg="#262626")
        self.lbl_qdev.pack(side="left", padx=(18, 4))
        self.cmb_qdev = ttk.Combobox(row1, state="readonly", width=44,
                                     values=[SAME_MIC] + [d[1] for d in self.devices])
        self.cmb_qdev.current(0)
        self.cmb_qdev.pack(side="left")
        self.cmb_qdev.bind("<<ComboboxSelected>>", lambda e: self._on_devices())
        self.lbl_turn = tk.Label(row1, text="", bg="#262626", font=("Segoe UI", 12, "bold"))
        self.lbl_turn.pack(side="right")

        self.row2 = tk.Frame(iv, bg="#262626")
        tk.Label(self.row2, text="Frage tippen (Englisch):", bg="#262626", fg=MUTED,
                 font=("Segoe UI", 11)).pack(side="left")
        self.var_qtext = tk.StringVar()
        self.ent_q = tk.Entry(self.row2, textvariable=self.var_qtext, font=("Segoe UI", 13), bg="#2b2b2b", fg=FG,
                              insertbackground=FG, relief="flat")
        self.ent_q.pack(side="left", fill="x", expand=True, padx=6, ipady=3)
        self.ent_q.bind("<Return>", lambda e: self.send_typed_question())
        self.ent_q.bind("<Escape>", lambda e: self.root.focus_set())
        mk(self.row2, "Frage senden ⏎", self.send_typed_question, ORANGE, font=("Segoe UI", 11, "bold"))

        self.lbl_status = tk.Label(r, bg=BG, fg=FG, font=("Segoe UI", 12), anchor="w")
        self.lbl_status.pack(fill="x", padx=16, pady=(6, 4))

        frame = tk.Frame(r, bg=BG)
        frame.pack(fill="both", expand=True, padx=16, pady=(0, 6))
        self.tree = ttk.Treeview(frame, columns=("time", "who", "text", "tr"), show="headings")
        for col, w, title in (("time", 70, "Zeit"), ("who", 130, "Wer / Quelle"),
                              ("text", 480, "Gesagt (Doppelklick = korrigieren)"), ("tr", 420, "Übersetzung")):
            self.tree.heading(col, text=title, anchor="w")
            self.tree.column(col, width=w, anchor="w", stretch=col in ("text", "tr"))
        self.tree.tag_configure("question", foreground=Q_COLOR)
        sb = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.tree.bind("<Double-Button-1>", self.correct)
        tk.Label(r, text="Doppelklick auf eine Zeile: Text korrigieren – korrigierte Aufnahmen des Sprechers "
                         "werden beim nächsten Training mitbenutzt.", bg=BG, fg=MUTED,
                 font=("Segoe UI", 10)).pack(pady=(0, 8))

        r.bind("<space>", lambda e: None if (self._typing() or self._interview()) else self.toggle_live())
        self.keys_down = set()
        r.bind("<KeyPress>", self._on_key, add="+")
        r.bind("<KeyRelease>", lambda e: self.keys_down.discard(e.keycode), add="+")
        r.bind("<Escape>", lambda e: self.cancel_recording())
        r.protocol("WM_DELETE_WINDOW", self.on_close)

    def _on_key(self, e):
        """Q = our side, Z = speaker (by physical key, so a Russian/German layout works too)."""
        role = KEYCODES.get(e.keycode)
        if role is None or self._typing() or not self._interview():
            return
        if e.keycode in self.keys_down:     # held key: Windows auto-repeat sends more presses
            return
        self.keys_down.add(e.keycode)
        self.press(role)

    def _typing(self):
        return isinstance(self.root.focus_get(), (tk.Entry, ttk.Entry))

    def status(self, msg, color=FG):
        self.lbl_status.config(text=msg, fg=color)

    def _pick_default_device(self):
        choice = None
        for n, (i, name) in enumerate(self.devices):
            if "rode" in name.lower():
                choice = n
                break
        if choice is None:
            for n, (i, _) in enumerate(self.devices):
                if i == sd.default.device[0]:
                    choice = n
        if choice is None and self.devices:
            choice = 0
        if choice is not None:
            self.cmb_dev.current(choice)

    # interview mode
    def _interview(self):
        return self.var_interview.get()

    def _qdevice(self):
        k = self.cmb_qdev.current()
        return self.devices[k - 1][0] if k > 0 else None

    def _on_interview_toggle(self):
        self.root.focus_set()
        on = self._interview()
        for w in (self.ivbar, self.btns, self.btns_common, self.sl, self.row2):
            w.pack_forget()
        if on:
            if self.live:
                self.toggle_live()
            self.ivbar.pack(pady=10, before=self.opts)
            self.btns_common.pack(pady=(0, 6), before=self.opts)
            self.row2.pack(fill="x", padx=8, pady=(2, 8))
            self.lbl_qdev.pack(side="left", padx=(18, 4))
            self.cmb_qdev.pack(side="left")
            if not self.var_en.get():
                self.var_en.set(True)
            self._load_interview_models()
        else:
            self.cancel_recording()
            self.btns.pack(pady=(10, 0), before=self.opts)
            self.btns_common.pack(pady=(4, 6), before=self.opts)
            self.sl.pack(fill="x", padx=16, pady=(4, 0), after=self.opts)
            self.lbl_qdev.pack_forget()
            self.cmb_qdev.pack_forget()
            self.lbl_q.config(text="")
            self.lbl_q2.config(text="")
        self._open_recorders()
        self._show_buttons()

    def _on_devices(self):
        self.root.focus_set()
        if self.live:                       # normal mode: reopen on the new mic
            self.toggle_live()
            self.toggle_live()
        self._open_recorders()

    def _open_recorders(self):
        """Interview mode keeps the microphone(s) open so a key press records at once."""
        self.cancel_recording()
        for rec in set(self.recorders.values()):
            rec.close()
        self.recorders = {}
        if not self._interview():
            return
        try:
            a = Recorder(self.devices[self.cmb_dev.current()][0])
            qd = self._qdevice()
            q = a if qd is None or qd == a.device else Recorder(qd)
            self.recorders = {"answer": a, "question": q}
        except Exception as e:
            self.status(f"Mikrofon-Fehler: {e}", RED)

    def _show_buttons(self):
        rec = self.recording
        self.btn_q.config(text="■  Frage beenden  (Q)" if rec == "question" else "●  Frage aufnehmen  (Q)",
                          bg=RED if rec == "question" else "#8a5a22")
        self.btn_a.config(text="■  Antwort beenden  (Z)" if rec == "answer" else "●  Antwort aufnehmen  (Z)",
                          bg=RED if rec == "answer" else "#2c5d86")
        self.btn_cancel.config(state="normal" if rec else "disabled")
        if not self._interview():
            self.lbl_turn.config(text="")
        elif rec:
            self.lbl_turn.config(text=f"● Aufnahme: {'FRAGE' if rec == 'question' else 'ANTWORT'}",
                                 fg=Q_COLOR if rec == "question" else "#8ecbff")
        else:
            self.lbl_turn.config(text="bereit – Q Frage · Z Antwort", fg=MUTED)

    def press(self, role):
        """Q / Z or button: start, or stop and recognise. The other key switches sides."""
        if not self._interview():
            return
        if not self.recorders:
            self.status("Kein Mikrofon offen.", RED)
            return
        if self.recording == role:
            self._finish()
        else:
            if self.recording:
                self._finish()
            self.recording = role
            self.rec_t0 = time.time()
            self.recorders[role].start()
            self._send_osc(f"/{role}/active", 1)
            self.set_turn(role)
            self.status(f"Aufnahme {ROLE_LABEL[role]} … ({ROLE_KEY[role]} = beenden, Esc = abbrechen)",
                        Q_COLOR if role == "question" else "#8ecbff")
        self._show_buttons()

    def cancel_recording(self):
        if not self.recording:
            return
        role, self.recording = self.recording, None
        self.recorders[role].stop()
        self._send_osc(f"/{role}/active", 0)
        self.status("Aufnahme verworfen.", MUTED)
        self._show_buttons()

    def _finish(self):
        role, self.recording = self.recording, None
        rec = self.recorders[role]
        audio = rec.stop()
        self._send_osc(f"/{role}/active", 0)
        self._show_buttons()
        if len(audio) < 0.3 * rec.rate:
            self.status("Zu kurz – nichts erkannt.", MUTED)
            return
        threading.Thread(target=self._recognize, args=(role, audio, rec.rate), daemon=True).start()

    def _recognize(self, role, audio, rate):
        model = self.rec if role == "answer" else self.rec_en
        if model is None:
            self.ui_q.put(("status", "Modell lädt noch …", ORANGE))
            return
        self.ui_q.put(("status", f"Erkenne {ROLE_LABEL[role]} ({len(audio) / rate:.1f} s) …", ORANGE))
        audio = to_16k(audio, rate)
        t0 = time.time()
        with self.gpu_lock:
            text = model.transcribe_long(audio)
        wav = None
        if role == "answer" and text and self.var_save.get():
            wav = self._save_wav(audio)
        self._publish(role, "Taste", text or "", wav)
        self.ui_q.put(("status", f"Fertig in {time.time() - t0:.1f} s – Q Frage · Z Antwort", GREEN))

    def _save_wav(self, audio):
        os.makedirs(self.session_dir, exist_ok=True)
        self.n_saved += 1
        wav = os.path.join(self.session_dir, f"live_{time.strftime('%H%M%S')}_{self.n_saved:03d}.wav")
        sf.write(wav, np.clip(audio, -1, 1), SR, subtype="PCM_16")
        return wav

    def set_turn(self, turn):
        if turn != self.turn:
            self.turn = turn
            self._send_osc("/turn", turn)

    def _load_interview_models(self):
        if self.rec_en is not None and "en-de" in self.translators:
            return
        self.status("Interview-Modus: lade Übersetzer EN→DE …", ORANGE)

        def work():
            try:
                while self.busy:                    # the speaker's personal model loading: it brings the English one along
                    time.sleep(0.2)
                if self.rec_en is None:             # fallback when the shared model could not be built
                    self.rec_en = Recognizer(DEFAULT_BASE, language="en")
                self._translator("en-de")
                self.ui_q.put(("status", "Interview-Modus bereit: Q = Frage aufnehmen, Z = Antwort aufnehmen.",
                               GREEN))
            except Exception as e:
                self.ui_q.put(("status", f"Interview-Modus Fehler: {e}", RED))

        threading.Thread(target=work, daemon=True).start()

    def send_typed_question(self):
        text = self.var_qtext.get().strip()
        if text:
            self.var_qtext.set("")
            threading.Thread(target=self._publish, args=("question", "getippt", text), daemon=True).start()
        self.root.focus_set()

    # model
    def load_model(self):
        if self.live:
            self.toggle_live()
        path = self.models[self.cmb_model.current()]
        self.status(f"Lade Modell {os.path.basename(path)} …", ORANGE)
        self.busy = True
        self.root.focus_set()

        def work():
            # One Whisper in GPU memory for the speaker (personal deltas on) and our side (off):
            # the laptop GPU (6 GB) is shared with TouchDesigner, and running out of it makes everything crawl.
            import gc
            import torch
            try:
                with self.gpu_lock:
                    self.rec = self.rec_en = None
                    gc.collect()
                    torch.cuda.empty_cache()
                    if not os.path.exists(os.path.join(path, "shared_deltas.pt")):
                        self.ui_q.put(("status", f"Bereite Modell {os.path.basename(path)} vor (einmalig, ~1 min) …",
                                       ORANGE))
                    try:
                        sh = SharedWhisper(path)
                        self.rec = Recognizer(path, shared=(sh, True))
                        self.rec_en = Recognizer(path, language="en", shared=(sh, False))
                    except Exception as e:
                        print("shared model failed, loading a separate one:", e)
                        self.rec = Recognizer(path)
                hint = "Q Frage · Z Antwort" if self._interview() else "Leertaste = Live, oder Dateien öffnen"
                self.ui_q.put(("status", f"Bereit – Modell {self.rec.name}. {hint}.", GREEN))
            except Exception as e:
                self.ui_q.put(("status", f"Modell-Fehler: {e}", RED))
            self.busy = False

        threading.Thread(target=work, daemon=True).start()

    def _translator(self, direction):
        """'de-en' or 'en-de'. Loaded once."""
        with self.tr_lock:                  # several threads may ask at once
            if direction not in self.translators:
                import torch
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                tok = MarianTokenizer.from_pretrained(TR_MODELS[direction])
                mdl = MarianMTModel.from_pretrained(TR_MODELS[direction]).to(dev)
                if dev == "cuda":
                    mdl = mdl.half()                # ~150 MB instead of 300 MB of GPU memory

                def tr(text, tok=tok, mdl=mdl):
                    # sentence by sentence: Marian tends to drop the second sentence of a longer input
                    parts = [x for x in re.split(r"(?<=[.!?])\s+", text.strip()) if x]
                    if not parts:
                        return ""
                    t = tok(parts, return_tensors="pt", padding=True).to(dev)
                    return " ".join(tok.batch_decode(mdl.generate(**t), skip_special_tokens=True))
                tr("Hallo" if direction == "de-en" else "Hello")     # warm-up
                self.translators[direction] = tr
        return self.translators[direction]

    def _translate(self, direction, text):
        try:
            return self._translator(direction)(text)
        except Exception as e:
            return f"(Übersetzung fehlgeschlagen: {e})"

    def _on_en_toggle(self):
        """Load the translator as soon as the box is ticked, not on the first phrase."""
        self.root.focus_set()
        if not self.var_en.get():
            self.lbl_en.config(text="")
            return
        if "de-en" in self.translators:
            return

        def work():
            try:
                self._translator("de-en")
            except Exception as e:
                self.ui_q.put(("status", f"Übersetzer-Fehler: {e}", RED))

        threading.Thread(target=work, daemon=True).start()

    # publishing (worker threads)
    def _publish(self, role, source, text, wav=None):
        """Translate + OSC, then hand to the UI. role: 'answer' (speaker, German) or 'question' (English)."""
        with self.pub_lock:
            if role == "question":
                de = self._translate("en-de", text) if text else ""
                self.answer_full = ("", "")
                if text:
                    self._send_osc("/question/pair", de, text)
                    self._send_osc("/answer/full", "", "")
                self.ui_q.put(("result", "question", source, text, de, None))
                return
            en = self._translate("de-en", text) if text and self.var_en.get() else ""
            if text:
                fde, fen = self.answer_full
                self.answer_full = ((fde + " " + text).strip(), (fen + " " + en).strip())
                self._send_osc("/answer/pair", text, en)
                self._send_osc("/answer/full", *self.answer_full)
            self.ui_q.put(("result", "answer", source, text, en, wav))

    def _send_osc(self, address, *args):
        """Send one OSC message if the box is ticked. Host/port are read on every send."""
        if not self.var_osc.get():
            return
        try:
            target = (self.var_osc_host.get().strip(), int(self.var_osc_port.get()))
            if self.osc is None or self.osc[0] != target:
                from pythonosc.udp_client import SimpleUDPClient
                self.osc = (target, SimpleUDPClient(*target))
            self.osc[1].send_message(address, list(args) if len(args) > 1 else args[0])
        except Exception as e:
            self.ui_q.put(("status", f"OSC-Fehler: {e}", RED))

    # normal Live mode (automatic phrase detection)
    def toggle_live(self):
        if self.live:
            self.live = False
            if self.stream:
                self.stream.stop()
                self.stream.close()
                self.stream = None
            self.audio_q.put(None)
            self.btn_live.config(text="●  Live starten  (Leertaste)", bg=RED)
            self.status("Live gestoppt.")
            return
        if self.rec is None or self.busy:
            self.status("Modell lädt noch …", ORANGE)
            return
        dev = self.devices[self.cmb_dev.current()][0]
        rate = device_rate(dev)
        self.segmenter = Segmenter(rate, self.var_sens.get(), self.var_pause.get())
        self.audio_q = queue.Queue()
        try:
            self.stream = sd.InputStream(device=dev, channels=1, samplerate=rate, dtype="float32",
                                         blocksize=int(0.03 * rate),
                                         callback=lambda d, f, t, s: self.audio_q.put(d[:, 0].copy()))
            self.stream.start()
        except Exception as e:
            self.status(f"Mikrofon-Fehler: {e}", RED)
            return
        self.live = True
        self.btn_live.config(text="■  Live stoppen  (Leertaste)", bg="#e74c3c")
        self.status("Hört zu … (die ersten 1–2 s ruhig bleiben, damit das Rauschen gemessen wird)", GREEN)
        threading.Thread(target=self._live_worker, args=(rate, self.audio_q), daemon=True).start()

    def _live_worker(self, rate, q):
        speaking = False
        while True:
            block = q.get()
            if block is None:
                return
            self.segmenter.sensitivity = self.var_sens.get()
            self.segmenter.pause = self.var_pause.get()
            segs = self.segmenter.feed(block)
            if self.segmenter.speaking != speaking:
                speaking = self.segmenter.speaking
                self._send_osc("/answer/active", int(speaking))
            for seg in segs:
                self.ui_q.put(("status", "Erkenne …", ORANGE))
                audio = to_16k(seg, rate)
                t0 = time.time()
                with self.gpu_lock:
                    text = self.rec.transcribe(audio)
                wav = self._save_wav(audio) if self.var_save.get() else None
                self._publish("answer", "Live", text, wav)
                self.ui_q.put(("status", f"Hört zu …   (letzter Satz {len(audio) / SR:.1f} s, erkannt in "
                                         f"{time.time() - t0:.1f} s)", GREEN))

    # files
    def open_files(self):
        if self.rec is None or self.busy:
            self.status("Modell lädt noch …", ORANGE)
            return
        paths = filedialog.askopenfilenames(title="Audiodateien wählen",
                                            filetypes=[("Audio", "*.wav *.mp3 *.m4a *.flac *.ogg"), ("Alle", "*.*")])
        self.root.focus_set()
        if not paths:
            return
        self.busy = True

        def work():
            for k, p in enumerate(paths, 1):
                name = os.path.basename(p)
                self.ui_q.put(("status", f"Datei {k}/{len(paths)}: {name} …", ORANGE))
                try:
                    with self.gpu_lock:
                        segs = self.rec.transcribe_file(p)
                    if not segs:
                        self._publish("answer", name, "(nichts erkannt)")
                    for s, e, text in segs:
                        label = name if len(segs) == 1 else f"{name}  [{int(s // 60)}:{s % 60:04.1f}]"
                        self._publish("answer", label, text)
                except Exception as ex:
                    self.ui_q.put(("status", f"Fehler bei {name}: {ex}", RED))
            self.ui_q.put(("status", f"Fertig: {len(paths)} Datei(en).", GREEN))
            self.busy = False

        threading.Thread(target=work, daemon=True).start()

    # list
    def _row(self, e):
        who = ROLE_LABEL[e["role"]] + ("" if e["source"] in ("Live", "Taste") else f" · {e['source']}")
        shown = f"✎ {e['corrected']}" if e["corrected"] else e["text"]
        return (e["time"], who, shown, e["tr"])

    def _add_entry(self, role, source, text, tr, wav):
        e = {"time": time.strftime("%H:%M:%S"), "role": role, "source": source, "text": text, "tr": tr,
             "corrected": "", "wav": wav, "model": (self.rec.name if role == "answer" and self.rec else "whisper-en")}
        e["iid"] = self.tree.insert("", "end", values=self._row(e), tags=(role,))
        self.entries.append(e)
        self.tree.see(e["iid"])
        self._show(e)
        if wav:
            self._save_live_log()

    def _show(self, e):
        text = e["corrected"] or e["text"]
        if e["role"] == "question":
            self.lbl_q.config(text=e["tr"] or text)        # German, big: the speaker reads this
            self.lbl_q2.config(text=text if e["tr"] else "")
            self.lbl_big.config(text="")
            self.lbl_en.config(text="")
        else:
            self.lbl_big.config(text=text or "…")
            self.lbl_en.config(text=e["tr"])

    def _latest(self, role):
        return next((x for x in reversed(self.entries) if x["role"] == role), None)

    def correct(self, event):
        iid = self.tree.identify_row(event.y)
        if not iid:
            return
        e = next(x for x in self.entries if x["iid"] == iid)
        lang = "Englisch" if e["role"] == "question" else "Deutsch"
        new = simpledialog.askstring("Korrigieren", f"Was wurde wirklich gesagt? ({lang})\n(erkannt: {e['text']})",
                                     initialvalue=e["corrected"] or e["text"], parent=self.root)
        self.root.focus_set()
        if new is None:
            return
        e["corrected"] = new.strip()
        is_latest = self._latest(e["role"]) is e

        def work():
            if e["role"] == "question":
                e["tr"] = self._translate("en-de", e["corrected"])
                if is_latest:
                    self._send_osc("/question/pair", e["tr"], e["corrected"])
            else:
                if self.var_en.get():
                    e["tr"] = self._translate("de-en", e["corrected"])
                if is_latest:
                    self._send_osc("/answer/pair", e["corrected"], e["tr"])
            self.ui_q.put(("corrected", e, is_latest))

        threading.Thread(target=work, daemon=True).start()

    def _after_correct(self, e, is_latest):
        self.tree.item(e["iid"], values=self._row(e))
        if is_latest:
            self._show(e)
        if e["wav"]:
            self._save_live_log()

    def _save_live_log(self):
        """One log.csv per day; prepare_data.py picks up rows with a correction. The speaker's takes only."""
        os.makedirs(self.session_dir, exist_ok=True)
        path = os.path.join(self.session_dir, "log.csv")
        rows = {}
        if os.path.exists(path):
            with open(path, encoding="utf-8-sig") as f:
                rows = {r["filename"]: r for r in csv.DictReader(f)}
        for e in self.entries:
            if e["wav"]:
                fn = os.path.basename(e["wav"])
                rows[fn] = {"filename": fn, "recognized": e["text"], "corrected": e["corrected"], "model": e["model"]}
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["filename", "recognized", "corrected", "model"])
            w.writeheader()
            w.writerows(rows.values())

    def export(self):
        if not self.entries:
            return
        path = filedialog.asksaveasfilename(defaultextension=".txt",
                                            filetypes=[("Text", "*.txt"), ("CSV", "*.csv")])
        self.root.focus_set()
        if not path:
            return
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            if path.lower().endswith(".csv"):
                w = csv.writer(f)
                w.writerow(["time", "who", "source", "recognized", "corrected", "translation"])
                for e in self.entries:
                    w.writerow([e["time"], ROLE_LABEL[e["role"]], e["source"], e["text"], e["corrected"], e["tr"]])
            else:
                for e in self.entries:
                    f.write(f"[{e['time']}] {ROLE_LABEL[e['role']]}: {e['corrected'] or e['text']}\n")
                    if e["tr"]:
                        f.write(f"           ({e['tr']})\n")
        self.status(f"Gespeichert: {path}", GREEN)

    def clear(self):
        self.tree.delete(*self.tree.get_children())
        self.entries.clear()
        for lbl in (self.lbl_q, self.lbl_q2, self.lbl_big, self.lbl_en):
            lbl.config(text="")
        self.answer_full = ("", "")

    # loop
    def _tick(self):
        try:
            while True:
                msg = self.ui_q.get_nowait()
                if msg[0] == "status":
                    self.status(msg[1], msg[2])
                elif msg[0] == "result":
                    self._add_entry(*msg[1:])
                elif msg[0] == "corrected":
                    self._after_correct(*msg[1:])
        except queue.Empty:
            pass
        if self.recording:
            level = self.recorders[self.recording].level
            color = ORANGE if self.recording == "question" else BLUE
            secs = time.time() - self.rec_t0
            self.lbl_turn.config(text=f"● Aufnahme: {ROLE_LABEL[self.recording]}  {secs:4.1f} s")
        elif self.live:
            level = self.segmenter.level
            color = BLUE if self.segmenter.speaking else GREEN
        else:
            level, color = 0.0, GREEN
        w = min(700, int(level * 700 * 8))
        self.canvas.coords(self.bar, 0, 0, w, 14)
        self.canvas.itemconfig(self.bar, fill=RED if level > 0.3 else color)
        self.root.after(50, self._tick)

    # settings (remembered between starts)
    def _settings_vars(self):
        return {"translate": self.var_en, "osc": self.var_osc, "save_live": self.var_save,
                "sensitivity": self.var_sens, "pause": self.var_pause,
                "osc_host": self.var_osc_host, "osc_port": self.var_osc_port, "interview": self.var_interview}

    def _load_settings(self):
        try:
            with open(SETTINGS, encoding="utf-8") as f:
                s = json.load(f)
        except (OSError, ValueError):
            s = {}
        for key, var in self._settings_vars().items():
            if key in s:
                try:
                    var.set(s[key])
                except Exception:
                    pass
        if s.get("model") in self.cmb_model["values"]:
            self.cmb_model.set(s["model"])
        names = [d[1] for d in self.devices]
        if s.get("device") in names:
            self.cmb_dev.current(names.index(s["device"]))
        if s.get("qdevice") in self.cmb_qdev["values"]:
            self.cmb_qdev.set(s["qdevice"])
        if self.var_en.get():
            self._on_en_toggle()            # preload the translator
        for var in self._settings_vars().values():
            var.trace_add("write", lambda *a: self._save_settings())
        for cmb in (self.cmb_model, self.cmb_dev, self.cmb_qdev):
            cmb.bind("<<ComboboxSelected>>", lambda e: self._save_settings(), add="+")

    def _save_settings(self):
        s = {key: var.get() for key, var in self._settings_vars().items()}
        s["model"] = self.cmb_model.get()
        s["device"] = self.cmb_dev.get()
        s["qdevice"] = self.cmb_qdev.get()
        try:
            with open(SETTINGS, "w", encoding="utf-8") as f:
                json.dump(s, f, ensure_ascii=False, indent=1)
        except OSError:
            pass

    def on_close(self):
        if self.live:
            self.toggle_live()
        self.cancel_recording()
        for rec in set(self.recorders.values()):
            rec.close()
        self._save_settings()
        self.root.destroy()


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
