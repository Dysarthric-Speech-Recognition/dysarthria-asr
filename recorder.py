#!/usr/bin/env python3
"""
Aufnahme-Helfer (recording session helper)

Run inside the project venv:
    python recorder.py
    python recorder.py other_sentence_list.csv      (optional: another sentence list)

Keys (when you are NOT typing in the transcript box):
    Space        start / stop recording   (every new recording = a new take: s001_a, s001_b, ...)
    P            play the selected take
    Delete       delete the selected take
    Left/Right   previous / next sentence
    PgUp/PgDn    jump 10 sentences
    Esc          leave the transcript box

Output (all in OUT_BASE):
    audio\\s001_a.wav ...          16 kHz mono WAV, ready for training
    session2_recorded.csv          training-ready rows (filename,transcript,language)
    session2_todo.csv              takes that still need work: empty transcript or longer than 30 s
    session2_state.json            transcripts per take (lets you close and continue later)
"""
import csv
import json
import os
import string
import sys
import time
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
import sounddevice as sd
import soundfile as sf

# Settings
OUT_BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "speaker")
SENTENCE_LIST = os.path.join("prompts", "de_sentences_general.csv")   # next to this script, or in OUT_BASE
LANG = "de"
SR = 16000            # Whisper sample rate
MAX_SECONDS = 30      # Whisper limit per file

FREE_PROMPTS = []   # no free speech: everything is scripted, so no transcribing needed

HERE = os.path.dirname(os.path.abspath(__file__))
if not os.path.isdir(OUT_BASE):
    OUT_BASE = os.path.join(HERE, "recordings")
AUDIO_DIR = os.path.join(OUT_BASE, "audio")
RECORDED_CSV = os.path.join(OUT_BASE, "session2_recorded.csv")
TODO_CSV = os.path.join(OUT_BASE, "session2_todo.csv")
STATE_JSON = os.path.join(OUT_BASE, "session2_state.json")
os.makedirs(AUDIO_DIR, exist_ok=True)

BG, FG, MUTED = "#1e1e1e", "#f2f2f2", "#9a9a9a"
RED, GREEN, BLUE, GREY = "#c0392b", "#27ae60", "#2980b9", "#444444"


def find_sentence_list():
    if len(sys.argv) > 1:
        return sys.argv[1]
    for p in (os.path.join(HERE, SENTENCE_LIST), os.path.join(OUT_BASE, SENTENCE_LIST)):
        if os.path.exists(p):
            return p
    return None


def load_items(path):
    items = [{"id": f"f{i:02d}", "text": q, "free": True} for i, q in enumerate(FREE_PROMPTS, 1)]
    if path:
        with open(path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                pid = os.path.splitext(row["filename"].strip())[0]
                items.append({"id": pid, "text": row["transcript"].strip(), "free": False})
    return items


def to_16k(audio, rate):
    if rate == SR:
        return audio
    try:
        import librosa
        return librosa.resample(audio, orig_sr=rate, target_sr=SR).astype(np.float32)
    except Exception:
        n = int(len(audio) * SR / rate)
        return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)


def input_devices():
    apis = sd.query_hostapis()
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            out.append((i, f'{i}: {d["name"]}  ({apis[d["hostapi"]]["name"]})'))
    return out


class App:
    def __init__(self, root, items):
        self.root = root
        self.items = items
        self.idx = 0
        self.sel = None              # selected take filename
        self.recording = False
        self.stream = None
        self.frames = []
        self.level = 0.0
        self.rec_start = 0.0
        self.durations = {}
        self.texts = {}
        if os.path.exists(STATE_JSON):
            with open(STATE_JSON, encoding="utf-8") as f:
                self.texts = json.load(f)

        self._build_ui()
        self._pick_default_device()
        self.idx = self._first_unrecorded()
        self.show()
        self.write_csv()
        self._tick()

    # UI
    def _build_ui(self):
        r = self.root
        r.title("Aufnahme")
        r.geometry("1150x780")
        r.configure(bg=BG)

        top = tk.Frame(r, bg=BG)
        top.pack(fill="x", padx=20, pady=(14, 0))
        self.lbl_pos = tk.Label(top, bg=BG, fg=MUTED, font=("Segoe UI", 14))
        self.lbl_pos.pack(side="left")
        tk.Label(top, text="Mikrofon:", bg=BG, fg=MUTED, font=("Segoe UI", 11)).pack(side="right", padx=(0, 6))
        self.devices = input_devices()
        self.cmb_dev = ttk.Combobox(top, state="readonly", width=55, values=[d[1] for d in self.devices])
        self.cmb_dev.pack(side="right")
        self.cmb_dev.bind("<<ComboboxSelected>>", lambda e: self._set_device(self.devices[self.cmb_dev.current()][0]))

        self.lbl_tag = tk.Label(r, bg=BG, fg="#f39c12", font=("Segoe UI", 16, "bold"))
        self.lbl_tag.pack(pady=(24, 0))
        self.lbl_text = tk.Label(r, bg=BG, fg=FG, font=("Segoe UI", 40, "bold"),
                                 wraplength=1080, justify="center")
        self.lbl_text.pack(pady=(6, 18), padx=20, fill="x")

        self.canvas = tk.Canvas(r, width=700, height=18, bg="#2b2b2b", highlightthickness=0)
        self.canvas.pack()
        self.bar = self.canvas.create_rectangle(0, 0, 0, 18, fill=GREEN, width=0)

        btns = tk.Frame(r, bg=BG)
        btns.pack(pady=18)

        def mk(text, cmd, color):
            b = tk.Button(btns, text=text, command=cmd, bg=color, fg="white", activebackground=color,
                          font=("Segoe UI", 15, "bold"), relief="flat", padx=16, pady=10, takefocus=0)
            b.pack(side="left", padx=6)
            return b

        mk("◀  Zurück", lambda: self.go(-1), GREY)
        self.btn_rec = mk("●  Aufnehmen  (Leertaste)", self.toggle_record, RED)
        mk("▶  Anhören  (P)", self.play, BLUE)
        mk("✖  Löschen  (Entf)", self.delete, GREY)
        mk("Weiter  ▶", lambda: self.go(1), GREY)

        mid = tk.Frame(r, bg=BG)
        mid.pack(fill="both", expand=True, padx=20)
        left = tk.Frame(mid, bg=BG)
        left.pack(side="left", fill="y")
        tk.Label(left, text="Aufnahmen für diesen Satz:", bg=BG, fg=MUTED, font=("Segoe UI", 11)).pack(anchor="w")
        self.lst = tk.Listbox(left, width=24, height=7, font=("Consolas", 13), bg="#2b2b2b", fg=FG,
                              selectbackground=BLUE, highlightthickness=0, activestyle="none", exportselection=False)
        self.lst.pack(anchor="w", pady=4)
        self.lst.bind("<<ListboxSelect>>", self._on_select)
        self.lst.bind("<Double-Button-1>", lambda e: self.play())

        right = tk.Frame(mid, bg=BG)
        right.pack(side="left", fill="both", expand=True, padx=(24, 0))
        tk.Label(right, text="Was wurde wirklich gesagt? (geht so in die CSV – bei Abweichung korrigieren)",
                 bg=BG, fg=MUTED, font=("Segoe UI", 11)).pack(anchor="w")
        self.var_text = tk.StringVar()
        self.entry = tk.Entry(right, textvariable=self.var_text, font=("Segoe UI", 17), bg="#2b2b2b", fg=FG,
                              insertbackground=FG, relief="flat")
        self.entry.pack(fill="x", pady=4, ipady=6)
        self.entry.bind("<KeyRelease>", self._on_text_edit)
        self.lbl_status = tk.Label(right, bg=BG, fg=FG, font=("Segoe UI", 13), anchor="w", justify="left")
        self.lbl_status.pack(fill="x", pady=(14, 0))

        self.lbl_total = tk.Label(r, bg=BG, fg=MUTED, font=("Segoe UI", 11))
        self.lbl_total.pack(side="bottom", pady=8)

        r.bind("<Key>", self.on_key)
        r.protocol("WM_DELETE_WINDOW", self.on_close)

    # devices
    def _pick_default_device(self):
        choice = None
        for n, (i, name) in enumerate(self.devices):
            if "realtek" in name.lower() and "MME" in name:
                choice = n
                break
        if choice is None:
            default_in = sd.default.device[0]
            for n, (i, _) in enumerate(self.devices):
                if i == default_in:
                    choice = n
        if choice is None and self.devices:
            choice = 0
        if choice is not None:
            self.cmb_dev.current(choice)
            self._set_device(self.devices[choice][0])

    def _set_device(self, dev):
        self.device = dev
        try:
            sd.check_input_settings(device=dev, channels=1, samplerate=SR, dtype="float32")
            self.rate = SR
        except Exception:
            self.rate = int(sd.query_devices(dev)["default_samplerate"])
        self.status(f"Mikrofon gewählt (Aufnahme mit {self.rate} Hz, gespeichert als 16 kHz).")
        self.root.focus_set()

    # data helpers
    def item(self):
        return self.items[self.idx]

    def takes(self, pid):
        return [f"{pid}_{c}.wav" for c in string.ascii_lowercase
                if os.path.exists(os.path.join(AUDIO_DIR, f"{pid}_{c}.wav"))]

    def next_take_name(self, pid):
        for c in string.ascii_lowercase:
            fn = f"{pid}_{c}.wav"
            if not os.path.exists(os.path.join(AUDIO_DIR, fn)):
                return fn
        return None

    def duration(self, fn):
        if fn not in self.durations:
            try:
                self.durations[fn] = sf.info(os.path.join(AUDIO_DIR, fn)).duration
            except Exception:
                self.durations[fn] = 0.0
        return self.durations[fn]

    def text_for(self, fn, it):
        if fn in self.texts:
            return self.texts[fn]
        return "" if it["free"] else it["text"]

    def _first_unrecorded(self):
        for n, it in enumerate(self.items):
            if not self.takes(it["id"]):
                return n
        return 0

    def save_state(self):
        with open(STATE_JSON, "w", encoding="utf-8") as f:
            json.dump(self.texts, f, ensure_ascii=False, indent=1)

    def write_csv(self):
        ready, todo = [], []
        for it in self.items:
            for fn in self.takes(it["id"]):
                text = self.text_for(fn, it).strip()
                row = [fn, text, LANG]
                (ready if text and self.duration(fn) <= MAX_SECONDS else todo).append(row)
        for path, rows in ((RECORDED_CSV, ready), (TODO_CSV, todo)):
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["filename", "transcript", "language"])
                w.writerows(rows)

    # display
    def show(self, select=None):
        it = self.item()
        tk_takes = self.takes(it["id"])
        mark = f"   ✓ {len(tk_takes)} Aufnahme(n)" if tk_takes else ""
        self.lbl_pos.config(text=f"{self.idx + 1} / {len(self.items)}   ·   {it['id']}{mark}")
        self.lbl_tag.config(text="FREIE REDE – frei antworten, 1–2 Minuten" if it["free"] else "")
        self.lbl_text.config(text=it["text"])

        self.lst.delete(0, "end")
        for fn in tk_takes:
            self.lst.insert("end", f"{fn:<12} {self.duration(fn):5.1f} s")
        if tk_takes:
            sel = select if select in tk_takes else tk_takes[-1]
            n = tk_takes.index(sel)
            self.lst.selection_set(n)
            self.lst.see(n)
            self.sel = sel
            self.var_text.set(self.text_for(sel, it))
            self.entry.config(state="normal")
        else:
            self.sel = None
            self.var_text.set("")
            self.entry.config(state="disabled")
        self._update_total()

    def _update_total(self):
        done, n_takes, secs = 0, 0, 0.0
        for it in self.items:
            t = self.takes(it["id"])
            if t:
                done += 1
                n_takes += len(t)
                secs += sum(self.duration(fn) for fn in t)
        self.lbl_total.config(text=f"Gesamt: {done} von {len(self.items)} Sätzen · {n_takes} Aufnahmen · "
                                   f"{secs / 60:.1f} Minuten Audio")

    def status(self, msg, color=FG):
        self.lbl_status.config(text=msg, fg=color)

    # actions
    def go(self, step):
        if self.recording:
            return
        sd.stop()
        self.idx = max(0, min(len(self.items) - 1, self.idx + step))
        self.show()
        self.status("")

    def toggle_record(self):
        if self.recording:
            self.stop_record()
        else:
            self.start_record()

    def start_record(self):
        sd.stop()
        if self.next_take_name(self.item()["id"]) is None:
            self.status("Zu viele Aufnahmen für diesen Satz.", RED)
            return
        self.frames = []
        try:
            self.stream = sd.InputStream(device=self.device, channels=1, samplerate=self.rate,
                                         dtype="float32", callback=self._audio_cb)
            self.stream.start()
        except Exception as e:
            self.status(f"Mikrofon-Fehler: {e}", RED)
            return
        self.recording = True
        self.rec_start = time.time()
        self.btn_rec.config(text="■  STOPP  (Leertaste)", bg="#e74c3c")
        self.root.configure(bg="#3a1414")

    def _audio_cb(self, indata, frames, t, status):
        self.frames.append(indata.copy())
        self.level = float(np.sqrt(np.mean(indata ** 2)))

    def stop_record(self):
        self.stream.stop()
        self.stream.close()
        self.stream = None
        self.recording = False
        self.level = 0.0
        self.btn_rec.config(text="●  Aufnehmen  (Leertaste)", bg=RED)
        self.root.configure(bg=BG)

        if not self.frames:
            self.status("Nichts aufgenommen.", RED)
            return
        audio = to_16k(np.concatenate(self.frames)[:, 0], self.rate)
        if len(audio) < 0.3 * SR:
            self.status("Zu kurz – verworfen.", RED)
            return

        it = self.item()
        fn = self.next_take_name(it["id"])
        sf.write(os.path.join(AUDIO_DIR, fn), np.clip(audio, -1, 1), SR, subtype="PCM_16")
        self.durations[fn] = len(audio) / SR
        self.texts[fn] = "" if it["free"] else it["text"]
        self.save_state()
        self.write_csv()
        self.show(select=fn)

        d = self.durations[fn]
        if it["free"]:
            self.status(f"Gespeichert: {fn} ({d:.0f} s). Freie Rede → später schneiden und abtippen "
                        f"(steht in session2_todo.csv).", "#f39c12")
        elif d > MAX_SECONDS:
            self.status(f"Gespeichert: {fn}, aber {d:.0f} s ist länger als 30 s – bitte kürzer aufnehmen.", "#f39c12")
        else:
            self.status(f"Gespeichert: {fn} ({d:.1f} s).  P = anhören · Leertaste = noch eine Aufnahme · → = weiter",
                        GREEN)

    def play(self):
        if self.recording or not self.sel:
            return
        data, sr = sf.read(os.path.join(AUDIO_DIR, self.sel), dtype="float32")
        sd.stop()
        sd.play(data, sr)
        self.status(f"Spielt: {self.sel}")

    def delete(self):
        if self.recording or not self.sel:
            return
        fn = self.sel
        if not messagebox.askyesno("Löschen", f"{fn} löschen?"):
            self.root.focus_set()
            return
        sd.stop()
        os.remove(os.path.join(AUDIO_DIR, fn))
        self.texts.pop(fn, None)
        self.durations.pop(fn, None)
        self.save_state()
        self.write_csv()
        self.show()
        self.status(f"Gelöscht: {fn}")
        self.root.focus_set()

    def _on_select(self, _):
        sel = self.lst.curselection()
        tk_takes = self.takes(self.item()["id"])
        if sel and sel[0] < len(tk_takes):
            self.sel = tk_takes[sel[0]]
            self.var_text.set(self.text_for(self.sel, self.item()))
        self.root.focus_set()

    def _on_text_edit(self, e):
        if e.keysym == "Escape":
            self.root.focus_set()
            return
        if self.sel:
            self.texts[self.sel] = self.var_text.get()
            self.save_state()
            self.write_csv()

    def on_key(self, e):
        if self.root.focus_get() is self.entry:
            if e.keysym in ("Escape", "Return"):
                self.root.focus_set()
            return
        k = e.keysym
        if k == "space":
            self.toggle_record()
        elif k.lower() == "p":
            self.play()
        elif k in ("Delete", "BackSpace"):
            self.delete()
        elif k == "Right":
            self.go(1)
        elif k == "Left":
            self.go(-1)
        elif k == "Next":
            self.go(10)
        elif k == "Prior":
            self.go(-10)

    def _tick(self):
        w = min(700, int(self.level * 700 * 6))
        self.canvas.coords(self.bar, 0, 0, w, 18)
        self.canvas.itemconfig(self.bar, fill=RED if self.level > 0.15 else GREEN)
        if self.recording:
            secs = time.time() - self.rec_start
            limit = "" if self.item()["free"] else f"  (max {MAX_SECONDS} s)"
            self.status(f"● Aufnahme läuft … {secs:4.1f} s{limit}   – Leertaste zum Stoppen", "#ff6b6b")
        self.root.after(50, self._tick)

    def on_close(self):
        if self.recording:
            self.stop_record()
        sd.stop()
        self.save_state()
        self.write_csv()
        self.root.destroy()


def main():
    path = find_sentence_list()
    root = tk.Tk()
    if not path:
        messagebox.showwarning("Satzliste fehlt",
                               f"{SENTENCE_LIST} nicht gefunden.\nLege die Datei neben recorder.py.\n"
                               "Es werden nur die Fragen für freie Rede angezeigt.")
    App(root, load_items(path))
    root.mainloop()


if __name__ == "__main__":
    main()
