# dysarthria-asr

Speech recognition for one person at a time. We fine-tune Whisper on about an hour of
recordings of someone with dysarthria and run it locally and live. Translation between German
and English and OSC output to TouchDesigner are optional.

So far it's built around one speaker, a collaborator with spastic dysarthria who records with us
and uses the app in interviews. Some settings in the code are still tuned to that one voice. The
next step is making it something a new speaker can set up without us.

*Kurz auf Deutsch:* Spracherkennung für Menschen mit Dysarthrie. Whisper wird mit etwa einer
Stunde eigener Aufnahmen an eine Person angepasst und läuft komplett lokal, ohne Cloud. Bisher ist
es ein Prototyp für einen Sprecher.

## Results

Test set: 119 takes of 95 sentences that never appeared in training. WER with 95% bootstrap CI:

```
whisper-large-v3-turbo, no fine-tuning          > 100%
full fine-tune of the lower 8 encoder layers     35.2%   [29.8, 40.7]
VI-LoRA on the encoder, avg of 3 best epochs     23.5%   [18.5, 28.5]
```

All runs: [results/compare_v4.txt](results/compare_v4.txt)

## What it does

Only the encoder gets adapters. Dysarthria changes how speech sounds, and the encoder handles
sound. The decoder is frozen: it already knows German, and frozen it can't just memorise our
sentence list. We use LoRA rank 32 on the encoder attention. The variational version from
Pokel et al. did best for us. Full fine-tuning of the lower layers did worse (see above).

Some things we learned the hard way:

- Split by sentence, not by recording. Otherwise repeated takes of the same sentence end up in
  both train and test, and the numbers look much better than they are.
- Our two sessions were recorded at very different levels: around −19 dBFS with a lot of
  clipping, then −38 dBFS. Everything is trimmed and normalised to −23 dBFS, both in training
  and in the live app.
- Our collaborator pauses up to ~0.8 s between words, so live mode waits 1.3 s of silence before it ends a phrase.
- The laptop has a 6 GB RTX 3060, and TouchDesigner runs next to the app. Once VRAM spilled into
  system RAM, one phrase took almost 8 minutes. So the app keeps a single Whisper in memory and
  adds the personal encoder changes on top, compressed to about 25 MB. That costs almost nothing in
  accuracy: 24.0% vs 23.7% WER.

Training takes about an hour on that same laptop GPU.

## Files

```
recorder.py                 guided recording of prompt sentences, level/clipping check
prompts/                    290 general German sentences to record
pipeline/prepare_data.py    manifest + sentence-level train/val/test split
pipeline/train.py           training (--method lora | vilora | fullenc)
pipeline/evaluate.py        WER on the test split
pipeline/compare.py         model comparison with bootstrap CIs
pipeline/average.py         averaging of the best epochs
pipeline/engine.py          inference, shared Whisper + personal adapter
asr_app.py                  the app (tkinter)
docs/pipeline_notes_ru.md   our working notes, in Russian
```

## Setup

Windows, NVIDIA GPU, Python 3.10:

```
python -m venv venv
venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
venv\Scripts\python -m pip install -r requirements.txt
```

Whisper and the opus-mt translation models download from Hugging Face on first run.

## Running

```
start_recorder.bat                                     record
venv\Scripts\python pipeline\prepare_data.py           build the dataset
venv\Scripts\python pipeline\train.py --method vilora  train
venv\Scripts\python pipeline\evaluate.py --model models\<name>
start_app.bat                                          use it
```

`train.py --max-steps 5 --out models\test` is a quick check that everything runs.

In the app, Space starts and stops live mode. Double-click a line to correct it. Corrected
takes go into training the next time you run `prepare_data.py`.

In interview mode someone asks in English and our collaborator answers in German. Q records the
question, Z records the answer, and Esc cancels.

OSC goes to 127.0.0.1:9000 by default. Pairs are always German first, then English:

```
/question/pair     de en
/answer/pair       de en      one phrase
/answer/full       de en      whole answer since the last question
/question/active   1|0
/answer/active     1|0
/turn              question|answer
```

## Data

There are no recordings or trained models in this repo. They're a real person's voice, and they stay
with that person. `data/` and `models/` are in `.gitignore`.

## License

The code is MIT. Whisper large-v3-turbo is MIT, and Helsinki-NLP opus-mt-de-en / en-de are CC-BY 4.0.
