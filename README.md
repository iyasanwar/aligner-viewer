# Aligner Viewer

A local web page that shows how
[`force_align`](https://github.com/obadx/prepare-quran-dataset/pull/50) splits a
Quran recitation into phoneme groups. You add a folder of recordings, and for
each one you see:

- the waveform, shaded by the detected groups, with each group's text on it;
- under it, the model's own output (one spike per letter), so you can compare
  what the model hears with what the alignment adds: a start and end for every
  group.

Click a group to hear it alone, or play the whole clip and drag the playhead.

## Run it

### 1. Once: get the aligner

The viewer uses the aligner and its Python environment from
`prepare-quran-dataset`. Put both repos side by side:

```
Quran-Mualim/
├── aligner-viewer/
└── prepare-quran-dataset/
```

Then, in `prepare-quran-dataset`:

```bash
git checkout forced-aligner   # until PR #50 is merged into fastconformer
uv sync
```

### 2. Start the viewer

```bash
cd aligner-viewer
./run.sh
```

The page opens in your browser. The model loads in the background, and the
first run downloads it from Hugging Face.

If port 8000 is taken, the viewer picks the next free one and prints it.
Stop it with `Ctrl+C`.

### 3. Add recordings

Click **إضافة مجلد** (Add folder), or drag a folder onto the page. Audio files
(wav, mp3, flac, ogg, m4a, opus) are aligned one by one; each shows up in the
side panel when it is ready.

Files you checked before open at once, marked **محفوظ** (saved): see
[Cache](#cache).

## If something goes wrong

| You see | Do this |
| --- | --- |
| `Cannot find .../prepare-quran-dataset/.venv` | Run `uv sync` in `prepare-quran-dataset`, or point to it: `PREPARE_QURAN_DATASET=/path/to/repo ./run.sh` |
| `No module named 'prepare_quran_dataset.forced_aligner'` (in the terminal or on the page) | `prepare-quran-dataset` is on another branch: `git checkout forced-aligner` |
| The page says the model could not load | Check your internet connection (first run), then restart `./run.sh` |
| A file shows **فشلت المحاذاة** (alignment failed) | Its error is written under the waveform |

## Cache

Every result is saved in `~/.cache/aligner-viewer/`, named by a fingerprint
(SHA-256) of the audio, the model, and the transcript if any. So:

- a file seen before opens at once, even if renamed or moved;
- a file whose audio changed is aligned again;
- **أعد المحاذاة** (Re-align), under the groups, runs the model again on the
  open file.

To clear the cache, delete that folder.

## Options

Pass these after `./run.sh`:

| Option | What it does |
| --- | --- |
| `path/to/folder` | Align this folder at start-up instead of from the page |
| `--transcripts file.json` | Align against known phonemes, `{"1_5.flac": "ءِييَاكَ..."}`, instead of the model's own output |
| `--model ID` | Another Hub model or local checkpoint (default `obadx/muaalem-model-v3_2`) |
| `--model-type fastconformer` | For FastConformer models (default `w2v2-bert`) |
| `--port N` | Start from another port (default 8000) |
| `--no-browser` | Do not open the browser |
| `--no-cache` | Always run the model |
| `--cache-dir DIR` | Keep the cache elsewhere |
| `--save-data out.json` / `--from-data out.json` | Save start-up results to one file, and reopen it later without the model |

Notes:

- Without `--transcripts`, a few stray diacritics in the model's output may
  fit no group (a mark with no letter before it). They are dropped before
  aligning, and the page lists them.
- Recordings stay on your machine. The page sends them only to the local
  server.

## Tests

```bash
../prepare-quran-dataset/.venv/bin/python -m pytest
```

If you change how an alignment is produced, bump `CACHE_VERSION` in
`viewer.py` so old cached results are not reused.
