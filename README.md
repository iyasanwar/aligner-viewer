# Aligner Viewer

A local web page for inspecting the phoneme-group alignments produced by
`prepare_quran_dataset.forced_aligner.force_align`. It draws each waveform,
shades the detected groups with their text, and plays the whole clip, a single
group, or from any point you drag the playhead to.

This tool lives outside `prepare-quran-dataset` and imports the aligner from it,
so run it with that project's environment.

## Use

```bash
./run.sh
```

`run.sh` uses the environment of `../prepare-quran-dataset` (set
`PREPARE_QURAN_DATASET=/path/to/repo` if it lives elsewhere) and passes any
options through to `viewer.py`. If the port is taken, the next free one is used
and printed.

The page opens in your browser while the model loads in the background. Then:

1. Click **إضافة مجلد** (Add folder), or drag a folder onto the page.
2. Each audio file in it (wav, mp3, flac, ogg, m4a, opus) is aligned one by one.
   A file shows up as soon as it is ready; a progress bar tracks the rest.
3. Add more folders at any time. The side panel groups files by folder and
   has a search box.

Files are sent to the local server only and are not stored. Their results are
cached (next section), so reloading the page or adding the same folder again
is quick.

## Cache

Each result is kept in `~/.cache/aligner-viewer/` (or `$XDG_CACHE_HOME`), named
by a SHA-256 of the audio bytes together with the model, the transcript if any,
and the viewer's `CACHE_VERSION`. So:

- a file seen before is shown at once, marked **محفوظ**, without running the model,
  even if it was renamed or moved;
- a file whose audio changed, another `--model`, or a new transcript is aligned
  again;
- **أعد المحاذاة** (Re-align) under the groups runs the model on the open file
  again and replaces its cached result.

Bump `CACHE_VERSION` in `viewer.py` when a change alters what an alignment
produces. Use `--cache-dir DIR` to keep the cache elsewhere, `--no-cache` to
always run the model, or delete the folder to clear it.

Phonemes come from the model's own greedy output unless you pass
`--transcripts transcripts.json`, which maps a file name (or relative path such
as `tlog-20/1_5.flac`) to its phoneme script:

```json
{"test.wav": "ءِننننَللَااهَ..."}
```

The greedy output sometimes holds a diacritic with no letter before it, or two
diacritics on one letter. These fit no phoneme group, so they are dropped
before alignment and the page lists them. Transcripts are not cleaned this way:
a malformed transcript still fails, with its error shown.

## Other options

```bash
# Align folders at start-up instead of from the page
./run.sh path/to/folder
# ...and keep the results to reopen them instantly later
./run.sh path/to/folder --save-data aligned.json
./run.sh --from-data aligned.json
```

`--model-type {w2v2-bert,fastconformer}`, `--model` (Hub id or local
checkpoint, default `obadx/muaalem-model-v3_2`), `--batch-size`, `--host`,
`--port` (default 8000, or the next free one), `--no-browser`.

## Tests

```bash
../prepare-quran-dataset/.venv/bin/python -m pytest
```
