"""Local web viewer for phoneme-group alignments.

Serves a page that draws each waveform split into the phoneme groups found by
:func:`force_align`. Sample folders are added from the page itself::

    page: "Add folder" ──► POST /api/align (one file at a time)
        ──► phonemes (transcripts.json or the model's greedy CTC output)
        ──► force_align ──► groups drawn over the waveform

Usage::

    # Open the viewer, then add sample folders from the page
    python viewer.py

    # Or align files at start-up
    python viewer.py assets/audio-sampels

    # Align against known phonemes instead of the model's own output
    python viewer.py \\
        assets/audio-sampels --transcripts transcripts.json

    # Results are cached by file content (see ResultCache): reopening a
    # folder only runs the model on new or changed files.

    # Save the results, then reopen them later without loading a model
    python viewer.py \\
        assets/audio-sampels --save-data aligned.json
    python viewer.py --from-data aligned.json

``transcripts.json`` maps a file name (or path) to its phoneme script::

    {"test.wav": "ءِننننَللَااهَ..."}
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import mimetypes
import sys
import threading
import webbrowser
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import parse_qs, urlsplit

if TYPE_CHECKING:  # the aligner pulls in torch; --from-data does not need it
    from prepare_quran_dataset.forced_aligner.forced_aligner import ModelType

AUDIO_EXTENSIONS = frozenset({".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus"})
DEFAULT_MODEL = "obadx/muaalem-model-v3_2"
PAGE_PATH = Path(__file__).resolve().parent / "static" / "viewer.html"
PhonemeSource = Literal["transcript", "greedy"]
# Bump when a change here alters what an alignment produces, so cached
# results made by an older version are not reused.
CACHE_VERSION = 2


# ---- Data model ----


@dataclass
class GroupSpan:
    """One aligned phoneme group in milliseconds (end exclusive)."""

    text: str
    start: int
    end: int


@dataclass
class FileResult:
    """Alignment result of one audio file, as sent to the page.

    Attributes:
        name: File name shown in the side panel.
        path: Absolute path of the audio file on disk, ``None`` for uploads.
        duration_ms: Audio duration in milliseconds.
        phonemes: Phoneme script the audio was aligned against.
        source: ``"transcript"`` when the script came from the transcripts
            file, ``"greedy"`` when it is the model's own CTC output.
        groups: Aligned phoneme groups, in order (the aligner's output).
        error: Why the file could not be aligned, if it failed.
        frames: The model's raw output: the phoneme it picked in each frame,
            ``""`` where it picked the CTC blank (the aligner's input).
        frame_ms: Length of one model frame in milliseconds.
        dropped: Characters of the model's greedy output that fit no phoneme
            group (e.g. a diacritic with no letter before it) and were removed
            before alignment.
        cached: Whether this result was read from the cache instead of
            running the model.
    """

    name: str
    path: str | None
    duration_ms: int
    phonemes: str
    source: PhonemeSource
    groups: list[GroupSpan] = field(default_factory=list)
    error: str | None = None
    frames: list[str] = field(default_factory=list)
    frame_ms: float = 0.0
    dropped: str = ""
    cached: bool = False


# ---- Inputs ----


def find_audio_files(paths: Sequence[Path]) -> list[Path]:
    """Expand files and directories into a sorted, de-duplicated audio list.

    Directories are searched recursively for :data:`AUDIO_EXTENSIONS`.

    Args:
        paths: Audio files and/or directories.

    Returns:
        Resolved audio file paths, sorted by path.

    Raises:
        ValueError: If a path does not exist or no audio file is found.

    Example:
        >>> find_audio_files([Path("does-not-exist")])
        Traceback (most recent call last):
        ValueError: Path does not exist: does-not-exist
    """
    found: set[Path] = set()
    for path in paths:
        if path.is_dir():
            found.update(
                p.resolve()
                for p in path.rglob("*")
                if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
            )
        elif path.is_file():
            found.add(path.resolve())
        else:
            raise ValueError(f"Path does not exist: {path}")
    if not found:
        raise ValueError(f"No audio files found in: {', '.join(map(str, paths))}")
    return sorted(found)


def load_transcripts(path: Path | None) -> dict[str, str]:
    """Read a ``{file name or path: phoneme script}`` JSON file.

    Args:
        path: The JSON file, or ``None`` for no transcripts.

    Returns:
        The mapping (empty when ``path`` is ``None``).

    Raises:
        ValueError: If the file is not a JSON object of strings.

    Example:
        >>> load_transcripts(None)
        {}
    """
    if path is None:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in data.items()
    ):
        raise ValueError(f"{path} must be a JSON object of {{file: phonemes}} strings")
    return data


def lookup_transcript(audio: Path, transcripts: dict[str, str]) -> str | None:
    """Find the transcript of ``audio`` by exact path, then by file name.

    Example:
        >>> lookup_transcript(Path("/a/test.wav"), {"test.wav": "قُل"})
        'قُل'
        >>> lookup_transcript(Path("/a/other.wav"), {"test.wav": "قُل"}) is None
        True
    """
    for key in (str(audio), audio.name):
        if key in transcripts:
            return transcripts[key]
    return None


# ---- Alignment ----


def greedy_phonemes(token_ids: Sequence[int], id_to_token: dict[int, str], blank_id: int) -> str:
    """Collapse frame-wise argmax ids into a phoneme script (greedy CTC decode).

    Args:
        token_ids: Argmax token id of every frame.
        id_to_token: Phoneme vocabulary, id to character.
        blank_id: CTC blank id, dropped from the output.

    Returns:
        The decoded phoneme script.

    Example:
        >>> greedy_phonemes([0, 5, 5, 0, 5, 7, 7], {5: "ق", 7: "ل"}, blank_id=0)
        'ققل'
    """
    out: list[str] = []
    prev: int | None = None
    for tid in token_ids:
        if tid != prev and tid != blank_id:
            out.append(id_to_token[tid])
        prev = tid
    return "".join(out)


def drop_ungrouped(phonemes: str) -> tuple[str, str]:
    """Keep only the characters that fall into a phoneme group.

    The model's greedy output can hold a diacritic with no letter before
    it, or two diacritics on one letter. ``chunck_phonemes`` places these in
    no group, so the aligner rejects the whole script. Dropping them lets
    the rest of the clip be aligned.

    Returns:
        ``(kept, dropped)``: the groupable script without spaces, and the
        removed characters in order.

    Example:
        >>> drop_ungrouped("\u064eقَال")
        ('قَال', '\u064e')
        >>> drop_ungrouped("قُل هُوَ")
        ('قُلهُوَ', '')
    """
    from quran_transcript import chunck_phonemes

    script = phonemes.replace(" ", "")
    kept, dropped, pos = [], [], 0
    for group in chunck_phonemes(script):
        at = script.index(group, pos)
        dropped.append(script[pos:at])
        kept.append(group)
        pos = at + len(group)
    dropped.append(script[pos:])
    return "".join(kept), "".join(dropped)


def frame_tokens(token_ids: Sequence[int], id_to_token: dict[int, str], blank_id: int) -> list[str]:
    """Name the phoneme the model picked in each frame, ``""`` for blank.

    This is what the model itself returns: a short spike per sound, with
    no start or end, which is why forced alignment is needed.

    Example:
        >>> frame_tokens([0, 5, 0, 0, 7, 7], {5: "ق", 7: "ل"}, blank_id=0)
        ['', 'ق', '', '', 'ل', 'ل']
    """
    return ["" if tid == blank_id else id_to_token[tid] for tid in token_ids]


def to_group_spans(groups: Sequence[str], spans: Sequence[tuple[int, int]]) -> list[GroupSpan]:
    """Pair group texts with their ``(start, end)`` spans.

    Raises:
        ValueError: If the two sequences differ in length.

    Example:
        >>> to_group_spans(["قُ", "ل"], [(0, 120), (120, 300)])
        [GroupSpan(text='قُ', start=0, end=120), GroupSpan(text='ل', start=120, end=300)]
    """
    if len(groups) != len(spans):
        raise ValueError(f"{len(groups)} groups but {len(spans)} spans")
    return [GroupSpan(text, start, end) for text, (start, end) in zip(groups, spans)]


AudioSource = tuple[str, "Path | bytes"]  # (display name, file path or raw bytes)


def align_sources(
    sources: Sequence[AudioSource],
    transcripts: dict[str, str],
    model_type: ModelType,
    model_name_or_path: str,
    batch_size: int = 16,
) -> list[FileResult]:
    """Align every source; one source failing does not stop the others.

    Sources without a transcript are aligned against the model's own greedy
    output, so the page shows where the model heard each group.

    Args:
        sources: ``(name, audio)`` pairs; audio is a file path or raw bytes.
        transcripts: Known phoneme scripts, see :func:`lookup_transcript`.
        model_type: ``"w2v2-bert"`` or ``"fastconformer"``.
        model_name_or_path: Hub id or local checkpoint.
        batch_size: Sources per model forward pass.

    Returns:
        One :class:`FileResult` per source, in input order.
    """
    from prepare_quran_dataset.forced_aligner.forced_aligner import (
        compute_emissions,
        count_audio_frames,
        force_align,
        load_aligner_model,
        load_audio,
        split_phoneme_groups,
    )

    aligner = load_aligner_model(model_type, model_name_or_path)
    id_to_token = {i: t for t, i in aligner.phoneme_vocab.items()}
    audios = [audio for _, audio in sources]
    results: list[FileResult] = []
    waves: dict[int, Any] = {}
    for i, (name, audio) in enumerate(sources):
        result = FileResult(
            name=name,
            path=str(audio) if isinstance(audio, Path) else None,
            duration_ms=0,
            phonemes="",
            source="greedy",
        )
        results.append(result)
        try:
            waves[i] = load_audio(audio, aligner.sampling_rate)
        except Exception as exc:  # unreadable or unsupported audio
            result.error = f"Could not read audio: {exc}"
            continue
        result.duration_ms = round(len(waves[i]) * 1000 / aligner.sampling_rate)
        known = lookup_transcript(Path(result.path or name), transcripts)
        if known is not None:
            result.phonemes, result.source = known, "transcript"

    # The model's own output for every file, shown on the page next to the
    # alignment; files without a transcript are also aligned against it.
    frame_ms = aligner.samples_per_frame * 1000 / aligner.sampling_rate
    loaded = list(waves)
    for start in range(0, len(loaded), batch_size):
        chunk = loaded[start : start + batch_size]
        emissions = compute_emissions(aligner, [waves[i] for i in chunk])
        for i, emission in zip(chunk, emissions):
            n = count_audio_frames(len(waves[i]), aligner.samples_per_frame)
            ids = emission.argmax(-1).tolist()[:n]
            results[i].frames = frame_tokens(ids, id_to_token, aligner.blank_id)
            results[i].frame_ms = frame_ms
            if results[i].source == "greedy":
                raw = greedy_phonemes(ids, id_to_token, aligner.blank_id)
                results[i].phonemes, results[i].dropped = drop_ungrouped(raw)

    def attach(result: FileResult, spans: Sequence[tuple[int, int]]) -> None:
        result.groups = to_group_spans(split_phoneme_groups(result.phonemes), spans)

    ok = list(waves)
    try:
        all_spans = force_align(
            [audios[i] for i in ok],
            [results[i].phonemes for i in ok],
            model_type,
            model_name_or_path,
            batch_size=batch_size,
        )
        for i, spans in zip(ok, all_spans):
            attach(results[i], spans)
    except ValueError:
        # Retry one by one so a bad sample only fails itself.
        for i in ok:
            try:
                (spans,) = force_align(
                    [audios[i]], [results[i].phonemes], model_type, model_name_or_path
                )
                attach(results[i], spans)
            except ValueError as exc:
                results[i].error = str(exc)
    return results


# ---- Page data ----


def result_to_page(result: FileResult, audio_url: str | None) -> dict[str, Any]:
    """Serialise a result for the page, without the local path.

    Example:
        >>> r = FileResult("a.wav", "/x/a.wav", 300, "قُ", "greedy",
        ...                [GroupSpan("قُ", 0, 300)])
        >>> page = result_to_page(r, "audio/0")
        >>> page["audio"], page["groups"], "path" in page
        ('audio/0', [{'text': 'قُ', 'start': 0, 'end': 300}], False)
    """
    data = asdict(result)
    del data["path"]
    return {**data, "audio": audio_url}


def save_results(path: Path, results: Sequence[FileResult], model: str) -> None:
    """Write results to JSON so they can be reopened with ``--from-data``."""
    payload = {"model": model, "files": [asdict(r) for r in results]}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def load_results(path: Path) -> tuple[list[FileResult], str]:
    """Read results written by :func:`save_results`.

    Returns:
        The results and the model name they were aligned with.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    results = [
        FileResult(**{**f, "groups": [GroupSpan(**g) for g in f["groups"]]})
        for f in payload["files"]
    ]
    return results, payload["model"]


# ---- Cache ----


def default_cache_dir() -> Path:
    """``$XDG_CACHE_HOME/aligner-viewer``, or ``~/.cache/aligner-viewer``."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "aligner-viewer"


class ResultCache:
    """Alignment results on disk, keyed by what produced them.

    The key hashes the audio bytes (not the file name or date), the model,
    the transcript if any, and :data:`CACHE_VERSION`. So a renamed or moved
    file is still found, while a changed file, another model or a newer
    viewer gets aligned again.

    Example:
        >>> import tempfile
        >>> cache = ResultCache(Path(tempfile.mkdtemp()))
        >>> key = cache.key(b"audio", "w2v2-bert", "m", None)
        >>> cache.get(key) is None
        True
        >>> cache.put(key, FileResult("a.wav", None, 10, "قُ", "greedy",
        ...                           [GroupSpan("قُ", 0, 10)]))
        >>> hit = cache.get(key, name="b.wav")
        >>> hit.name, hit.cached, hit.groups[0].text
        ('b.wav', True, 'قُ')
        >>> key == cache.key(b"audio!", "w2v2-bert", "m", None)
        False
    """

    def __init__(self, root: Path) -> None:
        self.root = root

    @staticmethod
    def key(audio: bytes, model_type: str, model: str, transcript: str | None) -> str:
        """Hex digest naming one alignment of ``audio``."""
        stamp = model
        local = Path(model)
        if local.exists():  # a local checkpoint can change under the same path
            stamp += f"@{local.stat().st_mtime_ns}"
        meta = json.dumps([CACHE_VERSION, model_type, stamp, transcript], ensure_ascii=False)
        digest = hashlib.sha256(meta.encode())
        digest.update(hashlib.sha256(audio).digest())
        return digest.hexdigest()

    def _path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str, name: str | None = None, path: str | None = None) -> FileResult | None:
        """The cached result for ``key``, renamed to ``name``; ``None`` if absent."""
        try:
            data = json.loads(self._path(key).read_text(encoding="utf-8"))
            result = FileResult(**{**data, "groups": [GroupSpan(**g) for g in data["groups"]]})
        except (OSError, ValueError, TypeError, KeyError):  # missing or unreadable
            return None
        result.name = name or result.name
        result.path, result.cached = path, True
        return result

    def put(self, key: str, result: FileResult) -> None:
        """Store ``result``; a cache that cannot be written is skipped."""
        data = {**asdict(result), "path": None, "cached": False}
        target = self._path(key)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            tmp.replace(target)
        except OSError as exc:
            print(f"Could not write cache {target}: {exc}", file=sys.stderr)


Aligner = Any  # align_sources, or a stand-in with its signature


def cached_align(
    sources: Sequence[AudioSource],
    transcripts: dict[str, str],
    cache: ResultCache | None,
    model_type: str,
    model: str,
    align: Aligner,
    force: bool = False,
) -> list[FileResult]:
    """Align ``sources``, running ``align`` only on those not in ``cache``.

    Args:
        sources: ``(name, audio)`` pairs; audio is a file path or raw bytes.
        transcripts: Known phoneme scripts, see :func:`lookup_transcript`.
        cache: Where results are kept; ``None`` disables caching.
        model_type: Part of the cache key.
        model: Part of the cache key.
        align: Called as ``align(sources, transcripts)`` for the misses.
        force: Align every source again and overwrite its cached result.

    Returns:
        One :class:`FileResult` per source, in input order.
    """
    results: list[FileResult | None] = [None] * len(sources)
    keys: dict[int, str] = {}
    for i, (name, audio) in enumerate(sources):
        if cache is None:
            continue
        try:
            data = audio.read_bytes() if isinstance(audio, Path) else audio
        except OSError:
            continue  # align() reports the read error
        path = str(audio) if isinstance(audio, Path) else None
        transcript = lookup_transcript(Path(path or name), transcripts)
        keys[i] = cache.key(data, model_type, model, transcript)
        if not force:
            results[i] = cache.get(keys[i], name=name, path=path)
    misses = [i for i, r in enumerate(results) if r is None]
    if misses:
        for i, result in zip(misses, align([sources[i] for i in misses], transcripts)):
            results[i] = result
            if i in keys:
                cache.put(keys[i], result)
    return results  # type: ignore[return-value]


# ---- Server ----


MAX_UPLOAD_BYTES = 200 * 1024 * 1024


def read_page() -> bytes:
    """Return the viewer HTML that sits next to this script."""
    return PAGE_PATH.read_bytes()


class ViewerState:
    """What the server holds: start-up results and the model settings.

    Files added from the page are aligned on request and kept by the page,
    not here, so the server never writes uploads to disk.
    """

    def __init__(
        self,
        results: Sequence[FileResult],
        model_type: ModelType,
        model: str,
        transcripts: dict[str, str] | None = None,
        aligner: Any = None,
        cache: ResultCache | None = None,
    ) -> None:
        self.results = list(results)
        self.model_type = model_type
        self.model = model
        self.transcripts = transcripts or {}
        self.cache = cache
        self.model_ready = threading.Event()
        self.model_error: str | None = None
        self._lock = threading.Lock()
        # ``aligner`` replaces :func:`align_sources` in tests.
        self._align = aligner or partial(align_sources, model_type=model_type, model_name_or_path=model)

    def preload(self) -> None:
        """Load the model in the background so the first file aligns sooner."""

        def load() -> None:
            try:
                from prepare_quran_dataset.forced_aligner.forced_aligner import (
                    load_aligner_model,
                )

                with self._lock:
                    load_aligner_model(self.model_type, self.model)
            except Exception as exc:  # shown on the page
                self.model_error = str(exc)
            self.model_ready.set()

        threading.Thread(target=load, daemon=True).start()

    def align(self, name: str, audio: bytes, force: bool = False) -> FileResult:
        """Align one uploaded file, from the cache when it was seen before.

        Cache hits return at once; the model runs one request at a time.
        """
        ran: list[bool] = []

        def run(sources: Sequence[AudioSource], transcripts: dict[str, str]) -> list[FileResult]:
            ran.append(True)
            with self._lock:
                return self._align(sources, transcripts)

        (result,) = cached_align(
            [(name, audio)], self.transcripts, self.cache, self.model_type, self.model, run, force
        )
        if ran:
            self.model_ready.set()
        return result

    def page_data(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "model_ready": self.model_ready.is_set() and not self.model_error,
            "model_error": self.model_error,
            "cache": str(self.cache.root) if self.cache else None,
            "files": [
                result_to_page(r, f"audio/{i}" if r.path else None)
                for i, r in enumerate(self.results)
            ],
        }


class ViewerHandler(BaseHTTPRequestHandler):
    """Routes: ``GET /``, ``GET /data.json``, ``GET /audio/<i>``,
    ``POST /api/align?name=<name>[&force=1]`` (body: the audio bytes)."""

    def __init__(self, *args: Any, page: bytes, state: ViewerState, **kwargs: Any) -> None:
        self.page, self.state = page, state
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:  # noqa: N802 (http.server naming)
        route = urlsplit(self.path).path
        results = self.state.results
        if route in ("/", "/index.html"):
            self._send(self.page, "text/html; charset=utf-8")
        elif route == "/data.json":
            self._send_json(self.state.page_data())
        elif route.startswith("/audio/") and route[7:].isdigit() and int(route[7:]) < len(results):
            path = results[int(route[7:])].path
            if not path or not Path(path).is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            mime = mimetypes.guess_type(path)[0] or "application/octet-stream"
            self._send(Path(path).read_bytes(), mime)
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        url = urlsplit(self.path)
        if url.path != "/api/align":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        query = parse_qs(url.query)
        name = query.get("name", ["audio"])[0]
        force = query.get("force", ["0"])[0] == "1"
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= MAX_UPLOAD_BYTES:
            self.send_error(HTTPStatus.BAD_REQUEST, "Empty or too large upload")
            return
        try:
            result = self.state.align(name, self.rfile.read(length), force=force)
        except Exception as exc:  # report instead of dropping the connection
            result = FileResult(name, None, 0, "", "greedy", error=str(exc))
        self._send_json(result_to_page(result, None))

    def _send_json(self, payload: Any) -> None:
        self._send(json.dumps(payload, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _send(self, body: bytes, content_type: str) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:  # quiet console
        pass


def open_server(host: str, port: int, handler: Any, tries: int = 20) -> ThreadingHTTPServer:
    """Bind ``port``, or the next free one when it is taken.

    Tries ``port`` .. ``port + tries - 1``, then lets the OS pick any free port.

    Example:
        >>> import socket
        >>> busy = socket.socket(); busy.bind(("127.0.0.1", 0)); busy.listen()
        >>> taken = busy.getsockname()[1]
        >>> server = open_server("127.0.0.1", taken, BaseHTTPRequestHandler, tries=1)
        >>> server.server_port != taken
        True
        >>> server.server_close(); busy.close()
    """
    for candidate in [*range(port, port + tries), 0]:
        try:
            return ThreadingHTTPServer((host, candidate), handler)
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE:
                raise
    raise OSError(errno.EADDRINUSE, f"No free port from {port}")


def serve(state: ViewerState, host: str, port: int, open_browser: bool = True) -> None:
    """Serve the viewer until interrupted with Ctrl+C."""
    handler = partial(ViewerHandler, page=read_page(), state=state)
    with open_server(host, port, handler) as server:
        url = f"http://{host}:{server.server_port}"
        if server.server_port != port:
            print(f"Port {port} is in use, using {server.server_port} instead.")
        print(f"Viewer running at {url}  (Ctrl+C to stop)")
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


# ---- CLI ----


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Open the phoneme-group alignment viewer. Add sample folders from the "
            "page, or pass audio paths to align them at start-up."
        )
    )
    parser.add_argument("paths", nargs="*", type=Path, help="Audio files or folders to align at start-up")
    parser.add_argument("--model-type", default="w2v2-bert", choices=["w2v2-bert", "fastconformer"])
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hub id or local checkpoint")
    parser.add_argument("--transcripts", type=Path, help="JSON of {file: phonemes}")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--save-data", type=Path, help="Write start-up results to this JSON")
    parser.add_argument("--from-data", type=Path, help="Show results saved with --save-data")
    parser.add_argument(
        "--cache-dir", type=Path, default=default_cache_dir(),
        help="Where results are cached by file content (default: %(default)s)",
    )
    parser.add_argument("--no-cache", action="store_true", help="Always run the model")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser tab")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    sys.stdout.reconfigure(line_buffering=True)  # show progress even when piped
    args = parse_args(argv)
    transcripts = load_transcripts(args.transcripts)
    results: list[FileResult] = []
    model = args.model
    cache = None if args.no_cache else ResultCache(args.cache_dir)
    if args.from_data:
        results, model = load_results(args.from_data)
    elif args.paths:
        files = find_audio_files(args.paths)
        print(f"Aligning {len(files)} file(s) with {model} ...")
        align = partial(
            align_sources, model_type=args.model_type, model_name_or_path=model,
            batch_size=args.batch_size,
        )
        results = cached_align(
            [(f.name, f) for f in files], transcripts, cache, args.model_type, model, align
        )
        for r in results:
            status = f"error: {r.error}" if r.error else f"{len(r.groups)} groups"
            print(f"  {r.name}: {status}{' (cached)' if r.cached else ''}")
    if args.save_data and results:
        save_results(args.save_data, results, model)
        print(f"Saved results to {args.save_data}")

    state = ViewerState(results, args.model_type, model, transcripts, cache=cache)
    if args.paths and not all(r.cached for r in results):
        state.model_ready.set()  # already loaded for the start-up files
    else:
        print(f"Loading {model} in the background ...")
        state.preload()
    serve(state, args.host, args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
