"""Unit tests for the alignment viewer (no model download)."""

import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from functools import partial
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from viewer import (
    ResultCache,
    cached_align,
    drop_ungrouped,
    FileResult,
    GroupSpan,
    ViewerHandler,
    ViewerState,
    find_audio_files,
    frame_tokens,
    greedy_phonemes,
    load_results,
    load_transcripts,
    lookup_transcript,
    parse_args,
    read_page,
    result_to_page,
    save_results,
    to_group_spans,
)


def make_result(name: str = "a.wav", path: str = "/x/a.wav") -> FileResult:
    return FileResult(
        name, path, 300, "قُل", "greedy", [GroupSpan("قُ", 0, 120), GroupSpan("ل", 120, 300)]
    )


# ---- Inputs ----


def test_find_audio_files_expands_dirs_and_skips_other_files(tmp_path):
    """Directories are searched recursively; non-audio files are ignored."""
    (tmp_path / "sub").mkdir()
    for name in ["b.wav", "a.MP3", "notes.txt", "sub/c.flac"]:
        (tmp_path / name).write_bytes(b"")
    names = [p.relative_to(tmp_path).as_posix() for p in find_audio_files([tmp_path])]
    assert names == ["a.MP3", "b.wav", "sub/c.flac"]


def test_find_audio_files_deduplicates(tmp_path):
    """A file given directly and via its directory appears once."""
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"")
    assert find_audio_files([wav, tmp_path]) == [wav.resolve()]


@pytest.mark.parametrize("make", ["missing", "empty_dir"])
def test_find_audio_files_errors(tmp_path, make):
    """Missing paths and empty selections raise a clear error."""
    target = tmp_path / "nope" if make == "missing" else tmp_path
    with pytest.raises(ValueError):
        find_audio_files([target])


def test_load_transcripts_reads_and_validates(tmp_path):
    """A JSON object of strings loads; anything else raises."""
    good = tmp_path / "t.json"
    good.write_text(json.dumps({"a.wav": "قُل"}, ensure_ascii=False), encoding="utf-8")
    assert load_transcripts(good) == {"a.wav": "قُل"}
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"a.wav": 3}))
    with pytest.raises(ValueError):
        load_transcripts(bad)


def test_lookup_transcript_prefers_full_path():
    """An exact path key wins over a bare file name key."""
    audio = Path("/data/a.wav")
    assert lookup_transcript(audio, {"a.wav": "x", "/data/a.wav": "y"}) == "y"


# ---- Alignment helpers ----


@pytest.mark.parametrize(
    "ids, expected",
    [
        ([], ""),
        ([0, 0], ""),
        ([5, 5, 5], "ق"),
        ([5, 0, 5], "قق"),
        ([0, 5, 7, 7, 0, 7], "قلل"),
    ],
)
def test_greedy_phonemes(ids, expected):
    """Repeats collapse, blanks split repeats and are dropped."""
    assert greedy_phonemes(ids, {5: "ق", 7: "ل"}, blank_id=0) == expected


def test_frame_tokens_keeps_one_entry_per_frame():
    """Every frame is kept, blanks become empty strings."""
    assert frame_tokens([0, 5, 5, 0], {5: "ق"}, blank_id=0) == ["", "ق", "ق", ""]


@pytest.mark.parametrize(
    ("raw", "kept", "dropped"),
    [
        # Real greedy outputs that the aligner rejected (tlog-20 19_31, 19_76).
        ("\u064eاتَ\u0650ۦۦيَ", "اتَۦۦيَ", "\u064e\u0650"),
        ("\u064eااوَيَ", "ااوَيَ", "\u064e"),
        ("قُل هُوَ", "قُلهُوَ", ""),
    ],
)
def test_drop_ungrouped(raw, kept, dropped):
    """Diacritics with no letter to sit on are removed; the rest is kept."""
    assert drop_ungrouped(raw) == (kept, dropped)


def test_drop_ungrouped_output_is_alignable():
    """What is kept splits into groups that cover it exactly."""
    from prepare_quran_dataset.forced_aligner.forced_aligner import split_phoneme_groups

    kept, _ = drop_ungrouped("\u064eمُشَونِۦءِتِ\u064f")
    assert "".join(split_phoneme_groups(kept)) == kept


def test_to_group_spans_length_mismatch():
    """Group and span counts must match."""
    with pytest.raises(ValueError):
        to_group_spans(["قُ"], [(0, 1), (1, 2)])


# ---- Page data ----


def test_result_to_page_hides_local_path():
    """The page never sees local paths, only an audio URL."""
    page = result_to_page(make_result(), "audio/0")
    assert "path" not in page and page["audio"] == "audio/0"
    assert page["groups"][1] == {"text": "ل", "start": 120, "end": 300}


def test_state_page_data_links_only_files_on_disk():
    """Start-up files get ``audio/<i>``; results without a path get none."""
    upload = FileResult("u.wav", None, 10, "", "greedy")
    state = ViewerState([make_result(), upload], "w2v2-bert", "m", aligner=lambda *a: [])
    data = state.page_data()
    assert [f["audio"] for f in data["files"]] == ["audio/0", None]
    assert data["model"] == "m" and data["model_ready"] is False


def test_save_and_load_results_round_trip(tmp_path):
    """Saved results reload unchanged, with the model name."""
    out = tmp_path / "r.json"
    results = [make_result(), FileResult("b.wav", "/x/b.wav", 10, "", "greedy", error="too short")]
    save_results(out, results, "model-x")
    assert load_results(out) == (results, "model-x")


def test_parse_args_allows_no_input():
    """With no paths the viewer opens empty and folders are added from the page."""
    args = parse_args([])
    assert args.paths == [] and args.from_data is None
    assert parse_args(["--from-data", "r.json"]).from_data == Path("r.json")


# ---- Cache ----


class CountingAligner:
    """Stands in for align_sources and records which sources it ran on."""

    def __init__(self):
        self.ran = []

    def __call__(self, sources, transcripts):
        self.ran.extend(name for name, _ in sources)
        return [
            FileResult(name, None, 10, transcripts.get(name, "قُ"), "greedy", [GroupSpan("قُ", 0, 10)])
            for name, _ in sources
        ]


def test_cached_align_runs_the_model_once_per_content(tmp_path):
    """Same bytes are read from the cache, even under another name."""
    cache, align = ResultCache(tmp_path), CountingAligner()
    first = cached_align([("a.wav", b"x")], {}, cache, "w2v2-bert", "m", align)
    again = cached_align([("a.wav", b"x"), ("renamed.wav", b"x")], {}, cache, "w2v2-bert", "m", align)
    assert align.ran == ["a.wav"]
    assert not first[0].cached and [r.cached for r in again] == [True, True]
    assert again[1].name == "renamed.wav" and again[1].groups == first[0].groups


@pytest.mark.parametrize(
    "change",
    [
        {"audio": b"y"},  # the file changed
        {"model": "other"},  # another model
        {"transcripts": {"a.wav": "لَ"}},  # a transcript was added
        {"force": True},  # asked to align again
    ],
)
def test_cached_align_reruns_when_something_changed(tmp_path, change):
    cache, align = ResultCache(tmp_path), CountingAligner()
    cached_align([("a.wav", b"x")], {}, cache, "w2v2-bert", "m", align)
    args = {"audio": b"x", "model": "m", "transcripts": {}, "force": False, **change}
    (result,) = cached_align(
        [("a.wav", args["audio"])], args["transcripts"], cache, "w2v2-bert", args["model"],
        align, force=args["force"],
    )
    assert align.ran == ["a.wav", "a.wav"] and not result.cached


def test_cached_align_reads_files_and_keeps_their_path(tmp_path):
    """Start-up files are hashed from disk; a hit still serves the local audio."""
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF")
    cache, align = ResultCache(tmp_path / "cache"), CountingAligner()
    cached_align([("a.wav", wav)], {}, cache, "w2v2-bert", "m", align)
    (hit,) = cached_align([("a.wav", wav)], {}, cache, "w2v2-bert", "m", align)
    assert hit.cached and hit.path == str(wav) and align.ran == ["a.wav"]


def test_cached_align_without_cache_always_runs(tmp_path):
    align = CountingAligner()
    for _ in range(2):
        cached_align([("a.wav", b"x")], {}, None, "w2v2-bert", "m", align)
    assert align.ran == ["a.wav", "a.wav"]


def test_cache_ignores_unreadable_entries(tmp_path):
    cache = ResultCache(tmp_path)
    key = cache.key(b"x", "w2v2-bert", "m", None)
    (tmp_path / key[:2]).mkdir()
    (tmp_path / key[:2] / f"{key}.json").write_text("{broken")
    assert cache.get(key) is None


def test_old_saved_results_still_load(tmp_path):
    """Files saved before ``dropped``/``cached`` existed still open."""
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"model": "m", "files": [{
        "name": "a.wav", "path": None, "duration_ms": 1, "phonemes": "قُ", "source": "greedy",
        "groups": [], "error": None,
    }]}))
    (r,), _ = load_results(path)
    assert r.dropped == "" and r.cached is False


# ---- Server ----


def test_page_is_bundled():
    """The viewer HTML ships with the package and loads ``data.json``."""
    page = read_page().decode()
    assert page.startswith("<!doctype html>") and 'fetch("data.json")' in page


@pytest.fixture
def server(tmp_path):
    """A live viewer with one start-up file and a fake aligner."""
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFFdata")
    calls = []

    def fake_align(sources, transcripts):
        calls.append(sources)
        (name, audio), = sources
        return [FileResult(name, None, 50, "قُ", "greedy", [GroupSpan("قُ", 0, 50)])]

    state = ViewerState(
        [make_result(path=str(wav))], "w2v2-bert", "m", aligner=fake_align,
        cache=ResultCache(tmp_path / "cache"),
    )
    handler = partial(ViewerHandler, page=b"<html>", state=state)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", calls
    httpd.shutdown()
    httpd.server_close()


def fetch(url, data=None):
    req = urllib.request.Request(url, data=data, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req) as res:
        return res.read(), res.headers["Content-Type"]


def test_handler_serves_page_data_and_audio_only(server):
    """GET routes: page, data, start-up audio by index; everything else is 404."""
    base, _ = server
    assert fetch(base + "/") == (b"<html>", "text/html; charset=utf-8")
    data = json.loads(fetch(base + "/data.json")[0])
    assert data["files"][0]["audio"] == "audio/0"
    assert fetch(base + "/audio/0") == (b"RIFFdata", "audio/x-wav")
    for bad in ["/audio/1", "/audio/../a.wav", "/a.wav"]:
        with pytest.raises(urllib.error.HTTPError) as err:
            fetch(base + bad)
        assert err.value.code == 404


def test_upload_is_aligned_from_bytes(server):
    """POST /api/align hands the raw bytes and name to the aligner."""
    base, calls = server
    body, _ = fetch(base + "/api/align?name=" + urllib.parse.quote("tlog/1_5.flac"), b"FLACbytes")
    result = json.loads(body)
    assert calls == [[("tlog/1_5.flac", b"FLACbytes")]]
    assert result["name"] == "tlog/1_5.flac" and result["groups"][0]["text"] == "قُ"
    assert result["audio"] is None and "path" not in result


@pytest.mark.parametrize("path, body", [("/api/align", b""), ("/api/other", b"x")])
def test_upload_rejects_empty_or_unknown(server, path, body):
    """Empty uploads are 400, unknown POST routes are 404."""
    base, _ = server
    with pytest.raises(urllib.error.HTTPError) as err:
        fetch(base + path, body)
    assert err.value.code in (400, 404)


def test_upload_is_cached_unless_forced(server):
    """The same upload is answered from the cache; ``force=1`` runs it again."""
    base, calls = server
    url = base + "/api/align?name=a.flac"
    first = json.loads(fetch(url, b"FLAC")[0])
    second = json.loads(fetch(url, b"FLAC")[0])
    forced = json.loads(fetch(url + "&force=1", b"FLAC")[0])
    assert len(calls) == 2
    assert [first["cached"], second["cached"], forced["cached"]] == [False, True, False]
