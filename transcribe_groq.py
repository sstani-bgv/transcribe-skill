#!/usr/bin/env python3
"""Phase 3 transcriber — Groq Cloud (whisper-large-v3). DEFAULT ASR path.

Fast cloud ASR with word timestamps. Extracts the chosen track once as
compressed 16k-mono audio, then cuts it into ~--chunk second pieces AT PAUSES
(ffmpeg silencedetect) with --pad seconds of overlap on each side, transcribes
the pieces in parallel and stitches them back: from each piece only words whose
midpoint falls in its core range are kept, so nothing is doubled or lost at a
seam.

Why short pieces: one 12-minute request came back with zero punctuation, ~3% of
words dropped and whole paragraphs turned to mush; the same audio in 30-55 s
pieces came back coherent and partly punctuated. Long requests also returned an
empty (non-JSON) body on an 875 MB .mov — extracting the audio once fixes that.

Groq word timings overlap (next word starts before the previous one ends; 723 of
2414 words on one video). Downstream cutters then chop the last word of a clip,
so timings are made monotonic before writing: start >= prev.end, end >= start+0.12.

Unlike the bare montage helper, this writes the full Phase 3 output contract so
downstream skills (transcript-fixer, orchestrator) work unchanged:

    Projects/<slug>/transcript/
        raw.words.json   ── [{"start","end","word"}, ...]  (raw Groq, source timeline)
        raw.srt          ── segmented subtitles
        raw.txt          ── readable paragraphs (split on long pauses)
        raw.json         ── {"language","duration","segments":[{id,start,end,text}]}

Usage:
    uv run --with requests transcribe_groq.py <video> --slug <slug> [--language ru]
    GROQ_API_KEY=gsk_... python transcribe_groq.py <video> --transcript-dir <dir>

Cached: skips if raw.srt exists and is newer than <video> (override with --force).
Falls back to local transcribe.py (faster-whisper) only if invoked there.
"""
import argparse, json, os, re, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _load_env():
    """Auto-load GROQ_API_KEY from a .env so sessions don't need it inline.
    Searches cwd and every parent of this helper plus ~/.claude/.env."""
    if os.environ.get("GROQ_API_KEY"):
        return
    cands = [Path.cwd() / ".env"] + [p / ".env" for p in Path(__file__).resolve().parents[:6]]
    cands.append(Path.home() / ".claude" / ".env")
    for c in cands:
        if c.exists():
            for line in c.read_text().splitlines():
                line = line.strip()
                if line.startswith("GROQ_API_KEY") and "=" in line:
                    os.environ["GROQ_API_KEY"] = line.split("=", 1)[1].strip().strip('"\'')
                    return


_load_env()

ap = argparse.ArgumentParser(description="Phase 3 transcriber — Groq whisper-large-v3")
ap.add_argument("video", type=Path, help="Path to video/audio file")
ap.add_argument("--slug", type=str, default=None,
                help="Project slug; output -> Projects/<slug>/transcript/")
ap.add_argument("--transcript-dir", type=Path, default=None,
                help="Explicit output dir (overrides --slug)")
ap.add_argument("--language", type=str, default="ru")
ap.add_argument("--model", type=str, default="whisper-large-v3")
ap.add_argument("--chunk", type=float, default=45.0,
                help="target seconds per request; cut lands on a pause in [0.6x, 1.3x]")
ap.add_argument("--pad", type=float, default=2.5, help="overlap seconds on each side of a piece")
ap.add_argument("--jobs", type=int, default=4, help="parallel requests")
ap.add_argument("--prompt", type=str, default=None,
                help="Whisper style prompt: punctuated text + terms/names. Default for ru "
                     "is a short punctuated sentence — without it Groq often returns "
                     "lowercase text with no punctuation at all")
ap.add_argument("--track", type=str, default="0:a:0", help="which audio track to read")
ap.add_argument("--key", type=str, default=os.environ.get("GROQ_API_KEY", ""))
ap.add_argument("--force", action="store_true")
a = ap.parse_args()

src = a.video
if not src.exists():
    sys.exit(f"source not found: {src}")
if not a.key:
    sys.exit("GROQ_API_KEY missing (env, .env, or --key)")

# resolve output dir
ROOT = Path(__file__).resolve().parents[3]   # .../automation
if a.transcript_dir:
    out_dir = a.transcript_dir
elif a.slug:
    out_dir = ROOT / "Projects" / a.slug / "transcript"
else:
    out_dir = src.parent / "transcript"
out_dir.mkdir(parents=True, exist_ok=True)

raw_srt = out_dir / "raw.srt"
if raw_srt.exists() and not a.force and raw_srt.stat().st_mtime >= src.stat().st_mtime:
    print(f"cached: {raw_srt}  (use --force to redo)")
    sys.exit(0)

dur = float(subprocess.run(
    ["ffprobe", "-v", "error", "-show_entries", "format=duration",
     "-of", "default=noprint_wrappers=1:nokey=1", str(src)],
    capture_output=True, text=True).stdout.strip())


tmpdir = tempfile.mkdtemp(prefix="groq_")
audio = os.path.join(tmpdir, "audio.mp3")
subprocess.run(["ffmpeg", "-y", "-i", str(src), "-map", a.track, "-vn", "-ac", "1", "-ar", "16000",
                "-c:a", "libmp3lame", "-b:a", "64k", audio],
               check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def plan_cuts():
    """Cut points on pauses: target --chunk s, allowed window [0.6x, 1.3x]."""
    log = subprocess.run(["ffmpeg", "-i", audio, "-af", "silencedetect=noise=-35dB:d=0.3",
                          "-f", "null", "-"], capture_output=True, text=True).stderr
    mids = [float(e) - float(d) / 2 for e, d in
            re.findall(r"silence_end: ([\d.]+) \| silence_duration: ([\d.]+)", log)]
    cuts = [0.0]
    lo, hi = a.chunk * 0.6, a.chunk * 1.3
    while dur - cuts[-1] > hi:
        c0 = cuts[-1]
        cand = [m for m in mids if c0 + lo <= m <= c0 + hi]
        # the pause nearest the target length; none → hard cut at target (pad covers it)
        cuts.append(min(cand, key=lambda m: abs(m - c0 - a.chunk)) if cand else c0 + a.chunk)
    cuts.append(dur)
    return list(zip(cuts, cuts[1:]))


PROMPT = a.prompt if a.prompt is not None else (
    "Привет! Сегодня расскажу, как работать с нейронками: ИИ, Claude, ChatGPT, Codex. "
    "Итак, начнём." if a.language == "ru" else "")


def transcribe_piece(core, use_prompt=True):
    c0, c1 = core
    s0, s1 = max(0.0, c0 - a.pad), min(dur, c1 + a.pad)
    cf = os.path.join(tmpdir, f"p{c0:09.3f}.mp3")
    subprocess.run(["ffmpeg", "-y", "-ss", f"{s0:.3f}", "-t", f"{s1 - s0:.3f}", "-i", audio,
                    "-c", "copy", cf], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    err = None
    attempt = waited = 0
    while attempt < 5:
        r = subprocess.run(
            ["curl", "-s", "--max-time", "300",
             "https://api.groq.com/openai/v1/audio/transcriptions",
             "-H", f"Authorization: Bearer {a.key}",
             "-F", f"file=@{cf}", "-F", f"model={a.model}"]
            + (["-F", f"language={a.language}"] if a.language else [])
            + (["-F", f"prompt={PROMPT}"] if PROMPT and use_prompt else [])
            + ["-F", "response_format=verbose_json", "-F", "timestamp_granularities[]=word"],
            capture_output=True, text=True)
        try:
            d = json.loads(r.stdout)
        except Exception:
            err = f"non-JSON: {r.stdout[:200]!r}"
        else:
            if isinstance(d, dict) and "error" in d:
                err = f"Groq error: {d['error']}"
                # hourly audio-seconds limit: wait as Groq says instead of failing a long file
                m = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", str(d["error"]))
                if "rate_limit" in err and m and waited < 86400:
                    h, mi, s = (float(x or 0) for x in m.groups())
                    pause = h * 3600 + mi * 60 + s + 5
                    print(f"  rate limit, sleeping {pause:.0f}s", flush=True)
                    time.sleep(pause); waited += pause
                    continue
            else:
                ws = d.get("words", []) or []
                out = []
                for w in ws:
                    st, en = float(w["start"]) + s0, float(w["end"]) + s0
                    if c0 <= (st + en) / 2 < c1:
                        out.append({"start": round(st, 3), "end": round(en, 3),
                                    "word": w["word"].strip()})
                return c0, c1, out
        time.sleep(3 * 2 ** attempt)      # transient: 3, 6, 12, 24 s
        attempt += 1
    raise RuntimeError(f"piece {c0:.1f}-{c1:.1f}s failed after retries: {err}")


# Whisper hallucinations that appear on Russian audio, mostly when a prompt is set
HALLU = re.compile(r"(Субтитры (сделал|создавал|делал)|DimaTorzok|Редактор субтитров|"
                   r"Продолжение следует|Спасибо за просмотр|Корректор [А-Я])", re.I)


def density(r):
    c0, c1, ws = r
    return len(ws) / max(c1 - c0, 1e-6)


def suspicious(r, med):
    txt = " ".join(w["word"] for w in r[2])
    return bool(HALLU.search(txt)) or density(r) < 0.7 * med


pieces = plan_cuts()
print(f"  {len(pieces)} pieces (~{a.chunk:.0f}s at pauses, ±{a.pad}s overlap)")
with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
    results = sorted(ex.map(transcribe_piece, pieces))

# The style prompt buys punctuation, but on some pieces Whisper then stops early
# (3 words for 45 s on one test) or invents "Субтитры сделал ...". Such pieces are
# redone without the prompt; the longer clean result wins.
if PROMPT:
    med = sorted(density(r) for r in results)[len(results) // 2]
    bad = [i for i, r in enumerate(results) if suspicious(r, med)]
    if bad:
        with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
            redo = list(ex.map(lambda i: transcribe_piece(results[i][:2], use_prompt=False), bad))
        for i, r in zip(bad, redo):
            old = results[i]
            cand = [x for x in (old, r) if not HALLU.search(" ".join(w["word"] for w in x[2]))] or [r]
            results[i] = max(cand, key=lambda x: len(x[2]))
            print(f"  redo {old[0]:7.1f}-{old[1]:7.1f}s without prompt: "
                  f"{len(old[2])} -> {len(results[i][2])} words")
words = []
for c0, c1, ws in results:
    print(f"  piece {c0:7.1f}-{c1:7.1f}s -> {len(ws)} words")
    words.extend(ws)
subprocess.run(["rm", "-rf", tmpdir])

# monotonic timings (see module docstring)
for i in range(1, len(words)):
    if words[i]["start"] < words[i - 1]["end"]:
        words[i]["start"] = words[i - 1]["end"]
    if words[i]["end"] < words[i]["start"] + 0.12:
        words[i]["end"] = round(words[i]["start"] + 0.12, 3)

if not words:
    sys.exit("Groq returned no words")

json.dump(words, open(out_dir / "raw.words.json", "w"), ensure_ascii=False, indent=0)


def ts(s):
    h = int(s // 3600); m = int((s % 3600) // 60); sec = int(s % 60); ms = int(round((s - int(s)) * 1000))
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"


# words -> segments (sentence-end / pause / length bounded)
segs, cur = [], []
for i, w in enumerate(words):
    cur.append(w)
    nxt = words[i + 1] if i + 1 < len(words) else None
    gap = (nxt["start"] - w["end"]) if nxt else 99
    seg_dur = w["end"] - cur[0]["start"]
    ends = w["word"].endswith((".", "?", "!", "…", ":"))
    if (ends and len(cur) >= 3) or seg_dur > 6.5 or gap > 0.8 or len(cur) >= 14:
        segs.append(cur); cur = []
if cur:
    segs.append(cur)

srt_lines, jsegs = [], []
for n, seg in enumerate(segs, 1):
    text = " ".join(x["word"] for x in seg).strip()
    s0, s1 = seg[0]["start"], seg[-1]["end"]
    srt_lines.append(f"{n}\n{ts(s0)} --> {ts(s1)}\n{text}\n")
    jsegs.append({"id": n, "start": round(s0, 3), "end": round(s1, 3), "text": text})

raw_srt.write_text("\n".join(srt_lines), encoding="utf-8")
json.dump({"language": a.language, "duration": round(words[-1]["end"], 3), "segments": jsegs},
          open(out_dir / "raw.json", "w"), ensure_ascii=False, indent=1)

# readable txt: paragraphs split on >1.5s pause
paras, buf = [], []
for i, w in enumerate(words):
    buf.append(w["word"])
    nxt = words[i + 1] if i + 1 < len(words) else None
    gap = (nxt["start"] - w["end"]) if nxt else 99
    if gap > 1.5:
        paras.append(" ".join(buf)); buf = []
if buf:
    paras.append(" ".join(buf))
(out_dir / "raw.txt").write_text("\n\n".join(paras), encoding="utf-8")

print(f"wrote {out_dir}/  segments={len(segs)} words={len(words)} dur={dur:.0f}s")
