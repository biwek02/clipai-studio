
import os
import uuid
import subprocess
import zipfile
import re
from pathlib import Path
from urllib.parse import urlparse, parse_qs
from concurrent.futures import ThreadPoolExecutor

from flask import (
    Flask,
    request,
    jsonify,
    send_from_directory,
    render_template_string
)

from faster_whisper import WhisperModel
import yt_dlp


# ==========================================
# APPLICATION CONFIGURATION
# ==========================================

app = Flask(__name__)

root = Path(
    os.environ.get("DATA_DIR", "/tmp/clipai")
).resolve()

root.mkdir(parents=True, exist_ok=True)

jobs = {}

pool = ThreadPoolExecutor(max_workers=1)

whisper_model = None


# ==========================================
# FFMPEG HELPER
# ==========================================

def run(args):

    result = subprocess.run(
        args,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(
            result.stderr[-1500:]
        )


# ==========================================
# SUBTITLE TIMESTAMP
# ==========================================

def stamp(t):

    m = max(0, int(t * 1000))

    return (
        f"{m // 3600000:02}:"
        f"{m // 60000 % 60:02}:"
        f"{m // 1000 % 60:02},"
        f"{m % 1000:03}"
    )


# ==========================================
# YOUTUBE URL VALIDATION
# ==========================================

def validate_youtube_url(url):

    try:

        parsed = urlparse(url.strip())

        if parsed.scheme not in ("http", "https"):
            return None

        host = parsed.hostname

        if host == "youtu.be":

            video_id = (
                parsed.path.strip("/").split("/")[0]
            )

        elif host in (
            "youtube.com",
            "www.youtube.com",
            "m.youtube.com"
        ):

            video_id = parse_qs(
                parsed.query
            ).get("v", [""])[0]

            if not video_id:

                parts = parsed.path.strip("/").split("/")

                if (
                    len(parts) >= 2
                    and parts[0] in (
                        "shorts",
                        "live",
                        "embed"
                    )
                ):

                    video_id = parts[1]

        else:
            return None

        if not re.fullmatch(
            r"[A-Za-z0-9_-]{11}",
            video_id
        ):
            return None

        return (
            "https://www.youtube.com/watch?v="
            + video_id
        )

    except Exception:
        return None


# ==========================================
# YOUTUBE DOWNLOAD PROGRESS
# ==========================================

def download_progress(job_id, data):

    state = jobs[job_id]

    if data.get("status") == "downloading":

        downloaded = data.get(
            "downloaded_bytes", 0
        )

        total = (
            data.get("total_bytes")
            or data.get("total_bytes_estimate")
        )

        if total:

            percentage = min(
                100,
                int(downloaded / total * 100)
            )

            state.update(
                status=(
                    f"Retrieving video: {percentage}%"
                ),
                progress=min(
                    19,
                    5 + int(percentage * 0.14)
                )
            )

    elif data.get("status") == "finished":

        state.update(
            status="Preparing downloaded video",
            progress=19
        )


# ==========================================
# AUTOMATIC YOUTUBE VIDEO RETRIEVAL
# ==========================================

def download_youtube_video(url, folder, job_id):

    def reject_live(info, *, incomplete=False):

        if info.get("is_live"):
            return "Active livestreams are not supported."

        return None

    options = {

        "format": (
            "bestvideo[height<=1080]+bestaudio/"
            "best[height<=1080]/best"
        ),

        "outtmpl": str(
            folder / "source.%(ext)s"
        ),

        "merge_output_format": "mp4",

        "noplaylist": True,

        "quiet": True,

        "no_warnings": False,

        "socket_timeout": 30,

        "retries": 3,

        "fragment_retries": 3,

        "js_runtimes": {
            "deno": {}
        },

        "match_filter": reject_live,

        "progress_hooks": [
            lambda data: download_progress(
                job_id, data
            )
        ]
    }

    with yt_dlp.YoutubeDL(options) as downloader:

        downloader.extract_info(
            url,
            download=True
        )

    for extension in (
        "mp4",
        "webm",
        "mkv",
        "mov"
    ):

        source = folder / f"source.{extension}"

        if source.is_file():
            return source

    raise RuntimeError(
        "Source video could not be retrieved."
    )


# ==========================================
# WHISPER AI MODEL
# ==========================================

def get_whisper_model():

    global whisper_model

    if whisper_model is None:

        whisper_model = WhisperModel(
            os.getenv("WHISPER_MODEL", "base"),
            device="cpu",
            compute_type="int8",
            cpu_threads=2,
            num_workers=1
        )

    return whisper_model


# ==========================================
# VIDEO PROCESSING
# ==========================================

def process(j, src, formats, subs, count):

    d = root / j
    state = jobs[j]

    try:

        state.update(
            status="Loading speech recognition model",
            progress=20
        )

        model = get_whisper_model()

        state.update(
            status="Transcribing video",
            progress=22
        )

        segments, info = model.transcribe(
            str(src),
            vad_filter=True
        )

        s = []

        for segment in segments:

            s.append(segment)

            duration = getattr(
                info, "duration", 0
            )

            if duration:

                progress = 22 + int(
                    16 * segment.end / duration
                )

                state.update(
                    status="Transcribing video",
                    progress=min(38, progress)
                )

        if not s:

            raise ValueError(
                "No speech detected in source video"
            )

        # ==================================
        # MEANINGFUL HIGHLIGHT SELECTION
        # ==================================

        state.update(
            status="Identifying meaningful highlights",
            progress=39
        )

        candidates = []

        for i, a in enumerate(s):

            group = []

            for k in range(i, len(s)):

                b = s[k]

                if b.end - a.start > 90:
                    break

                group.append(b)

                if (
                    b.end - a.start >= 25
                    and b.text.strip().endswith(
                        (".", "?", "!")
                    )
                ):
                    break

            if not group:
                continue

            length = group[-1].end - a.start

            if length < 5:
                continue

            text = " ".join(
                x.text for x in group
            )

            unique_words = len(
                set(
                    re.findall(
                        r"\w+",
                        text.lower()
                    )
                )
            )

            score = unique_words / max(length, 1)

            if re.search(
                r"\b(why|how|because|important|"
                r"example|learn|story|secret|"
                r"reason|mistake|remember)\b",
                text,
                re.I
            ):
                score += 0.5

            if text.strip().endswith(
                (".", "?", "!")
            ):
                score += 0.3

            if 25 <= length <= 60:
                score += 0.4

            candidates.append(
                (
                    score,
                    a.start,
                    group[-1].end,
                    group
                )
            )

        chosen = []

        for candidate in sorted(
            candidates,
            key=lambda x: x[0],
            reverse=True
        ):

            no_overlap = all(
                candidate[2] <= x[1]
                or candidate[1] >= x[2]
                for x in chosen
            )

            if no_overlap:
                chosen.append(candidate)

            if len(chosen) >= count:
                break

        if not chosen:

            raise ValueError(
                "No suitable speech segments found"
            )

        # ==================================
        # GENERATE VIDEO CLIPS
        # ==================================

        files = []

        total = (
            len(chosen)
            * len(formats)
            * len(subs)
        )

        chosen = sorted(
            chosen,
            key=lambda x: x[1]
        )

        for i, (_, a, b, group) in enumerate(
            chosen, 1
        ):

            caption = d / f"{i}.srt"

            subtitle_blocks = []

            for k, x in enumerate(group, 1):

                start = stamp(
                    max(0, x.start - a)
                )

                end = stamp(
                    min(b - a, x.end - a)
                )

                subtitle_blocks.append(
                    f"{k}\n"
                    f"{start} --> {end}\n"
                    f"{x.text.strip()}"
                )

            caption.write_text(
                "\n\n".join(subtitle_blocks) + "\n",
                encoding="utf-8"
            )

            for fmt in formats:

                dimensions = {

                    "9:16": (720, 1280),

                    "16:8": (1280, 640),

                    "16:9": (1280, 720)

                }

                w, h = dimensions[fmt]

                for sub in subs:

                    name = (
                        f"clip_{i}_"
                        f"{fmt.replace(':', 'x')}_"
                        f"{sub}.mp4"
                    )

                    vf = (
                        f"scale={w}:{h}:"
                        "force_original_aspect_ratio=decrease,"
                        f"pad={w}:{h}:"
                        "(ow-iw)/2:(oh-ih)/2,"
                        "setsar=1"
                    )

                    if sub == "captions":

                        vf += (
                            f",subtitles='{caption}':"
                            "force_style='"
                            "FontName=DejaVu Sans,"
                            "FontSize=18,"
                            "Alignment=2,"
                            "MarginV=24,"
                            "Outline=2'"
                        )

                    state.update(
                        status=(
                            f"Rendering clip {i} "
                            f"({fmt}, {sub})"
                        )
                    )

                    run([

                        "ffmpeg",

                        "-nostdin",

                        "-y",

                        "-ss", str(a),

                        "-i", str(src),

                        "-t", str(b - a),

                        "-vf", vf,

                        "-c:v", "libx264",

                        "-preset", "veryfast",

                        "-crf", "23",

                        "-threads", "2",

                        "-pix_fmt", "yuv420p",

                        "-c:a", "aac",

                        "-b:a", "128k",

                        "-movflags", "+faststart",

                        str(d / name)

                    ])

                    files.append(name)

                    state.update(
                        status="Rendering clips",
                        progress=40 + int(
                            55 * len(files) / total
                        )
                    )

        # ==================================
        # ZIP DOWNLOAD
        # ==================================

        state.update(
            status="Preparing downloads",
            progress=96
        )

        with zipfile.ZipFile(
            d / "all_clips.zip",
            "w"
        ) as z:

            for f in files:

                z.write(
                    d / f,
                    arcname=f
                )

        state.update(
            status="Complete",
            progress=100,
            files=files + ["all_clips.zip"]
        )

    except Exception as error:

        app.logger.exception(
            "Video processing failed"
        )

        state.update(
            status="Failed: " + str(error)[:1000],
            progress=100
        )

    finally:

        src.unlink(missing_ok=True)


# ==========================================
# BACKGROUND YOUTUBE JOB
# ==========================================

def process_youtube_job(
    job_id,
    url,
    formats,
    subs,
    count
):

    folder = root / job_id

    try:

        jobs[job_id].update(
            status="Retrieving YouTube video",
            progress=5
        )

        source = download_youtube_video(
            url,
            folder,
            job_id
        )

        jobs[job_id].update(
            status="Video retrieved. Starting AI analysis",
            progress=20
        )

        process(
            job_id,
            source,
            formats,
            subs,
            count
        )

    except Exception as error:

        app.logger.exception(
            "YouTube processing failed"
        )

        jobs[job_id].update(
            status="Failed: " + str(error)[:1000],
            progress=100
        )


# ==========================================
# HOME PAGE
# ==========================================

@app.get("/")
def index():

    html = Path(__file__).with_name(
        "index.html"
    ).read_text(encoding="utf-8")

    return render_template_string(html)


# ==========================================
# CREATE VIDEO PROCESSING JOB
# ==========================================

@app.post("/jobs")
def create():

    url = validate_youtube_url(
        request.form.get("youtube_url", "")
    )

    formats = list(
        dict.fromkeys(
            request.form.getlist("format")
        )
    )

    subs = list(
        dict.fromkeys(
            request.form.getlist("subs")
        )
    )

    if not url:

        return jsonify(
            error="Enter a valid YouTube link"
        ), 400

    if request.form.get("authorized") != "yes":

        return jsonify(
            error=(
                "Confirm you have permission "
                "to process the video"
            )
        ), 400

    if not formats or not subs:

        return jsonify(
            error=(
                "Select video format "
                "and subtitle options"
            )
        ), 400

    if not set(formats) <= {
        "9:16", "16:8", "16:9"
    }:

        return jsonify(
            error="Invalid video format"
        ), 400

    if not set(subs) <= {
        "captions", "clean"
    }:

        return jsonify(
            error="Invalid subtitle option"
        ), 400

    try:

        count = max(
            1,
            min(
                50,
                int(
                    request.form.get("count", 5)
                )
            )
        )

    except ValueError:

        return jsonify(
            error="Invalid clip count"
        ), 400

    active_jobs = sum(
        x["progress"] < 100
        for x in jobs.values()
    )

    if active_jobs >= 3:

        return jsonify(
            error=(
                "Server busy. "
                "Please try again later."
            )
        ), 429

    job_id = uuid.uuid4().hex

    folder = root / job_id

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    jobs[job_id] = {

        "status": "Queued",

        "progress": 0,

        "files": []

    }

    pool.submit(
        process_youtube_job,
        job_id,
        url,
        formats,
        subs,
        count
    )

    return jsonify(id=job_id)


# ==========================================
# JOB STATUS
# ==========================================

@app.get("/jobs/<j>")
def status(j):

    return jsonify(

        jobs.get(

            j,

            {
                "status": (
                    "Job not found or server restarted"
                ),

                "progress": 100,

                "files": []
            }

        )

    )


# ==========================================
# DOWNLOAD GENERATED VIDEO
# ==========================================

@app.get("/download/<j>/<name>")
def download(j, name):

    allowed_files = jobs.get(
        j, {}
    ).get("files", [])

    if name not in allowed_files:

        return "Not found", 404

    return send_from_directory(

        root / j,

        name,

        as_attachment=(
            request.args.get("preview") != "1"
        )

    )


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health():

    return jsonify(
        status="ok"
    )


# ==========================================
# LOCAL DEVELOPMENT
# ==========================================

if __name__ == "__main__":

    app.run(

        host="0.0.0.0",

        port=int(
            os.environ.get("PORT", 10000)
        ),

        debug=False

    )
