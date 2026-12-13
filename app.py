import os, uuid, threading, subprocess, zipfile, re
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory, render_template_string
from faster_whisper import WhisperModel
from concurrent.futures import ThreadPoolExecutor
import yt_dlp
from urllib.parse import urlparse, parse_qs
app=Flask(__name__)
root=Path(os.environ.get('DATA_DIR','/tmp/clipai')); root.mkdir(parents=True,exist_ok=True)
jobs={}; pool=ThreadPoolExecutor(max_workers=1)
def run(args): subprocess.run(args,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
def stamp(t):
 m=int(t*1000); return f'{m//3600000:02}:{m//60000%60:02}:{m//1000%60:02},{m%1000:03}'
def process(j,src,formats,subs,count):
 d=root/j; state=jobs[j]
 try:
  state.update(status='Transcribing video',progress=10)
  model=WhisperModel(os.getenv('WHISPER_MODEL','base'),device='cpu',compute_type='int8')
  segments,_=model.transcribe(str(src),vad_filter=True); s=list(segments)
  if not s: raise ValueError('No speech detected in source video')
  candidates=[]
  for i,a in enumerate(s):
   group=[]
   for b in s[i:]:
    if b.end-a.start>90: break
    group.append(b)
    if b.end-a.start>=25 and b.text.strip().endswith(('.', '?','!')): break
   if not group: continue
   length=group[-1].end-a.start
   if length<5: continue
   text=' '.join(x.text for x in group)
   score=len(set(re.findall(r'\w+',text.lower())))/max(length,1)+0.5*bool(re.search(r'\b(why|how|because|important|example|learn|story)\b',text,re.I))+0.3*text.strip().endswith(('.', '?','!'))
   candidates.append((score,a.start,group[-1].end,group))
  chosen=[]
  for c in sorted(candidates,key=lambda x:x[0],reverse=True):
   if all(c[2]<=x[1] or c[1]>=x[2] for x in chosen): chosen.append(c)
   if len(chosen)>=count: break
  if not chosen: raise ValueError('No suitable speech segments found')
  files=[]; total=len(chosen)*len(formats)*len(subs)
  for i,(_,a,b,group) in enumerate(sorted(chosen,key=lambda x:x[1]),1):
   caption=d/f'{i}.srt'; caption.write_text('\n\n'.join(f'{k}\n{stamp(max(0,x.start-a))} --> {stamp(min(b-a,x.end-a))}\n{x.text.strip()}' for k,x in enumerate(group,1)),encoding='utf-8')
   for fmt in formats:
    w,h={'9:16':(720,1280),'16:8':(1280,640),'16:9':(1280,720)}[fmt]
    for sub in subs:
     name=f'clip_{i}_{fmt.replace(":","x")}_{sub}.mp4'; vf=f'scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1'
     if sub=='captions': vf+=f",subtitles={caption}:force_style='FontSize=18,Alignment=2,MarginV=24,Outline=2'"
     run(['ffmpeg','-nostdin','-y','-ss',str(a),'-i',str(src),'-t',str(b-a),'-vf',vf,'-c:v','libx264','-preset','veryfast','-crf','23','-pix_fmt','yuv420p','-c:a','aac','-movflags','+faststart',str(d/name)])
     files.append(name); state.update(status='Rendering clips',progress=40+int(55*len(files)/total))
  with zipfile.ZipFile(d/'all_clips.zip','w') as z:
   for f in files:z.write(d/f,f)
  state.update(status='Complete',progress=100,files=files+['all_clips.zip'])
 except Exception as e: state.update(status='Failed: '+str(e)[:300],progress=100)
 finally: src.unlink(missing_ok=True)
  def validate_youtube_url(url):
    try:
        parsed = urlparse(url.strip())

        if parsed.scheme not in ('http', 'https'):
            return None

        host = parsed.hostname

        if host == 'youtu.be':
            video_id = parsed.path.strip('/').split('/')[0]

        elif host in (
            'youtube.com',
            'www.youtube.com',
            'm.youtube.com'
        ):
            video_id = parse_qs(parsed.query).get(
                'v', ['']
            )[0]

            if not video_id:
                parts = parsed.path.strip('/').split('/')

                if len(parts) >= 2 and parts[0] in (
                    'shorts', 'live', 'embed'
                ):
                    video_id = parts[1]

        else:
            return None

        if not re.fullmatch(r'[A-Za-z0-9_-]{11}', video_id):
            return None

        return f'https://www.youtube.com/watch?v={video_id}'

    except Exception:
        return None


def download_youtube_video(url, folder):

    options = {
        'format': (
            'bestvideo[height<=1080]+bestaudio/'
            'best[height<=1080]'
        ),
        'outtmpl': str(folder / 'source.%(ext)s'),
        'merge_output_format': 'mp4',
        'noplaylist': True,
        'quiet': True,
        'socket_timeout': 30,
        'retries': 3,
        'js_runtimes': {'deno': {}},
    }

    with yt_dlp.YoutubeDL(options) as downloader:

        info = downloader.extract_info(
            url,
            download=False
        )

        if info.get('is_live'):
            raise ValueError(
                'Active livestreams are not supported.'
            )

        downloader.download([url])

    for extension in ('mp4', 'webm', 'mkv', 'mov'):
        source = folder / f'source.{extension}'

        if source.exists():
            return source

    raise RuntimeError('Source video could not be retrieved.')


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
            status='Retrieving YouTube video',
            progress=5
        )

        source = download_youtube_video(url, folder)

        jobs[job_id].update(
            status='Video retrieved. Starting AI analysis',
            progress=10
        )

        process(
            job_id,
            source,
            formats,
            subs,
            count
        )

    except Exception as error:
        app.logger.exception('YouTube processing failed')

        jobs[job_id].update(
            status='Failed: ' + str(error)[:500],
            progress=100
        )
@app.get('/')
def index():return render_template_string(Path(__file__).with_name('index.html').read_text())
@app.post('/jobs')
def create():

    url = validate_youtube_url(
        request.form.get('youtube_url', '')
    )

    formats = request.form.getlist('format')
    subs = request.form.getlist('subs')

    if not url:
        return jsonify(
            error='Enter a valid YouTube link'
        ), 400

    if request.form.get('authorized') != 'yes':
        return jsonify(
            error='Confirm you have permission to process the video'
        ), 400

    if not formats or not subs:
        return jsonify(
            error='Select video format and subtitle options'
        ), 400

    if not set(formats) <= {'9:16', '16:8', '16:9'}:
        return jsonify(error='Invalid format'), 400

    if not set(subs) <= {'captions', 'clean'}:
        return jsonify(error='Invalid subtitle option'), 400

    try:
        count = max(
            1,
            min(50, int(request.form.get('count', 5)))
        )

    except ValueError:
        return jsonify(error='Invalid clip count'), 400

    if sum(
        x['progress'] < 100 for x in jobs.values()
    ) >= 3:
        return jsonify(
            error='Server busy. Please try again later.'
        ), 429

    job_id = uuid.uuid4().hex

    folder = root / job_id
    folder.mkdir()

    jobs[job_id] = {
        'status': 'Queued',
        'progress': 0,
        'files': []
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
@app.get('/jobs/<j>')
def status(j):return jsonify(jobs.get(j,{'status':'Job not found or server restarted','progress':100,'files':[]}))
@app.get('/download/<j>/<name>')
def download(j,name):
 if name not in jobs.get(j,{}).get('files',[]):return 'Not found',404
 return send_from_directory(root/j,name,as_attachment=request.args.get('preview')!='1')
