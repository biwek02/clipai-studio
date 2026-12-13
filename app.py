import os, uuid, threading, subprocess, zipfile, re
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory, render_template_string
from faster_whisper import WhisperModel
from concurrent.futures import ThreadPoolExecutor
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
@app.get('/')
def index():return render_template_string(Path(__file__).with_name('index.html').read_text())
@app.post('/jobs')
def create():
 f=request.files.get('video'); formats=request.form.getlist('format'); subs=request.form.getlist('subs')
 if not f or not formats or not subs or not set(formats)<= {'9:16','16:8','16:9'} or not set(subs)<= {'captions','clean'}:return jsonify(error='Choose a source video and output settings'),400
 try: count=max(1,min(50,int(request.form.get('count',5))))
 except ValueError:return jsonify(error='Invalid count'),400
 if sum(x['progress']<100 for x in jobs.values())>=3:return jsonify(error='Queue full; try later'),429
 j=uuid.uuid4().hex; d=root/j; d.mkdir(); src=d/'source.video'; f.save(src); jobs[j]={'status':'Queued','progress':0,'files':[]}; pool.submit(process,j,src,formats,subs,count);return jsonify(id=j)
@app.get('/jobs/<j>')
def status(j):return jsonify(jobs.get(j,{'status':'Job not found or server restarted','progress':100,'files':[]}))
@app.get('/download/<j>/<name>')
def download(j,name):
 if name not in jobs.get(j,{}).get('files',[]):return 'Not found',404
 return send_from_directory(root/j,name,as_attachment=request.args.get('preview')!='1')
