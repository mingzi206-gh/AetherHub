import os,subprocess,time,json,urllib.request
from pathlib import Path
import requests
MODEL="huihui_ai/Qwen3.8-abliterated:27b"
def command(args):
 subprocess.run(args,check=True)
command(["bash","-lc","apt-get update -qq && apt-get install -y -qq zstd"] )
def download(url,dest):
 session=requests.Session();session.trust_env=False
 for attempt in range(6):
  try:
   with session.get(url,headers={'Accept':'application/octet-stream'},stream=True,timeout=(30,180)) as response:
    response.raise_for_status()
    with open(dest,'wb') as output:
     for chunk in response.iter_content(1024*1024):output.write(chunk)
   return
  except Exception:
   if attempt==5:raise
   time.sleep(3)
download('https://api.github.com/repos/ollama/ollama/releases/assets/715495290','/tmp/ollama.tar.zst')
command(['tar','--zstd','-xf','/tmp/ollama.tar.zst','-C','/usr/local'])

env=os.environ.copy();env.update(OLLAMA_HOST="127.0.0.1:11434",OLLAMA_CONTEXT_LENGTH="32768",OLLAMA_NUM_PARALLEL="1",OLLAMA_MAX_LOADED_MODELS="1",OLLAMA_FLASH_ATTENTION="1",OLLAMA_KV_CACHE_TYPE="q8_0")
log=open('/kaggle/working/ollama.log','w')
server=subprocess.Popen(['ollama','serve'],env=env,stdout=log,stderr=subprocess.STDOUT)
for i in range(120):
 try:
  if requests.get('http://127.0.0.1:11434/api/version',timeout=2).ok:break
 except requests.RequestException:pass
 time.sleep(1)
else:raise RuntimeError('ollama startup failed')
print('OLLAMA_READY',flush=True)
with requests.post('http://127.0.0.1:11434/api/pull',json={'model':MODEL},stream=True,timeout=(30,1200)) as r:
 r.raise_for_status();last=0
 for line in r.iter_lines():
  if not line:continue
  item=json.loads(line)
  if 'error' in item:raise RuntimeError(item['error'])
  if time.time()-last>30 or item.get('status')=='success':
   print('PULL',json.dumps(item),flush=True);last=time.time()
print('MODEL_DOWNLOADED',flush=True)
start=time.time()
r=requests.post('http://127.0.0.1:11434/v1/chat/completions',json={'model':MODEL,'messages':[{'role':'user','content':'Reply with exactly READY.'}],'max_tokens':64,'stream':False},timeout=900)
print('CHAT_STATUS',r.status_code,flush=True);r.raise_for_status()
result={'chat':r.json(),'elapsed':time.time()-start}
result['ps']=requests.get('http://127.0.0.1:11434/api/ps',timeout=30).json()
result['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used,memory.total','--format=csv'],text=True)
print('RESULT',json.dumps(result),flush=True)
Path('/kaggle/working/validation.json').write_text(json.dumps(result,indent=2))

import threading,hmac,re
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
KEY='__WORKBENCH_KEY__'
class Gateway(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def do_GET(self):self.proxy()
 def do_POST(self):self.proxy()
 def proxy(self):
  if not hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+KEY):
   self.send_response(401);self.end_headers();return
  if self.path.split('?')[0] not in ['/v1/models','/v1/chat/completions','/v1/embeddings','/api/ps']:
   self.send_response(404);self.end_headers();return
  try:
   body=self.rfile.read(int(self.headers.get('Content-Length','0')))
   with requests.request(self.command,'http://127.0.0.1:11434'+self.path,data=body,headers={'Content-Type':'application/json'},stream=True,timeout=(10,900)) as upstream:
    self.send_response(upstream.status_code)
    self.send_header('Content-Type',upstream.headers.get('Content-Type','application/json'))
    self.send_header('Connection','close');self.end_headers()
    for chunk in upstream.iter_content(chunk_size=1):
     if chunk:self.wfile.write(chunk);self.wfile.flush()
  except (BrokenPipeError,ConnectionResetError):pass
  except Exception:
   self.close_connection=True
httpd=ThreadingHTTPServer(('127.0.0.1',8080),Gateway)
threading.Thread(target=httpd.serve_forever,daemon=True).start()
download('https://api.github.com/repos/cloudflare/cloudflared/releases/assets/692817008','/tmp/cloudflared')
command(['chmod','700','/tmp/cloudflared'])
tunnel_log=open('/kaggle/working/tunnel.log','w')
tunnel=subprocess.Popen(['/tmp/cloudflared','tunnel','--url','http://127.0.0.1:8080','--protocol','http2','--no-autoupdate'],stdout=tunnel_log,stderr=subprocess.STDOUT)
url=None
for _ in range(120):
 text=Path('/kaggle/working/tunnel.log').read_text()
 match=re.search(r'https://[a-z0-9-]+\.trycloudflare\.com',text)
 if match:url=match.group(0);break
 if tunnel.poll() is not None:raise RuntimeError('Tunnel process exited')
 time.sleep(1)
if not url:raise RuntimeError('No tunnel URL')
print('SERVICE_URL '+url+'/v1',flush=True)
Path('/kaggle/working/endpoint.json').write_text(json.dumps({'base_url':url+'/v1','model':MODEL}))
# Bound runtime: stop automatically after two hours of serving.
try:
 for _ in range(720):
  if tunnel.poll() is not None or server.poll() is not None:raise RuntimeError('Service subprocess stopped')
  time.sleep(10)
finally:
 httpd.shutdown();tunnel.terminate();server.terminate()
