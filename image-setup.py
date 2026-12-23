import json,os,subprocess,tarfile
from pathlib import Path
ROOT=Path(__file__).parent
status=ROOT/'run/setup-progress.json'
def mark(stage,**details):
 status.write_text(json.dumps({'stage':stage,**details}));print(stage,flush=True)
def main():
 env=os.environ.copy();env['GIT_CONFIG_NOSYSTEM']='1';env['GIT_CONFIG_GLOBAL']='/dev/null'
 dest=ROOT/'source/ComfyUI'
 if not (dest/'.verified-source.json').exists():
  mark('extracting_source')
  stage=ROOT/'source/ComfyUI-workbench-stage';stage.mkdir(exist_ok=True)
  with tarfile.open(ROOT/'run/comfy-source-upload.tar.gz') as tar:tar.extractall(stage,filter='data')
  children=list(stage.iterdir())
  if len(children)!=1 or not children[0].is_dir():raise RuntimeError('Unexpected source archive')
  src=children[0]
  marker=src/'.verified-source.json'
  if marker.exists():marker.unlink()
  subprocess.run(['git','init','-q',str(src)],check=True,env=env)
  subprocess.run(['git','-C',str(src),'-c','core.autocrlf=false','add','-f','.'],check=True,env=env)
  tree=subprocess.check_output(['git','-C',str(src),'write-tree'],text=True,env=env).strip()
  if tree!='3c4d50ce142a40fd363f05e9837c1f197912b7b8':raise RuntimeError('Source Git tree checksum mismatch')
  (src/'.verified-source.json').write_text(json.dumps({'commit':'c5751c81abe131202eea9e4c66d000589013dd0b','tree':tree}))
  src.rename(dest);stage.rmdir()
 mark('source_verified')
 if not (ROOT/'venv/bin/python').exists():subprocess.run(['python3','-m','venv','--system-site-packages',str(ROOT/'venv')],check=True)
 python=str(ROOT/'venv/bin/python')
 mark('installing_dependencies')
 result=subprocess.run([python,'-m','pip','install','--prefer-binary','--timeout','25','--retries','2','-i','https://mirrors.aliyun.com/pypi/simple','-r',str(dest/'requirements.txt')],env=env)
 if result.returncode:
  mark('retrying_dependencies_on_pypi')
  subprocess.run([python,'-m','pip','install','--prefer-binary','--timeout','25','--retries','2','-i','https://pypi.org/simple','-r',str(dest/'requirements.txt')],check=True,env=env)
 with (ROOT/'run/comfy-help.txt').open('w') as f:subprocess.run([python,str(dest/'main.py'),'--help'],check=True,stdout=f,stderr=subprocess.STDOUT,env=env)
 mark('ready')
if __name__=='__main__':
 try:main()
 except Exception as e:mark('failed',error=type(e).__name__+': '+str(e)[:150]);raise
