"""Install isolated Windows runtimes; reuse compatible packages and show pip output."""
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TORCH = ('torch==2.12.0', 'torchvision==0.27.0')
BASE_EXTRA = ('ultralytics==8.4.60', 'numpy==1.26.4', 'opencv-python==4.10.0.84',
              'opencv-contrib-python==4.10.0.84', 'mediapipe==0.10.18',
              'jax==0.4.35', 'jaxlib==0.4.35', 'protobuf>=4.25.3,<5')
OCR = ('paddleocr==3.2.0', 'numpy==1.26.4')
SAM3 = ('onnx==1.21.0', 'tokenizers==0.23.1', 'numpy>=1.26,<3',
        'opencv-python-headless>=4.10,<5', 'pillow>=10,<13')
PACKAGE_CHECK = r'''
import importlib.metadata as m,json,sys
from pip._vendor.packaging.requirements import Requirement
result={"installed":{},"missing":[]}
for text in json.loads(sys.argv[1]):
 r=Requirement(text)
 try:
  version=m.version(r.name)
  if not r.specifier.contains(version,prereleases=True):raise m.PackageNotFoundError()
  result["installed"][r.name]=version
 except m.PackageNotFoundError:result["missing"].append(text)
print(json.dumps(result))
'''


def query(python, code, *arguments):
    result = subprocess.run([str(python), '-X', 'utf8', '-c', code, *arguments],
                            capture_output=True, text=True, encoding='utf-8', errors='replace',
                            timeout=120, env={**os.environ, 'PYTHONUTF8': '1'})
    if result.returncode:
        raise RuntimeError(f'Check failed ({python}): {result.stderr[-2000:]}')
    return result.stdout.strip()


def compatible(python, requirements):
    return json.loads(query(python, PACKAGE_CHECK, json.dumps(requirements)))


def environment_python(root, name):
    return root / name / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def runtime_plan(root, device, base_only=False):
    base = [line.strip() for line in (root / 'requirements.txt').read_text().splitlines()
            if line.strip() and not line.lstrip().startswith('#')]
    torch = tuple(v + '+cu126' for v in TORCH) if device == 'cuda' else TORCH
    index = 'https://download.pytorch.org/whl/' + ('cu126' if device == 'cuda' else 'cpu')
    plans = [dict(name='base', folder='.venv', torch=list(torch), torch_index=index,
                  packages=[*base, *BASE_EXTRA], imports='fastapi,uvicorn,PIL,cv2,numpy,ultralytics,mediapipe')]
    if not base_only:
        paddle = 'paddlepaddle-gpu==3.2.0' if device == 'cuda' else 'paddlepaddle==3.2.0'
        plans += [dict(name='ocr', folder='.venv-ocr', packages=list(OCR), paddle=paddle,
                       paddle_index='https://www.paddlepaddle.org.cn/packages/stable/cu118/' if device == 'cuda' else None,
                       imports='paddle,paddleocr,cv2,numpy'),
                  dict(name='sam3', folder='.venv-sam3', torch=list(torch), torch_index=index,
                       packages=[*SAM3, 'onnxruntime-gpu==1.25.1' if device == 'cuda' else 'onnxruntime==1.25.1'],
                       imports='onnx,onnxruntime,tokenizers,cv2,numpy,PIL')]
    return plans


class Installer:
    def __init__(self, root, python, device, *, dry_run=False, check_only=False):
        self.root, self.python, self.device = root, python, device
        self.dry_run, self.check_only = dry_run, check_only
        self.log = None
        self.selected = {}

    def reusable_runtime(self, plan):
        local = environment_python(self.root, plan['folder'])
        if local.is_file():
            return local
        config = {'base':'data/python-runtime.json', 'ocr':'data/ocr_runtime.json',
                  'sam3':'data/sam3/config.json'}[plan['name']]
        candidates = []
        path = self.root/config
        if path.is_file():
            try:
                value=json.loads(path.read_text(encoding='utf-8')).get('python_executable')
                if value:candidates.append(Path(value))
            except (ValueError,OSError):
                self.say('[WARN] Existing runtime configuration could not be read: '+config)
        if plan['name']=='base':
            if os.environ.get('LABELPILOT_PYTHON'):candidates.append(Path(os.environ['LABELPILOT_PYTHON']))
            candidates.append(self.python)
        requirements=[*plan['packages'],*plan.get('torch',[])]
        if plan.get('paddle'):requirements.append(plan['paddle'])
        for candidate in candidates:
            if not candidate.is_file():continue
            try:
                if json.loads(query(candidate,'import sys,json;print(json.dumps(list(sys.version_info[:2])))')) != [3,11]:continue
                if compatible(candidate,requirements)['missing']:continue
                self.check_runtime(candidate,plan)
                self.say('[REUSE] Existing usable '+plan['name']+' runtime: '+str(candidate))
                return candidate
            except (RuntimeError,OSError,subprocess.SubprocessError) as error:
                self.say('[CHECK] Existing runtime is not usable: '+str(error))
        return local

    def say(self, message):
        print(message, flush=True)
        if self.log:
            self.log.write(message + '\n'); self.log.flush()

    def command(self, command):
        self.say('[RUN] ' + subprocess.list2cmdline([str(v) for v in command]))
        if self.dry_run:
            return
        if self.check_only:
            raise RuntimeError('Missing or incompatible dependency; check-only does not install anything.')
        env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONUTF8='1',
                   YOLO_CONFIG_DIR=str(self.root/'data/ultralytics'),
                   PIP_DISABLE_PIP_VERSION_CHECK='1')
        with subprocess.Popen([str(v) for v in command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding='utf-8', errors='replace', env=env) as process:
            for line in process.stdout:
                self.say(line.rstrip())
            if process.wait():
                raise RuntimeError(f'Command failed with exit {process.returncode}; see installation log.')

    def packages(self, python, requirements, index=None):
        if self.dry_run:
            existing = compatible(python, requirements) if python.is_file() else dict(installed={}, missing=list(requirements))
        else:
            existing = compatible(python, requirements)
        for name, version in existing['installed'].items():
            self.say(f'[SKIP] {name} {version}: version already compatible')
        missing = existing['missing']
        if missing:
            command = [python, '-m', 'pip', 'install', '--progress-bar', 'on', *missing]
            if index:
                command += ['--index-url', index]
            self.command(command)
        else:
            self.say('[SKIP] All packages in this stage are installed.')

    def check_runtime(self, python, plan):
        if self.dry_run:
            self.say('[PLAN] Import check and ' + self.device + ' tensor/provider check: ' + plan['name'])
            return
        query(python, 'import ' + plan['imports'])
        query(python, "import subprocess,sys; p=subprocess.run([sys.executable,'-m','pip','check'],capture_output=True,text=True); assert p.returncode==0,p.stdout+p.stderr")
        if plan.get('torch'):
            code = "import torch; x=torch.ones(2,device='" + ('cuda' if self.device == 'cuda' else 'cpu') + "'); assert float((x+x).sum())==4"
            query(python, code)
        if plan['name'] == 'ocr':
            query(python, "import paddle; paddle.set_device('" + ('gpu:0' if self.device == 'cuda' else 'cpu') + "'); assert float((paddle.ones([2])*2).sum())==4")
        if plan['name'] == 'sam3' and self.device == 'cuda':
            query(python, "import torch,onnxruntime as ort; assert torch.cuda.is_available(); ort.preload_dlls(); assert 'CUDAExecutionProvider' in ort.get_available_providers()")
        self.say('[OK] Imports and runtime checks passed: ' + plan['name'])

    def install(self, plans):
        try:
            if not self.dry_run and not self.check_only:
                directory = self.root/'data/install-logs'; directory.mkdir(parents=True, exist_ok=True)
                path = directory/(datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+'.log')
                self.log = path.open('x', encoding='utf-8'); self.say('[LOG] ' + str(path))
            for index, plan in enumerate(plans, 1):
                self.say(f'[{index}/{len(plans)}] {plan["name"]} | device={self.device}')
                python = self.reusable_runtime(plan)
                self.selected[plan['name']] = python
                if not python.is_file():
                    if (self.root/plan['folder']).exists():
                        raise RuntimeError('Environment folder is incomplete; preserve it and inspect: '+plan['folder'])
                    self.command([self.python, '-m', 'venv', self.root/plan['folder']])
                elif json.loads(query(python, 'import sys,json;print(json.dumps(list(sys.version_info[:2])))')) != [3,11]:
                    raise RuntimeError('Existing environment is not Python 3.11: '+str(python))
                if plan.get('torch'):
                    self.packages(python, plan['torch'], plan['torch_index'])
                if plan.get('paddle'):
                    self.packages(python, [plan['paddle']], plan['paddle_index'])
                self.packages(python, plan['packages'])
                self.check_runtime(python, plan)
            if not self.dry_run and not self.check_only:
                self.write_configs({p['name'] for p in plans})
            self.say('[DONE] Dependencies checked. Run start.cmd; select local model files in the UI.')
        finally:
            if self.log:
                self.log.close()

    def write_configs(self, names):
        device = 'gpu:0' if self.device == 'cuda' else 'cpu'
        configs = {}
        if 'base' in names:
            configs['data/python-runtime.json']=dict(python_executable=str(self.selected.get('base',environment_python(self.root,'.venv'))))
        if 'ocr' in names:
            configs['data/ocr_runtime.json'] = dict(python_executable=str(self.selected.get('ocr',environment_python(self.root,'.venv-ocr'))),
                model_cache=str(Path(os.environ.get('LOCALAPPDATA',str(self.root/'data')))/'LabelPilot/ocr-cache'),
                model_directory=str(self.root/'models/ocr'), device=device,
                text_detection_model_dir=None, text_recognition_model_dir=None)
        if 'sam3' in names:
            configs['data/sam3/config.json'] = dict(backend='onnx',python_executable=str(self.selected.get('sam3',environment_python(self.root,'.venv-sam3'))),
                checkpoint_path='',device=self.device)
        for relative, value in configs.items():
            path=self.root/relative
            if path.exists():
                self.say('[KEEP] Existing configuration: '+relative); continue
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('x',encoding='utf-8') as stream:json.dump(value,stream,ensure_ascii=False,indent=2)
            self.say('[CONFIG] Created '+relative)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    parser.add_argument('--base-only',action='store_true')
    parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    if sys.version_info[:2] != (3,11) or sys.maxsize<=2**32:
        raise RuntimeError('Python 3.11 (64 bit) is required. Use install.ps1 -PythonExe PATH_TO_PYTHON311.')
    nvidia=shutil.which('nvidia-smi')
    available=bool(nvidia and subprocess.run([nvidia,'--query-gpu=name','--format=csv,noheader'],capture_output=True,timeout=20).returncode==0)
    device=('cuda' if available else 'cpu') if args.device=='auto' else args.device
    if device=='cuda' and not available:
        raise RuntimeError('NVIDIA GPU/driver is unavailable. Fix the driver or explicitly select --device cpu.')
    Installer(ROOT,Path(sys.executable),device,dry_run=args.dry_run,check_only=args.check_only).install(runtime_plan(ROOT,device,args.base_only))

if __name__=='__main__':
    try:main()
    except (RuntimeError,OSError,subprocess.SubprocessError) as error:
        print('[FAILED] '+str(error),file=sys.stderr);sys.exit(1)
