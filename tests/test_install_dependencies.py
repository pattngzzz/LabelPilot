import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

spec = importlib.util.spec_from_file_location('installer', Path(__file__).parents[1]/'scripts/install_dependencies.py')
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)


def root(tmp_path):
    (tmp_path/'requirements.txt').write_text('fastapi>=0.115,<1\nnumpy>=1.23\n')
    return tmp_path


def test_full_plan_separates_runtime_backends(tmp_path):
    plans=installer.runtime_plan(root(tmp_path),'cuda')
    assert [p['folder'] for p in plans]==['.venv','.venv-ocr','.venv-sam3']
    assert all('+cu126' in r for r in plans[0]['torch'])
    assert plans[1]['paddle']=='paddlepaddle-gpu==3.2.0'
    assert plans[1]['paddle_index'].endswith('/cu118/')
    assert 'onnxruntime-gpu==1.25.1' in plans[2]['packages']


def test_cpu_plan_does_not_install_gpu_wheels(tmp_path):
    plans=installer.runtime_plan(root(tmp_path),'cpu')
    assert plans[0]['torch_index'].endswith('/cpu')
    assert plans[1]['paddle']=='paddlepaddle==3.2.0'
    assert not any('gpu' in r for p in plans for r in p['packages'])
    assert len(installer.runtime_plan(tmp_path,'cpu',True))==1


def test_dry_run_creates_no_environment_or_configuration(tmp_path,capsys,monkeypatch):
    root(tmp_path);before=list(tmp_path.iterdir())
    setup=installer.Installer(tmp_path,Path(sys.executable),'cpu',dry_run=True)
    monkeypatch.setattr(setup,'reusable_runtime',lambda plan:installer.environment_python(tmp_path,plan['folder']))
    setup.install(installer.runtime_plan(tmp_path,'cpu'))
    assert list(tmp_path.iterdir())==before
    assert '[3/3] sam3' in capsys.readouterr().out


def test_compatible_packages_skip_pip_entirely(tmp_path,monkeypatch,capsys):
    setup=installer.Installer(tmp_path,Path(sys.executable),'cpu')
    monkeypatch.setattr(installer,'compatible',lambda *a:dict(installed={'numpy':'1.26.4'},missing=[]))
    monkeypatch.setattr(setup,'command',lambda *a:pytest.fail('pip must not run'))
    setup.packages(Path(sys.executable),['numpy==1.26.4'])
    assert '[SKIP] numpy 1.26.4' in capsys.readouterr().out


def test_only_missing_packages_are_installed(tmp_path,monkeypatch):
    setup=installer.Installer(tmp_path,Path(sys.executable),'cpu');commands=[]
    monkeypatch.setattr(installer,'compatible',lambda *a:dict(installed={'numpy':'1.26.4'},missing=['pillow>=10,<13']))
    monkeypatch.setattr(setup,'command',commands.append)
    setup.packages(Path(sys.executable),['numpy==1.26.4','pillow>=10,<13'])
    assert commands[0][-1]=='pillow>=10,<13'
    assert 'numpy==1.26.4' not in commands[0]
    assert commands[0][2:4]==['pip','install']


def test_check_only_never_installs(tmp_path):
    setup=installer.Installer(tmp_path,Path(sys.executable),'cpu',check_only=True)
    with pytest.raises(RuntimeError,match='check-only'):
        setup.command([sys.executable,'-m','pip','install','anything'])
    assert list(tmp_path.iterdir())==[]


def test_existing_configs_are_preserved_exactly(tmp_path):
    setup=installer.Installer(tmp_path,Path(sys.executable),'cpu')
    path=tmp_path/'data/ocr_runtime.json';path.parent.mkdir();before=b'{"keep":"human configuration"}\n';path.write_bytes(before)
    setup.write_configs({'ocr','sam3'})
    assert path.read_bytes()==before
    sam=json.loads((tmp_path/'data/sam3/config.json').read_text())
    assert sam['device']=='cpu' and sam['checkpoint_path']==''


def test_command_failure_stops_without_config_writes(tmp_path):
    setup=installer.Installer(tmp_path,Path(sys.executable),'cpu')
    with pytest.raises(RuntimeError,match='exit 7'):
        setup.command([sys.executable,'-c','print("visible progress");raise SystemExit(7)'])
    assert not (tmp_path/'data/ocr_runtime.json').exists()


def test_real_package_inspection_handles_missing_distribution():
    result=installer.compatible(Path(sys.executable),['pip>=1','labelpilot-deliberately-absent-package==1'])
    assert 'pip' in result['installed']
    assert result['missing']==['labelpilot-deliberately-absent-package==1']


def test_existing_usable_runtime_is_reused_without_creating_venv(tmp_path,monkeypatch):
    setup=installer.Installer(tmp_path,Path(sys.executable),'cpu');calls=[]
    monkeypatch.setattr(installer,'query',lambda *a:'[3,11]')
    monkeypatch.setattr(installer,'compatible',lambda *a:dict(installed={'all':'compatible'},missing=[]))
    monkeypatch.setattr(setup,'check_runtime',lambda *a:calls.append(a))
    plan=dict(name='base',folder='.venv',packages=['pip>=1'])
    assert setup.reusable_runtime(plan)==Path(sys.executable)
    assert calls and not (tmp_path/'.venv').exists()
