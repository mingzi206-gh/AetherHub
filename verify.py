"""AetherHub v2 regression verifier: Python AST, frontend TypeScript/Vite build, and unit tests."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
FLAGS = getattr(subprocess, 'CREATE_NO_WINDOW', 0)


def sources(root):
    explicit = ['model-manifests.json', 'extra_model_paths.yaml', 'start-comfy.sh',
                '启动工作台.cmd', 'requirements.txt', '.gitignore']
    paths = list(root.glob('*.py')) + list(root.glob('*.md')) + [root / n for n in explicit]
    for package in ('compute', 'engines', 'services', 'routes', 'tests'):
        folder = root / package
        if folder.is_dir():
            paths += list(folder.rglob('*.py'))
    frontend = root / 'frontend'
    if frontend.is_dir():
        for p in frontend.rglob('*'):
            if 'node_modules' in p.parts:
                continue
            if p.is_file() and p.suffix in {'.ts', '.tsx', '.css', '.html', '.json'}:
                paths.append(p)
    paths += [p for p in (root / 'recipes').rglob('*') if p.suffix in {'.py', '.json'}]
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(set(paths)) if p.is_file()}


def fingerprints(values):
    return {name: hashlib.sha256(data).hexdigest() for name, data in values.items()}


def command(args, cwd, log, timeout=360):
    started = time.monotonic()
    with log.open('wb') as output:
        process = subprocess.Popen(
            args, cwd=cwd, stdout=output, stderr=output,
            stdin=subprocess.DEVNULL, creationflags=FLAGS,
        )
        code = process.wait(timeout=timeout)
    if code:
        try:
            lines = log.read_text(encoding='utf8', errors='replace').splitlines()
            summary = [ln for ln in lines if ln.startswith(('ERROR:', 'FAIL:', 'FAILED ('))][:40]
            if summary:
                print('=== FAILURE SUMMARY ===\n' + '\n'.join(summary) + '\n=======================', file=sys.stderr, flush=True)
            tail = lines[-120:]
            if tail:
                print('\n'.join(tail), file=sys.stderr, flush=True)
        except OSError:
            pass
        raise RuntimeError(f'检查失败（退出码 {code}），见 {log}')
    return {'passed': True, 'elapsed_seconds': round(time.monotonic() - started, 2), 'log': str(log)}


def frontend_dist_status(root):
    """Compare frontend source mtimes against built web/index.html to catch frontend/backend drift."""
    root = Path(root)
    dist_index = root / 'web/index.html'
    frontend_dir = root / 'frontend'
    if not frontend_dir.is_dir():
        return {'built': dist_index.is_file(), 'stale': False, 'stale_files': []}
    if not dist_index.is_file():
        return {'built': False, 'stale': True, 'stale_files': ['web/index.html (missing)']}
    dist_mtime = dist_index.stat().st_mtime
    watch_paths = []
    for rel in ('index.html', 'package.json', 'vite.config.ts'):
        p = frontend_dir / rel
        if p.is_file():
            watch_paths.append(p)
    src_dir = frontend_dir / 'src'
    if src_dir.is_dir():
        for p in src_dir.rglob('*'):
            if p.is_file() and p.suffix in {'.ts', '.tsx', '.css', '.html', '.json'}:
                watch_paths.append(p)
    stale = []
    newest_mtime = 0.0
    for p in watch_paths:
        mt = p.stat().st_mtime
        if mt > newest_mtime:
            newest_mtime = mt
        if mt > dist_mtime + 2.0:
            stale.append(p.relative_to(root).as_posix())
    stale.sort()
    return {
        'built': True,
        'stale': bool(stale),
        'dist_mtime': round(dist_mtime, 2),
        'newest_src_mtime': round(newest_mtime, 2),
        'stale_files': stale[:8],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description='AetherHub v2 回归验证；不操作真实云 GPU。')
    parser.add_argument('--skip-frontend', action='store_true', help='跳过前端 TypeScript / Vite 构建检查')
    parser.add_argument('--strict-dist', action='store_true', help='当跳过前端构建但 web/ 产物过期时报错')
    args = parser.parse_args(argv)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder = ROOT / 'logs/verification' / stamp
    folder.mkdir(parents=True)
    before = sources(ROOT)
    report = {
        'started_at': datetime.now(timezone.utc).isoformat(),
        'passed': False,
        'checks': {},
        'source_hashes': fingerprints(before),
        'cloud_gpu_tested': False,
    }
    try:
        print('检查 Python 语法。', flush=True)
        for name, data in before.items():
            if name.endswith('.py'):
                ast.parse(data.decode('utf8'), filename=name)
        report['checks']['syntax'] = {'passed': True}

        if not args.skip_frontend and (ROOT / 'frontend/package.json').is_file():
            runner = shutil.which('bun') or shutil.which('npm')
            if not runner:
                raise RuntimeError('缺少 bun 或 npm，无法验证前端构建。')
            print('验证前端 TypeScript 与 Vite 生产构建。', flush=True)
            report['checks']['frontend'] = command([runner, 'run', 'build'], ROOT / 'frontend', folder / 'frontend.log')

        dist_info = frontend_dist_status(ROOT)
        report['checks']['frontend_dist'] = dist_info
        if dist_info.get('stale'):
            hint = ', '.join(dist_info.get('stale_files') or [])
            msg = f'前端构建产物已过期（{hint}），请运行 bun run build 同步 web/ 产物。'
            if args.strict_dist or not args.skip_frontend:
                raise RuntimeError(msg)
            print('警告：' + msg, flush=True)

        print('运行全部本地单元测试。', flush=True)
        test_dir = ROOT / 'tests' if (ROOT / 'tests').is_dir() else ROOT
        result = command(
            [sys.executable, '-B', '-X', 'utf8', '-m', 'unittest', 'discover', '-s', str(test_dir), '-t', str(ROOT), '-p', 'test_*.py', '-v'],
            ROOT, folder / 'tests.log',
        )
        match = re.search(r'Ran (\d+) tests? in', (folder / 'tests.log').read_text(encoding='utf8', errors='replace'))
        if not match or int(match.group(1)) == 0:
            raise RuntimeError('未确认有测试实际执行。')
        report['checks']['tests'] = dict(result, count=int(match.group(1)))

        after = fingerprints(sources(ROOT))
        if after != report['source_hashes']:
            raise RuntimeError('验证期间源码发生变化，请停止并行写入后重试。')

        report['passed'] = True
        print('全部通过。测试数量：' + str(report['checks']['tests']['count']), flush=True)
        return 0
    except Exception as error:
        report['error'] = str(error)
        print(str(error), file=sys.stderr, flush=True)
        return 1
    finally:
        report['finished_at'] = datetime.now(timezone.utc).isoformat()
        path = folder / 'report.json'
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
        print('报告：' + str(path), flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
