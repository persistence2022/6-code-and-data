import hashlib
from http.client import HTTPException
import json
import re
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path

base = 'https://github.com/persistence2022/6-code-and-data/releases/download/motion-histories/'
root = Path(__file__).resolve().parent
block = 1024 * 1024


def valid(file, spec):
    if not file.is_file() or file.stat().st_size != spec['bytes']:
        return False
    digest = hashlib.sha256()
    with file.open('rb') as stream:
        for chunk in iter(lambda: stream.read(block), b''):
            digest.update(chunk)
    return digest.hexdigest() == spec['sha256']


def download(spec, folder):
    path = folder / spec['name']
    if valid(path, spec):
        return path
    if path.exists():
        raise FileExistsError(f'Unexpected content in {path}. Move the file and retry.')
    for attempt in range(5):
        temp = None
        try:
            request = urllib.request.Request(base + spec['name'],
                                             headers={'User-Agent': 'Jacket-response-data'})
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as stream:
                temp = Path(stream.name)
                with urllib.request.urlopen(request, timeout=120) as source:
                    if not source.geturl().startswith('https://'):
                        raise ValueError('Expected HTTPS')
                    for chunk in iter(lambda: source.read(block), b''):
                        if stream.tell() + len(chunk) > spec['bytes']:
                            raise ValueError(spec['name'])
                        stream.write(chunk)
            if not valid(temp, spec):
                raise IOError('Incomplete or incorrect download')
            if path.exists():
                raise FileExistsError(path)
            temp.replace(path)
            return path
        except (OSError, HTTPException, EOFError, ValueError) as exc:
            if attempt == 4:
                raise RuntimeError(f"Could not retrieve {spec['name']}") from exc
            time.sleep(3 * (attempt + 1))
        finally:
            if temp is not None and temp.exists():
                temp.unlink()


def main():
    specs = json.loads((root / 'history_files.json').read_text(encoding='utf-8'))
    if [item['name'] for item in specs] != ['Inference.zip', 'Pile_recovery.zip']:
        raise ValueError('Unexpected archive names')
    histories = root / 'Histories'
    histories.mkdir(exist_ok=True)
    folder = histories / 'parts'
    for archive in specs:
        dest = histories / archive['name']
        if valid(dest, archive):
            print(dest.name, 'verified', flush=True)
            continue
        if dest.exists():
            raise FileExistsError(f'Unexpected content in {dest}. Move the file and retry.')
        folder.mkdir(exist_ok=True)
        parts = []
        for index, spec in enumerate(archive['parts'], start=1):
            if spec['name'] != dest.name + f'.part{index:02d}' or not re.fullmatch('[0-9a-f]{64}', spec['sha256']):
                raise ValueError('Unexpected part description')
            parts.append(download(spec, folder))
            print(spec['name'], 'verified', flush=True)
        with tempfile.TemporaryDirectory(dir=histories) as temp:
            target = Path(temp) / dest.name
            with target.open('xb') as stream:
                for part in parts:
                    with part.open('rb') as source:
                        shutil.copyfileobj(source, stream, block)
            if not valid(target, archive):
                raise IOError(f'Checksum mismatch for {dest.name}')
            if dest.exists():
                raise FileExistsError(dest)
            target.replace(dest)
        for part in parts:
            part.unlink()
        if not any(folder.iterdir()):
            folder.rmdir()
        print(dest.name, 'verified', flush=True)


if __name__ == '__main__':
    main()
