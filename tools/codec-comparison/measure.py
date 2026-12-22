"""Compare standalone UORC transport with Prism's CK-14 representations."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2] / 'uor-matmul/oracles/symbols'


def checked(path, expected):
    data = path.read_bytes()
    if 'sha256:' + hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'digest mismatch: {path.name}')
    return data


def compare(cli, root=ROOT):
    def run(*args):
        return subprocess.run([cli, *args], check=True, capture_output=True,
                              timeout=600).stdout

    if run('--version').strip() != b'uorc 0.6.0':
        raise ValueError('expected uorc 0.6.0')
    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest['id'] != 'CK-14' or [c['stem'] for c in manifest['cases']] != [
            '13x257', '1024x1024']:
        raise ValueError('unexpected fixture set')
    book = checked(root / 'codebook.f32.bin', manifest['codebook_sha256'])
    if len(book) != 1024:
        raise ValueError('expected 256 four-byte symbols')
    symbols = [book[i:i+4] for i in range(0, len(book), 4)]
    results = []
    for case in manifest['cases']:
        stem = case['stem']
        codes = checked(root / (stem + '.codes.bin'), case['codes_sha256'])
        source = root / (stem + '.weights.f32.bin')
        dense = checked(source, case['weights_sha256'])
        if len(codes) != case['shape']['n'] * case['shape']['k'] or (
                b''.join(map(symbols.__getitem__, codes)) != dense):
            raise ValueError('symbol expansion mismatch')
        gz = gzip.compress(dense, compresslevel=6, mtime=0)
        if gzip.decompress(gz) != dense:
            raise ValueError('gzip round trip failed')
        row = dict(case=stem, dense=len(dense), gzip6=len(gz),
                   codes=len(codes), codes_with_book=len(codes)+len(book))
        with tempfile.TemporaryDirectory() as scratch:
            for name, path, data in [('weights', source, dense),
                                     ('codes', root / (stem + '.codes.bin'), codes)]:
                archive = Path(scratch) / (name + '.uorc')
                output = Path(scratch) / name
                run('compress', '--threads', '2', path, '-o', archive)
                run('verify', archive, path)
                run('decompress', archive, '-o', output)
                if output.read_bytes() != data:
                    raise ValueError('UORC round trip failed')
                row['uorc_' + name] = archive.stat().st_size
                damaged = bytearray(archive.read_bytes())
                damaged[-1] ^= 1
                archive.write_bytes(damaged)
                try:
                    run('verify', archive, path)
                except subprocess.CalledProcessError as error:
                    if error.returncode != 4:
                        raise
                else:
                    raise ValueError('damaged archive accepted')
        results.append(row)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('uorc', type=Path)
    print(json.dumps(compare(parser.parse_args().uorc.resolve()), indent=2))
