"""Read the shared UORC container-profile vectors as a reader of profiles 1 and 2.

Profile 1 is the UORC client's own container, sealed by UORC-SHA256-CHAIN-v1.
Profile 2 is the Prism container of PrismPM ADR-018 (holo v6), sealed by
unkeyed BLAKE3. The reader here accepts both and reports which one it read;
the uorc client, when a path to it is given, must accept profile 1 alone.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

VECTORS = (Path(__file__).resolve().parents[2]
           / 'compression/crates/uorc/tests/profiles/containers.tsv')
SEAL = 32
MAX_OBJECTS = 16
REFUSAL = b'uorc: input is not a decodable stream of self-contained UORC archives'

TAG = b'UORC-SHA256-CHAIN-v1\0'


def chain(preimage):
    """UORC-SHA256-CHAIN-v1: one SHA-256 per whole 64-byte block, then the tail."""
    def sha(*parts):
        return hashlib.sha256(b''.join(parts)).digest()
    value = sha(TAG, b'\0')
    whole = len(preimage) - len(preimage) % 64
    for at in range(0, whole, 64):
        value = sha(TAG, b'\1', value, preimage[at:at + 64])
    tail = preimage[whole:]
    return sha(TAG, b'\2', value, bytes([len(tail)]), tail)


IV = (0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
      0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19)
ORDER = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
CHUNK_START, CHUNK_END, PARENT, ROOT = 1, 2, 4, 8
MASK = 0xFFFFFFFF


def _compress(cv, words, counter, length, flags):
    s = list(cv) + list(IV[:4]) + [counter & MASK, counter >> 32, length, flags]
    m = list(words)

    def mix(a, b, c, d, x, y):
        s[a] = (s[a] + s[b] + x) & MASK
        s[d] = ((s[d] ^ s[a]) >> 16 | (s[d] ^ s[a]) << 16) & MASK
        s[c] = (s[c] + s[d]) & MASK
        s[b] = ((s[b] ^ s[c]) >> 12 | (s[b] ^ s[c]) << 20) & MASK
        s[a] = (s[a] + s[b] + y) & MASK
        s[d] = ((s[d] ^ s[a]) >> 8 | (s[d] ^ s[a]) << 24) & MASK
        s[c] = (s[c] + s[d]) & MASK
        s[b] = ((s[b] ^ s[c]) >> 7 | (s[b] ^ s[c]) << 25) & MASK

    for _ in range(7):
        mix(0, 4, 8, 12, m[0], m[1])
        mix(1, 5, 9, 13, m[2], m[3])
        mix(2, 6, 10, 14, m[4], m[5])
        mix(3, 7, 11, 15, m[6], m[7])
        mix(0, 5, 10, 15, m[8], m[9])
        mix(1, 6, 11, 12, m[10], m[11])
        mix(2, 7, 8, 13, m[12], m[13])
        mix(3, 4, 9, 14, m[14], m[15])
        m = [m[i] for i in ORDER]
    return [s[i] ^ s[i + 8] for i in range(8)]


def _words(block):
    block = block.ljust(64, b'\0')
    return [int.from_bytes(block[i:i + 4], 'little') for i in range(0, 64, 4)]


def _node(data, counter):
    """The last compression of the subtree over `data`, left open for ROOT."""
    if len(data) <= 1024:
        cv, blocks = IV, [data[i:i + 64] for i in range(0, len(data), 64)] or [b'']
        for at, block in enumerate(blocks[:-1]):
            cv = _compress(cv, _words(block), counter, 64, CHUNK_START if at == 0 else 0)
        flags = CHUNK_END | (CHUNK_START if len(blocks) == 1 else 0)
        return cv, _words(blocks[-1]), counter, len(blocks[-1]), flags
    chunks = -(-len(data) // 1024)
    left = 1 << ((chunks - 1).bit_length() - 1)
    halves = (_node(data[:left * 1024], counter), _node(data[left * 1024:], counter + left))
    return IV, [w for half in halves for w in _compress(*half)], 0, 64, PARENT


def blake3(data):
    """Unkeyed BLAKE3 with a 256-bit output."""
    cv, words, counter, length, flags = _node(data, 0)
    out = _compress(cv, words, counter, length, flags | ROOT)
    return b''.join(word.to_bytes(4, 'little') for word in out)


SEALS = {1: ('sha256-chain', chain), 2: ('blake3', blake3)}


def _uleb(data, at):
    start, value, shift = at, 0, 0
    while True:
        if at >= len(data) or at - start > 9:
            raise ValueError('number is not a ULEB128')
        byte = data[at]
        at += 1
        value |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            if byte == 0 and at - start > 1:
                raise ValueError('number is not in shortest form')
            return value, at


def read_container(data):
    """The profile and ordered objects of a sealed raw self-contained archive."""
    if data[:5] != b'UORC\x02' or len(data) < 6 or data[5] not in SEALS:
        raise ValueError('not a UORC format 2 archive of profile 1 or 2')
    profile = data[5]
    if len(data) < 8 + SEAL:
        raise ValueError('archive is truncated')
    preimage, seal = data[:-SEAL], data[-SEAL:]
    # The seal comes first, so any changed byte is an integrity failure.
    if SEALS[profile][1](preimage) != seal:
        raise ValueError(f'{SEALS[profile][0]} seal does not match the archive')
    if preimage[6:8] != b'\0\0':
        raise ValueError('archive is not self-contained with raw objects')
    count, at = _uleb(preimage, 8)
    if not 1 <= count <= MAX_OBJECTS:
        raise ValueError('object count is outside 1 to 16')
    lengths = []
    for _ in range(count):
        length, at = _uleb(preimage, at)
        lengths.append(length)
    body, start = _uleb(preimage, at)
    if body != sum(lengths) or len(preimage) - start != body:
        raise ValueError('body length disagrees with the objects')
    objects = []
    for length in lengths:
        objects.append(preimage[start:start + length])
        start += length
    return profile, objects


def seal_name(data):
    if len(data) >= SEAL:
        for name, seal in SEALS.values():
            if seal(data[:-SEAL]) == data[-SEAL:]:
                return name
    return 'none'


def check(path=VECTORS, cli=None):
    known = {b'': 'af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262',
             b'abc': '6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85'}
    if any(blake3(data).hex() != digest for data, digest in known.items()):
        raise ValueError('BLAKE3 known answer mismatch')
    read = {}
    ids = set()
    for line in path.read_text(encoding='ascii').splitlines():
        if line.startswith('#'):
            continue
        name, kind, profile, seal, uorc, prism, objects, archive = line.split('\t')
        if name in ids or kind not in ('positive', 'negative', 'mutation'):
            raise ValueError(f'{name}: duplicate or unknown class')
        ids.add(name)
        data = bytes.fromhex(archive)
        if (data[5] if len(data) > 5 else 0) != int(profile) or seal_name(data) != seal:
            raise ValueError(f'{name}: profile or seal column is wrong')
        try:
            got = read_container(data)
        except ValueError:
            got = None
        if (got is not None) != (prism == 'accept') or (prism == 'accept') != (kind == 'positive'):
            raise ValueError(f'{name}: reader verdict differs from the prism column')
        if got is not None:
            want = [bytes.fromhex('' if item == '_' else item) for item in objects.split(',')]
            if got != (int(profile), want):
                raise ValueError(f'{name}: profile or objects differ')
        elif objects != '!':
            raise ValueError(f'{name}: a refused archive lists objects')
        if (uorc == 'accept') != (got is not None and got[0] == 1):
            raise ValueError(f'{name}: uorc column is not "profile 1 only"')
        if cli is not None:
            run = subprocess.run([cli, 'verify', '-'], input=data, capture_output=True,
                                 timeout=600)
            if uorc == 'accept':
                ok = run.returncode == 0
            else:
                ok = (run.returncode == 4 and run.stdout == b''
                      and run.stderr.strip() == REFUSAL)
            if not ok:
                raise ValueError(f'{name}: uorc verify exited {run.returncode}')
        key = f'{kind} profile {profile}' if int(profile) in SEALS else f'{kind} other profile'
        read[key] = read.get(key, 0) + 1
        if got is not None:
            read[f'accepted as profile {got[0]}'] = read.get(f'accepted as profile {got[0]}', 0) + 1
    # An emptied or filtered file must not pass.
    floor = {'positive': 12, 'negative': 8, 'mutation': 10}
    for kind, least in floor.items():
        for profile in SEALS:
            if read.get(f'{kind} profile {profile}', 0) < least:
                raise ValueError(f'too few {kind} vectors of profile {profile}')
    if read.get('negative other profile', 0) < 4:
        raise ValueError('too few vectors of unregistered profiles')
    read['uorc'] = 'checked' if cli is not None else 'not run'
    return read


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--uorc', type=Path, help='a uorc binary to hold to the uorc column')
    arguments = parser.parse_args()
    print(json.dumps(check(cli=arguments.uorc and arguments.uorc.resolve()), indent=2, sort_keys=True))
