#!/usr/bin/env python3
"""Restore the original single Colab upload ZIP, verifying every byte. Python 3.6+."""
import base64
import hashlib
import json
from pathlib import Path
import zipfile


def sha(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def restore(root):
    root = Path(root).resolve()
    manifest = json.loads((root / 'restore_manifest.json').read_text(encoding='utf-8'))
    output = root / manifest['output_name']
    if output.exists():
        if sha(output) != manifest['sha256']:
            raise ValueError('Existing output differs; preserve it and choose a clean directory.')
        print('Already restored and verified: ' + str(output))
        return output
    pending = root / (manifest['output_name'] + '.restoring')
    with zipfile.ZipFile(str(pending), 'x') as archive:
        for record in manifest['entries']:
            if 'inline_b64' in record:
                data = base64.b64decode(record['inline_b64'])
            else:
                source = (root / record['source']).resolve()
                if root.parent not in source.parents:
                    raise ValueError('Input is outside this experiment tree')
                data = source.read_bytes()
            if hashlib.sha256(data).hexdigest() != record['sha256']:
                raise ValueError('Source changed: ' + record['filename'])
            entry = zipfile.ZipInfo(record['filename'], tuple(record['date_time']))
            for name in ('compress_type', 'create_system', 'create_version', 'extract_version',
                         'external_attr', 'internal_attr', 'flag_bits', 'volume', 'reserved'):
                setattr(entry, name, record[name])
            entry.extra = base64.b64decode(record['extra_b64'])
            entry.comment = base64.b64decode(record['comment_b64'])
            archive.writestr(entry, data)
    if sha(pending) != manifest['sha256']:
        raise ValueError('Restored ZIP hash mismatch; original files are unchanged.')
    if output.exists():
        raise ValueError('Output appeared concurrently; preserve both files.')
    pending.rename(output)
    print('Restored original Colab upload: ' + str(output))
    print('SHA-256: ' + manifest['sha256'])
    return output


if __name__ == '__main__':
    restore(Path(__file__).parent)
