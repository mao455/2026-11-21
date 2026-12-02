"""Scene asset registry, never mounted into the policy sandbox."""
import json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
MANIFEST=Path(__import__('os').environ.get('FINGEREYE_OBJECT_MANIFEST',str(HERE/'examples/objects.json')))
OBJECTS={r['object_id']:r for r in json.loads(MANIFEST.read_text())['objects']}
def create(name):
    row=OBJECTS[name];p=Path(row['asset'])
    if not p.is_absolute():p=MANIFEST.parent/p
    p=p.resolve()
    if not p.is_file():raise FileNotFoundError(p)
    if row.get('sha256') and hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:raise ValueError('Object asset checksum mismatch')
    return p


def collision_asset(name):
    """Optional pre-authored compound collider; visual mesh stays unchanged."""
    value=OBJECTS[name].get('collision_asset')
    if value is None:return None
    path=Path(value)
    if not path.is_absolute():path=MANIFEST.parent/path
    path=path.resolve()
    if not path.is_file():raise FileNotFoundError(path)
    expected=OBJECTS[name].get('collision_sha256')
    if expected and hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise ValueError('Object collision asset checksum mismatch')
    return path
