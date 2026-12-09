"""
download_mp3.py - Python 3 downloader for Matterport3D, with the same URL pattern as the official script.
The base URL is NOT included: it is given to each user who signs the Matterport3D Terms of Use
(https://niessner.github.io/Matterport/). Set it before use:
    import os; os.environ['MP3D_BASE_URL'] = '<URL from the Terms of Use e-mail>'
Files are written to <out>/v1/scans/<id>/<type>.zip, the layout mp3d_recon.py expects.

USE (Colab):
  from download_mp3 import download
  ids = download('/content/mp3d')                      # all scans, house_segmentations only
  download('/content/mp3d', ids=['rPc6DW4iMge'], types=['house_segmentations', 'matterport_mesh'])
"""
import os, random, urllib.request

BASE = os.environ.get('MP3D_BASE_URL', '')   # base URL given with the Matterport3D Terms of Use
if BASE and not BASE.endswith('/'): BASE += '/'
TYPES_DEFAULT = ['house_segmentations']          # bastano per la ricognizione

def list_scans():
    if not BASE:
        raise RuntimeError('Set MP3D_BASE_URL to the download URL you receive after signing the Matterport3D Terms of Use.')
    with urllib.request.urlopen(BASE + 'v1/scans.txt', timeout=60) as r:
        return [l.strip() for l in r.read().decode().splitlines() if l.strip()]

def download(out_dir, ids=None, n=None, types=TYPES_DEFAULT, seed=0):
    scans = list_scans()
    assert len(scans) >= 90, f'lista scans sospetta: {len(scans)} voci'
    if ids is None:
        ids = scans if n is None else sorted(random.Random(seed).sample(scans, n))
    bad = set(ids) - set(scans)
    assert not bad, f'id non nella release: {bad}'
    for i, sid in enumerate(ids, 1):
        d = os.path.join(out_dir, 'v1', 'scans', sid); os.makedirs(d, exist_ok=True)
        for ft in types:
            dst = os.path.join(d, ft + '.zip')
            url = f'{BASE}v1/scans/{sid}/{ft}.zip'
            if os.path.exists(dst) and os.path.getsize(dst) > 0:
                print(f'[{i}/{len(ids)}] {sid}/{ft}: gia\' presente, salto'); continue
            print(f'[{i}/{len(ids)}] {sid}/{ft} ...', flush=True)
            tmp = dst + '.part'
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, dst)
            print(f'    {os.path.getsize(dst)/1e6:.0f} MB')
    return ids
