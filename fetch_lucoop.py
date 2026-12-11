"""Download the parts of the LUCOOP dataset (Axmann et al., IEEE IV 2023; DOI 10.25835/75o9yrc0; CC BY-NC 3.0) used by
protocol L, and extract them to data_lucoop/x. The data are not redistributed with this repository."""
import os, zipfile, hashlib, urllib.request
from pathlib import Path
HERE = Path(__file__).resolve().parent
D = HERE / 'data_lucoop'; Z = D / 'zips'; X = D / 'x'
Z.mkdir(parents=True, exist_ok=True)
V = 'https://data.uni-hannover.de/vault/icsens/axmann/lucoop-leibniz-university-cooperative-perception-and-urban-navigation-dataset'
UPD = 'https://data.uni-hannover.de/dataset/a20cf8fa-f692-40b3-9b9b-d2f7c8a1e3fe/resource/76d6598d-98ff-439b-b7c8-e657c001be5c/download/updates.zip'
FILES = {'Trajectories_Vehicle1.zip': (f'{V}/Trajectories/Vehicle1.zip', '783267c832c92b27c076b40bec79212e'),
         'Trajectories_Vehicle2.zip': (f'{V}/Trajectories/Vehicle2.zip', '5467fccb22d05ccc1736e407988b2893'),
         'Transformations_Vehicle1.zip': (f'{V}/Transformations/Vehicle1.zip', '78e68c36410628f1331a87f4e9a434f8'),
         'Transformations_Vehicle2.zip': (f'{V}/Transformations/Vehicle2.zip', '5eccd138dee5dd6fb3fe5e9ab8a64050'),
         'Transformations_Vehicle3.zip': (f'{V}/Transformations/Vehicle3.zip', 'df4f0c4fbde4fdf046935dd5f14f749e'),
         'updates.zip': (UPD, None)}


def safe_extract(zf, out):
    for n in zf.namelist():
        p = os.path.normpath(os.path.join(out, n))
        assert p.startswith(str(out)), n
    zf.extractall(out)


for name, (url, md5) in FILES.items():
    f = Z / name
    if not f.exists():
        urllib.request.urlretrieve(url, f)
    if md5:
        assert hashlib.md5(f.read_bytes()).hexdigest() == md5, f'checksum mismatch: {name}'
    safe_extract(zipfile.ZipFile(f), X / name[:-4])
# the Updates archive supersedes the file server for UWB and vehicle 3's trajectory (dataset notes)
U = X / 'updates' / 'Updates'
safe_extract(zipfile.ZipFile(U / 'UWB' / 'UWB.zip'), X / 'UWB_UWB')
safe_extract(zipfile.ZipFile(U / 'Trajectories' / 'Vehicle3.zip'), X / 'Trajectories_Vehicle3')
print('LUCOOP extract ready in', X)
