from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import shutil

OUT=Path(__file__).resolve().parent/'data'/'raw'
BASE='https://data.pyg.org/datasets/elliptic'
FILES=['elliptic_txs_features.csv','elliptic_txs_edgelist.csv','elliptic_txs_classes.csv']
for name in FILES:
    target=OUT/name
    if target.exists() and target.stat().st_size:
        print(f'Already present: {target.name} ({target.stat().st_size:,} bytes)',flush=True)
        continue
    archive=OUT/(name+'.zip')
    url=f'{BASE}/{name}.zip'
    print(f'Downloading {url}',flush=True)
    with urlopen(url,timeout=90) as resp, archive.open('wb') as dst:
        shutil.copyfileobj(resp,dst,1024*1024)
    print(f'Extracting {archive.name}',flush=True)
    with ZipFile(archive) as zf:
        member=next((m for m in zf.namelist() if Path(m).name==name),None)
        if member is None:
            raise FileNotFoundError(f'{name} is not inside {archive}')
        with zf.open(member) as src, target.open('wb') as dst:
            shutil.copyfileobj(src,dst,1024*1024)
    archive.unlink()
    print(f'Saved {target.name} ({target.stat().st_size:,} bytes)',flush=True)
