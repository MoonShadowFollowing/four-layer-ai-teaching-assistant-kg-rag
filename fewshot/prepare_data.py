"""Download learn2learn's published Zenodo mirror and verify before conversion."""
import hashlib,json,pickle,time,urllib.request
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent
RECORD='https://zenodo.org/api/records/7978538'
class ArrayUnpickler(pickle.Unpickler):
    def find_class(self,module,name):
        import codecs
        allowed={('numpy','ndarray'):np.ndarray,('numpy','dtype'):np.dtype,('_codecs','encode'):codecs.encode}
        for prefix in ('numpy.core.multiarray','numpy._core.multiarray'):
            allowed[(prefix,'_reconstruct')]=np._core.multiarray._reconstruct
            allowed[(prefix,'scalar')]=np._core.multiarray.scalar
        if (module,name) not in allowed:raise pickle.UnpicklingError('Unexpected pickle global '+module+'.'+name)
        return allowed[(module,name)]
def digest(path):
    md5=hashlib.md5()
    with path.open('rb')as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):md5.update(b)
    return 'md5:'+md5.hexdigest()
def main():
    cache=ROOT/'downloads';cache.mkdir(exist_ok=True)
    with urllib.request.urlopen(RECORD,timeout=40)as r:record=json.load(r)
    files={f['key']:f for f in record['files']};manifest=[];seen=set()
    for source,target,count in [('validation','val',16),('test','test',20),('train','train',64)]:
        name='mini-imagenet-cache-'+source+'.pkl';meta=files[name];path=cache/name
        if not path.exists()or path.stat().st_size!=meta['size']or digest(path)!=meta['checksum']:
            part=path.with_suffix('.part')
            for attempt in range(4):
                try:
                    offset=part.stat().st_size if part.exists()else 0
                    headers={'Range':f'bytes={offset}-'}if offset else {}
                    req=urllib.request.Request(meta['links']['self'],headers=headers)
                    with urllib.request.urlopen(req,timeout=90)as response:
                        mode='ab'if response.status==206 else'wb'
                        done=offset if mode=='ab'else 0;last=0
                        with part.open(mode)as f:
                            while b:=response.read(2*1024*1024):
                                f.write(b);done+=len(b)
                                if time.monotonic()-last>20:print(name,round(done/1e6,1),'/',round(meta['size']/1e6,1),'MB',flush=True);last=time.monotonic()
                    if part.stat().st_size!=meta['size']or digest(part)!=meta['checksum']:raise ValueError('Download checksum mismatch')
                    part.replace(path);break
                except Exception:
                    if attempt==3:raise
            print('Verified',name,flush=True)
        with path.open('rb')as f:data=ArrayUnpickler(f,encoding='latin1').load()
        images=data['image_data'];classes=data['class_dict']
        if len(classes)!=count or images.dtype!=np.uint8 or images.ndim!=4 or images.shape[-1]!=3:raise ValueError('Unexpected split format')
        current=set(classes)
        if seen&current:raise ValueError('Overlapping classes')
        seen|=current;indices=[]
        for class_id,items in classes.items():
            if not str(class_id).isalnum()or len(items)!=600:raise ValueError('Invalid class ID or noncanonical image count')
            dest=ROOT/'data'/target/str(class_id);dest.mkdir(parents=True,exist_ok=True)
            for index in items:
                indices.append(index);out=dest/(str(index)+'.png')
                if not out.exists():Image.fromarray(images[index]).resize((84,84)).save(out)
        if len(set(indices))!=len(images):raise ValueError('Duplicate or unassigned images')
        manifest.append({'split':target,'classes':len(classes),'images':len(images),'source_shape':list(images.shape),'checksum':meta['checksum'],'source':meta['links']['self']})
        (ROOT/'data_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        print('Prepared',target,len(images),flush=True)
    print('Dataset ready: 64/16/20 disjoint classes, 600 images each.',flush=True)
if __name__=='__main__':main()
