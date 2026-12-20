"""Public DATA acquisition only: provenance, bounded HTTP ranges, no model weights."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import io
import json
from pathlib import Path
import urllib.parse
import urllib.request
import zipfile
import zlib
import threading
from transparent3d.scene import write_json

DATA_SUFFIXES=('.png','.jpg','.json','.npy','.ply','.txt','.yaml','.yml')


CATALOG={
    'transcg':{'url':'https://graspnet.net/transcg','license':'CC-BY-NC-SA-4.0',
        'modalities':['RGB','raw_depth','ground_truth_depth','masks','object_poses','intrinsics','object_meshes'],
        'use':'real RGB-D training and calibrated multi-view geometry benchmarks',
        'info_url':'https://drive.usercontent.google.com/download?id=18LkbelKNTURF-8f8N-ykzs79FJ013knH&export=download&confirm=t',
        'data1_url':'https://drive.usercontent.google.com/download?id=1rDgbMrzyO8GvTwEyPDbyx6pS9TVVDJLI&export=download&confirm=t'},
    'cleargrasp':{'url':'https://sites.google.com/view/cleargrasp/data',
        'repository':'https://github.com/Shreeyak/cleargrasp','repository_license':'Apache-2.0',
        'dataset_terms':'Check original release; do not infer all dataset terms from the code license.',
        'use':'synthetic training and real depth/mask validation; individual samples lack verified shared camera poses'},
    'syn_todd':{'url':'https://ac-rad.github.io/MVTrans/',
        'dataset_url':'https://borealisdata.ca/dataset.xhtml?persistentId=doi:10.5683/SP3/LQKTXE',
        'use':'calibrated multi-view synthetic transparent objects; inspect release metadata and terms'},
    'trans10k':{'url':'https://github.com/xieenze/Segment_Transparent_Objects',
        'use':'real transparent-object segmentation; not a calibrated RGB-D reconstruction dataset'},
}


class HTTPRangeFile(io.RawIOBase):
    """Seekable ZIP access without downloading a 15 GB archive in full."""
    def __init__(self,url,budget=256*1024**2,block_size=1024**2):
        self.url=url;self.budget=budget;self.block_size=block_size;self.transferred=0;self.position=0;self.cache=OrderedDict()
        self.cache_limit=8;self._reserved=0;self._transfer_lock=threading.Lock()
        _,total=self._fetch(0,1);self.size=total

    def _fetch(self,start,length):
        with self._transfer_lock:
            if self.transferred+self._reserved+length>self.budget:raise ValueError('Vượt ngân sách tải tập con; chưa tải toàn bộ archive.')
            self._reserved+=length
        end=start+length-1
        separator='&' if '?' in self.url else '?'
        url=self.url+separator+urllib.parse.urlencode({'transparent3d_range':f'{start}-{end}'})
        request=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}','User-Agent':'Transparent3D-research-data/1.0'})
        downloaded=0
        try:
            with urllib.request.urlopen(request,timeout=45) as response:
                content_range=response.headers.get('Content-Range','')
                if response.status!=206 or not content_range.startswith(f'bytes {start}-{end}/'):
                    raise ValueError('Nguồn không hỗ trợ byte range đúng; dừng trước khi tải cả archive.')
                data=response.read(length+1)
                downloaded=len(data)
                if len(data)!=length:raise ValueError('Byte range thiếu hoặc sai kích thước.')
                total=int(content_range.rsplit('/',1)[1])
            return data,total
        finally:
            with self._transfer_lock:
                self.transferred+=downloaded;self._reserved-=length

    def prefetch_members(self,archive,names,output,workers=4,progress=None):
        """Fetch independent ZIP blocks concurrently, then decode/verify serially.

        Only absent selected members are prefetched. Existing files still go
        through extract_members CRC/SHA checks; the seek cursor is never shared
        between download threads. The same byte budget covers all workers.
        """
        blocks=set();output=Path(output)
        for name in names:
            info=archive.getinfo(name);path=Path(name)
            if path.is_absolute() or '..' in path.parts:raise ValueError('Tên archive không an toàn.')
            if path.suffix.lower() not in DATA_SUFFIXES or info.file_size>32*1024**2:
                raise ValueError('Chỉ tải thành viên dữ liệu có kích thước trong giới hạn.')
            if (output/path).exists():continue
            # ZIP local header = 30 bytes + encoded name + extra. Use the
            # central extra length plus a 2 KiB allowance; ordinary reads can
            # fetch any additional header blocks under the same budget.
            start=info.header_offset
            end=min(self.size,start+30+len(name.encode('utf-8'))+len(info.extra)+2048+info.compress_size)
            blocks.update(range(start//self.block_size,(max(start,end-1))//self.block_size+1))
        blocks=sorted(blocks-set(self.cache))
        lengths={b:min(self.block_size,self.size-b*self.block_size) for b in blocks}
        if self.transferred+sum(lengths.values())>self.budget:raise ValueError('Tập con vượt ngân sách byte range.')
        self.cache_limit=max(self.cache_limit,len(self.cache)+len(blocks))
        with ThreadPoolExecutor(max_workers=max(1,min(int(workers),8))) as pool:
            futures={pool.submit(self._fetch,b*self.block_size,lengths[b]):b for b in blocks}
            for done,future in enumerate(as_completed(futures),1):
                self.cache[futures[future]]=future.result()[0]
                if progress:progress(done,len(blocks),self.transferred)

    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        self.position=offset+(self.position if whence==1 else self.size if whence==2 else 0)
        if self.position<0:raise ValueError('Negative seek')
        return self.position

    def read(self,size=-1):
        if size<0:size=self.size-self.position
        size=min(size,max(0,self.size-self.position));chunks=[]
        while size:
            block=self.position//self.block_size
            if block not in self.cache:
                start=block*self.block_size
                self.cache[block]=self._fetch(start,min(self.block_size,self.size-start))[0]
                if len(self.cache)>self.cache_limit:self.cache.popitem(last=False)
            data=self.cache[block];offset=self.position%self.block_size;n=min(size,len(data)-offset)
            chunks.append(data[offset:offset+n]);self.position+=n;size-=n
        return b''.join(chunks)


def extract_members(archive,names,output):
    output=Path(output);manifest=[]
    for name in names:
        path=Path(name)
        if path.is_absolute() or '..' in path.parts:raise ValueError('Tên archive không an toàn.')
        if path.suffix.lower() not in DATA_SUFFIXES:raise ValueError('Chỉ nhập dữ liệu, không nhập mã hoặc checkpoint.')
        info=archive.getinfo(name)
        if info.file_size>32*1024**2:raise ValueError('File dữ liệu riêng lẻ vượt 32 MB.')
        target=output/path
        if target.exists():
            data=target.read_bytes()
            if len(data)!=info.file_size or zlib.crc32(data)!=info.CRC:raise ValueError(f'File cũ đã thay đổi, không ghi đè: {target}')
            manifest.append({'member':name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()});continue
        data=archive.read(name)  # ZipFile also checks CRC on every selected member.
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        manifest.append({'member':name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
    return manifest


def fetch_cleargrasp_samples(output,progress=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    ref=json.load(urllib.request.urlopen('https://api.github.com/repos/Shreeyak/cleargrasp/git/ref/heads/master',timeout=30))
    revision=ref['object']['sha']
    tree=json.load(urllib.request.urlopen(f'https://api.github.com/repos/Shreeyak/cleargrasp/git/trees/{revision}?recursive=1',timeout=30))
    suffixes=('-mask.png','-transparent-rgb-img.jpg','-transparent-depth-img.exr','-opaque-depth-img.exr')
    selected=[r['path'] for r in tree['tree'] if r['path'].startswith('data/sample_dataset/real-val/d435/') and r['path'].endswith(suffixes)]
    manifest=[];total=0
    for path in selected+['LICENSE']:
        url=f'https://raw.githubusercontent.com/Shreeyak/cleargrasp/{revision}/{path}'
        with urllib.request.urlopen(url,timeout=45) as response:data=response.read(16*1024**2+1)
        total+=len(data)
        if len(data)>16*1024**2 or total>100*1024**2:raise ValueError('Tập mẫu vượt giới hạn tải 100 MB.')
        target=output/path
        if target.exists() and target.read_bytes()!=data:raise ValueError(f'Dữ liệu cũ khác nguồn, không ghi đè: {target}')
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        manifest.append({'path':path,'url':url,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
        if progress:progress(len(manifest),len(selected)+1)
    result={'dataset':'ClearGrasp official repository samples','source':CATALOG['cleargrasp'],'revision':revision,
        'partition':'validation','intended_role':'evaluation_only','files':manifest,'bytes':total,
        'pretrained_model_weights_downloaded':False,'verified_shared_camera_poses_available':False}
    write_json(output/'provenance.json',result)
    return result


def fetch_transcg_subset(output,scenes=(6,7),views=20,progress=None):
    import numpy as np
    if not scenes or any(not 1<=s<=10 for s in scenes) or not 3<=views<=50:
        raise ValueError('Tập con hiện hỗ trợ scene 1–10, mỗi scene 3–50 góc.')
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    source=CATALOG['transcg'];members=[];scene_metadata={}
    data_reader=HTTPRangeFile(source['data1_url'],budget=384*1024**2)
    with zipfile.ZipFile(data_reader) as archive:
        for scene in scenes:
            path=f'transcg/scene{scene}/metadata.json'
            members+=extract_members(archive,[path],output)
            metadata=json.loads((output/path).read_text());scene_metadata[str(scene)]=metadata
            valid=metadata['D435_valid_perspective_list']
            selected=[valid[i] for i in np.unique(np.linspace(0,len(valid)-1,min(views,len(valid))).astype(int))]
            selected_names=[]
            for perspective in selected:
                prefix=f'transcg/scene{scene}/{perspective}/'
                selected_names += [prefix+n for n in ['rgb1.png','depth1.png','depth1-gt.png','depth1-gt-mask.png']]
                selected_names += [prefix+f'corrected_pose/{model}.npy' for model in metadata['model_list']]
            data_reader.prefetch_members(archive,selected_names,output,
                progress=(lambda i,n,b:progress(f'{scene}:blocks',i,n,b)) if progress else None)
            for index,perspective in enumerate(selected):
                prefix=f'transcg/scene{scene}/{perspective}/'
                names=[prefix+n for n in ['rgb1.png','depth1.png','depth1-gt.png','depth1-gt-mask.png']]
                names += [prefix+f'corrected_pose/{model}.npy' for model in metadata['model_list']]
                members+=extract_members(archive,names,output)
                write_json(output/'download_progress.json',{'scene':scene,'views_completed':index+1,'bytes_fetched':data_reader.transferred})
                if progress:progress(scene,index+1,len(selected),data_reader.transferred)
    objects={o for m in scene_metadata.values() for o in m['model_list']}
    info_reader=HTTPRangeFile(source['info_url'],budget=128*1024**2)
    with zipfile.ZipFile(info_reader) as archive:
        names=[n for n in archive.namelist() if n=='transcg/metadata.json' or '/camera_intrinsics/' in n and n.endswith('.npy')]
        names += [n for n in archive.namelist() if '/models/' in n and n.endswith('.ply') and int(Path(n).name.split('-')[0]) in objects]
        info_reader.prefetch_members(archive,names,output)
        members+=extract_members(archive,names,output)
    train_objects={o for m in scene_metadata.values() if m['split']=='train' for o in m['model_list']}
    test_objects={o for m in scene_metadata.values() if m['split']=='test' for o in m['model_list']}
    result={'dataset':'TransCG official D435 subset','source_url':source['url'],'license':source['license'],
            'license_url':'https://creativecommons.org/licenses/by-nc-sa/4.0/',
            'archive_urls':[source['data1_url'],source['info_url']],
            'scenes':scene_metadata,'train_object_ids':sorted(train_objects),'test_object_ids':sorted(test_objects),
            'train_test_object_overlap':sorted(train_objects&test_objects),'files':members,
            'http_bytes_fetched_this_run':data_reader.transferred+info_reader.transferred,
            'full_archive_downloaded':False,'pretrained_model_weights_downloaded':False,
            'reference_mesh_role':'evaluation_only_not_reconstruction_input',
            'sample_note':'Official scene splits retained; the subset is not the full official benchmark.'}
    write_json(output/'provenance.json',result);return result
