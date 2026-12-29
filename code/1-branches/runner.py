"""Single-sequence box-initialized SOT runner. Never opens subsequent GT.

Separate processes/containers preserve the five existing source forks.
This wrapper exports native masks and explicit per-model box conventions.
"""
from __future__ import annotations
import argparse, contextlib, hashlib, json, os, random, resource, shutil, socket, sys, tarfile, time, traceback, zipfile
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import numpy as np
from PIL import Image
from mask_io import encode_mask

CHECKPOINT_SHA='2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318'
MODELS=('SAM2.1','DAM4SAM','SAMURAI','HiM2SAM','SENTRY-D4S')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def jsonable(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    return str(x)
def save(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,default=jsonable)+'\n');tmp.replace(path)
def safe_name(name):
    p=PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name:raise ValueError('Unsafe package path: '+name)
    return p
def unpack(package,dest):
    dest.mkdir()
    if zipfile.is_zipfile(package):
        with zipfile.ZipFile(package) as z:
            for m in z.infolist():
                safe_name(m.filename)
                if ((m.external_attr>>16)&0o170000)==0o120000:raise ValueError('Symlink not permitted')
            z.extractall(dest)
    else:
        with tarfile.open(package) as t:
            for m in t.getmembers():
                safe_name(m.name)
                if not (m.isfile() or m.isdir()):raise ValueError('Only ordinary package files permitted')
            t.extractall(dest)
def bbox_xyxy(box):
    x,y,w,h=map(float,box)
    if not np.isfinite([x,y,w,h]).all() or w<=0 or h<=0:raise ValueError('Invalid initialization box')
    return [x,y,x+w,y+h]
def mask_box(mask,inclusive):
    y,x=np.nonzero(mask)
    if not len(x):return [0,0,0,0]
    return [int(x.min()),int(y.min()),int(x.max()-x.min()+inclusive),int(y.max()-y.min()+inclusive)]

class LazyFrames:
    """Native JPEG normalization with two CPU images cached; sampled bitwise validation."""
    def __init__(self,paths,width,height):
        import torch
        self.paths,self.width,self.height=paths,width,height;self.cache=OrderedDict();self.size=1024
        self.mean=torch.tensor([.485,.456,.406],dtype=torch.float32)[:,None,None]
        self.std=torch.tensor([.229,.224,.225],dtype=torch.float32)[:,None,None]
    def __len__(self):return len(self.paths)
    def __getitem__(self,i):
        from sam2.utils.misc import _load_img_as_tensor
        if i not in self.cache:
            im,h,w=_load_img_as_tensor(str(self.paths[i]),1024)
            assert (w,h)==(self.width,self.height)
            self.cache[i]=(im.float()-self.mean)/self.std
            if len(self.cache)>2:self.cache.popitem(last=False)
        self.cache.move_to_end(i);return self.cache[i]

def local_cotracker():
    import torch
    native=torch.hub.load
    def load(repo,model,*a,**kw):
        if repo!='facebookresearch/co-tracker' or model!='cotracker3_offline':raise RuntimeError('Unexpected remote torch.hub request')
        kw['source']='local';return native('/opt/baselines/CoTracker3',model,*a,**kw)
    torch.hub.load=load
    return native

def verify_baseline_sources(report):
    source=Path('/opt/baseline-input/source-record.json')
    record=json.loads(source.read_text())
    for name,digest in record['files'].items():
        assert sha(Path('/opt/baselines')/name)==digest,name
    report['source_repositories']=record['repositories']
    report['source_manifest_sha256']=sha(source)

def video_masks(model,paths,box,checkpoint,out,report,dataset):
    import torch
    if model=='SAM2.1':root=Path('/opt/baselines/SAM2');cfg='configs/sam2.1/sam2.1_hiera_l.yaml';package=root/'sam2'
    elif model=='SAMURAI':root=Path('/opt/SAMURAI');cfg='configs/samurai/sam2.1_hiera_l.yaml';package=root/'sam2/sam2';sys.path.insert(0,str(root/'sam2'))
    else:
        root=Path('/opt/baselines/HiM2SAM');package=root/'sam2/sam2';sys.path[:0]=[str(root/'sam2'),str(root)]
        family='lasotext' if dataset.lower().replace('-','_') in ['lasot_ext','lasotext'] else 'lasot'
        cfg=f'configs/him2sam/{family}/sam2.1_hiera_l.yaml';local_cotracker()
        report['profile_transfer']='official '+family+' profile; UAV/NFS have no dedicated released profile' if dataset.lower() not in ['lasot','lasot-ext','lasot_ext'] else 'official dataset profile'
    if model=='SAM2.1':sys.path.insert(0,str(root))
    import sam2
    assert Path(sam2.__file__).resolve().is_relative_to(package.resolve()),str(sam2.__file__)
    from sam2.build_sam import build_sam2_video_predictor
    from sam2.utils.misc import load_video_frames_from_jpg_images
    shutil.copyfile(package/cfg,out/'model-config.yaml')
    report.update(source_root=str(root),model_config=cfg,model_config_sha256=sha(package/cfg),initialization_api='add_new_points_or_box(box=xyxy)')
    if model=='SAMURAI':
        rec=json.loads((root/'SOURCE_RECORD.json').read_text());assert rec['commit']=='76ba195984892b0d1e3db5d9c9f90bb62175680a';report['source_commit']=rec['commit']
        for name,digest in rec['source_file_sha256'].items():assert sha(root/name)==digest,name
    with Image.open(paths[0]) as im:w,h=im.size
    images=LazyFrames(paths,w,h);check=out/'loader-check';check.mkdir();indices=sorted({0,len(paths)//2,len(paths)-1})
    for i in indices:os.link(paths[i],check/f'{i+1:08d}.jpg')
    native,nh,nw=load_video_frames_from_jpg_images(str(check),1024,True,async_loading_frames=False)
    assert (nw,nh)==(w,h) and all(torch.equal(native[j],images[i]) for j,i in enumerate(indices))
    report['loader_equivalence']={'sampled_indices':indices,'bitwise_equal':True,'max_cached_images':2}
    one=out/'first-frame';one.mkdir();os.link(paths[0],one/'00000001.jpg')
    predictor=build_sam2_video_predictor(cfg,str(checkpoint),device='cuda')
    report['stage']='model_constructed'
    if model=='SAMURAI':assert predictor.samurai_mode is True
    state=predictor.init_state(str(one),offload_video_to_cpu=True,offload_state_to_cpu=(model!='SAM2.1'),async_loading_frames=False)
    assert torch.equal(state['images'][0],images[0]);state['images']=images;state['num_frames']=len(paths)
    predictor.add_new_points_or_box(state,frame_idx=0,obj_id=0,box=np.asarray(bbox_xyxy(box),dtype=np.float32))
    report['stage']='bbox_initialized'
    for expected,(idx,ids,logits) in enumerate(predictor.propagate_in_video(state,start_frame_idx=0,reverse=False)):
        assert idx==expected and ids==[0]
        yield idx,(logits[0,0]>0).cpu().numpy().astype(np.uint8),{}

def dam_masks(paths,box,checkpoint,out,report):
    root=out/'DAM4SAM-runtime';shutil.copytree('/opt/DAM4SAM',root)
    ref=Path(__file__).with_name('dam-source-reference.json')
    if not ref.is_file():raise FileNotFoundError('Required frozen DAM source reference missing')
    record=json.loads(ref.read_text())
    for name,digest in record['code_sha256'].items():
        if name=='verify_didi_sequence.py':continue
        assert (root/name).is_file() and sha(root/name)==digest,name
    checkpoints=root/'checkpoints';checkpoints.mkdir(exist_ok=True);target=checkpoints/'sam2.1_hiera_large.pt'
    if target.exists():assert sha(target)==CHECKPOINT_SHA
    else:target.symlink_to(checkpoint)
    sys.path.insert(0,str(root));previous=Path.cwd();os.chdir(root)
    try:
        from dam4sam_tracker import DAM4SAMTracker
        import sam2
        assert Path(sam2.__file__).resolve().is_relative_to(root)
        tracker=DAM4SAMTracker('sam21pp-L')
        report['stage']='model_constructed'
        report.update(source_root='/opt/DAM4SAM',source_commit=record['expected_source_commit'],initialization_api='DAM4SAMTracker.initialize(image,None,bbox=xywh)')
        shutil.copyfile(root/'sam2/sam21pp_hiera_l.yaml',out/'model-config.yaml')
        for i,p in enumerate(paths):
            with Image.open(p) as im:image=im.convert('RGB')
            result=tracker.initialize(image,None,bbox=box) if i==0 else tracker.track(image)
            if i==0:report['stage']='bbox_initialized'
            yield i,(np.asarray(result['pred_mask'])>0).astype(np.uint8),{}
    finally:os.chdir(previous)

def sentry_masks(paths,box,checkpoint,out,report,dataset):
    from sentry_tracking.backends.factory import build_tracker
    from sentry_tracking.config import SENTRYConfig
    from sentry_tracking.diagnostics.jsonl import to_jsonable
    root=Path('/opt/baselines/SENTRY');config_path=root/'configs/sentry/default.yaml';config=SENTRYConfig.from_yaml(config_path)
    report['sentry_config']=config.to_dict();shutil.copyfile(config_path,out/'sentry-config.yaml')
    tracker=build_tracker(method='sentry',backend='dam4sam',config=config,dataset=dataset.lower(),tracker_name='sam21-L',checkpoint=str(checkpoint),device='cuda:0')
    report['stage']='model_constructed'
    import sam2
    assert Path(sam2.__file__).resolve().is_relative_to(root/'baseline/DAM4SAM')
    report.update(source_root=str(root),initialization_api='SENTRY initialize(image,bbox,mask=None)',host_source='SENTRY bundled DAM fork; not the standalone DAM baseline')
    for i,p in enumerate(paths):
        with Image.open(p) as im:image=im.convert('RGB')
        result=tracker.initialize(image,box,mask=None) if i==0 else tracker.track(image)
        if i==0:report['stage']='bbox_initialized'
        d=to_jsonable(result.diagnostics)
        text=json.dumps(d).lower()
        if any(e in text for e in ['cuda out of memory','cuda error','modulenotfounderror','importerror']):raise RuntimeError('SENTRY caught backend failure: '+text[:1000])
        with Image.open(paths[0]) as first:w,h=first.size
        mask=np.zeros((h,w),np.uint8) if result.mask is None else (np.asarray(result.mask)>0).astype(np.uint8)
        yield i,mask,{'source':result.source,'diagnostics':d}

def validate_manifest(manifest):
    assert manifest['schema_version']==1
    assert re_safe(manifest['sequence']) and re_safe(manifest['key'])
    assert len(manifest['frames'])==manifest['frame_count']>0
    assert len(set(manifest['frames']))==manifest['frame_count']
    for n in manifest['frames']:safe_name(n)
    bbox_xyxy(manifest['init_bbox_xywh'])
    assert manifest.get('coordinate_convention'),'Dataset adapter must document first-box coordinates'
    assert not any(k in manifest for k in ['groundtruth','gt','annotations','gt_masks'])
def re_safe(s):return bool(s) and '/' not in s and '\\' not in s and s not in ['.','..']

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--model',choices=MODELS,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    manifest=json.loads(a.manifest.read_text());validate_manifest(manifest)
    out=a.output.resolve();out.mkdir(exist_ok=False)
    report={'status':'running','stage':'validating_inputs','model':a.model,'key':manifest['key'],'sequence':manifest['sequence'],'dataset':manifest['dataset'],'frame_count':manifest['frame_count'],'frames_tracked':0,'started_at_utc':datetime.now(timezone.utc).isoformat(),'hostname':socket.gethostname(),'future_GT_used':False,'initialization':'benchmark first-frame bbox only','init_bbox_xywh':manifest['init_bbox_xywh'],'coordinate_convention':manifest['coordinate_convention']}
    t0=time.monotonic();save(out/'verification.json',report)
    try:
        package=Path(manifest['package']['path']).resolve();checkpoint=Path(manifest.get('checkpoint',{}).get('path','sam2.1_hiera_large.pt')).resolve()
        assert sha(package)==manifest['package']['sha256'];assert sha(checkpoint)==CHECKPOINT_SHA
        unpack(package,out/'dataset');paths=[(out/'dataset'/n).resolve() for n in manifest['frames']]
        assert all(p.is_file() for p in paths)
        with Image.open(paths[0]) as im:w,h=im.size
        assert manifest['image_size']==[w,h]
        report.update(package_sha256=sha(package),checkpoint_sha256=CHECKPOINT_SHA,image_size=[w,h],frame_members=manifest['frames'],wrapper_sha256=sha(Path(__file__)))
        import torch,torchvision
        assert torch.cuda.is_available();random.seed(0);np.random.seed(0);torch.manual_seed(0);torch.cuda.manual_seed_all(0)
        report['runtime']={'torch':torch.__version__,'torchvision':torchvision.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'capability':list(torch.cuda.get_device_capability(0)),'autocast':'float16'}
        report['stage']='cuda_ready'
        if a.model in ['SAM2.1','HiM2SAM','SENTRY-D4S']:verify_baseline_sources(report)
        # Published SAMURAI/HiM scripts use max-min; other released wrappers use +1.
        inclusive=a.model not in ['SAMURAI','HiM2SAM'];report['bbox_extent_convention']='max-min+1' if inclusive else 'max-min'
        report['first_output_box']='exact benchmark initialization; raw model mask retained separately'
        seq=out/manifest['sequence'];seq.mkdir();native=seq/(manifest['sequence']+'.txt')
        iterator=(video_masks(a.model,paths,manifest['init_bbox_xywh'],checkpoint,out,report,manifest['dataset']) if a.model in ['SAM2.1','SAMURAI','HiM2SAM'] else dam_masks(paths,manifest['init_bbox_xywh'],checkpoint,out,report) if a.model=='DAM4SAM' else sentry_masks(paths,manifest['init_bbox_xywh'],checkpoint,out,report,manifest['dataset']))
        elapsed=[];empty=0;last=time.monotonic()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16),native.open('x') as f,(out/'boxes.txt').open('x') as boxes,(out/'diagnostics.jsonl').open('x') as debug:
            for expected,(i,mask,details) in enumerate(iterator):
                assert i==expected;mask=(np.asarray(mask)>0).astype(np.uint8);assert mask.shape==(h,w)
                f.write(encode_mask(mask)+'\n');b=manifest['init_bbox_xywh'] if i==0 else mask_box(mask,inclusive)
                boxes.write(','.join(f'{float(v):.8f}' for v in b)+'\n');debug.write(json.dumps({'frame':i+1,**details},default=jsonable)+'\n')
                torch.cuda.synchronize();now=time.monotonic();elapsed.append(now-last);last=now;empty+=int(not mask.any());report['frames_tracked']=i+1
                if i==0:
                    report.update(stage='first_frame_complete',first_frame_mask_shape=list(mask.shape),first_frame_mask_pixels=int(mask.sum()),first_output_bbox=list(b),first_frame_elapsed_seconds=elapsed[-1])
                    save(out/'verification.json',report)
                if (i+1)%100==0:f.flush();boxes.flush();debug.flush();save(out/'verification.json',report);print('FRAME',i+1,'/',len(paths),flush=True)
        assert report['frames_tracked']==len(paths)
        (out/'timing.txt').write_text(''.join(f'{x:.8f}\n' for x in elapsed))
        report.update(status='verified',stage='complete',empty_mask_frames=empty,mask_sha256=sha(native),boxes_sha256=sha(out/'boxes.txt'),trajectory_sha256=sha(native),gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(),gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(),max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        # Do not transfer an entire extracted dataset/source tree back to the Access Point.
    except BaseException as error:
        report.update(status='failed',error=repr(error),traceback=traceback.format_exc());print(report['traceback'],flush=True)
    finally:
        # Failed jobs also retain only predictions/configs/logs, never the source images.
        for directory in ['dataset','DAM4SAM-runtime','loader-check','first-frame']:
            if (out/directory).exists():shutil.rmtree(out/directory)
        report.update(elapsed_seconds=time.monotonic()-t0,finished_at_utc=datetime.now(timezone.utc).isoformat());save(out/'verification.json',report)
    return 0 if report['status']=='verified' else 1

if __name__=='__main__':sys.exit(main())
