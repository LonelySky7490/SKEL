"""Fail before long jobs when data, assets, dependencies or GPU configuration are wrong."""
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from collections import Counter
from .storage import file_sha256, atomic_json, code_fingerprint
from .config import canonical_hash


def check(runtime,root,deep=True):
    import torch
    import torchvision
    import torchaudio
    import sklearn
    import scipy
    import numpy
    from .data import load_metadata,category_names,EventDataset
    from .config import TrainConfig
    root=Path(root)
    info={'python':sys.version,'platform':platform.platform(),'torch':torch.__version__,
          'torchvision':torchvision.__version__,'torchaudio':torchaudio.__version__,
          'numpy':numpy.__version__,'sklearn':sklearn.__version__,'scipy':scipy.__version__,'cuda':torch.version.cuda,
          'code_hash':code_fingerprint(root)}
    info['dependencies']={name:version(name) for name in ('timm','einops','ftfy','regex','iopath','fvcore','Pillow','soundfile','joblib','threadpoolctl')}
    if runtime.get('synthetic'):
        return {'synthetic':True,'asset_hashes':{},'environment':info,'code_hash':info['code_hash']}
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. Install requirements using scripts/setup_linux.sh.')
    gpus=runtime['gpu_ids']
    if not gpus or len(gpus)!=len(set(gpus)):raise ValueError('gpu_ids must contain unique visible CUDA indices')
    info['gpus']=[]
    for gpu in gpus:
        if not isinstance(gpu,int) or not 0<=gpu<torch.cuda.device_count():raise ValueError(f'Invalid visible GPU index {gpu}')
        props=torch.cuda.get_device_properties(gpu)
        info['gpus'].append({'index':gpu,'name':props.name,'memory_bytes':props.total_memory})
    data=Path(runtime['data_root']);weights=Path(runtime['weights'])
    if not data.is_dir():raise FileNotFoundError(f'Dataset root missing: {data}; set data_root or --data-root')
    if not weights.is_file():raise FileNotFoundError(f'ImageBind weights missing: {weights}; set weights or --weights')
    required=['bpe/bpe_simple_vocab_16e6.txt.gz','meta_anno_files/ovave_dataset_meta.csv',
              'meta_anno_files/released_ovavel_dataset_anno.json','meta_anno_files/ovave_train_close_categories.csv',
              'meta_anno_files/ovave_total_close_open_categories.csv']
    hashes={n:file_sha256(root/n) for n in required}
    hashes['weights_sha256']=file_sha256(weights)
    rows,ann=load_metadata(root)
    train_names,total_names=category_names(True,root),category_names(False,root)
    if len(train_names)!=47 or len(total_names)!=68 or train_names[-1]!='other' or total_names[-1]!='other':
        raise ValueError('Expected original OV-AVEBench 46/67 event classes plus other')
    if not set(train_names).issubset(total_names):raise ValueError('Train categories not included in evaluation categories')
    counts=Counter();ids=set();inventory=[];missing=[]
    for row in rows:
        vid,split,category=row['vid_name'],row['split'],row['cls_name']
        if vid in ids:raise ValueError(f'Duplicate video ID across metadata: {vid}')
        ids.add(vid);counts[(split,row['cls_type'])]+=1
        if split=='train' and (row['cls_type']!='close' or category not in train_names[:-1]):
            raise ValueError(f'Unseen training category: {row}')
        label=json.loads(ann[vid]['label'])
        if len(label)!=10 or any(x not in (0,1) for x in label):raise ValueError(f'Invalid labels: {vid}')
        wav=data/split/'audio'/category/(vid+'.wav')
        directory=data/split/'video'/category/vid
        frames=sorted(p for p in directory.iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg')) if directory.is_dir() else []
        if not wav.is_file() or len(frames)!=10:
            missing.append({'video':vid,'audio_exists':wav.is_file(),'frame_count':len(frames)})
            continue
        for path in [wav,*frames]:
            stat=path.stat()
            inventory.append((str(path.relative_to(data)),stat.st_size,stat.st_mtime_ns))
    if missing:raise RuntimeError(f'{len(missing)} samples have missing audio or invalid frame counts; examples: {missing[:8]}')
    hashes['data_inventory_sha256']=canonical_hash(inventory)
    info['split_counts']={f'{s}/{t}':n for (s,t),n in counts.items()}
    if deep:
        cfg=TrainConfig()
        for split in ('train','val','test'):
            dataset=EventDataset(data,split,cfg,root)
            example=dataset[0]
            if tuple(example['vision'].shape)!=(10,3,224,224) or tuple(example['audio'].shape)!=(10,1,128,204):
                raise ValueError(f'Invalid preprocessed shape for {split}')
    return {'asset_hashes':hashes,'environment':info,'code_hash':info['code_hash']}


def main():
    import argparse
    from .storage import read_json
    parser=argparse.ArgumentParser()
    parser.add_argument('--server',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    atomic_json(args.output,check(read_json(args.server),Path(__file__).resolve().parents[1]))


if __name__=='__main__':main()
