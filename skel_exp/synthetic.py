"""Explicit test fixtures. Their scores are never scientific experiment results."""
import hashlib
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset


class SyntheticDataset(Dataset):
    def __init__(self, split, cfg):
        self.split, self.cfg, self.epoch = split, cfg, 0
        self.classes = ["a", "b", "c", "other"] if split == "train" else ["a", "b", "c", "d", "other"]
        self.bg_id = len(self.classes)-1
        gen = torch.Generator().manual_seed(42)
        prototypes = torch.randn(5, 16, generator=gen)
        self.text = prototypes[[0,1,2,4]] if split == "train" else prototypes
        self.rows = [{"vid_name": f"{split}-{i}", "cls_type": "open" if split != "train" and i % 2 else "close"} for i in range(cfg.synthetic_samples)]
        self.indices_hash = hashlib.sha256(str(self.rows).encode()).hexdigest()

    def __len__(self):
        return len(self.rows)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def class_weights(self):
        return torch.ones(len(self.classes))

    def __getitem__(self, index):
        gen = torch.Generator().manual_seed(1000 + index + (0 if self.split == "train" else 2000))
        cat = index % (len(self.classes)-1)
        labels = torch.full((10,), self.bg_id, dtype=torch.long)
        labels[2:7] = cat
        if index % 5 == 0:
            cat = self.bg_id
            labels[:] = self.bg_id
        features = self.text[labels] + 0.1*torch.randn(10,16,generator=gen)
        return {"audio":features, "vision":features+0.05*torch.randn(10,16,generator=gen),
                "labels":labels, "category":cat, "id":self.rows[index]["vid_name"], "group":self.rows[index]["cls_type"]}


class SyntheticModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.manifold_align_flag = cfg.pse_enabled
        self.temporal_av_layer = nn.Sequential(nn.Linear(16,16), nn.Tanh(), nn.Dropout(0.1))
        self.manifold_adapter = nn.Linear(16,16)
        self.cluster_proj = nn.Linear(16,16)
        self.audio_cluster_proj = nn.Linear(16,16)
        self.teacher_v = nn.Linear(16,16)
        self.teacher_a = nn.Linear(16,16)
        for name in ("modality_preprocessors", "modality_trunks", "modality_heads", "modality_postprocessors"):
            setattr(self,name,nn.ModuleDict())

    def forward(self, x):
        text = x.get('_cached_text')
        if text is None:
            text = x['text'] + (0.1*self.manifold_adapter(x['text']) if self.manifold_align_flag else 0)
        text = F.normalize(text,dim=-1)
        prompts = F.normalize(text[:,None,:] + torch.arange(self.cfg.prompt_tokens,device=text.device)[None,:,None]*0.1,dim=-1)
        gram = prompts @ prompts.transpose(-1,-2)
        out = {'text':text,'prompts_proj':prompts,'aux_loss':(gram-torch.eye(self.cfg.prompt_tokens,device=text.device)).square().mean()}
        if 'audio' not in x:
            return out
        for name,proj,teacher in [('vision',self.cluster_proj,self.teacher_v),('audio',self.audio_cluster_proj,self.teacher_a)]:
            raw = x[name]
            student = self.temporal_av_layer(raw)
            final = student
            center_name = 'raw_guide_centers' if name=='vision' else 'raw_audio_guide_centers'
            valid_name = 'valid_centers_v' if name=='vision' else 'valid_centers_a'
            if self.training and center_name in x:
                addition = teacher(proj(x[center_name]))
                if self.cfg.center_key_mask:
                    addition = addition * x[valid_name][...,None]
                final = final+0.1*addition
            out[name],out[name+'_student'] = final,student
            cl_name = 'video_features_for_cl' if name=='vision' else 'audio_features_for_cl'
            out[cl_name] = F.normalize(student if self.cfg.center_feature=='student' else raw,dim=-1)
        return out
