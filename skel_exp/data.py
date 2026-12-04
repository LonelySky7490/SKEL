"""Stateless augmentation and fixed stratified subsets for exact batch resume."""
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
import torch
from torch.utils.data import Dataset, Sampler
import torchaudio
from PIL import Image
from torchvision.transforms import functional as VF, InterpolationMode
from imagebind_finetune.models.multimodal_preprocessors import SimpleTokenizer


ROOT = Path(__file__).resolve().parents[1]
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little") % (2**63-1)


def category_names(train=False, root=ROOT):
    filename = "ovave_train_close_categories.csv" if train else "ovave_total_close_open_categories.csv"
    with (Path(root)/"meta_anno_files"/filename).open() as f:
        return [row[0] for row in csv.reader(f)]


def tokenize(names, root=ROOT):
    tokenizer = SimpleTokenizer(bpe_path=str(Path(root)/"bpe/bpe_simple_vocab_16e6.txt.gz"))
    return torch.stack([tokenizer(name) for name in names])


def load_metadata(root=ROOT):
    with (Path(root)/"meta_anno_files/ovave_dataset_meta.csv").open() as f:
        rows = list(csv.DictReader(f))
    annotations = json.loads((Path(root)/"meta_anno_files/released_ovavel_dataset_anno.json").read_text())
    return rows, annotations


def stratified_rows(rows, annotations, fraction, seed):
    if fraction == 1:
        return rows
    strata = defaultdict(list)
    for row in rows:
        labels = json.loads(annotations[row["vid_name"]]["label"])
        strata[(row["cls_name"], row["cls_type"], bool(sum(labels)))].append(row)
    selected = set()
    for key, group in sorted(strata.items()):
        ranked = sorted(group, key=lambda r: stable_seed(seed, *key, r["vid_name"]))
        selected.update(r["vid_name"] for r in ranked[:max(1, math.ceil(len(ranked)*fraction))])
    return [r for r in rows if r["vid_name"] in selected]


def mel(waveform, sample_rate=16000):
    waveform = waveform - waveform.mean()
    bank = torchaudio.compliance.kaldi.fbank(waveform, htk_compat=True,
              sample_frequency=sample_rate, use_energy=False, window_type="hanning",
              num_mel_bins=128, dither=0.0, frame_length=25, frame_shift=10).T
    bank = torch.nn.functional.pad(bank, (0, max(0, 204-bank.shape[1])))[:, :204]
    return ((bank.unsqueeze(0) + 4.268) / 9.138)


def audio_segments(path, mode, rng, augment=False):
    waveform, sr = torchaudio.load(str(path))
    if sr != 16000:
        waveform = torchaudio.functional.resample(waveform, sr, 16000)
    # Upstream Kaldi defaults to the first channel; keep this convention.
    waveform = waveform[:1, :160000]
    waveform = torch.nn.functional.pad(waveform, (0, max(0, 160000-waveform.shape[1])))
    if augment:
        waveform = waveform * (10 ** (rng.uniform(-3, 3)/20))
    values = []
    for t in range(10):
        if mode == "repeat1":
            segment = waveform[:, t*16000:(t+1)*16000].repeat(1, 2)
        elif mode == "context2":
            # [t-0.5, t+1.5), centered at the annotated 1-second interval.
            padded = torch.nn.functional.pad(waveform, (8000, 8000))
            segment = padded[:, t*16000:t*16000+32000]
        else:
            raise ValueError(mode)
        bank = mel(segment)
        if augment:
            fw, tw = rng.randint(0, 6), rng.randint(0, 8)
            f, q = rng.randrange(128-fw+1), rng.randrange(204-tw+1)
            bank[:, f:f+fw] = 0
            bank[:, :, q:q+tw] = 0
        values.append(bank)
    return torch.stack(values)


def visual_frames(paths, rng, augment=False):
    # Same spatial/color parameters for all 10 frames.
    flip = rng.random() < 0.5 if augment else False
    brightness = rng.uniform(0.9, 1.1) if augment else 1.0
    crop_x, crop_y = rng.random(), rng.random()
    images = []
    for path in paths:
        with Image.open(path) as f:
            im = f.convert("RGB")
        im = VF.resize(im, 240 if augment else 224, interpolation=InterpolationMode.BICUBIC)
        if augment:
            x, y = int((im.width-224)*crop_x), int((im.height-224)*crop_y)
            im = VF.crop(im, y, x, 224, 224)
            if flip:
                im = VF.hflip(im)
            im = VF.adjust_brightness(im, brightness)
        else:
            im = VF.center_crop(im, [224,224])
        images.append(VF.normalize(VF.to_tensor(im), MEAN, STD))
    return torch.stack(images)


class EventDataset(Dataset):
    def __init__(self, data_root, split, cfg, root=ROOT):
        self.cfg, self.split, self.epoch = cfg, split, 0
        self.data_root, self.root = Path(data_root), Path(root)
        rows, self.annotations = load_metadata(root)
        rows = [r for r in rows if r["split"] == split]
        fraction = cfg.train_fraction if split == "train" else (cfg.val_fraction if split == "val" else 1.0)
        self.rows = stratified_rows(rows, self.annotations, fraction, cfg.subset_seed)
        self.classes = category_names(split == "train", root)
        self.text = tokenize(self.classes, root)
        self.class_index = {n:i for i,n in enumerate(self.classes)}
        self.bg_id = len(self.classes)-1
        self.indices_hash = hashlib.sha256("\n".join(r["vid_name"] for r in self.rows).encode()).hexdigest()

    def __len__(self):
        return len(self.rows)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def labels(self, row):
        binary = torch.tensor(json.loads(self.annotations[row["vid_name"]]["label"]), dtype=torch.bool)
        cat = self.class_index[row["cls_name"]] if binary.any() else self.bg_id
        full = torch.full((10,), self.bg_id, dtype=torch.long)
        full[binary] = cat
        return full, cat

    def class_weights(self):
        count = torch.zeros(len(self.classes))
        for row in self.rows:
            labels, _ = self.labels(row)
            count += torch.bincount(labels, minlength=len(count))
        # Clip to avoid making rare or absent labels dominate gradients.
        weight = (count.sum()/count.clamp_min(1)).sqrt()
        weight = weight/weight.mean()
        return weight.clamp(0.25, 4)

    def __getitem__(self, index):
        r = self.rows[index]
        base = self.data_root/self.split
        directory = base/"video"/r["cls_name"]/r["vid_name"]
        files = sorted(p for p in directory.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
        if len(files) != 10:
            raise ValueError(f"Expected 10 frames: {directory}, found {len(files)}")
        rng = random.Random(stable_seed(self.cfg.seed, self.epoch, r["vid_name"]))
        augment = self.split == "train" and self.cfg.weak_augmentation
        visual = visual_frames(files, rng, augment)
        audio = audio_segments(base/"audio"/r["cls_name"]/(r["vid_name"]+".wav"), self.cfg.audio_window, rng, augment)
        labels, cat = self.labels(r)
        return {"audio": audio, "vision": visual, "labels": labels, "category": cat,
                "id": r["vid_name"], "group": r["cls_type"]}


class EpochSampler(Sampler):
    def __init__(self, size, seed, epoch, start=0):
        self.size, self.seed, self.epoch, self.start = size, seed, epoch, start

    def __iter__(self):
        gen = torch.Generator().manual_seed(stable_seed(self.seed, self.epoch, "sampler"))
        yield from torch.randperm(self.size, generator=gen).tolist()[self.start:]

    def __len__(self):
        return self.size-self.start
