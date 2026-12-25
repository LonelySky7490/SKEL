import os
import time
import random
import re
import json
import shutil
from contextlib import nullcontext
from pathlib import Path
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_ 
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter

from utils.visualizer import check_space_distribution
import numpy as np
from configs.opts import parser
from utils import AverageMeter, Prepare_logger, get_and_save_args
from utils.eval_metrics import segment_level, event_level
from utils.epoch_report import save_epoch_report, score_evidence

from imagebind_finetune.models import imagebind_model as imagebind_model_fully
from imagebind_finetune.models.imagebind_model import ModalityType
from einops import rearrange, repeat, reduce
from dataloader import OVAVE_Dataset
from config import cfg
import round8
import round9
from abcd import (full_foreground_pull, fuse_similarities, hard_two_cross_entropy,
                  training_schedule, vote_stages, boundary_margin, foreground_av_contrast,
                  center_features, masked_teacher, superclass_members, scaled_event_cross_entropy,
                  same_run_mask, run_distillation_loss, run_attention_loss)
import pdb

parser.add_argument('--num_clusters', type=int, default=20, help='Number of clusters for KMeans')
parser.add_argument('--center_dropout', type=float, default=0.5, help='Probability to drop GT center during training')

parser.add_argument('--disable_cluster_module', action='store_true',
                    help='Use for ablation study: completely remove cluster params')

parser.add_argument('--result_file', type=str, default='',
                    help='If set, write best metric to this file for Optuna to read')
parser.add_argument('--manifold_token_num', type=int, default=4,
                    help='Number of manifold tokens for Semantic Manifold Alignment')

parser.add_argument('--exp_a', action='store_true', help='Use the class-aligned prompt slice for guidance')
parser.add_argument('--exp_b', action='store_true', help='Mask positions after EOT during text pooling')
parser.add_argument('--exp_c', action='store_true', help='Add positive prompt guidance on all-foreground videos')
parser.add_argument('--exp_d', action='store_true', help='Use signed fusion for training and evaluation')
parser.add_argument('--exp_t', action='store_true', help='Enable the temporal distance bias in self-attention')
parser.add_argument('--exp_h', action='store_true', help='Upweight the two hardest seconds of constant-label clips')
parser.add_argument('--full_fg_weight', type=float, default=0.25, help='Inner coefficient for --exp_c')
parser.add_argument('--exp_lr', action='store_true', help='Multiply LR by 0.25 after epoch 3')
parser.add_argument('--exp_v', action='store_true', help='Use other seconds as foreground evidence')
parser.add_argument('--exp_x', action='store_true', help='Train with paired foreground audio/vision contrast')

parser.add_argument('--exp_n', action='store_true', help='Guard background with pre-vote neighbors')
round_four = parser.add_mutually_exclusive_group()
round_four.add_argument('--exp_edge', action='store_true', help='Train on the two sides of real event boundaries')
round_four.add_argument('--exp_student', action='store_true', help='Share classification loss with the student')
round_four.add_argument('--exp_path', action='store_true', help='Use single-class temporal path support')

round_five = parser.add_mutually_exclusive_group()
round_five.add_argument('--exp_encoded_div', action='store_true', help='Compute prompt diversity after text encoding')
round_five.add_argument('--exp_fg_clusters', action='store_true', help='Exclude the background text from K-Means')
round_five.add_argument('--exp_student_cl', action='store_true', help='Align temporal student features to centers')
round_five.add_argument('--exp_teacher_mask', action='store_true', help='Limit teacher residuals to retained foreground queries')

parser.add_argument('--train_ce_scale', type=float, default=1.0, choices=(1.0, 4.0, 6.0),
                    help='Training classification term only: CE(scale * scores, labels) / scale')
parser.add_argument('--pure_bg_weight', type=float, default=1.0, choices=(1.0, 0.75),
                    help='Relative classification weight for entirely background training videos')
parser.add_argument('--run_kd_weight', type=float, default=0., choices=(0., 0.05),
                    help='Distill teacher margins within continuous label runs from epoch 2')
parser.add_argument('--run_attn_weight', type=float, default=0., choices=(0., 0.01),
                    help='Supervise temporal attention within foreground runs from epoch 1')
round_group = parser.add_mutually_exclusive_group()
round_group.add_argument('--round8', choices=tuple(round8.START), help='One round-eight variant')
round_group.add_argument('--round9', choices=round9.GROUPS, help='One round-nine variant')

args = get_and_save_args(parser)
adjust_ce = args.train_ce_scale != 1.0 or args.pure_bg_weight != 1.0
interventions = {key for key, enabled in vars(args).items() if key.startswith('exp_') and enabled}
at_only = interventions == {'exp_a', 'exp_t'} and not args.disable_cluster_module
experiment = args.round9 or args.round8
evaluation_epoch = 1
if args.evaluate and args.resume:
    tag = re.search(r'_(R[89][A-Z])_epoch(\d+)\.pth\.tar$', os.path.basename(args.resume))
    if tag and tag.group(1) != experiment:
        parser.error(f"Use run_abcd.sh {tag.group(1)} --evaluate with this checkpoint")
    if experiment:
        if not tag or int(tag.group(2)) < 1:
            parser.error("Evaluation needs the checkpoint's original group and epoch suffix")
        evaluation_epoch = int(tag.group(2))
if experiment:
    if (not at_only or args.train_ce_scale != 4 or args.pure_bg_weight != .75
            or args.run_kd_weight or args.run_attn_weight or not cfg.TA.TA_ATTN_FLAG):
        parser.error("This group requires only AT-S4-BG, the temporal student and the cluster module")
    if args.evaluate != bool(args.resume):
        parser.error("This group trains from ImageBind. Only --evaluate uses --resume.")
if adjust_ce and not at_only:
    parser.error("Classification adjustments require only --exp_a --exp_t and the cluster module")
if args.train_ce_scale == 6 and args.pure_bg_weight != 0.75:
    parser.error("R7A requires --pure_bg_weight 0.75")
if args.run_kd_weight or args.run_attn_weight:
    if not at_only or args.train_ce_scale != 4 or args.pure_bg_weight != 0.75:
        parser.error("R7B/C/D require AT with --train_ce_scale 4 --pure_bg_weight 0.75")
    if not cfg.TA.TA_ATTN_FLAG:
        parser.error("R7B/C/D require the temporal student")
if args.exp_encoded_div or args.exp_fg_clusters or args.exp_student_cl or args.exp_teacher_mask:
    if not (args.exp_a and args.exp_t) or args.disable_cluster_module or any((
            args.exp_b, args.exp_c, args.exp_d, args.exp_h, args.exp_lr, args.exp_v, args.exp_x)):
        parser.error("Round five requires AT with the cluster module and no other interventions")
if args.exp_n and not args.exp_v:
    parser.error("--exp_n requires --exp_v")
if (args.exp_edge or args.exp_student or args.exp_path) and not args.exp_n:
    parser.error("Fourth-round variants require --exp_v --exp_n")
if args.exp_student and args.disable_cluster_module:
    parser.error("--exp_student requires the teacher/student cluster module")

SEED = args.seed
random.seed(SEED)
np.random.seed(seed=SEED)
torch.manual_seed(seed=SEED)
torch.cuda.manual_seed_all(seed=SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

if not os.path.exists(args.snapshot_pref):
    os.makedirs(args.snapshot_pref, exist_ok=True)
if os.path.isfile(args.resume):
    args.snapshot_pref = os.path.dirname(args.resume)

logger = Prepare_logger(args, eval=args.evaluate)

if cfg.SA.SA_ATTN_FLAG:
    if cfg.SA.SA_ATTN_TYPE == 'bothFirst':
        audio_layer_ids = list(range(cfg.SA.SA_BOTH_LAYER_K))
        visual_layer_ids = list(range(cfg.SA.SA_BOTH_LAYER_K))
        sattn_type = 'bothFirst'
    elif cfg.SA.SA_ATTN_TYPE == 'bothLast':
        audio_layer_ids = list(range(12 - cfg.SA.SA_BOTH_LAYER_K, 12))
        visual_layer_ids = list(range(32 - cfg.SA.SA_BOTH_LAYER_K, 32))
        sattn_type = 'bothLast'
    elif cfg.SA.SA_ATTN_TYPE == 'evenFirst':
        audio_layer_ids = list(range(0, 12, 3)) + [11]
        visual_layer_ids = list(range(0, 32, 8)) + [31]
        audio_layer_ids = audio_layer_ids[:cfg.SA.SA_EVEN_LAYER_K]
        visual_layer_ids = visual_layer_ids[:cfg.SA.SA_EVEN_LAYER_K]
        sattn_type = 'evenFirst'
    elif cfg.SA.SA_ATTN_TYPE == 'evenLast':
        audio_layer_ids = list(range(0, 12, 3)) + [11]
        visual_layer_ids = list(range(0, 32, 8)) + [31]
        audio_layer_ids = audio_layer_ids[-cfg.SA.SA_EVEN_LAYER_K:]
        visual_layer_ids = visual_layer_ids[-cfg.SA.SA_EVEN_LAYER_K:]
        sattn_type = 'evenLast'
    elif cfg.SA.SA_ATTN_TYPE == 'fixedBlkids':
        audio_layer_ids = cfg.SA.SA_FIXED_LAYER_A
        visual_layer_ids = cfg.SA.SA_FIXED_LAYER_V
        sattn_type = 'fixedBlkids'
    else:
        raise NotImplementedError
else:
    audio_layer_ids = []
    visual_layer_ids = []
    sattn_type = 'none'

logger.info(f"==> Spatial Attention Mode: {sattn_type}")
logger.info(f"==> Spatial Attention audio_layer_ids: {audio_layer_ids}")
logger.info(f"==> Spatial Attention visual_layer_ids: {visual_layer_ids}")

if not args.evaluate:
    logger.info(f'\nCreating folder: {args.snapshot_pref}')
    logger.info('\nRuntime args\n\n{}\n'.format(json.dumps(vars(args), indent=4)))
else:
    logger.info(f'\nLog file will be save in {args.snapshot_pref}/Eval_{args.test_data_type}.log.')
    logger.info('\nRuntime args\n\n{}\n'.format(json.dumps(vars(args), indent=4)))


class CenterLoss(nn.Module):
    def __init__(self):
        super(CenterLoss, self).__init__()

    def forward(self, features, centers):
        diff = features - centers
        loss_part = diff.pow(2).sum(dim=1)
        loss = 0.5 * loss_part.mean()
        return loss


def run_text_clustering(model, train_dataloader, n_clusters=20):
    print(f"\n[Clustering] Running Text Clustering (K={n_clusters})...")
    class_names = None
    dataset = train_dataloader.dataset
    if hasattr(dataset, 'classes'):
        class_names = dataset.classes
    elif hasattr(dataset, 'label_map'):
        label_map = dataset.label_map
        if isinstance(label_map, dict):
            class_names = [label_map[i] for i in range(len(label_map))]
        else:
            class_names = label_map
    elif hasattr(dataset, 'labels'):
        class_names = dataset.labels
    if class_names is None:
        print("[Warning] Could not find class names in dataset. Will show IDs only.")

    model.eval()
    text_feats_norm = None
    for _, _, text, _, _, _, _ in train_dataloader:
        text_inputs = text[0].cuda()
        inputs = {ModalityType.TEXT: text_inputs}
        with torch.no_grad():
            outputs = model(inputs)
            text_feats_norm = outputs['text']
        break

    if text_feats_norm is None: return None, None

    excluded = cfg.TRAIN_BG_CLASS_ID if args.exp_fg_clusters else None
    members = superclass_members(text_feats_norm, n_clusters, excluded)
    if args.exp_fg_clusters:
        logger.info(f"ATFG: excluded background ID {excluded} from clustering only")
    logger.info(f"  > Found {len(members)} clusters.")

    current_cluster_bank = {}
    current_index_to_cluster = {}

    logger.info(f"\n{'-' * 30} Cluster Semantic Report {'-' * 30}")
    with torch.no_grad():
        for lbl, indices in members.items():
            indices_list = indices.tolist()
            content_str = ""
            if class_names is not None:
                names = [class_names[i] for i in indices_list if i < len(class_names)]
                content_str = f"{names}"
            else:
                content_str = f"IDs: {indices_list}"
            logger.info(f"  [Cluster {lbl:02d}] ({len(indices)} events): {content_str}")
            raw_group_feats = text_feats_norm[indices]
            raw_center = torch.mean(raw_group_feats, dim=0)
            current_cluster_bank[lbl] = raw_center.cpu()
            for original_idx in indices:
                current_index_to_cluster[int(original_idx)] = lbl
    logger.info(f"{'-' * 85}\n")
    return current_cluster_bank, current_index_to_cluster


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    train_dataloader = DataLoader(OVAVE_Dataset(split='train', debug=args.debug), batch_size=args.train_batch_size,
                                  shuffle=True, num_workers=8, pin_memory=True)
    val_dataloader = DataLoader(OVAVE_Dataset(split='val', test_data_type=args.val_data_type, debug=args.debug),
                                batch_size=args.val_batch_size, shuffle=False, num_workers=8, pin_memory=True)
    test_dataloader = DataLoader(OVAVE_Dataset(split='test', test_data_type=args.test_data_type, debug=args.debug),
                                 batch_size=args.test_batch_size, shuffle=False, num_workers=8, pin_memory=True)

    seen_ids = None
    if args.round9:
        # Some seen classes have no positive seconds in the test split.
        train_names = set(train_dataloader.dataset.text_list)
        seen_ids = [i for i, name in enumerate(test_dataloader.dataset.text_list)
                    if i != cfg.TOTAL_BG_CLASS_ID and name in train_names]

    mainModel = imagebind_model_fully.imagebind_huge(
        pretrained=True,
        spatial_av_attn_layer_ids=(audio_layer_ids, visual_layer_ids),
        sattn_flag=sattn_type,
        tattn_flag=cfg.TA.TA_ATTN_FLAG,
        sa_layer_num=cfg.TA.SA_LAYER_NUM,
        xa_layer_num=cfg.TA.XA_LAYER_NUM,
        feat_dim=1024,
        hid_dim=cfg.TA.HIDDEN_DIM,
        d_ff=cfg.TA.FF_DIM,
        head_num=cfg.TA.HEAD_NUM,
        dropout=cfg.TA.DROPOUT,
        use_adj_in_attn=cfg.TA.USE_ADJ_IN_ATTN or args.exp_t,
        gamma=cfg.TA.GAMMA,
        bias=cfg.TA.BIAS,
        use_mask_in_attn=cfg.TA.USE_MASK_IN_ATTN,
        win_size=cfg.TA.WIN_SIZE,
        norm_flag=cfg.TA.NORM_FLAG,
        text_tune_flag=cfg.TEXT_TUNE_FLAG,
        manifold_align_flag=cfg.manifold_align_flag,
        manifold_token_num=args.manifold_token_num,
        use_cluster_module=not args.disable_cluster_module,
        fix_prompt_axis=args.exp_a,
        mask_prompt_padding=args.exp_b,
        guide_full_fg=args.exp_c,
        encoded_diversity=args.exp_encoded_div,
    )
    mainModel.to(device)

    for name, params in mainModel.named_parameters():
        if 'spatial_av_layers' in name:
            params.requires_grad = True
        elif 'temporal_av_layer' in name:
            params.requires_grad = True
        elif 'task_res' in name:
            params.requires_grad = True
        elif 'manifold_adapter' in name:
            params.requires_grad = True
        elif 'cluster_proj' in name or 'cross_attn' in name or 'norm_video' in name \
                or 'audio_cluster_proj' in name or 'audio_cross_attn' in name or 'norm_audio' in name:
            print(f"Unfreezing Clustering Layer: {name}")
            params.requires_grad = True
        elif 'alpha_' in name or 'beta_' in name:
            print(f"Unfreezing Calibration Params: {name}")
            params.requires_grad = False
        else:
            params.requires_grad = False

    for name, params in mainModel.named_parameters():
        if params.requires_grad: print(name)

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, mainModel.parameters()), lr=args.lr)
    scheduler = training_schedule(optimizer, early_decay=args.exp_lr)

    criterion = nn.BCEWithLogitsLoss().cuda()
    criterion_event = nn.CrossEntropyLoss().cuda()
    criterion_center = CenterLoss().cuda()

    if os.path.isfile(args.resume):
        logger.info(f"\nLoading Checkpoint: {args.resume}\n")
        mainModel.load_state_dict(torch.load(args.resume))
    elif args.resume != "" and (not os.path.isfile(args.resume)):
        logger.info(f"\nCheckpoint {args.resume} not found. Starting from scratch.\n")
        raise FileNotFoundError
    else:
        logger.info(f"\nNo checkpoint specified. Starting from scratch.\n")

    if args.round8 == "R8D":
        logger.info("R8D fusion " + " ".join(
            f"{key}={getattr(mainModel, key).item():.7g}"
            for key in ("alpha_v", "beta_v", "alpha_a", "beta_a")))
    latest_cluster_bank = None
    latest_index_to_cluster = None

    if args.evaluate:
        logger.info(f"\nStart testing..")
        if args.disable_cluster_module:
            latest_cluster_bank = None
            latest_index_to_cluster = None
        else:
            latest_cluster_bank, latest_index_to_cluster = run_text_clustering(mainModel, train_dataloader,
                                                                               n_clusters=args.num_clusters)
        validate_epoch(mainModel, test_dataloader, criterion, criterion_event,
                       epoch=evaluation_epoch - 1, eval_only=True)

        return

    best_accuracy = 0
    average = round9.WeightAverage() if args.round9 == "R9D" else None
    for epoch in range(args.n_epoch):
        logger.info(f"Epoch {epoch + 1} learning rate: {optimizer.param_groups[0]['lr']:.8g}")
        loss = train_epoch(mainModel, train_dataloader, criterion, criterion_event, criterion_center,
                           optimizer, epoch, latest_cluster_bank, latest_index_to_cluster)

        if average is not None:
            average.update(mainModel, epoch + 1)

        if ((epoch) % args.eval_freq == 0) or (epoch == args.n_epoch - 1):
            if average is not None:
                raw_dir = Path(args.snapshot_pref) / "D-raw"
                raw_dir.mkdir(exist_ok=True)
                if average.count >= 2:
                    with round9.isolated_evaluation(test_dataloader, next(mainModel.parameters()).device):
                        validate_epoch(mainModel, test_dataloader, criterion, criterion_event, epoch,
                                       raw_dir=raw_dir, seen_ids=seen_ids)
                logger.info(f"R9D epoch={epoch + 1} averaged_snapshots={average.count}")

            # The checkpoint must contain exactly the parameters used for this score.
            with average.installed(mainModel) if average is not None else nullcontext():
                acc = validate_epoch(mainModel, test_dataloader, criterion, criterion_event, epoch,
                                     seen_ids=seen_ids)
                if average is not None and average.count < 2 and args.result_file:
                    for filename in ("epoch_metrics.csv", f"predictions_{epoch + 1:02d}.npz"):
                        shutil.copyfile(Path(args.snapshot_pref) / filename, raw_dir / filename)
                improved = acc > best_accuracy
                if improved:
                    best_accuracy = acc
                    logger.info(f'best average result at epoch-{epoch}: {best_accuracy:.4f}')
                elif epoch < 2:
                    logger.info(f'saving checkpoint for epoch-{epoch} (first 2 epochs, acc: {acc:.4f})')
                if improved or epoch < 2:
                    save_checkpoint(mainModel.state_dict(), top1=acc, task='FullySupervised', epoch=epoch + 1,
                                    seed=SEED)

        if args.disable_cluster_module:
            latest_cluster_bank = None
            latest_index_to_cluster = None
        else:
            latest_cluster_bank, latest_index_to_cluster = run_text_clustering(mainModel, train_dataloader,
                                                                               n_clusters=args.num_clusters)

        scheduler.step()

    if args.result_file:
        os.makedirs(os.path.dirname(args.result_file), exist_ok=True)
        with open(args.result_file, 'w') as f:
            json.dump({'best_metric': best_accuracy}, f)
        logger.info(f"[Optuna] Best metric {best_accuracy:.6f} saved to {args.result_file}")

    return best_accuracy


def _gradient_norm(term, tensors):
    """For sampled logs only. Do not accumulate anything into parameter gradients."""
    grads = torch.autograd.grad(term, tensors, retain_graph=True)
    return torch.stack([grad.square().sum() for grad in grads]).sum().sqrt().item()


def log_term(group, epoch, step, loss, inputs, stats, labels=None):
    # Sampled score/prompt gradients do not accumulate in model parameters.
    grad, = torch.autograd.grad(loss, inputs, retain_graph=True)
    stats["grad_norm"] = grad.norm()
    if labels is not None:
        for name, mask in round8.regions(labels, cfg.TRAIN_BG_CLASS_ID).items():
            stats[name + "_grad_norm"] = grad[mask].norm()
    values = " ".join(f"{k}={float(v):.7g}" for k, v in stats.items())
    logger.info(f"{group} term [{epoch}][{step}] weighted={loss.item():.7g} {values}")


def temporal_training_terms(embeddings, teacher, labels, epoch, n_iter):
    """Training-only terms. Epochs are zero-based inside the training loop."""
    bg = cfg.TRAIN_BG_CLASS_ID
    same_run = same_run_mask(labels)
    sampled = n_iter % args.print_iter_freq == 0
    student = None
    extra = teacher.new_zeros(())
    if args.run_kd_weight and epoch >= 1:
        # Keep the normal teacher CE and feature KD graphs unchanged. Only student
        # audio and vision should receive gradients from this additional term.
        inputs = dict(embeddings, text=embeddings['text'].detach())
        student = classification_scores(inputs, bg, student=True)[0]
        kd, target, margin = run_distillation_loss(
            teacher, student, labels, same_run, bg, args.pure_bg_weight)
        term = args.run_kd_weight * kd
        extra = extra + term
        if sampled:
            supported = target.gt(0)
            eligible = same_run.sum(-1).gt(1).sum().item()
            count = supported.sum().item()
            weak = (supported & margin.lt(target)).sum().item()
            logger.info(f"Run KD [{epoch}][{n_iter}] weighted={term.item():.7f} "
                        f"support={count}/{eligible} weak={weak}/{count} "
                        f"score_grad_norm={_gradient_norm(term, student):.7g}")
    if args.run_attn_weight:
        logits = embeddings['temporal_attention_logits']
        kl, valid = run_attention_loss(logits, labels, same_run, bg)
        term = args.run_attn_weight * kl
        extra = extra + term
        if sampled:
            logger.info(f"Run attention [{epoch}][{n_iter}] weighted={term.item():.7f} "
                        f"valid={valid.sum().item()}/{labels.numel()} "
                        f"logit_grad_norm={_gradient_norm(term, logits):.7g}")
    return extra, student.detach() if student is not None else None


def train_epoch(model, train_dataloader, criterion, criterion_event, criterion_center, optimizer, epoch,
                cluster_bank=None, index_to_cluster=None):
    variant = round8.active(args.round8, epoch + 1)
    terms = round9.training_terms(args.round9, epoch + 1)
    train_agreement = variant == "R8D" or "R9A" in terms
    if experiment:
        active = variant or "+".join(terms) or "AT-S4-BG"
        logger.info(f"{experiment} epoch={epoch + 1} active={active}")
        if (variant or terms) and cluster_bank is None:
            raise RuntimeError("Missing cluster bank after the warm-up epoch")
    batch_time = AverageMeter()
    losses = AverageMeter()
    train_acc = AverageMeter()
    train_seg_fscore = AverageMeter()
    train_eve_fscore = AverageMeter()
    end_time = time.time()

    model.train()


    has_bank = (cluster_bank is not None)
    if has_bank: print(f"  [Train] Injecting Centers with Dropout {args.center_dropout}...")

    for n_iter, batch_data in enumerate(train_dataloader):
        optimizer.zero_grad(set_to_none=True)
        audio, visual, text, full_label, avc_label, category_label, vid_name = batch_data
        audio_inputs = audio.squeeze(1).cuda()
        visual_inputs = visual.cuda()
        text_inputs = text[0].cuda()
        avc_labels = avc_label.cuda()
        full_labels = full_label.cuda()
        category_labels = category_label.reshape(-1).cuda().long()

        bs = visual_inputs.size(0)
        seq_len = visual_inputs.size(1)
        feat_dim = 1024

        guide_centers_v = None
        guide_centers_a = None
        gt_centers_tensor_v = None
        gt_centers_tensor_a = None
        valid_cl_mask_v = None
        valid_cl_mask_a = None

        if has_bank:
            guide_centers_v = torch.zeros(bs, seq_len, feat_dim).cuda()
            guide_centers_a = torch.zeros(bs, seq_len, feat_dim).cuda()
            bg_id = cfg.TRAIN_BG_CLASS_ID

            keep_center_mask_v = (torch.rand(bs) > args.center_dropout).cuda()
            keep_center_mask_a = (torch.rand(bs) > args.center_dropout).cuda()

            gt_centers_tensor_v = torch.zeros(bs, seq_len, feat_dim).cuda()
            gt_centers_tensor_a = torch.zeros(bs, seq_len, feat_dim).cuda()
            valid_cl_mask_v = torch.zeros(bs, seq_len).cuda()
            valid_cl_mask_a = torch.zeros(bs, seq_len).cuda()

            for b in range(bs):
                should_keep_v = keep_center_mask_v[b].item()
                should_keep_a = keep_center_mask_a[b].item()
                for t in range(seq_len):
                    lbl = full_labels[b, t].item()
                    if lbl != bg_id:
                        if (lbl in index_to_cluster) and (index_to_cluster[lbl] in cluster_bank):
                            cid = index_to_cluster[lbl]
                            c_raw = cluster_bank[cid].cuda()

                            if should_keep_v: guide_centers_v[b, t] = c_raw
                            gt_centers_tensor_v[b, t] = c_raw
                            valid_cl_mask_v[b, t] = 1.0

                            if should_keep_a: guide_centers_a[b, t] = c_raw
                            gt_centers_tensor_a[b, t] = c_raw
                            valid_cl_mask_a[b, t] = 1.0

        inputs = {
            ModalityType.TEXT: text_inputs.cuda(),
            ModalityType.VISION: visual_inputs.cuda(),
            ModalityType.AUDIO: audio_inputs.cuda(),
            'raw_guide_centers': guide_centers_v,
            'raw_audio_guide_centers': guide_centers_a
        }

        if args.run_attn_weight:
            embeddings = model(inputs, return_temporal_attention=True)
        elif "R9F" in terms:
            embeddings = model(inputs, return_temporal_inputs=True)
        else:
            embeddings = model(inputs)

        if args.exp_teacher_mask and has_bank:
            # A zero center at t does not prevent attention to another time.
            # Gate the teacher before classification, prompt guidance and KD.
            embeddings['vision'] = masked_teacher(
                embeddings['vision_student'], embeddings['vision'], valid_cl_mask_v, keep_center_mask_v)
            embeddings['audio'] = masked_teacher(
                embeddings['audio_student'], embeddings['audio'], valid_cl_mask_a, keep_center_mask_a)

        sample = n_iter % args.print_iter_freq == 0
        detail = {} if sample and train_agreement else None
        pred_logits, _, _, _ = classification_scores(
            embeddings, cfg.TRAIN_BG_CLASS_ID, agreement=train_agreement, evidence=detail)
        if torch.sum(pred_logits.isnan()) > 0: continue

        if variant == "R8E":
            loss, stats = round8.easy_background_ce(
                pred_logits, full_labels, cfg.TRAIN_BG_CLASS_ID, args.train_ce_scale, args.pure_bg_weight)
        elif args.exp_h:
            loss = hard_two_cross_entropy(pred_logits, full_labels)
        elif adjust_ce:
            loss = scaled_event_cross_entropy(
                pred_logits, full_labels, cfg.TRAIN_BG_CLASS_ID,
                scale=args.train_ce_scale, pure_bg_weight=args.pure_bg_weight)
        else:
            loss = criterion_event(pred_logits.permute(0, 2, 1), full_labels)
        event_ce = loss.detach()
        if sample and (train_agreement or variant == "R8E"):
            if detail is not None:
                delta = detail["bg_delta"]
                stats = {"valid": detail["av_valid"].sum(), "lower_bg": delta.gt(0).sum(),
                         "raise_bg": delta.lt(0).sum(), "delta": delta.mean()}
            log_term(variant or "R9A", epoch, n_iter, loss, pred_logits, stats, full_labels)

        if args.exp_edge:
            edge_loss = boundary_margin(pred_logits, full_labels, cfg.TRAIN_BG_CLASS_ID)
            loss = loss + 0.05 * edge_loss

        if args.exp_student and has_bank:
            # Reuse the student before injection. No second ImageBind forward.
            student_logits, _, _, _ = classification_scores(embeddings, cfg.TRAIN_BG_CLASS_ID, student=True)
            student_ce = criterion_event(student_logits.transpose(1, 2), full_labels)
            loss = 0.8 * loss + 0.2 * student_ce

        diversity_term = 124.6268 * embeddings.get('aux_loss', torch.tensor(0.0).cuda())
        loss = loss + diversity_term

        all_class_prompts = embeddings.get('prompts_proj', None)
        if all_class_prompts is None: all_class_prompts = embeddings.get('prompts', None)

        guide_term = None
        if all_class_prompts is not None:
            selected_prompts = all_class_prompts[category_labels]
            bg_id = cfg.TRAIN_BG_CLASS_ID

            fg_mask = (full_labels != bg_id).float()
            bg_mask = (full_labels == bg_id).float()

            v_feat = embeddings['vision'].detach()
            a_feat = embeddings['audio'].detach()

            fg_count = torch.clamp(fg_mask.sum(dim=1, keepdim=True), min=1e-8)
            bg_count = torch.clamp(bg_mask.sum(dim=1, keepdim=True), min=1e-8)

            v_fg_avg = (v_feat * fg_mask.unsqueeze(-1)).sum(dim=1) / fg_count
            a_fg_avg = (a_feat * fg_mask.unsqueeze(-1)).sum(dim=1) / fg_count

            v_bg_avg = (v_feat * bg_mask.unsqueeze(-1)).sum(dim=1) / bg_count
            a_bg_avg = (a_feat * bg_mask.unsqueeze(-1)).sum(dim=1) / bg_count

            p_visual = selected_prompts[:, 0, :]
            p_audio = selected_prompts[:, 1, :]

            if "R9I" in terms:
                old_v, old_a = v_bg_avg, a_bg_avg
                v_bg_avg, a_bg_avg, eligible = round9.cross_modal_negatives(
                    v_feat, a_feat, embeddings["text"], full_labels, category_labels, bg_id, old_v, old_a)

            sim_v_pos = F.cosine_similarity(p_visual, v_fg_avg, dim=-1)
            sim_v_neg = F.cosine_similarity(p_visual, v_bg_avg, dim=-1)

            sim_a_pos = F.cosine_similarity(p_audio, a_fg_avg, dim=-1)
            sim_a_neg = F.cosine_similarity(p_audio, a_bg_avg, dim=-1)

            margin = 0.5
            loss_v = F.relu(margin - sim_v_pos + sim_v_neg)
            loss_a = F.relu(margin - sim_a_pos + sim_a_neg)

            valid_contrastive_mask = (
                        (fg_mask.sum(dim=1) > 0) & (bg_mask.sum(dim=1) > 0) & (category_labels != bg_id)).float()

            loss_v = loss_v * valid_contrastive_mask
            loss_a = loss_a * valid_contrastive_mask
            num_valid = valid_contrastive_mask.sum() + 1e-8

            loss_v_pull = (1 - sim_v_pos) * valid_contrastive_mask
            loss_a_pull = (1 - sim_a_pos) * valid_contrastive_mask

            guide_loss = ((loss_v + loss_v_pull).sum() + (loss_a + loss_a_pull).sum()) / num_valid
            if args.exp_c:
                guide_loss = guide_loss + args.full_fg_weight * full_foreground_pull(
                    embeddings['full_fg_prompts'], category_labels, fg_mask, bg_id, v_fg_avg, a_fg_avg
                )
            guide_term = 0.1071 * guide_loss
            loss = loss + guide_term
            if "R9I" in terms and sample:
                with torch.no_grad():
                    before = F.cosine_similarity(p_visual, old_v) + F.cosine_similarity(p_audio, old_a)
                    count = eligible.sum()
                    stats = {"eligible": count, "mixed": valid_contrastive_mask.sum(),
                             "before": (before * eligible).sum() / (2 * count.clamp_min(1)),
                             "after": ((sim_v_neg + sim_a_neg) * eligible).sum() / (2 * count.clamp_min(1))}
                log_term("R9I", epoch, n_iter, guide_term, all_class_prompts, stats)
        elif "R9I" in terms:
            raise RuntimeError("R9I requires the projected prompts")

        loss_cl_v = torch.tensor(0.0).cuda()
        loss_cl_a = torch.tensor(0.0).cuda()

        if has_bank and valid_cl_mask_v.any():
            # Both modalities share the same valid foreground positions.
            # Center dropout only affects the teacher, not the center loss.
            vid_feats, aud_feats = center_features(embeddings, args.exp_student_cl)
            projector_v = model.cluster_proj if hasattr(model, 'cluster_proj') else model.module.cluster_proj
            gt_proj_centers_v = projector_v(gt_centers_tensor_v)
            gt_proj_centers_v = F.normalize(gt_proj_centers_v, dim=-1)
            diff_v = (vid_feats - gt_proj_centers_v).pow(2).sum(dim=-1)
            loss_cl_v = 0.5 * (diff_v * valid_cl_mask_v).sum() / (valid_cl_mask_v.sum() + 1e-8)

            projector_a = model.audio_cluster_proj if hasattr(model,
                                                              'audio_cluster_proj') else model.module.audio_cluster_proj
            gt_proj_centers_a = projector_a(gt_centers_tensor_a)
            gt_proj_centers_a = F.normalize(gt_proj_centers_a, dim=-1)
            diff_a = (aud_feats - gt_proj_centers_a).pow(2).sum(dim=-1)
            loss_cl_a = 0.5 * (diff_a * valid_cl_mask_a).sum() / (valid_cl_mask_a.sum() + 1e-8)

        loss_cl = loss_cl_v + loss_cl_a
        center_term = 0.3318 * loss_cl
        loss = loss + center_term

        loss_kd_v = F.mse_loss(embeddings['vision_student'], embeddings['vision'].detach())
        loss_kd_a = F.mse_loss(embeddings['audio_student'], embeddings['audio'].detach())
        loss_kd = 0.2083 * (loss_kd_v + loss_kd_a)
        loss = loss + loss_kd

        student_scores = None
        if variant in ("R8A", "R8B") or (terms and args.round9 in round9.STUDENT_TERMS):
            # Reuse the same student features. No text or teacher gradients from these terms.
            inputs_kd = dict(embeddings, text=embeddings['text'].detach())
            student = classification_scores(inputs_kd, bg_id, student=True)[0]
            if "R9E" in terms:
                term, stats = round9.coverage_loss(student, full_labels, bg_id, args.pure_bg_weight)
            elif "R9G" in terms or "R9H" in terms:
                term, stats = round9.target_term(
                    student, pred_logits, full_labels, category_labels, bg_id, args.pure_bg_weight,
                    gated="R9H" in terms)
            elif "R9J" in terms:
                term, stats = round9.rival_loss(student, full_labels, category_labels, bg_id)
            elif variant == "R8A":
                term, stats = round8.foreground_distillation(
                    pred_logits, student, full_labels, bg_id, args.pure_bg_weight)
            else:
                term, stats = round8.pair_ranking(student, full_labels, bg_id, args.pure_bg_weight)
            if sample:
                log_term(experiment, epoch, n_iter, term, student, stats, full_labels)
            loss = loss + term
            student_scores = student.detach()
        elif "R9F" in terms:
            temporal = model.module if hasattr(model, "module") else model
            term, restored, stats = round9.masked_recovery(
                temporal.temporal_av_layer, embeddings, full_labels, bg_id, args.pure_bg_weight,
                seed=SEED + epoch * len(train_dataloader) + n_iter)
            if sample:
                log_term("R9F", epoch, n_iter, term, restored, stats)
            loss = loss + term
        if variant == "R8C" or "R9B" in terms:
            term, stats = round8.prompt_contrast(
                embeddings["prompts_proj"], embeddings["vision"], embeddings["audio"], full_labels, bg_id)
            if sample:
                log_term(variant or "R9B", epoch, n_iter, term, embeddings["prompts_proj"], stats)
            loss = loss + term
        if args.run_attn_weight or (args.run_kd_weight and epoch >= 1):
            extra, student_scores = temporal_training_terms(
                embeddings, pred_logits, full_labels, epoch, n_iter)
            loss = loss + extra

        if args.exp_x:
            # Use the student features, before class-center injection. Test
            # videos are never paired with one another.
            av_contrast = foreground_av_contrast(
                embeddings['audio_student'], embeddings['vision_student'],
                full_labels, category_labels, cfg.TRAIN_BG_CLASS_ID)
            loss = loss + 0.02 * av_contrast

        loss.backward()
        if args.clip_gradient is not None:
            total_norm = clip_grad_norm_(filter(lambda p: p.requires_grad, model.parameters()), args.clip_gradient)

        optimizer.step()

        if args.test_strategy_type == 'v1':
            acc = compute_accuracy_supervised_v1(pred_logits, full_labels, bg_flag=cfg.TRAIN_BG_CLASS_ID)
            train_acc.update(acc.item(), bs * 10)
            seg_f, eve_f = compute_seg_eve_fscores_v1(pred_logits, avc_labels, category_labels,
                                                      bg_flag=cfg.TRAIN_BG_CLASS_ID)
            train_seg_fscore.update(seg_f, n=1)
            train_eve_fscore.update(eve_f, n=1)

        losses.update(loss.item(), bs * 10)
        batch_time.update(time.time() - end_time)
        end_time = time.time()

        if n_iter % args.print_iter_freq == 0:
            if at_only:
                # Reuse the same forward pass. No second model call or change to training RNG.
                with torch.no_grad():
                    bg = cfg.TRAIN_BG_CLASS_ID
                    fg = full_labels.ne(bg)
                    if student_scores is None:
                        student_scores = (classification_scores(
                            embeddings, bg, student=True, agreement=variant == "R8D")[0]
                                          if has_bank else pred_logits.detach())
                    teacher_miss = (pred_logits.argmax(-1).eq(bg) & fg).sum().item()
                    student_miss = (student_scores.argmax(-1).eq(bg) & fg).sum().item()
                    fg_count = fg.sum().item()
                    guide_value = guide_term.item() if guide_term is not None else 0.0
                    if experiment:
                        bg_counts = {}
                        for key, mask in round8.regions(full_labels, bg).items():
                            if key != "fg":
                                for branch, out in (("teacher", pred_logits), ("student", student_scores)):
                                    fp = (out.argmax(-1).ne(bg) & mask).sum().item()
                                    bg_counts[f"{branch}_{key}_fp"] = f"{fp}/{mask.sum().item()}"
                        logger.info(f"Background [{epoch}][{n_iter}] {bg_counts}")
                logger.info(
                    f"Train terms [{epoch}][{n_iter}] CE={event_ce.item():.6f} "
                    f"div={diversity_term.item():.6f} guide={guide_value:.6f} "
                    f"center={center_term.item():.6f} KD={loss_kd.item():.6f} "
                    f"pure_bg={(~fg.any(dim=1)).sum().item()}/{bs} "
                    f"teacher_fg_to_bg={teacher_miss}/{fg_count} student_fg_to_bg={student_miss}/{fg_count}")
            if args.exp_edge:
                logger.info(f"Boundary margin loss (before weight): {edge_loss.item():.5f}")
            if args.exp_student and has_bank:
                logger.info(f"Direct student CE (before weight): {student_ce.item():.5f}")
            if args.exp_x:
                logger.info(f"Foreground AV contrast (before weight): {av_contrast.item():.5f}")
            logger.info(
                f'Train Epoch: [{epoch}][{n_iter}/{len(train_dataloader)}]\t'
                f'Loss {losses.val:.4f} ({losses.avg:.4f})\t'
                f'CL_V {loss_cl_v.item():.4f} CL_A {loss_cl_a.item():.4f}\t'
                f'Prec@1 {train_acc.val:.3f} ({train_acc.avg:.3f})\t'
                f'Seg@F1 {train_seg_fscore.val:.3f} ({train_seg_fscore.avg:.3f})\t'
                f'Eve@F1 {train_eve_fscore.val:.3f} ({train_eve_fscore.avg:.3f})'
            )
    return losses.avg


def compute_cross_modal_similarity(tensor_a, tensor_t):
    B, T, D = tensor_a.shape
    _, C, _ = tensor_t.shape
    tensor_a_expanded = tensor_a.unsqueeze(2).expand(B, T, C, D)
    tensor_t_expanded = tensor_t.unsqueeze(1).expand(B, T, C, D)
    cos_sim = F.cosine_similarity(tensor_a_expanded, tensor_t_expanded, dim=-1)
    return cos_sim


def classification_scores(outputs, bg_id, *, student=False, agreement=False, evidence=None):
    """Use the same SKEL scoring, normalization and temporal rules in all paths."""
    audio = outputs['audio_student' if student else 'audio']
    vision = outputs['vision_student' if student else 'vision']
    text = outputs['text'].unsqueeze(0).repeat(audio.size(0), 1, 1)
    simm_at = compute_cross_modal_similarity(audio, text)
    simm_vt = compute_cross_modal_similarity(vision, text)
    margin_v = simm_vt.max(dim=-1)[0] - simm_vt.mean(dim=-1)
    margin_a = simm_at.max(dim=-1)[0] - simm_at.mean(dim=-1)
    q_v = F.softplus(margin_v.max(dim=-1, keepdim=True)[0].unsqueeze(-1)
                     * outputs['alpha_v'] + outputs['beta_v'])
    q_a = F.softplus(margin_a.max(dim=-1, keepdim=True)[0].unsqueeze(-1)
                     * outputs['alpha_a'] + outputs['beta_a'])
    w_v = q_v / (q_v + q_a + 1e-8)
    w_a = q_a / (q_v + q_a + 1e-8)
    valid = ((w_v >= 0.1) & (w_a >= 0.1)).float()
    scores = fuse_similarities(simm_at, simm_vt, signed=args.exp_d) * valid
    low = scores.min(-1)[0].unsqueeze(-1)
    high = scores.max(-1)[0].unsqueeze(-1)
    scores = (scores - low) / (high - low + 1e-8) * valid
    if agreement or evidence is not None:
        scores = round8.agreement_scores(scores, simm_at, simm_vt, valid, bg_id,
                                         enabled=agreement, evidence=evidence)
    if not args.exp_v:
        return scores, None, None, None
    final, voted, guarded = vote_stages(scores, bg_id, local=args.exp_n, path=args.exp_path)
    return final, scores, voted, guarded


@torch.no_grad()
def validate_epoch(model, val_dataloader, criterion, criterion_event, epoch, eval_only=False, *, raw_dir=None,
                   seen_ids=None):
    report_batches = [] if args.result_file and not eval_only else None
    agreement = round8.active(args.round8, epoch + 1) == "R8D"
    if experiment:
        logger.info(f"Evaluate {'D-raw' if raw_dir else experiment} epoch={epoch + 1} agreement={agreement}")
    evidence_batches = []
    batch_time = AverageMeter()
    losses = AverageMeter()
    accuracy = AverageMeter()
    seg_fscore = AverageMeter()
    eve_fscore = AverageMeter()
    end_time = time.time()

    model.eval()


    for n_iter, batch_data in enumerate(val_dataloader):
        audio, visual, text, full_label, avc_label, category_label, vid_name = batch_data
        audio_inputs = audio.squeeze(1).cuda()
        visual_inputs = visual.cuda()
        text_inputs = text[0].cuda()
        avc_labels = avc_label.cuda()
        category_labels = category_label.reshape(-1).cuda()
        full_labels = full_label.cuda()

        bs = visual_inputs.size(0)
        
        inputs = {
            ModalityType.TEXT: text_inputs.cuda(),
            ModalityType.VISION: visual_inputs.cuda(),
            ModalityType.AUDIO: audio_inputs.cuda(),
        }

        outputs = model(inputs)

        detail = {} if experiment and report_batches is not None else None
        pred_logits, before_vote, voted, guarded = classification_scores(
            outputs, cfg.TOTAL_BG_CLASS_ID, agreement=agreement, evidence=detail)

        if args.test_strategy_type == 'v1':
            loss = criterion_event(pred_logits.permute(0, 2, 1), full_labels)
            acc = compute_accuracy_supervised_v1(pred_logits, full_labels, bg_flag=cfg.TOTAL_BG_CLASS_ID)
            accuracy.update(acc.item(), bs * 10)
            seg, eve = compute_seg_eve_fscores_v1(pred_logits, avc_labels, category_labels,
                                                  bg_flag=cfg.TOTAL_BG_CLASS_ID, per_video=True)
            seg_fscore.update(np.mean(seg), n=1)
            eve_fscore.update(np.mean(eve), n=1)
            if report_batches is not None:
                evidence_batches.append(score_evidence(
                    pred_logits, full_labels, cfg.TOTAL_BG_CLASS_ID, before_vote,
                    voted if args.exp_n else None, guarded if args.exp_path else None))
                if detail is not None:
                    if args.round9:
                        top_fg = pred_logits.clone()
                        top_fg[..., cfg.TOTAL_BG_CLASS_ID] = -torch.inf
                        detail["top_fg_id"] = top_fg.argmax(-1)
                    evidence_batches[-1].update({key: value.cpu().numpy() for key, value in detail.items()})
                top = pred_logits.topk(2, dim=-1).values
                report_batches.append((np.asarray(vid_name, dtype=str), pred_logits.argmax(-1).cpu().numpy(),
                                       full_labels.cpu().numpy(), (top[..., 0] - top[..., 1]).cpu().numpy(),
                                       seg, eve))

        batch_time.update(time.time() - end_time)
        end_time = time.time()
        losses.update(loss.item(), bs * 10)

        if n_iter % args.print_iter_freq == 0:
            logger.info(
                f'Test Epoch [{epoch}][{n_iter}/{len(val_dataloader)}]\t'
                f'Loss {losses.val:.4f} ({losses.avg:.4f})\t'
                f'Prec@1 {accuracy.val:.3f} ({accuracy.avg:.3f})\t'
                f'Seg@F1 {seg_fscore.val:.3f} ({seg_fscore.avg:.3f})\t'
                f'Eve@F1 {eve_fscore.val:.3f} ({eve_fscore.avg:.3f})'
            )


    logger.info(
        f"\t{'D-raw' if raw_dir else 'Evaluation'} results (acc): {accuracy.avg:.4f}\t (Segment-level F1score): {seg_fscore.avg:.4f}\t (Event-level F1score): {eve_fscore.avg:.4f}"
    )
    if report_batches:
        save_epoch_report(raw_dir or args.snapshot_pref, epoch + 1, report_batches,
                          val_dataloader.dataset.split_meta_df, cfg.TOTAL_BG_CLASS_ID,
                          (accuracy.avg, seg_fscore.avg, eve_fscore.avg), evidence_batches, seen_ids=seen_ids)
    return (accuracy.avg + seg_fscore.avg + eve_fscore.avg) / 3



def compute_accuracy_supervised_v1(pred_logits, full_labels, bg_flag):
    _, pred = pred_logits.max(-1)
    targets = full_labels
    correct = pred.eq(targets)
    correct_num = correct.sum().double()
    acc = correct_num / correct.numel()
    return acc


def compute_seg_eve_fscores_v1(pred_logits, avc_labels, category_labels, bg_flag=cfg.TOTAL_BG_CLASS_ID,
                              per_video=False):
    def obtain_pred_mat(pred_logits, bg_flag):
        pred_logits = pred_logits.permute(0, 2, 1)
        pred_mat = torch.zeros_like(pred_logits).cuda()
        pred_cls_ids = pred_logits.max(dim=1)[1]
        B = pred_logits.shape[0]
        for i in range(B):
            class_id = pred_cls_ids[i]
            for j in range(len(class_id)):
                pred_mat[i][class_id[j]][j] = 1
        return pred_mat.cpu().data.numpy()

    def obtain_gt_mat(avc_labels, category_labels, bg_flag):
        B, T = avc_labels.shape
        K = bg_flag + 1
        gt_mat = torch.zeros(B, K, T).cuda()
        for i in range(B):
            class_id = category_labels[i].item()
            if class_id != bg_flag:
                gt_mat[i][class_id] = avc_labels[i]
                gt_mat[i][-1] = 1 - avc_labels[i]
            else:
                gt_mat[i][-1] = 1 - avc_labels[i]
        return gt_mat.cpu().data.numpy()

    pred = obtain_pred_mat(pred_logits, bg_flag)
    targets = obtain_gt_mat(avc_labels, category_labels, bg_flag)
    B = avc_labels.shape[0]
    seg_fscore = np.zeros(B)
    eve_fscore = np.zeros(B)
    for i in range(B):
        seg_f = segment_level(pred[i], targets[i])
        seg_fscore[i] = seg_f
        eve_f = event_level(pred[i], targets[i])
        eve_fscore[i] = eve_f
    if per_video:
        return seg_fscore, eve_fscore
    return np.mean(seg_fscore), np.mean(eve_fscore)


def save_checkpoint(state_dict, top1, task, epoch, seed):
    import datetime
    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    stem = os.path.join(args.snapshot_pref, f'task_{task}_best_model_{timestamp}')
    # Keep a plain state_dict and carry the scoring phase in the filename.
    suffix = f'_{experiment}_epoch{epoch:02d}' if experiment else ''
    model_name = stem + suffix + '.pth.tar'
    # Fast runs can save an extra early checkpoint in the same second as the best.
    if os.path.exists(model_name):
        model_name = f'{stem}_epoch{epoch:02d}_{datetime.datetime.now():%f}{suffix}.pth.tar'
    torch.save(state_dict, model_name)
    print("best model is saved to ", model_name)


if __name__ == '__main__':
    cur = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time()))
    print(f'current time: {cur}')
    start = time.time()
    main()
    end = time.time()
    print(f'duration time {(end - start) / 60} mins.')
    cur = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time()))
    print(f'current time: {cur}')
