# =====================================================================================================
# train_path.py: train a path-only model (models/path_models.py). No PoseNet, no pose losses.
# =====================================================================================================
# Differences from train.py (see CLAUDE/pose_conditioned_path.md §5.3):
#   * path losses only: path MSE, final position, and, for heat-map models, trajectory-map BCE and collision
#   * --seed, so runs are reproducible
#   * leak-free validation: the LAST --val_frac of each training sequence in time, with a gap so that no
#     training window shares a frame with a validation window. (The .npz files store windows shuffled, so the
#     time order is rebuilt first, see utils/sequence_order.py.) The test sequence is never used here.
#   * --epochs is the TOTAL number of epochs. --resume continues from trainstate_last.pt (model, optimizer,
#     LR scheduler, RNG states), so a run can be spread over several Kaggle sessions without LR workarounds
#   * SIGTERM/Ctrl-C (e.g. `timeout 11h ...`) finishes the current epoch, saves, and exits cleanly
#
# Files in results/<cfg>_<exp>/:
#   config.yml          effective cfg (after --set / --test_seq). eval_path.py rebuilds the model from it
#   train_metrics.csv   one row per epoch: losses, LR, validation ADE/FDE (all windows and turns)
#   models/pathnet_<N>.pt  every save_freq epochs and at the end;  models/pathnet_best.pt  best validation
#   models/trainstate_last.pt  everything needed to resume (overwritten each save)
#
#   python train_path.py --cfg real_PathUNetPose --exp m1_s0 --seed 0 --epochs 600 \
#          --init_released results/real_Path_GRU_exp/models/pathnet_3600.pt --lr 1e-5
#   --init <pathnet_N.pt>: start from the weights of an earlier run with the SAME architecture (fine-tuning after
#          pretraining on another dataset, e.g. cfg/cmu_PathPoseUni_pretrain.yml); optimizer and LR start fresh
# =====================================================================================================
import argparse
import csv
import json
import os
import random
import signal
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from models.path_models import get_path_model
from utils.augment import add_joint_noise, mirror_batch
from utils.path_utils import UPTOR_SETS, load_cfg, make_dataset, predict, score, seed_worker, set_seed, summarize
from utils.sequence_order import temporal_rank
from utils.turns import get_thresholds, turn_features, turn_labels

STOP = {'requested': False}


def _request_stop(signum, frame):
    print(f'\nsignal {signum} received: stopping after this epoch and saving')
    STOP['requested'] = True


def turn_weights(hist, gt, cfg):
    # Per-window loss weights against the turn imbalance (loss.turn_weight, 1 = off): windows labelled 'turn' or
    # 'turn_heading' (utils/turns.py, same thresholds as the evaluation) get turn_weight, the rest 1, normalised to
    # mean 1 per batch so the loss scale stays the same. The labels use the TRUE future: fine for a training
    # weight, the model never sees them.
    th = get_thresholds(cfg)
    lab = turn_labels(turn_features(hist.detach().cpu().numpy(), gt.detach().cpu().numpy(), th), th)
    w = torch.ones(len(gt), device=gt.device)
    w[torch.from_numpy(lab['turn'] | lab['turn_heading']).to(gt.device)] = cfg['loss']['turn_weight']
    return w / w.mean()


def path_loss(out, label, cfg, hist=None):
    # Path-only version of train.py's loss_func. Terms are switched on by the cfg `loss:` block, and the
    # heat-map terms only apply when the model returns 'traj_map'. hist: past root path (B, n_hist, 2), needed
    # only for loss.turn_weight.
    loss_cfg, root_idx = cfg['loss'], cfg['dataset_specs']['root_idx']
    traj = out['traj']
    dev = traj.device
    gt = label['pose']['pose'][:, :, root_idx, :2].to(dev).float()
    terms = {}
    w = turn_weights(hist, gt, cfg) if loss_cfg.get('turn_weight', 1) != 1 and hist is not None else None
    # loss.distance: 'mse' (default, squared error as in train.py) or 'euclidean' (mean distance in metres, the
    # quantity ADE/FDE measure; as in the UPTor paper's L2-norm loss). Per window first, so it can be weighted.
    if loss_cfg.get('distance', 'mse') == 'euclidean':
        per = lambda a, b: ((a - b).pow(2).sum(-1) + 1e-9).sqrt().reshape(len(a), -1).mean(1)
    else:
        per = lambda a, b: (a - b).pow(2).reshape(len(a), -1).mean(1)
    dist = (lambda a, b: per(a, b).mean()) if w is None else (lambda a, b: (per(a, b) * w).mean())
    pred_d, gt_d = traj, gt                     # what the distance terms compare: x, y ...
    if 'height' in out:                         # ... or x, y, z for models that also predict the root height
        pred_d = torch.cat((traj, out['height'][..., None]), -1)
        gt_d = label['pose']['pose'][:, :, root_idx, :3].to(dev).float()
    if loss_cfg.get('use_traj', True):
        terms['traj'] = dist(pred_d, gt_d) * loss_cfg.get('weight_traj', 1.0)
    if loss_cfg.get('use_final_pos', True):
        terms['final_pos'] = dist(pred_d[:, -1], gt_d[:, -1]) * loss_cfg.get('weight_final_pos', 1.0)
    if loss_cfg.get('use_obstacle', False):
        occ = label['env']['map'][:, 0, :, :, 0].to(dev).float()
        terms['obstacle'] = obstacle_loss(traj, occ, loss_cfg.get('obstacle_margin', 0.2),
                                          cfg['dataset_specs']['map_extent']) * loss_cfg.get('weight_obstacle', 1.0)
    if 'traj_map' in out:
        if loss_cfg.get('use_traj_map', False):
            bce = nn.BCELoss(weight=torch.tensor(loss_cfg['weight_bce'], device=dev))
            terms['traj_map'] = bce(out['traj_map'], label['pose']['traj_map'].to(dev).float()) \
                * loss_cfg.get('weight_traj_map', 1.0)
        if loss_cfg.get('use_collision', False):
            # Penalise heat-map mass on non-free cells (|occupancy| > 0), as in train.py.
            occ = label['env']['map'].to(dev).float().abs()
            terms['collision'] = (occ * out['traj_map']).mean() * loss_cfg.get('weight_collision', 1.0)
    terms.update(out.get('extra_losses', {}))  # model-specific terms, already weighted (PathDWAL: speed, score, ...)
    return sum(terms.values()), {k: v.item() for k, v in terms.items()}


def obstacle_loss(traj, occ, margin, extent):
    # Penalise predicted path points closer than `margin` metres to an obstacle: mean over points of
    # relu(margin - distance to the nearest occupied cell centre)^2. Obstacles are binary (occupancy >= 0.5);
    # free and unknown (-0.01) cells never count. occ: (B, n, n) with row = y, column = x, covering +-extent.
    # Unlike an "inside an occupied cell" indicator (gradient zero everywhere), this pushes points away smoothly.
    n = occ.shape[-1]
    c = (torch.arange(n, device=traj.device, dtype=traj.dtype) + 0.5) * (2 * extent / n) - extent
    y, x = torch.meshgrid(c, c, indexing='ij')
    cells = torch.stack((x, y), -1).reshape(-1, 2)                         # (n*n, 2), same order as occ.reshape
    dist = ((traj[:, :, None] - cells).pow(2).sum(-1) + 1e-12).sqrt()     # (B, n_pred, n*n)
    dist = dist.masked_fill(occ.reshape(len(occ), 1, -1) < 0.5, float('inf'))
    return F.relu(margin - dist.min(-1).values).pow(2).mean()


def split_train_val(dataset, val_frac, root_idx, n_total):
    # Per training sequence: the latest val_frac of the windows (in time) -> validation. Training windows must
    # end before the first validation frame. Window at time t covers frames t .. t + n_total - 1.
    by_sub = {}
    for k, key in dataset.data.items():
        sub, fidx = (int(x) for x in key.split('.'))
        by_sub.setdefault(sub, []).append((k, fidx))
    train_idx, val_idx = [], []
    for sub, items in sorted(by_sub.items()):
        rank, n_chains = temporal_rank(dataset.pose[sub], root_idx)
        name = dataset.idx2scene[sub]
        if n_chains != 1:
            print(f'WARNING: {name} splits into {n_chains} continuous pieces; validation split is approximate')
        ks = np.array([k for k, _ in items])
        t = np.array([rank[f] for _, f in items])
        if val_frac <= 0:
            train_idx += ks.tolist()
            continue
        t_cut = np.quantile(t, 1 - val_frac)
        val, train = t >= t_cut, t <= t_cut - n_total
        train_idx += ks[train].tolist()
        val_idx += ks[val].tolist()
        print(f'  {name}: {train.sum()} train / {val.sum()} val windows ({(~train & ~val).sum()} dropped as gap)')
    return train_idx, val_idx


def save_trainstate(path, model, optimizer, scheduler, epoch, best, cfg, meta):
    state = {'model': model.pathnet.state_dict(), 'optimizer': optimizer.state_dict(),
             'scheduler': scheduler.state_dict(), 'epoch': epoch, 'best': best, 'cfg': cfg, 'meta': meta,
             'rng': {'torch': torch.get_rng_state(), 'numpy': np.random.get_state(), 'python': random.getstate(),
                     'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}}
    tmp = path + '.tmp'
    torch.save(state, tmp)
    os.replace(tmp, path)  # never leave a half-written resume file behind


def main(args):
    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)
    run_dir = f'results/{args.cfg}_{args.exp}'
    models_dir = os.path.join(run_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)

    state = None
    if args.resume:
        state = torch.load(args.resume, map_location='cpu', weights_only=False)
        cfg = state['cfg']
        print(f"resuming from {args.resume} (epoch {state['epoch']}); using the cfg stored in it")
    else:
        cfg = load_cfg(args.cfg, args.set, args.test_seq)
        if args.lr:
            cfg['lr'] = args.lr
    with open(os.path.join(run_dir, 'config.yml'), 'w') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    meta = {'cfg_name': args.cfg, 'exp': args.exp, 'seed': args.seed, 'test_seq': args.test_seq,
            'init_released': args.init_released}
    with open(os.path.join(run_dir, 'run_args.json'), 'w') as f:
        json.dump(vars(args), f, indent=1)
    set_seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds = cfg['dataset_specs']
    n_total = ds['n_hist'] + ds['n_pred']

    if cfg['dataset'] in UPTOR_SETS:
        # Split from the cfg (DARKO / CMU: by-trial folds, split_seed / n_folds / test_fold / val_frac; H36M: by
        # subject), see datasets/dataset_darko.py, dataset_uptor.py. The test set is never loaded here.
        train_set, val_set = make_dataset('train', cfg), make_dataset('val', cfg)
    else:
        print('train sequences:', ds['train'], '| test (never used here):', ds['test'])
        dataset = make_dataset('train', cfg)
        train_idx, val_idx = split_train_val(dataset, args.val_frac, ds['root_idx'], n_total)
        train_set, val_set = Subset(dataset, train_idx), (Subset(dataset, val_idx) if val_idx else None)
    gen = torch.Generator()
    gen.manual_seed(args.seed)
    loader_train = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, worker_init_fn=seed_worker, generator=gen, drop_last=True)
    loader_val = DataLoader(val_set, batch_size=64, shuffle=False,
                            num_workers=args.num_workers, worker_init_fn=seed_worker) if val_set is not None else None

    model = get_path_model(cfg).to(device)
    if state is None and args.init_released:
        model.init_from_released(args.init_released)
        print(f'initialised from released weights: {args.init_released}')
    if state is None and args.init:
        model.load_ckpt(args.init, device)
        print(f'initialised from {args.init}')
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{cfg['model_name']} (pose_input={model.pose_input}): {n_params / 1e6:.2f} M parameters, device {device}")

    params = [p for p in model.parameters() if p.requires_grad]
    weight_decay = cfg.get('weight_decay', 0.0)
    if weight_decay:  # AdamW = Adam with decoupled weight decay; without it, plain Adam exactly as before
        optimizer = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=weight_decay)
    else:
        optimizer = torch.optim.Adam(params, lr=cfg['lr'])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg['lr_step_size'], gamma=cfg['lr_gamma'])
    start_epoch, best = 0, {'metric': args.select, 'value': float('inf'), 'epoch': None}
    if state is not None:
        model.pathnet.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        start_epoch, best = state['epoch'], state['best']
        torch.set_rng_state(state['rng']['torch'])
        np.random.set_state(state['rng']['numpy'])
        random.setstate(state['rng']['python'])
        if state['rng']['cuda'] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state['rng']['cuda'])

    save_freq = args.save_freq or cfg.get('save_freq', 100)
    mirror_p = float((cfg.get('augment') or {}).get('mirror', 0.0))
    if mirror_p:
        print(f'augmentation: left/right mirror with probability {mirror_p}')
    joint_noise = float((cfg.get('augment') or {}).get('joint_noise', 0.0))
    if joint_noise:
        print(f'augmentation: joint noise, std {joint_noise} m')
    log_path = os.path.join(run_dir, 'train_metrics.csv')
    log_fields = ['epoch', 'lr', 'train_loss', 'loss_terms', 'val_ade', 'val_fde', 'val_turn_n', 'val_turn_ade',
                  'val_turn_fde', 'val_cv_fde', 'seconds']
    if not os.path.exists(log_path):
        with open(log_path, 'w', newline='') as f:
            csv.writer(f).writerow(log_fields)

    epoch = start_epoch
    for epoch in range(start_epoch + 1, args.epochs + 1):
        t0 = time.time()
        model.train()
        losses, terms_sum = [], {}
        for b, (poses_inp, poses_label) in enumerate(tqdm(loader_train, desc=f'epoch {epoch}', leave=False)):
            if args.max_train_batches and b >= args.max_train_batches:
                break
            if mirror_p:  # left/right mirror augmentation (training batches only), see utils/augment.py
                poses_inp, poses_label = mirror_batch(poses_inp, poses_label, mirror_p, cfg['dataset_specs']['n_joints'])
            if joint_noise:  # jitter of the input skeletons (training batches only), see utils/augment.py
                poses_inp = add_joint_noise(poses_inp, joint_noise)
            optimizer.zero_grad()
            hist = poses_inp['pose']['pose'][:, :, cfg['dataset_specs']['root_idx'], :2].to(device).float()
            # PathDWAL also takes the labels while training (teacher forcing, its own extra losses)
            out = model(poses_inp, poses_label) if getattr(model, 'uses_label', False) else model(poses_inp)
            loss, terms = path_loss(out, poses_label, cfg, hist)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            for k, v in terms.items():
                terms_sum[k] = terms_sum.get(k, 0.0) + v
        scheduler.step()
        row = {'epoch': epoch, 'lr': optimizer.param_groups[0]['lr'], 'train_loss': np.mean(losses),
               'loss_terms': ' '.join(f'{k}={v / len(losses):.4g}' for k, v in terms_sum.items())}

        if loader_val is not None and (epoch % args.val_freq == 0 or epoch == args.epochs or STOP['requested']):
            sc = score(predict(model, loader_val, ds['root_idx']), cfg)
            s = summarize(sc['errors'], sc['labels'], ['all', 'turn'])
            s_cv = summarize(sc['errors_cv'], sc['labels'], ['all'])
            row.update({'val_ade': s['all']['ade'], 'val_fde': s['all']['fde'], 'val_turn_n': s['turn']['n'],
                        'val_turn_ade': s['turn'].get('ade'), 'val_turn_fde': s['turn'].get('fde'),
                        'val_cv_fde': s_cv['all']['fde']})
            value = row.get(args.select)
            if value is not None and value < best['value']:
                best = {'metric': args.select, 'value': float(value), 'epoch': epoch}
                model.save_ckpt(os.path.join(models_dir, 'pathnet_best.pt'))
                with open(os.path.join(models_dir, 'best.json'), 'w') as f:
                    json.dump(best, f)
        row['seconds'] = time.time() - t0

        with open(log_path, 'a', newline='') as f:
            csv.writer(f).writerow([row.get(k, '') if not isinstance(row.get(k), float) else f'{row[k]:.6g}'
                                    for k in log_fields])
        msg = f"epoch {epoch}/{args.epochs}  loss {row['train_loss']:.4f}  ({row['loss_terms']})  {row['seconds']:.1f}s"
        if 'val_ade' in row:
            turn = f"turn({row['val_turn_n']}) FDE {row['val_turn_fde'] * 1000:.0f}" if row['val_turn_n'] else 'no turns'
            msg += (f"  | val ADE {row['val_ade'] * 1000:.0f} FDE {row['val_fde'] * 1000:.0f} mm, {turn}, "
                    f"CV FDE {row['val_cv_fde'] * 1000:.0f}  [best {best['metric']} @ {best['epoch']}]")
        print(msg, flush=True)

        if epoch % save_freq == 0 or epoch == args.epochs or STOP['requested']:
            model.save_ckpt(os.path.join(models_dir, f'pathnet_{epoch:03d}.pt'))
            save_trainstate(os.path.join(models_dir, 'trainstate_last.pt'), model, optimizer, scheduler,
                            epoch, best, cfg, meta)
        if STOP['requested']:
            print(f'stopped at epoch {epoch}; resume with --resume {models_dir}/trainstate_last.pt')
            return 124

    if loader_val is None:
        model.save_ckpt(os.path.join(models_dir, 'pathnet_best.pt'))  # no validation: "best" = last
    print(f"done: epoch {epoch}, best {best['metric']} = {best['value']:.4f} at epoch {best['epoch']}")
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', default='real_PathUNetPose', help='cfg name (cfg/<name>.yml)')
    parser.add_argument('--exp', default='exp_00', help='run name -> results/<cfg>_<exp>/')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=600, help='TOTAL epochs (a resumed run continues up to this)')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.0, help='initial LR (0 = cfg lr)')
    parser.add_argument('--test_seq', default=None, help='fold: use this sequence as the test set, train on the rest')
    parser.add_argument('--set', nargs='*', default=[], help='cfg overrides, e.g. model_specs.n_feats_pose_path=64')
    parser.add_argument('--init_released', default=None, help='warm start from a released pathnet_N.pt')
    parser.add_argument('--init', default=None, help='start from these weights (pathnet_N.pt, same architecture)')
    parser.add_argument('--resume', default=None, help='path to trainstate_last.pt')
    parser.add_argument('--val_frac', type=float, default=0.2)
    parser.add_argument('--val_freq', type=int, default=1)
    parser.add_argument('--select', default='val_ade', choices=['val_ade', 'val_fde', 'val_turn_fde'],
                        help='validation metric that picks pathnet_best.pt')
    parser.add_argument('--save_freq', type=int, default=0, help='0 = cfg save_freq')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--max_train_batches', type=int, default=0, help='debug: limit batches per epoch')
    raise SystemExit(main(parser.parse_args()))
