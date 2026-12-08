"""Reproducible full-MNIST training; resumable checkpoints include all RNG states."""
import argparse
import gc
import json
import random
import time
from pathlib import Path
import torch
import numpy as np
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import MNIST
from torchvision.utils import make_grid
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from models import (UnconditionalUNet, TimeConditionalUNet, ClassConditionalUNet,
                    time_fm_forward, class_fm_forward, time_fm_sample, class_fm_sample)

ROOT = Path(__file__).resolve().parent


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def grid(images, path, title, nrow=10):
    a = make_grid(images.detach().float().cpu().clamp(0, 1), nrow=nrow, padding=2)
    fig, ax = plt.subplots(figsize=(12, max(2, len(images)/nrow*1.2)))
    ax.imshow(a.permute(1, 2, 0)); ax.set_title(title); ax.axis('off')
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def plot_loss(losses, path, title):
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(losses, alpha=.3, lw=.5, label='Per batch')
    window = min(100, len(losses))
    if window:
        ax.plot(np.arange(window-1, len(losses)), np.convolve(losses, np.ones(window)/window, 'valid'),
                lw=1.2, label=f'{window}-step mean')
    ax.set(xlabel='Optimizer step', ylabel='MSE per pixel', title=title); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def atomic_json(path, value):
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(value, indent=2), encoding='utf-8'); tmp.replace(path)


def run(group, amp=False, denoise_batch=64):
    seed_all(180)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = ROOT/'results'/'partb'/group; out.mkdir(parents=True, exist_ok=True)
    train = MNIST(ROOT/'data', train=True, download=True)
    test = MNIST(ROOT/'data', train=False, download=True)
    assert len(train) == 60000 and len(test) == 10000
    denoise = group in ('denoise', 'pure_noise')
    epochs, hidden = (5, 128) if denoise else (10, 64)
    batch = denoise_batch if denoise else 64
    lr = 1e-4 if denoise else (1e-3 if group == 'no_scheduler' else 1e-2)
    cls = UnconditionalUNet if denoise else (TimeConditionalUNet if group == 'time' else ClassConditionalUNet)
    model = cls(num_hiddens=hidden).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, .1**(1/epochs)) if group in ('time', 'class') else None
    loader_generator = torch.Generator().manual_seed(180)
    loader = DataLoader(TensorDataset(train.data[:, None].float()/255, train.targets),
                        batch_size=batch, shuffle=True, num_workers=0, pin_memory=device.type=='cuda',
                        generator=loader_generator)
    scaler = torch.amp.GradScaler('cuda', enabled=amp and device.type=='cuda')
    losses, records, start = [], [], 0
    checkpoint_path = out/'latest.pt'
    if checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        assert state['config']['batch_size'] == batch and state['config']['amp'] == amp
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        if scheduler: scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        losses, records, start = state['losses'], state['records'], state['epoch']
        torch.set_rng_state(state['rng'].cpu())
        if device.type=='cuda': torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])
        loader_generator.set_state(state['loader_rng'].cpu())
        random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng'])
    config = dict(group=group, seed=180, epochs=epochs, hidden_dim=hidden, batch_size=batch,
                  learning_rate=lr, scheduler_gamma=.1**(1/epochs) if scheduler else None,
                  amp=amp, precision='AMP float16' if amp else 'float32', train_examples=60000,
                  test_examples=10000, torch=str(torch.__version__), device=str(device),
                  gpu=torch.cuda.get_device_name() if device.type=='cuda' else None,
                  parameters=sum(p.numel() for p in model.parameters()), sampling_steps=50 if group=='time' else 300,
                  cfg_gamma=5., class_dropout=.1)
    atomic_json(out/'config.json', config)
    fixed = test.data[:10, None].float().to(device)/255
    eval_gen = torch.Generator(device=device).manual_seed(777)
    epsilon = torch.randn(fixed.shape, generator=eval_gen, device=device)
    if group == 'denoise':
        sigmas = [0., .2, .4, .5, .6, .8, 1.]
        grid(torch.cat([fixed+s*epsilon for s in sigmas]), out/'noise_levels.png',
             'Input noise: rows sigma = 0, .2, .4, .5, .6, .8, 1 (display clipped only)')
    print(json.dumps(config), flush=True)
    for epoch in range(start+1, epochs+1):
        tic = time.perf_counter(); model.train(); total, seen = 0., 0
        for step, (x, y) in enumerate(loader):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type=='cuda'):
                if group == 'denoise': loss = F.mse_loss(model(x+.5*torch.randn_like(x)), x)
                elif group == 'pure_noise': loss = F.mse_loss(model(torch.randn_like(x)), x)
                elif group == 'time': loss = time_fm_forward(model, x)
                else: loss = class_fm_forward(model, x, y)
            if not torch.isfinite(loss): raise FloatingPointError(f'Nonfinite {group} loss')
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            value = float(loss.detach()); losses.append(value); total += value*len(x); seen += len(x)
            if step % 200 == 0:
                print(f'{group} epoch={epoch}/{epochs} step={step}/{len(loader)} loss={value:.6f}', flush=True)
        if scheduler: scheduler.step()
        records.append(dict(epoch=epoch, mean_mse=total/seen, seconds=time.perf_counter()-tic,
                            next_lr=optimizer.param_groups[0]['lr'], examples=seen))
        print(json.dumps(records[-1]), flush=True)
        # Capture RNG before sampling; the samplers use their own local generators.
        state = dict(config=config, epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     scheduler=scheduler.state_dict() if scheduler else None, scaler=scaler.state_dict(),
                     losses=losses, records=records, rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [],
                     loader_rng=loader_generator.get_state(), python_rng=random.getstate(), numpy_rng=np.random.get_state())
        tmp = out/'latest.tmp'; torch.save(state, tmp); tmp.replace(checkpoint_path)
        atomic_json(out/'metrics.json', dict(config=config, epochs=records, losses=losses))
        plot_loss(losses, out/f'{group}_loss.png', group.replace('_', ' ').title()+' training')
        if epoch in (1, 5, 10):
            torch.save(dict(model=model.state_dict(), config=config, epoch=epoch), out/f'epoch{epoch}.pt')
            model.eval()
            with torch.inference_mode():
                if group=='denoise':
                    pred = model(fixed+.5*epsilon)
                    grid(torch.cat((fixed, fixed+.5*epsilon, pred)), out/f'denoise_epoch{epoch}.png',
                         f'Epoch {epoch}: clean / sigma=.5 input / denoised')
                elif group=='pure_noise':
                    pred = model(epsilon)
                    grid(pred, out/f'pure_noise_epoch{epoch}.png', f'Pure-noise input denoising, epoch {epoch}')
                elif group=='time':
                    pred = time_fm_sample(model)
                    grid(pred, out/f'time_epoch{epoch}.png', f'Time-conditioned flow, epoch {epoch}, 50 Euler steps')
                else:
                    labels = torch.arange(10, device=device).repeat(4)
                    pred, caches = class_fm_sample(model, labels)
                    grid(pred, out/f'{group}_epoch{epoch}.png',
                         f'{group.replace("_", " ")}, epoch {epoch}, gamma=5; columns 0-9')
                torch.save(pred.cpu(), out/f'samples_epoch{epoch}.pt')
        if group=='denoise' and epoch==5:
            with torch.inference_mode():
                grid(torch.cat([model(fixed+s*epsilon) for s in sigmas]), out/'ood.png',
                     'Denoised test images: rows sigma = 0, .2, .4, .5, .6, .8, 1')
                atomic_json(out/'test_metrics.json', {'fixed_10_test_mse_sigma_0.5':F.mse_loss(model(fixed+.5*epsilon), fixed).item()})
    del model, optimizer, loader
    gc.collect()
    if device.type=='cuda': torch.cuda.empty_cache()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--group', choices=['all','denoise','pure_noise','time','class','no_scheduler'], default='all')
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--denoise-batch', type=int, default=64,
                        help='64 fits 4 GB; the assignment recommends 256')
    args = parser.parse_args()
    for group in ['denoise','pure_noise','time','class','no_scheduler'] if args.group=='all' else [args.group]:
        run(group, amp=args.amp, denoise_batch=args.denoise_batch)
