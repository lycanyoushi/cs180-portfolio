"""Run Part A 1.1 and 1.2 without allocating the pretrained image model."""
import json
from pathlib import Path
import torch
from torchvision.transforms.functional import gaussian_blur
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'support'))
from flow_model import preprocess,to_pil
from flow_ops import interpolate


def panel(path,items,columns=4):
    fig,axs=plt.subplots((len(items)+columns-1)//columns,columns,
                         figsize=(4*columns,4*((len(items)+columns-1)//columns)),squeeze=False,layout='constrained')
    for ax in axs.flat:ax.axis('off')
    for ax,(label,x) in zip(axs.flat,items.items()):
        ax.imshow(to_pil(x));ax.set_title(label)
    fig.savefig(path,dpi=110);plt.close(fig)


if __name__=='__main__':
    torch.set_num_threads(4)
    out=ROOT/'results/parta_baseline';out.mkdir(parents=True,exist_ok=True)
    image=preprocess(ROOT/'inputs/architecture.jpg')
    eps=torch.randn(image.shape,generator=torch.Generator().manual_seed(180))
    noisy={t:interpolate(image,eps,t) for t in [.25,.5,.75]}
    torch.save(dict(image=image,epsilon=eps,noisy=noisy),out/'noisy_inputs.pt')
    panel(out/'training_inputs.png',{'Original':image,**{f't={t:.2f}':x for t,x in noisy.items()}})
    to_pil(image).save(out/'original.png')
    metrics={'seed':180,'executed':True,'image':'inputs/architecture.jpg','model_evaluated':False,'blur':{}}
    for t,x in noisy.items():
        candidates={s:gaussian_blur(x/t,[int(6*s+1)]*2,[s,s]) for s in [1.,2.,4.,8.,16.]}
        sigma=min(candidates,key=lambda s:((candidates[s]-image)**2).mean().item())
        mse=float(((candidates[sigma]-image)**2).mean())
        metrics['blur'][str(t)]={'sigma':sigma,'mse':mse}
        panel(out/f'blur_{t}.png',{'Noisy input':x,f'Gaussian sigma={sigma:g}; t={t}':candidates[sigma]},2)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print(json.dumps(metrics,indent=2))
