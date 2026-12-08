"""Validate a core result run using its manifest, images, and saved input tensors."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import torch
from PIL import Image
from torchvision.transforms.functional import gaussian_blur

MODEL='MCG-NJU/PixNerd-XXL-P16-T2I'
REVISION='9fa8836b553976b88a3b27649ed1628499e02bf9'


def validate(run):
    torch.set_num_threads(4)
    run=Path(run)
    m=json.loads((run/'metrics.json').read_text(encoding='utf-8'))
    assert m['group'] in ('core','all') and m['run_completed'] is True
    assert m['model']==MODEL and m['revision']==REVISION
    assert m['seed']==180 and m['step_size']==.02 and m['cfg_w']==7
    required=['training_inputs.png','velocity_original.png','trajectory.png','comparison.png',
              'conditional_samples.png','cfg_samples.png']
    required += [f'blur_{t}.png' for t in [.25,.5,.75]]
    required += [f'one_step_{t}.png' for t in [.25,.5,.75]]
    required += [f'velocity_{t:.2f}.png' for t in [.25,.5,.75]]
    required += [f'{kind}_{i}.png' for kind in ['conditional','cfg'] for i in range(5)]
    images={}
    for name in required:
        path=run/name
        assert name in m['figures']
        with Image.open(path) as im:
            assert im.width>0 and im.height>0
            images[name]={'width':im.width,'height':im.height,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
            im.verify()
    state=torch.load(run/'noisy_inputs.pt',map_location='cpu',weights_only=True)
    clean,noise=state['image'],state['epsilon']
    assert clean.shape==noise.shape==(1,3,512,512)
    assert clean.dtype==noise.dtype==torch.float32
    assert torch.isfinite(clean).all() and torch.isfinite(noise).all()
    assert -1.<=clean.min() and clean.max()<=1.
    assert set(state['noisy'])=={.25,.5,.75}
    interpolation,blur={},{}
    for t,x in state['noisy'].items():
        assert x.shape==clean.shape and x.dtype==torch.float32 and torch.isfinite(x).all()
        expected=(1-t)*noise+t*clean
        torch.testing.assert_close(x,expected,atol=1e-6,rtol=1e-6)
        interpolation[str(t)]={'max_absolute_error':float((x-expected).abs().max())}
        candidates={s:gaussian_blur(x/t,[int(6*s+1)]*2,[s,s]) for s in [1.,2.,4.,8.,16.]}
        sigma=min(candidates,key=lambda s:float((candidates[s]-clean).square().mean()))
        blur[str(t)]={'sigma':sigma,'mse':float((candidates[sigma]-clean).square().mean())}
    reconstruction=m['reconstruction_mse']
    assert all(math.isfinite(v) and v>=0 for v in reconstruction.values())
    assert abs(blur['0.5']['mse']-reconstruction['blur'])<1e-5
    assert m['cfg_zero_check'] is True
    result={'passed':True,'run':run.name,'verified_png_count':len(images),
            'manifest_settings_checked':True,'saved_tensor_interpolation_checks':interpolation,
            'baseline':{'blur':blur,'computed_from':'this run saved clean and noisy tensors'},
            'reported_reconstruction_mse':reconstruction,'images':images,
            'model_inference_reexecuted_locally':False}
    (run/'validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='images'},indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);validate(p.parse_args().run)
