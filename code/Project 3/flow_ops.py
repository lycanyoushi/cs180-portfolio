"""Part A samplers. States and velocities use t=0 noise -> t=1 data."""
import math
import torch
from torchvision.transforms.functional import gaussian_blur


def interpolate(image, noise, t):
    if image.shape != noise.shape:
        raise ValueError('Image and noise must have identical shapes')
    if not 0 <= float(t) <= 1:
        raise ValueError('Time must lie in [0,1]')
    return (1-t)*noise + t*image


@torch.inference_mode()
def one_step_denoise(x, t, condition, predict_velocity):
    return x + (1-t)*predict_velocity(x, t, condition)


@torch.inference_mode()
def euler_sample(x_start, t_start, step_size, velocity):
    t_start, step_size = float(t_start), float(step_size)
    if not 0 <= t_start <= 1 or not math.isfinite(step_size) or step_size <= 0:
        raise ValueError('Require 0<=t_start<=1 and finite positive step_size')
    x = x_start.detach().clone().float()
    states = [(t_start, x.clone())]
    # Integer-indexed times avoid an extra tiny step from accumulated roundoff.
    count = max(0, math.ceil((1-t_start)/step_size-1e-10))
    for i in range(count):
        t = t_start + i*step_size
        next_t = min(1., t_start+(i+1)*step_size)
        v = velocity(x, t)
        if v.shape != x.shape or not torch.isfinite(v).all():
            raise ValueError('Velocity must be finite and have the state shape')
        x = x + (next_t-t)*v
        if (i+1) % 5 == 0 or i+1 == count:
            states.append((next_t, x.clone()))
    return x, states


@torch.inference_mode()
def cfg_velocity(x, t, condition, w, predict_velocity, null_condition=''):
    conditional = predict_velocity(x, t, condition)
    if w == 0:
        return conditional
    unconditional = predict_velocity(x, t, null_condition)
    return conditional + w*(conditional-unconditional)


@torch.inference_mode()
def edit(image, noise, t_start, condition, predict_velocity, w=7, step_size=.02):
    start = interpolate(image, noise, t_start)
    return euler_sample(start, t_start, step_size,
                        lambda x,t: cfg_velocity(x,t,condition,w,predict_velocity))[0]


def rotate180(x):
    return torch.flip(x, (-2,-1))


@torch.inference_mode()
def visual_anagrams(noise, condition_a, condition_b, predict_velocity, w=7, step_size=.02):
    def velocity(x,t):
        a = cfg_velocity(x,t,condition_a,w,predict_velocity)
        b = rotate180(cfg_velocity(rotate180(x),t,condition_b,w,predict_velocity))
        return (a+b)/2
    return euler_sample(noise,0.,step_size,velocity)[0]


def lowpass(x, sigma=16.):
    kernel = 2*round(16.5*x.shape[-1]/64)+1
    return gaussian_blur(x,[kernel,kernel],[sigma,sigma])


@torch.inference_mode()
def make_hybrids(noise, condition_a, condition_b, predict_velocity, w=7, step_size=.02):
    """condition_a supplies low frequencies; condition_b supplies high frequencies."""
    def velocity(x,t):
        low = cfg_velocity(x,t,condition_a,w,predict_velocity)
        high = cfg_velocity(x,t,condition_b,w,predict_velocity)
        return lowpass(low) + high-lowpass(high)
    return euler_sample(noise,0.,step_size,velocity)[0]


@torch.inference_mode()
def velocity_diagnostics(x_t,t,clean_image,epsilon,condition,predict_velocity):
    predicted = (1-t)*predict_velocity(x_t,t,condition)
    target = (1-t)*(clean_image-epsilon)
    error = ((predicted-target).square().mean(dim=1)).sqrt()
    return predicted,target,error
