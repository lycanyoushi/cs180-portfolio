"""Reproduce CS180 Project 2 figures, measurements, and the report manifest."""
from pathlib import Path
import argparse
import inspect
import json
import platform
from time import perf_counter

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from scipy.signal import convolve2d

import filters as f

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
OUT = ROOT / 'outputs'
SECTIONS = []
METRICS = {}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'figure.facecolor': '#fffdf8', 'axes.facecolor': '#fffdf8'})


def load(name, max_size=512, gray=False):
    with Image.open(DATA / name) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
        image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        a = np.asarray(image, dtype=np.float64) / 255.
    return grayscale(a) if gray else a


def grayscale(a):
    return a if a.ndim == 2 else a[..., :3] @ np.array([.2126, .7152, .0722])


def save_image(name, a):
    Image.fromarray(np.round(np.clip(a, 0, 1) * 255).astype('uint8')).save(OUT / name, quality=91)
    return name


def panel(name, items, columns=3, signed=False, limits=None, width=12):
    """Each item is (title, array[, kind]); signed panels share symmetric limits."""
    rows = (len(items) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(width, width / columns * rows * .85), squeeze=False)
    if signed:
        peak = max(float(np.max(np.abs(item[1]))) for item in items) or 1
    for ax, item in zip(axes.flat, items):
        title, a, *kind = item
        kind = kind[0] if kind else ('signed' if signed else 'image')
        if kind in {'signed', 'derivative'}:
            bound = limits or (peak if signed else float(np.max(np.abs(a))) or 1)
            if a.ndim == 3:
                ax.imshow(np.clip(.5 + a / (2 * bound), 0, 1))
            else:
                im = ax.imshow(a, cmap='gray' if kind == 'derivative' else 'RdBu_r',
                               vmin=-bound, vmax=bound)
                fig.colorbar(im, ax=ax, shrink=.7, fraction=.035, pad=.02,
                             extend='both' if kind == 'derivative' else 'neither')
        elif kind == 'strength':
            im = ax.imshow(np.abs(a), cmap='gray', vmin=0, vmax=limits)
            fig.colorbar(im, ax=ax, shrink=.7, fraction=.035, pad=.02, extend='max')
        elif kind == 'spectrum':
            ax.imshow(a, cmap='magma', vmin=limits[0] if limits else None,
                      vmax=limits[1] if limits else None)
        else:
            ax.imshow(np.clip(a, 0, 1), cmap='gray', vmin=0, vmax=1)
        ax.set_title(title, fontsize=10, pad=8)
        ax.axis('off')
    for ax in list(axes.flat)[len(items):]:
        ax.axis('off')
    fig.tight_layout(pad=1.2)
    fig.savefig(OUT / name, dpi=130, pil_kwargs={'quality': 90})
    plt.close(fig)
    # Assignment recommends medium-sized web images. Recompress oversized panels.
    path = OUT / name
    if path.stat().st_size > 780_000:
        with Image.open(path) as image:
            image.save(path, quality=78)
    return name


def figure(src, caption, wide=True):
    return {'src': src, 'caption': caption, 'alt': caption, 'wide': wide}


def derivative_display_limit(dx, dy):
    """Shared contrast for display only; omit artificial top/left padding edges."""
    interior = np.concatenate((np.abs(dx[1:, 1:]).ravel(), np.abs(dy[1:, 1:]).ravel()))
    return max(float(np.percentile(interior, 99)), np.finfo(float).eps)


def section(id, kicker, title, paragraphs, figures, **extra):
    SECTIONS.append(dict(id=id, kicker=kicker, title=title, paragraphs=paragraphs,
                         figures=figures, **extra))


def part1():
    portrait = load('portrait.jpg', max_size=192, gray=True)
    box = np.ones((9, 9), dtype=float) / 81
    dx = np.array([[1., -1.]])
    dy = dx.T
    rows, errors = [], {}
    # Use the same portrait, boundary rule, precision, and kernels for every timing.
    for name, kernel in [('9 x 9 box', box), ('Dx = [1, -1]', dx), ('Dy = [1, -1]^T', dy)]:
        timings, values = {}, {}
        for implementation, fn in [('Four loops', f.convolve_four_loops),
                                   ('Two loops', f.convolve_two_loops),
                                   ('SciPy', lambda a, k: convolve2d(a, k, mode='same', boundary='fill'))]:
            samples = []
            for _ in range(3):
                start = perf_counter()
                result = fn(portrait, kernel)
                samples.append(perf_counter() - start)
            timings[implementation] = float(np.median(samples))
            values[implementation] = result
        err4 = float(np.max(np.abs(values['Four loops'] - values['SciPy'])))
        err2 = float(np.max(np.abs(values['Two loops'] - values['SciPy'])))
        rows.append([name, *[f'{1000 * timings[k]:.2f}' for k in timings], f'{err4:.2e}', f'{err2:.2e}'])
        errors[name] = {'seconds': timings, 'four_loop_error': err4, 'two_loop_error': err2}
    METRICS['convolution'] = {'shape': list(portrait.shape), 'kernels': errors, 'repeats': 3}
    portrait_dx = f.convolve_two_loops(portrait, dx)
    portrait_dy = f.convolve_two_loops(portrait, dy)
    portrait_limit = derivative_display_limit(portrait_dx, portrait_dy)
    conv = panel('convolutions.jpg', [('Grayscale selfie', portrait),
        ('Dx (signed; gray = zero)', portrait_dx, 'derivative'),
        ('Dy (signed; gray = zero)', portrait_dy, 'derivative'),
        ('9 x 9 box (zero padding)', f.convolve_two_loops(portrait, box)),
        ('|Dx| (edge strength; black = zero)', portrait_dx, 'strength'),
        ('|Dy| (edge strength; black = zero)', portrait_dy, 'strength')],
        columns=3, limits=portrait_limit)
    code = '\n\n'.join([inspect.getsource(f.convolve_four_loops), inspect.getsource(f.convolve_two_loops)])
    # Include the padding helper as well so the snippets can be followed independently.
    helpers = ['_image', '_convolution_inputs']
    if helpers:
        code = '\n\n'.join(inspect.getsource(getattr(f, name)) for name in helpers) + '\n\n' + code
    section('convolution', 'Part 1.1', 'Convolution, one pixel at a time.', [
        f'The input is my Project 0 selfie, converted with luminance weights (0.2126, 0.7152, 0.0722) and resized to {portrait.shape[1]} × {portrait.shape[0]} pixels. Both implementations use NumPy only, flip the kernel along both axes, and return an image with the original shape.',
        'Zero padding treats every sample outside the image as black. To match SciPy’s <code>same</code> crop, a kernel of length k receives k // 2 pixels of padding before the image and (k − 1) // 2 after it. This asymmetry matters for the two-tap derivative filters. The dark frame after box filtering and the strong left/top derivative response are consequences of the boundary rule.',
        'The four-loop version iterates over output rows, output columns, kernel rows, and kernel columns. The two-loop version sums an entire NumPy window at each output location. Both require O(HWkhkw) arithmetic, but NumPy removes two levels of Python loop overhead. This is faster for the 9 × 9 box; for the tiny two-tap derivatives, repeatedly calling NumPy costs more than the short inner loops. Timings below are medians of three local runs, in milliseconds; they describe this machine and image size.'],
        [figure(conv, f'Selfie and box-filtered result, with signed grayscale Dx/Dy (neutral gray = zero, darker = negative, lighter = positive) and absolute derivative views |Dx|/|Dy| (black = zero). Both directions share a display limit of {portrait_limit:.3f}, the 99th percentile of their combined interior absolute values. Stronger responses saturate only in the display; the signed arrays and measured errors are unchanged. The artificial top/left padding edges are excluded only when choosing display contrast.')],
        table={'headers': ['Kernel', '4 loops (ms)', '2 loops (ms)', 'SciPy (ms)', '4-loop max error', '2-loop max error'], 'rows': rows},
        code='import numpy as np\n\n' + code + '\n\nbox = np.ones((9, 9)) / 81\nDx = np.array([[1., -1.]])\nDy = Dx.T')

    camera = load('cameraman.png', gray=True)
    gradients = f.finite_difference(camera, boundary='symm')
    raw_t = .12
    camera_limit = derivative_display_limit(gradients['dx'], gradients['dy'])
    raw = panel('finite-differences.jpg', [('Cameraman', camera),
        ('Dx (signed; gray = zero)', gradients['dx'], 'derivative'),
        ('Dy (signed; gray = zero)', gradients['dy'], 'derivative'),
        ('Gradient magnitude (original scale)', gradients['magnitude']),
        ('|Dx| (edge strength; black = zero)', gradients['dx'], 'strength'),
        ('|Dy| (edge strength; black = zero)', gradients['dy'], 'strength')],
        columns=3, limits=camera_limit)
    sweep = panel('edge-thresholds.jpg', [(f'Threshold {t:.2f}' + (' (selected)' if t == raw_t else ''),
        gradients['magnitude'] > t) for t in [.06, .12, .20]])
    METRICS['derivative_display'] = {'percentile': 99, 'selfie_shared_limit': portrait_limit,
        'cameraman_shared_limit': camera_limit, 'signed_zero': 'neutral gray',
        'absolute_zero': 'black', 'calculation_arrays_modified': False}
    section('finite-differences', 'Part 1.2', 'Edges begin with differences.', [
        'Convolving with Dx = [1, −1] measures horizontal changes, and Dy = Dxᵀ measures vertical changes. The gradient magnitude is √(Ix² + Iy²). Derivatives remain signed floating-point arrays until visualization. From this section onward, symmetric reflection is the usual boundary rule, avoiding artificial edges against a black image border.',
        'With intensities scaled to [0, 1], I selected a raw magnitude threshold of 0.12. The 0.06 trial retains substantially more ground texture; 0.20 removes more of the weaker scene structure. A single global threshold cannot keep every faint edge while removing all texture. The displayed comparison makes that tradeoff visible.'],
        [figure(raw, f'Cameraman signed grayscale derivatives (neutral gray = zero) and absolute derivative views |Dx|/|Dy| (black = zero). Dx and Dy share the same 99th-percentile display limit, {camera_limit:.3f}; stronger responses saturate only in the visualization. The gradient magnitude remains on the original [0, 1] intensity scale, and thresholds use the original floating-point values.'),
         figure(sweep, 'Binary edge maps from the original gradient magnitude. The middle result, threshold 0.12, is the selected edge image.')])

    sigma, size, smooth_t = 1.4, 11, .045
    g = f.gaussian_kernel(sigma, size)
    blurred = f.filter_image(camera, g, boundary='fill')
    sx = convolve2d(blurred, dx, mode='same', boundary='fill')
    sy = convolve2d(blurred, dy, mode='same', boundary='fill')
    dogx = convolve2d(g, dx, mode='full')
    dogy = convolve2d(g, dy, mode='full')
    directx = convolve2d(camera, dogx, mode='same', boundary='fill')
    directy = convolve2d(camera, dogy, mode='same', boundary='fill')
    # Intermediate 'same' cropping can lose samples used by a later convolution.
    margin = size // 2 + 1
    interior = (slice(margin, -margin),) * 2
    error = max(float(np.max(np.abs((sx-directx)[interior]))), float(np.max(np.abs((sy-directy)[interior]))))
    border_error = max(float(np.max(np.abs(sx-directx))), float(np.max(np.abs(sy-directy))))
    magnitude = np.hypot(sx, sy)
    # Display the interior result with reflected boundaries, so a black frame does not become an edge.
    smooth = f.finite_difference(f.gaussian_blur(camera, sigma, size), boundary='symm')
    dogfig = panel('dog-filters.jpg', [('Gaussian, sigma = 1.4 (scaled for display)', g / g.max()),
        ('G * Dx, 11 x 12', dogx, 'signed'), ('G * Dy, 12 x 11', dogy, 'signed')])
    smoothfig = panel('dog-edges.jpg', [('Gaussian-smoothed image', f.gaussian_blur(camera, sigma, size)),
        ('Smoothed magnitude (same scale)', smooth['magnitude']),
        (f'Smoothed edges > {smooth_t}', smooth['magnitude'] > smooth_t),
        ('Raw edges > 0.12', gradients['magnitude'] > raw_t),
        ('Sequential magnitude (zero boundary)', magnitude),
        ('Single DoG magnitude (zero boundary)', np.hypot(directx, directy))], columns=3)
    METRICS['dog'] = {'sigma': sigma, 'size': size, 'interior_max_abs_error': error,
                      'full_frame_max_abs_error': border_error, 'raw_threshold': raw_t, 'smooth_threshold': smooth_t}
    section('dog', 'Part 1.3', 'Smooth first. Then differentiate.', [
        'I form an 11 × 11 Gaussian with σ = 1.4 using <code>cv2.getGaussianKernel</code> and its outer product. Smoothing suppresses rapid intensity fluctuations, so the gradient map contains fewer small responses in the grass and background. Boundaries become wider and their peak magnitudes decrease; a lower threshold of 0.045 preserves useful structure.',
        'The derivative kernels are G * Dx and G * Dy, computed with <code>full</code> convolution so no filter coefficients are lost. Associativity gives (I * G) * D = I * (G * D) on an unbounded image. The kernels have shapes 11 × 12 and 12 × 11, and their signed lobes are visible below.',
        f'With the same zero-boundary convention, the maximum absolute sequential-versus-direct error on the valid interior is <strong>{error:.2e}</strong>. Over the complete frame it is {border_error:.2e}: cropping the intermediate blurred image to <code>same</code> discards samples needed at the border. The equality check therefore excludes a conservative 6-pixel margin; the reflected-boundary edge comparison is shown separately.'],
        [figure(dogfig, 'Gaussian and derivative-of-Gaussian kernels; only the Gaussian display is rescaled.'),
         figure(smoothfig, 'Raw versus smoothed edges and the two implementations of the Gaussian derivative.')])
    hsv = f.gradient_orientation_hsv(smooth['dx'], smooth['dy'])
    rgb = f.hsv_to_rgb(hsv)
    orient = panel('orientation.jpg', [('Smoothed cameraman', f.gaussian_blur(camera, sigma, size)),
        ('Hue = directed gradient angle', rgb), ('Magnitude', smooth['magnitude'])])
    save_image('orientation-hero.jpg', rgb)
    section('orientation', 'Bells & whistles', 'Give direction a color.', [
        'Hue encodes the directed gradient angle over one full turn, saturation is one, and value is normalized gradient magnitude. Dark pixels therefore have weak or absent gradients. Image coordinates have x pointing right and y pointing down.',
        'The implementation avoids built-in angle functions. It approximates arctangent on the ratio of the smaller absolute component to the larger, then restores the octant and quadrant from the component signs. This handles vertical gradients without division by zero. The approximation and numerical angular-error check are documented in the implementation and tests.'],
        [figure(orient, 'Gradient orientation in HSV, converted to RGB for display. Opposite gradient directions receive different hues.')])


def sharpening():
    figures = []
    for name, title in [('taj.jpg', 'Taj Mahal'), ('architecture.jpg', 'My Project 0 architecture photo')]:
        image = load(name, max_size=480)
        result = f.unsharp_mask(image, sigma=1.5, amount=1.5)
        slug = 'taj' if name.startswith('taj') else 'architecture'
        fig = panel(f'sharpen-{slug}.jpg', [('Original', image), ('Gaussian blur, sigma = 1.5', result['blurred']),
            ('High frequencies (neutral gray = 0)', result['high_frequency'], 'signed'),
            ('Unsharp: alpha = 0.5', f.unsharp_mask(image, sigma=1.5, amount=.5)['sharpened']),
            ('Unsharp: alpha = 1.5', result['sharpened']),
            ('Unsharp: alpha = 3', f.unsharp_mask(image, sigma=1.5, amount=3)['sharpened'])])
        figures.append(figure(fig, title + ': low and high frequencies, then three sharpening amounts. Only display copies are clipped to [0, 1].'))
        METRICS[f'unsharp_{slug}'] = {'max_single_kernel_error': float(np.max(np.abs(result['sharpened'] - result['single_convolution']))),
            'clipped_fraction_alpha_1_5': float(np.mean((result['sharpened'] < 0) | (result['sharpened'] > 1)))}
    original = load('architecture.jpg', max_size=480)
    blurred = f.gaussian_blur(original, sigma=2.)
    recovered = f.unsharp_mask(blurred, sigma=2., amount=1.5)['sharpened']
    mse_blur = float(np.mean((original-blurred)**2))
    mse_recovered = float(np.mean((original-np.clip(recovered, 0, 1))**2))
    METRICS['blur_resharpen'] = {'blurred_mse': mse_blur, 'resharpened_mse': mse_recovered}
    figures.append(figure(panel('blur-resharpen.jpg', [('Sharp original', original), ('Blurred, sigma = 2', blurred),
        ('Resharpened, alpha = 1.5', recovered)]), 'Controlled evaluation: start with a sharp photograph, blur it, then sharpen that blurred image.'))
    section('sharpening', 'Part 2.1', 'Turn up the high frequencies.', [
        'Gaussian blur gives the low frequencies L = G * I. The residual H = I − L contains high-frequency structure. Unsharp masking adds α times that residual: S = I + αH = ((1 + α)δ − αG) * I. The impulse δ is one at the kernel center and zero elsewhere. I implemented both the residual formulation and the single unsharp convolution.',
        f'The two implementations agree to {max(METRICS["unsharp_taj"]["max_single_kernel_error"], METRICS["unsharp_architecture"]["max_single_kernel_error"]):.2e} maximum absolute error on these examples. Higher α makes architectural lines and surface detail stronger, but also exaggerates halos, compression artifacts, and overshoot. The α = 3 example makes that cost visible.',
        f'For the controlled blur-and-resharpen test, mean squared error against the sharp original changes from {mse_blur:.6f} after blurring to {mse_recovered:.6f} after sharpening and display clipping. Edge contrast can improve, but the original fine detail is not fully recovered: frequencies attenuated by the blur cannot be recreated simply by boosting the remaining residual.'], figures)


def warp_points(image, source_points, destination_points, shape):
    """Unique orientation-preserving similarity mapping two points (x,y)."""
    p, q = np.asarray(source_points, float), np.asarray(destination_points, float)
    v, w = p[1] - p[0], q[1] - q[0]
    denom = float(v @ v)
    if denom == 0:
        raise ValueError('Alignment landmarks must be distinct.')
    a = float(v @ w) / denom
    b = float(v[0] * w[1] - v[1] * w[0]) / denom
    linear = np.array([[a, -b], [b, a]])
    matrix = np.column_stack([linear, q[0] - linear @ p[0]])
    h, width = shape
    result = cv2.warpAffine(image, matrix, (width, h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT)
    support = cv2.warpAffine(np.ones(image.shape[:2]), matrix, (width, h), flags=cv2.INTER_LINEAR)
    return result, support > .999, matrix


def largest_rectangle(valid):
    """Largest all-valid rectangle, so alignment introduces no padded image content."""
    heights = np.zeros(valid.shape[1], dtype=int)
    best, rectangle = 0, None
    for y, row in enumerate(valid):
        heights = np.where(row, heights + 1, 0)
        stack = []
        for x, height in enumerate(np.append(heights, 0)):
            start = x
            while stack and stack[-1][1] > height:
                left, old_height = stack.pop()
                area = (x-left) * old_height
                if area > best:
                    best, rectangle = area, (y-old_height+1, y+1, left, x)
                start = left
            if not stack or stack[-1][1] < height:
                stack.append((start, height))
    if rectangle is None:
        raise ValueError('The aligned images have no common support.')
    top, bottom, left, right = rectangle
    return (slice(top, bottom), slice(left, right)), list(map(int, rectangle))


def align_faces(low_name, low_points, high_name, high_points, shape=(448, 384)):
    # Landmarks refer to the saved originals, so load without resizing.
    low_original, high_original = load(low_name, 2000), load(high_name, 2000)
    target = [(144, 176), (240, 176)]
    low, ml, matrix_l = warp_points(low_original, low_points, target, shape)
    high, mh, matrix_h = warp_points(high_original, high_points, target, shape)
    region, bounds = largest_rectangle(ml & mh)
    return low_original, high_original, low[region], high[region], {
        'low_points_xy': low_points, 'high_points_xy': high_points, 'target_points_xy': target,
        'low_transform': matrix_l.tolist(), 'high_transform': matrix_h.tolist(),
        'common_crop_top_bottom_left_right': bounds}


def hybrids():
    derek_points, cat_points = [(292, 337), (430, 324)], [(430, 205), (534, 260)]
    orig_l, orig_h, low, high, alignment = align_faces('derek.jpg', derek_points, 'nutmeg.jpg', cat_points)
    gray_l, gray_h = grayscale(low), grayscale(high)
    sigma_l, sigma_h = 6., 2.5
    result = f.hybrid_image(gray_l, gray_h, sigma_l, sigma_h)
    METRICS['hybrids'] = {'derek_nutmeg': {'sigma_low': sigma_l, 'sigma_high': sigma_h,
        'high_weight': 1., 'alignment': alignment}}
    stages = panel('hybrid-derek-process.jpg', [('Original Derek', orig_l), ('Original Nutmeg', orig_h),
        ('Aligned Derek', gray_l), ('Aligned Nutmeg', gray_h), ('Low-pass Derek, sigma = 6', result['low']),
        ('High-pass Nutmeg, sigma = 2.5', result['high'], 'signed')], columns=3)
    spectra = [(name, f.fft_log_magnitude(a), 'spectrum') for name, a in [
        ('Aligned Derek', gray_l), ('Aligned Nutmeg', gray_h), ('Low-pass Derek', result['low']),
        ('High-pass Nutmeg', result['high']), ('Hybrid (before clipping)', result['hybrid'])]]
    bound = (min(float(a.min()) for _, a, _ in spectra), max(float(a.max()) for _, a, _ in spectra))
    fourier = panel('hybrid-fourier.jpg', spectra, columns=3, limits=bound)
    save_image('hybrid-derek.jpg', result['hybrid'])
    # A small image approximates the loss of high-frequency detail with viewing distance.
    small = cv2.resize(result['hybrid'], None, fx=.2, fy=.2, interpolation=cv2.INTER_AREA)
    near_far = panel('hybrid-derek-scales.jpg', [('Hybrid at full resolution', result['hybrid']),
        ('Area-averaged to 20%, enlarged for comparison', cv2.resize(small, (result['hybrid'].shape[1], result['hybrid'].shape[0]), interpolation=cv2.INTER_NEAREST))], columns=2)
    trials = panel('hybrid-cutoff-sweep.jpg', [(f'Low sigma {sl:g}; high sigma {sh:g}',
        f.hybrid_image(gray_l, gray_h, sl, sh)['hybrid']) for sl, sh in [(3., 1.), (6., 2.5), (10., 5.)]])
    fc_low = np.sqrt(np.log(2)) / (2 * np.pi * sigma_l)
    fc_high = np.sqrt(np.log(2)) / (2 * np.pi * sigma_h)
    section('hybrids', 'Part 2.2', 'Two subjects. Two viewing distances.', [
        'A hybrid adds a low-pass image to a zero-mean high-pass residual from a second image. Here Derek supplies the low frequencies and Nutmeg supplies the high frequencies: H = GσL * Derek + (Nutmeg − GσH * Nutmeg). No absolute value is taken, and no intermediate clipping is used.',
        'I manually selected two eye centers per image, solved a similarity transform (uniform scale, rotation, translation), and mapped both eye pairs to (144, 176) and (240, 176). Derek’s original points are (292, 337), (430, 324); Nutmeg’s are (430, 205), (534, 260). I then keep the largest rectangle valid in both transformed images. This prevents zero-filled alignment borders from entering the hybrid.',
        f'The selected Gaussian widths are σL = 6 and σH = 2.5 pixels at the aligned working resolution. For an ideal continuous Gaussian, the corresponding low-pass −3 dB radii are approximately {fc_low:.4f} and {fc_high:.4f} cycles/pixel. These characterize the two Gaussian kernels; the high-pass is their complement, not a hard frequency cutoff. The sweep shows why the widths matter: too little smoothing leaves both faces visible, while a wide high-pass retains more distracting large-scale structure.',
        'The spectra use log(1 + |fftshift(fft2(I))|), a finite version of the assignment’s log magnitude. All five panels share one display scale. Low-pass filtering concentrates energy near the center; subtracting the blur suppresses DC and emphasizes higher frequencies. The hybrid contains both. Bright horizontal/vertical lines also reflect finite image boundaries, not just subject detail.'],
        [figure(stages, 'Originals, aligned inputs, and separated frequency components.'), figure(fourier, 'Frequency analysis of the aligned inputs, filtered components, and the unclipped hybrid; one shared color scale.'),
         figure(near_far, 'Near/far comparison. The second panel explicitly removes detail by area downsampling; enlarge the standalone hybrid to inspect the near view.'),
         figure(trials, 'Three tested low/high Gaussian width pairs, with the middle pair selected.')])

    # First selected pair uses the user's earlier selfie with the course cat.
    pl, ph, low_p, high_p, alignment_p = align_faces('portrait.jpg', [(280, 530), (650, 547)], 'nutmeg.jpg', cat_points)
    portrait_hybrid = f.hybrid_image(grayscale(low_p), grayscale(high_p), 5., 2.)
    custom1 = panel('hybrid-selfie-cat.jpg', [('My original selfie', pl), ('Original Nutmeg', ph),
        ('Selfie (low) + cat (high)', portrait_hybrid['hybrid'])])
    # Second selected pair aligns circular silhouettes, instead of facial landmarks.
    orange, moon = load('orange.jpg', 2000), load('full_moon.jpg', 2000)
    mh, mw = moon.shape[:2]
    moon_aligned, _, moon_matrix = warp_points(moon, [(mw * .072, mh * .5), (mw * .928, mh * .5)],
                                             [(36, 274), (464, 274)], orange.shape[:2])
    fruit_hybrid = f.hybrid_image(orange, np.repeat(grayscale(moon_aligned)[..., None], 3, axis=2), 5., 2.5, high_weight=1.2)
    custom2 = panel('hybrid-orange-moon.jpg', [('Original orange', orange), ('Original Moon (NASA)', moon),
        ('Orange (low) + Moon (high)', fruit_hybrid['hybrid'])])
    METRICS['hybrids'].update({'selfie_cat': {'sigma_low': 5., 'sigma_high': 2., 'alignment': alignment_p},
        'orange_moon': {'sigma_low': 5., 'sigma_high': 2.5, 'high_weight': 1.2, 'moon_transform': moon_matrix.tolist()}})
    section('custom-hybrids', 'Part 2.2 / selected pairs', 'From a selfie to a cat. From fruit to a moon.', [
        'The selfie/cat pair uses my Project 0 portrait for low frequencies and Nutmeg’s whiskers and fur for high frequencies. Eye alignment helps the features group together, although the round glasses remain a competing cue. Its Gaussian widths are σL = 5 and σH = 2 pixels.',
        'The second pair combines the supplied orange with a NASA Scientific Visualization Studio full-Moon rendering based on lunar data. I align the left and right lunar limb to (36, 274) and (464, 274) in the 512 × 512 orange image. The orange supplies low-frequency color (σL = 5), while lunar texture supplies a grayscale high-pass (σH = 2.5, gain 1.2). This is a texture-change example: their silhouettes are similar, so the perceptual change is subtler than the face/cat pair. Both source images are credited references, not photographs I took.'],
        [figure(custom1, 'Custom pair 1: my selfie and Nutmeg.'), figure(custom2, 'Custom pair 2: an orange with lunar texture.')])
    gray_low = np.repeat(grayscale(low)[..., None], 3, axis=2)
    gray_high = np.repeat(grayscale(high)[..., None], 3, axis=2)
    colors = panel('hybrid-color.jpg', [('Color only in low frequencies', f.hybrid_image(low, gray_high, 6., 2.5)['hybrid']),
        ('Color only in high frequencies', f.hybrid_image(gray_low, high, 6., 2.5)['hybrid']),
        ('Color in both components', f.hybrid_image(low, high, 6., 2.5)['hybrid'])])
    section('hybrid-color', 'Bells & whistles', 'Which frequencies should carry color?', [
        'I compare low-only color, high-only color, and color in both components with identical alignment and filter widths. Color in the low-frequency component gives the distant interpretation a stable broad color cue. High-frequency color mostly appears around edges; using both can introduce distracting local color fringes. For the orange/Moon hybrid I therefore keep color in the orange’s low frequencies and use grayscale lunar detail. These preferences depend on the image pair.'],
        [figure(colors, 'Controlled color comparison on the Derek/Nutmeg hybrid, with identical parameters.')])


def stack_figure(name, stack, title, laplacian=False):
    items = [(f'{title} level {i}' + (' (residual)' if laplacian and i == len(stack)-1 else ''),
              a, 'signed' if laplacian and i < len(stack)-1 else 'image') for i, a in enumerate(stack)]
    return panel(name, items, columns=3)


def blend_process(name, result):
    items = []
    # Four rows x three columns recreate the textbook's (a) through (l) arrangement.
    for row, level in enumerate([0, 2, 4]):
        # Give faint high-frequency bands visible contrast while keeping the
        # source contributions and their sum on the same scale within each row.
        bound = max(float(np.max(np.abs(result[key][level])))
                    for key in ['weighted_a', 'weighted_b', 'blended_stack']) or 1
        for column, key in enumerate(['weighted_a', 'weighted_b', 'blended_stack']):
            label = chr(ord('a') + row*3 + column)
            items.append((f'({label}) ' + ['Masked A', 'Masked B', 'Sum'][column]
                          + f', band {level}\nDisplay range: +/- {bound:.3f}',
                          .5 + result[key][level] / (2 * bound), 'image'))
    items.extend([('(j) Sum of masked A bands', result['weighted_a'].sum(axis=0)),
                  ('(k) Sum of masked B bands', result['weighted_b'].sum(axis=0)),
                  ('(l) Reconstructed blend', result['blended'])])
    return panel(name, items, columns=3)


def blending():
    apple, orange = load('apple.jpg'), load('orange.jpg')
    if apple.shape != orange.shape:
        raise ValueError('Expected supplied apple and orange to have equal dimensions.')
    mask = np.zeros(apple.shape[:2]); mask[:, :mask.shape[1]//2] = 1
    result = f.multiresolution_blend(apple, orange, mask, levels=6, sigma=2.)
    reconstruct_a = float(np.max(np.abs(result['laplacian_a'].sum(axis=0)-apple)))
    reconstruct_b = float(np.max(np.abs(result['laplacian_b'].sum(axis=0)-orange)))
    METRICS['stacks'] = {'levels': 6, 'incremental_sigmas': [2, 4, 8, 16, 32],
                         'apple_reconstruction_error': reconstruct_a, 'orange_reconstruction_error': reconstruct_b}
    figures = [figure(stack_figure('apple-gaussian.jpg', result['gaussian_a'], 'Apple Gaussian'), 'Apple Gaussian stack; all six levels retain the original resolution.'),
        figure(stack_figure('apple-laplacian.jpg', result['laplacian_a'], 'Apple Laplacian', True), 'Apple Laplacian stack. Detail bands use neutral gray for zero, with each band independently scaled to reveal its structure; the final level is the low-frequency residual.'),
        figure(stack_figure('orange-gaussian.jpg', result['gaussian_b'], 'Orange Gaussian'), 'Orange Gaussian stack.'),
        figure(stack_figure('orange-laplacian.jpg', result['laplacian_b'], 'Orange Laplacian', True), 'Orange Laplacian stack, displayed using the same conventions as the apple.'),
        figure(stack_figure('mask-gaussian.jpg', result['gaussian_mask'], 'Mask Gaussian'), 'The binary left/right mask becomes progressively smoother at coarser levels.'),
        figure(blend_process('oraple-process.jpg', result), 'Figure 3.42 (a)–(l): twelve-panel Oraple decomposition for Part 2.3. Each detail row uses its own labeled symmetric display range, shared by masked apple, masked orange, and their sum; neutral gray means zero. The last row sums all six bands, including the coarse residual, on the original intensity scale.')]
    section('stacks', 'Part 2.3', 'Separate detail from structure.', [
        'These are stacks, so every level has exactly the same height and width. G₀ is the original image. Each next level blurs the preceding one with an incrementally wider Gaussian: σ = 2, 4, 8, 16, 32. The effective blur is cumulative: σeff² is the sum of the preceding incremental variances. No built-in pyramid functions or downsampling are used.',
        'For levels 0 through 4, Lᵢ = Gᵢ − Gᵢ₊₁; the sixth level is the residual L₅ = G₅. Summing every Laplacian level telescopes back to the original. The residual is essential: omitting it removes the broad structure and mean brightness.',
        f'Reconstruction maximum absolute errors are {reconstruct_a:.2e} for the apple and {reconstruct_b:.2e} for the orange. The mask uses the same Gaussian schedule as the image stacks, so large-scale color changes blend across a wider transition than fine details.',
        'The final figure recreates Figure 3.42 (a)–(l): three representative Laplacian bands (0, 2, 4), each shown as masked apple, masked orange, and their sum, followed by the sums of all six masked bands and the reconstructed Oraple. Detail rows are independently contrast-scaled to expose faint high-frequency structure; values are comparable across the three columns of a row, but not across rows. Part 2.4 applies this construction to compare blending methods and create custom composites.'], figures)
    save_image('oraple.jpg', result['blended'])
    blend_fig = panel('oraple-comparison.jpg', [('Apple', apple), ('Orange', orange), ('Binary seam mask', mask),
        ('Hard cut', mask[..., None]*apple + (1-mask[..., None])*orange),
        ('One-scale feather (sigma = 16)', (lambda m: m[...,None]*apple + (1-m[...,None])*orange)(f.gaussian_blur(mask,16))),
        ('Multiresolution oraple', result['blended'])])
    section('blending', 'Part 2.4', 'A different seam at every scale.', [
        'For each band, Bᵢ = MᵢLᵢ(A) + (1 − Mᵢ)Lᵢ(B), where Mᵢ is the Gaussian mask stack. The final image is the sum of all blended bands, including the blended coarse residual. Computation happens independently in all three RGB channels with one shared mask.',
        'A hard cut exposes a narrow color discontinuity. A single feathered mask softens it but also double-exposes fine structures across the full feather width. Multiresolution blending keeps the fine-scale transition narrow and smooths broad changes over a wider region. It does not geometrically align differently shaped objects.',
        'The full (a)–(l) Oraple band decomposition is shown in <a href="#stacks">Part 2.3: Gaussian and Laplacian stacks</a>. Here the final reconstruction is compared with a hard cut and a single feathered mask.'],
        [figure(blend_fig, 'Apple/orange inputs, the mask, and hard-cut, single-scale, and multiresolution comparisons.')])

    astronaut = load('astronaut.jpg')
    portrait = load('portrait.jpg', 2000)
    face, valid, matrix = warp_points(portrait, [(280, 530), (650, 547)], [(202, 101), (246, 103)], astronaut.shape[:2])
    y, x = np.indices(astronaut.shape[:2])
    face_mask = (((x-222)/46)**2 + ((y-125)/62)**2 <= 1).astype(float) * valid
    face_result = f.multiresolution_blend(face, astronaut, face_mask, levels=6, sigma=1.5)
    face_hard = face_mask[...,None]*face + (1-face_mask[...,None])*astronaut
    face_fig = panel('blend-space-selfie.jpg', [('Original selfie', portrait), ('NASA astronaut photograph', astronaut),
        ('Ellipse mask', face_mask), ('Aligned source within mask', face * face_mask[...,None]),
        ('Hard paste', face_hard), ('Multiresolution blend', face_result['blended'])])
    save_image('space-selfie.jpg', face_result['blended'])
    architecture = load('architecture.jpg')
    lunar = load('full_moon.jpg', 2000)
    h,w = architecture.shape[:2]; ly,lx = lunar.shape[:2]
    center = (.81*w, .105*h); radius = .088*w
    moon_layer, valid_moon, moon_matrix = warp_points(lunar, [(lx*.072, ly*.5),(lx*.928,ly*.5)],
        [(center[0]-radius,center[1]),(center[0]+radius,center[1])], (h,w))
    yy,xx = np.indices((h,w))
    moon_mask = (((xx-center[0])**2 + (yy-center[1])**2) <= (radius*.98)**2).astype(float)*valid_moon
    lunar_result = f.multiresolution_blend(moon_layer, architecture, moon_mask, levels=6, sigma=1.)
    moon_fig = panel('blend-campus-moon.jpg', [('NASA Moon', lunar), ('My campus photograph', architecture),
        ('Circular mask', moon_mask), ('Hard paste', moon_mask[...,None]*moon_layer+(1-moon_mask[...,None])*architecture),
        ('Color multiresolution blend', lunar_result['blended']),
        ('Grayscale comparison', grayscale(lunar_result['blended']))])
    METRICS['custom_blends'] = {'space_selfie': {'levels':6,'sigma':1.5,'transform':matrix.tolist(),
        'mask':'ellipse center=(222,125), radii=(46,62), restricted to valid source'},
        'campus_moon': {'levels':6,'sigma':1.,'transform':moon_matrix.tolist(),
        'mask_center_xy': list(center), 'mask_radius': radius*.98}}
    section('custom-blends', 'Part 2.4 / two irregular masks', 'A space selfie and a moon over campus.', [
        'Both additional examples use curved masks rather than straight seams. In the space-selfie composite, I align my portrait’s eye centers with the astronaut photograph and use an ellipse centered on the face. Six stack levels with initial σ = 1.5 blend the face into the destination. This is an explicitly edited composite using a NASA source photograph.',
        'For the campus composite, I position the lunar disk in the sky of my Project 0 architecture photograph and use a circular mask. Six levels with initial σ = 1 give a softer transition into the blue sky. The hard paste and grayscale comparison show what the stack and RGB color each contribute. This is a playful composite, not a photograph of an actual Moon sighting.',
        'Color helps retain the orange spacesuit and blue campus sky, but RGB blending can carry broad source color across a boundary. The mask does not solve lighting differences, facial geometry, or photographic realism. The following masked-band visualization exposes how the face and destination contribute at each scale.'],
        [figure(face_fig, 'Irregular blend 1: ellipse mask, hard paste, and color multiresolution space-selfie composite.'),
         figure(moon_fig, 'Irregular blend 2: circular Moon mask in the campus sky, plus a grayscale comparison.'),
         figure(blend_process('space-selfie-process.jpg', face_result), 'Favorite custom blend: masked source bands, masked destination bands, and their reconstruction. Each detail row shares its labeled symmetric display range; neutral gray means zero. The final row sums all six bands on the original intensity scale.')])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--only', choices=['filters', 'frequencies'], help='Generate a partial report for iteration')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    SECTIONS.clear(); METRICS.clear()
    if args.only != 'frequencies':
        print('Part 1: convolution, edges, DoG, orientation', flush=True)
        part1()
    if args.only != 'filters':
        print('Part 2.1: sharpening', flush=True)
        sharpening()
        print('Part 2.2: aligned hybrids and Fourier analysis', flush=True)
        hybrids()
        print('Part 2.3 / 2.4: stacks and multiresolution blends', flush=True)
        blending()
    section('reflection', 'Reflection', 'The same filter, different roles.', [
        'The most useful connection in these experiments is that the Gaussian is not just a blur tool. Subtracting it isolates detail, differentiating it suppresses noisy edge responses, and repeating it creates the scales used for blending. The same low/high frequency split explains sharpening, hybrid perception, and smooth seams.',
        'The checks also show why implementation details matter: a flipped kernel changes derivative sign, an even-sized kernel changes the crop origin, and a missing residual changes the entire reconstruction. A convincing picture is useful evidence, but boundary checks and reconstruction identities make the result easier to trust.',
        'Results shown here are generated by the included Python code. My Project 0 photographs are reused alongside credited course, NASA, and scikit-image sources.'], [])
    METRICS['runtime'] = {'python': platform.python_version(), 'numpy': np.__version__, 'opencv': cv2.__version__,
                          'platform': platform.platform()}
    (OUT / 'metrics.json').write_text(json.dumps(METRICS, indent=2), encoding='utf-8')
    report = {'title': 'Fun with Filters and Frequencies', 'subtitle': 'Edges, hybrids, and seamless blends — experiments in how images change across scales.',
        'author': 'Ang Cheng Jun, Lucas', 'sections': SECTIONS,
        'stats': [{'value':'7', 'label':'Core assignment sections'}, {'value':'3', 'label':'Hybrid image pairs'},
                  {'value':'3', 'label':'Multiresolution blends'}, {'value':'6', 'label':'Levels per stack'}],
        'sources': [
            {'title':'CS180 Project 2 assignment', 'url':'https://cal-cs180.github.io/fa26/hw/proj2/index.html'},
            {'title':'Oliva, Torralba & Schyns — Hybrid Images (2006)', 'url':'https://pages.cs.wisc.edu/~dyer/cs534/papers/OlivaTorralb_Hybrid_Siggraph06.pdf'},
            {'title':'Burt & Adelson — A Multiresolution Spline (1983)', 'url':'https://www.cs.princeton.edu/courses/archive/fall05/cos429/papers/burt_adelson.pdf'},
            {'title':'Image credits and source links', 'url':'sources.html'}]}
    if (OUT / 'oraple.jpg').exists():
        report['hero'] = {'src':'oraple.jpg','alt':'An apple and orange blended at multiple scales','caption':'An oraple, built from six frequency bands.'}
    if any(item['id'] == 'hybrids' for item in SECTIONS):
        report['hybrid_demo'] = {'src':'hybrid-derek.jpg', 'alt':'Derek and Nutmeg hybrid at adjustable display size'}
    (OUT / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'Wrote {len(SECTIONS)} report sections and measurements to {OUT}', flush=True)


if __name__ == '__main__':
    main()
