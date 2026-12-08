"""Build a clean teaching notebook; --check executes it with the current Python."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import textwrap
from time import perf_counter

import nbformat


ROOT = Path(__file__).resolve().parent


def notebook():
    cells = []

    def md(source):
        cells.append(nbformat.v4.new_markdown_cell(textwrap.dedent(source).strip()))

    def code(source):
        cells.append(nbformat.v4.new_code_cell(textwrap.dedent(source).strip()))

    md(r"""
    # Project 2: Fun with Filters and Frequencies

    This executable walkthrough follows Parts 1.1 through 2.4 of CS180 Project 2.
    Run all cells with the project requirements installed and the `data/` folder
    populated. The companion `main.py` produces the full experiment suite and
    `build_report.py` produces the submission webpage.

    Images enter as floating-point RGB or grayscale values in $[0,1]$.
    **Derivatives, high-frequency residuals, and Laplacian bands stay signed.**
    We clip only display copies, so negative values and sharpening overshoot
    remain available for subsequent arithmetic. The examples here are small
    enough to rerun interactively; report timing measurements use larger inputs.
    """)
    code("""
    from pathlib import Path
    from time import perf_counter
    import inspect
    import sys

    ROOT = Path.cwd()
    if not (ROOT / 'filters.py').exists() and (ROOT / 'Project 2' / 'filters.py').exists():
        ROOT = ROOT / 'Project 2'
    if not (ROOT / 'filters.py').exists():
        raise FileNotFoundError('Open this notebook from the Project 2 directory.')
    sys.path.insert(0, str(ROOT))

    import cv2
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.signal import convolve2d
    from IPython.display import display, Markdown, Image as NotebookImage
    import filters as f
    import main as project
    get_ipython().run_line_magic('matplotlib', 'inline')

    def derivative_display_bound(dx, dy):
        # Ignore the artificial top/left edge from zero padding when scaling.
        interior = np.concatenate([np.abs(dx[1:, 1:]).ravel(),
                                   np.abs(dy[1:, 1:]).ravel()])
        return max(float(np.percentile(interior, 99)), np.finfo(float).eps)

    def show(items, columns=3):
        rows = (len(items) + columns - 1) // columns
        fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3.4 * rows),
                                 squeeze=False)
        for ax, item in zip(axes.flat, items):
            title, data, *options = item
            kind = options[0] if options else 'image'
            if kind in ('signed_gray', 'derivative_magnitude'):
                bound = options[1]
                if kind == 'signed_gray':
                    plot = ax.imshow(data, cmap='gray', vmin=-bound, vmax=bound)
                else:
                    plot = ax.imshow(np.abs(data), cmap='gray', vmin=0, vmax=bound)
                fig.colorbar(plot, ax=ax, shrink=0.65)
            elif kind == 'signed':
                bound = (options[1] if len(options) > 1 else
                         max(float(np.max(np.abs(data))), np.finfo(float).eps))
                if data.ndim == 3:
                    ax.imshow(np.clip(0.5 + data / (2 * bound), 0, 1))
                else:
                    plot = ax.imshow(data, cmap='RdBu_r', vmin=-bound, vmax=bound)
                    fig.colorbar(plot, ax=ax, shrink=0.65)
            elif kind == 'spectrum':
                ax.imshow(data, cmap='magma')
            else:
                ax.imshow(np.clip(data, 0, 1), cmap='gray', vmin=0, vmax=1)
            ax.set_title(title)
            ax.axis('off')
        for ax in list(axes.flat)[len(items):]:
            ax.axis('off')
        fig.tight_layout()
        display(fig)
        plt.close(fig)

    CHECKS = {}
    print('Project directory:', ROOT)
    print('Core operations return signed float64 arrays.')
    """)

    md(r"""
    ## 1.1 Convolution from scratch

    For each output pixel, multiply a padded image window by the **flipped**
    kernel and add the products. Four loops visit every individual product;
    two loops let NumPy multiply and sum the entire window at once.

    Zero padding implements SciPy's `same` convention. For a kernel axis of
    length $k$, pad $k//2$ samples before the image and $(k-1)//2$ after it.
    The extra top/left sample for even kernels is important for $D_x=[1,-1]$.
    Here a 96-pixel selfie keeps the Python-loop demonstration quick.

    Signed derivative displays place zero at neutral gray, negative changes
    below gray, and positive changes above gray. Both directions share the
    99th percentile of their combined absolute interior values as a contrast
    bound, excluding the top/left padding edge. Stronger responses saturate
    **only in the display**. The additional $|D_x|$ and $|D_y|$ panels use
    that same bound and show edge strength against black.
    """)
    code("""
    # Inspect the NumPy-only padding and both actual loop implementations.
    print(inspect.getsource(f._convolution_inputs))
    print(inspect.getsource(f.convolve_four_loops))
    print(inspect.getsource(f.convolve_two_loops))
    """)
    code("""
    portrait = project.load('portrait.jpg', max_size=96, gray=True)
    box = np.ones((9, 9), dtype=float) / 81
    comparison = {}
    for name, operation in [('four loops', f.convolve_four_loops),
                            ('two loops', f.convolve_two_loops),
                            ('SciPy', lambda a, k: convolve2d(a, k, mode='same', boundary='fill'))]:
        start = perf_counter()
        comparison[name] = operation(portrait, box)
        print(f'{name:12s}: {(perf_counter() - start) * 1000:.2f} ms (one demonstration run)')
    for name in ['four loops', 'two loops']:
        error = float(np.max(np.abs(comparison[name] - comparison['SciPy'])))
        CHECKS['convolution_' + name] = error
        assert error < 1e-12
        print(f'{name} maximum absolute error: {error:.3e}')
    portrait_dx = f.convolve_two_loops(portrait, f.DX)
    portrait_dy = f.convolve_two_loops(portrait, f.DY)
    portrait_bound = derivative_display_bound(portrait_dx, portrait_dy)
    show([('Selfie', portrait), ('9 x 9 box', comparison['two loops']),
          ('Dx: signed', portrait_dx, 'signed_gray', portrait_bound),
          ('Dy: signed', portrait_dy, 'signed_gray', portrait_bound),
          ('|Dx|: edge strength', portrait_dx, 'derivative_magnitude', portrait_bound),
          ('|Dy|: edge strength', portrait_dy, 'derivative_magnitude', portrait_bound)])
    """)

    md(r"""
    ## 1.2 Finite differences

    The derivative images approximate horizontal and vertical changes.
    Their magnitude is $M=\sqrt{I_x^2+I_y^2}$. A threshold converts $M$ to
    a binary edge map. Compare several thresholds: lowering the threshold
    preserves faint edges and more ground texture; raising it removes both.

    Application filtering uses symmetric reflection at the image boundary,
    which avoids treating the frame as an edge against black. Magnitude panels
    use the fixed $[0,1]$ range. Signed derivatives use a shared symmetric
    grayscale bound selected as in Part 1.1, with neutral gray at zero;
    absolute derivatives use the same contrast bound with black at zero.
    This makes small gradients visible without changing any computed values.
    """)
    code("""
    camera = project.load('cameraman.png', max_size=256, gray=True)
    gradient = f.finite_difference(camera)
    camera_bound = derivative_display_bound(gradient['dx'], gradient['dy'])
    show([('Cameraman', camera),
          ('Dx: signed', gradient['dx'], 'signed_gray', camera_bound),
          ('Dy: signed', gradient['dy'], 'signed_gray', camera_bound),
          ('Magnitude', gradient['magnitude']),
          ('|Dx|: edge strength', gradient['dx'], 'derivative_magnitude', camera_bound),
          ('|Dy|: edge strength', gradient['dy'], 'derivative_magnitude', camera_bound),
          ('Threshold 0.08', gradient['magnitude'] > 0.08),
          ('Threshold 0.16', gradient['magnitude'] > 0.16)], columns=4)
    """)

    md(r"""
    ## 1.3 Derivatives of Gaussian

    Construct a two-dimensional Gaussian as the outer product of the vector
    returned by `cv2.getGaussianKernel` and its transpose. Smoothing suppresses
    high-frequency texture before differentiation. It also broadens edges and
    reduces their peaks, so the useful magnitude threshold changes.

    Associativity gives $(I*G)*D=I*(G*D)$. Construct $G*D$ using **full**
    convolution, preserving every coefficient. Sequential `same` operations
    crop the intermediate blurred image, so the two expressions can differ
    at the image boundary. The numerical comparison below uses zero fill and
    reports both full-frame and valid-interior errors honestly.
    """)
    code("""
    dog = f.dog_comparison(camera, sigma=1.4, size=11, boundary='fill')
    CHECKS['dog_interior_max_error'] = dog['interior_max_error']
    CHECKS['dog_full_max_error'] = dog['full_max_error']
    assert dog['interior_max_error'] < 1e-12
    print('Excluded border width:', dog['interior_margin'])
    print(f"Valid-interior error: {dog['interior_max_error']:.3e}")
    print(f"Full-frame error:     {dog['full_max_error']:.3e}")
    show([('Gaussian (display normalized)', dog['gaussian'] / dog['gaussian'].max()),
          ('G * Dx', dog['dog_x'], 'signed'), ('G * Dy', dog['dog_y'], 'signed'),
          ('Sequential magnitude', dog['sequential_magnitude']),
          ('Direct DoG magnitude', dog['direct_magnitude']),
          ('Dx boundary discrepancy', dog['sequential_dx'] - dog['direct_dx'], 'signed')])
    smooth = f.finite_difference(f.gaussian_blur(camera, 1.4, size=11))
    show([('Raw edges > 0.12', gradient['magnitude'] > 0.12),
          ('Smooth magnitude', smooth['magnitude']),
          ('Smooth edges > 0.045', smooth['magnitude'] > 0.045)])
    """)

    md(r"""
    ### Extension: orientation without an angle builtin

    Hue encodes directed orientation; value encodes gradient magnitude.
    The implementation reduces the ratio of gradient components to an octant,
    evaluates an 11-term arctangent Taylor series after range reduction, then
    explicitly restores the quadrant. The theoretical truncation error is
    below $7\times10^{-11}$ radians. No `atan`, `atan2`, or angle routine is
    called by the implementation. Because image $y$ increases downward, hue
    progresses clockwise. Pixels with zero gradient are black.
    """)
    code("""
    orientation = f.hsv_to_rgb(f.gradient_orientation_hsv(smooth['dx'], smooth['dy']))
    show([('Cameraman', camera), ('Gradient orientation', orientation)], columns=2)
    """)

    md(r"""
    ## 2.1 Unsharp masking

    Split $I$ into low frequencies $L=G*I$ and signed residual $H=I-L$.
    Sharpen by $S=I+\alpha H$. Rearranging gives a single convolution kernel
    $K=(1+\alpha)\delta-\alpha G$, where $\delta$ is the centered impulse.

    Compare the two implementations before clipping. Increasing $\alpha$
    increases edge contrast but can also amplify noise and introduce halos.
    A signed RGB residual is displayed around neutral gray, with its own
    symmetric scale, rather than clipping its negative half to black.
    """)
    code("""
    taj = project.load('taj.jpg', max_size=256)
    sharp = f.unsharp_mask(taj, sigma=1.5, amount=1.5)
    error = float(np.max(np.abs(sharp['sharpened'] - sharp['single_convolution'])))
    CHECKS['unsharp_single_kernel_error'] = error
    assert error < 1e-12
    print(f'Single-kernel equivalence error: {error:.3e}')
    print('Unclipped output range:', sharp['sharpened'].min(), sharp['sharpened'].max())
    show([('Taj Mahal', taj), ('Low frequencies', sharp['blurred']),
          ('High frequencies: signed', sharp['high_frequency'], 'signed'),
          ('alpha = 0.5', f.unsharp_mask(taj, 1.5, 0.5)['sharpened']),
          ('alpha = 1.5', sharp['sharpened']),
          ('alpha = 3', f.unsharp_mask(taj, 1.5, 3)['sharpened'])])
    """)
    code("""
    architecture = project.load('architecture.jpg', max_size=256)
    blurred = f.gaussian_blur(architecture, sigma=2)
    recovered = f.unsharp_mask(blurred, sigma=2, amount=1.5)['sharpened']
    show([('Sharp original', architecture), ('Deliberately blurred', blurred),
          ('Resharpened', recovered)])
    print('Blur MSE:', np.mean((architecture - blurred) ** 2))
    print('Resharpened display MSE:', np.mean((architecture - np.clip(recovered, 0, 1)) ** 2))
    # Stronger remaining edges cannot recreate all detail removed by blurring.
    """)

    md(r"""
    ## 2.2 Hybrid images and frequency analysis

    A hybrid combines low frequencies of one aligned image with high
    frequencies of another:
    $H=G_{\sigma_l}*A+(B-G_{\sigma_h}*B)$.
    At full size the high-frequency component is prominent; reducing the
    display size suppresses it and reveals the low-frequency component.

    The full report uses eye landmarks for Derek and Nutmeg and documents
    alignment for the custom pairs. This compact example uses the same helper
    and landmarks, then reduces the aligned images. Gaussian sigma is expressed in **pixels of
    the working image**, so changing its resolution changes the useful sigma.
    Fourier panels display $\log(1+|\operatorname{FFT}|)$ to avoid taking
    the logarithm of zero. The FFT is computed before clipping the hybrid.
    """)
    code("""
    # The eye coordinates refer to the supplied original image files.
    original_low, original_high, aligned_low, aligned_high, alignment = project.align_faces(
        'derek.jpg', [(292, 337), (430, 324)],
        'nutmeg.jpg', [(430, 205), (534, 260)])
    scale = 256 / max(aligned_low.shape[:2])
    low_source = project.grayscale(cv2.resize(aligned_low, None, fx=scale, fy=scale,
                                              interpolation=cv2.INTER_AREA))
    high_source = project.grayscale(cv2.resize(aligned_high, None, fx=scale, fy=scale,
                                               interpolation=cv2.INTER_AREA))
    print('Aligned image shape:', low_source.shape)
    print('Common valid crop:', alignment['common_crop_top_bottom_left_right'])
    hybrid = f.hybrid_image(low_source, high_source, sigma_low=4, sigma_high=2)
    near = hybrid['hybrid']
    far = cv2.resize(near, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    show([('Aligned low-frequency source', low_source),
          ('Aligned high-frequency source', high_source),
          ('Low-pass component', hybrid['low']),
          ('High-pass component: signed', hybrid['high'], 'signed'),
          ('Hybrid', near), ('Reduced hybrid', far)])
    show([(name, f.fft_log_magnitude(image), 'spectrum') for name, image in
          [('FFT: first input', low_source), ('FFT: second input', high_source),
           ('FFT: low-pass', hybrid['low']), ('FFT: high-pass', hybrid['high']),
           ('FFT: hybrid', near)]])
    """)

    md(r"""
    ## 2.3 Gaussian and Laplacian stacks

    Every level retains the original spatial dimensions. Level zero is the
    original image. Each next Gaussian level blurs its predecessor using
    sigma $2,4,8,16,32$; variances accumulate across levels. No downsampling
    or built-in pyramid operation is used.

    Laplacian level $L_k=G_k-G_{k+1}$ contains a frequency band. The final
    level stores the coarsest Gaussian residual. Adding **all** Laplacian
    levels telescopes exactly back to the input. Both fruit stacks are shown
    below. Each signed-band display has its own symmetric contrast scale,
    with zero at neutral gray; the stored values remain unchanged. Coarse
    residuals retain their original intensity scale.
    """)
    code("""
    apple = project.load('apple.jpg', max_size=256)
    orange = project.load('orange.jpg', max_size=256)
    orange = cv2.resize(orange, (apple.shape[1], apple.shape[0]), interpolation=cv2.INTER_AREA)
    mask = np.zeros(apple.shape[:2], dtype=float)
    mask[:, :mask.shape[1] // 2] = 1
    blend = f.multiresolution_blend(apple, orange, mask, levels=6, sigma=2)
    for name, source, suffix in [('Apple', apple, 'a'), ('Orange', orange, 'b')]:
        gaussian = blend['gaussian_' + suffix]
        laplacian = blend['laplacian_' + suffix]
        reconstruction_error = float(np.max(np.abs(laplacian.sum(axis=0) - source)))
        CHECKS[name.lower() + '_stack_reconstruction_error'] = reconstruction_error
        assert gaussian.shape == (6,) + source.shape
        assert reconstruction_error < 1e-12
        print(f'{name} Gaussian stack shape: {gaussian.shape}')
        print(f'{name} reconstruction error: {reconstruction_error:.3e}')
        show([(f'{name} Gaussian level {i}', level) for i, level in enumerate(gaussian)])
        show([(f'{name} Laplacian band {i}', laplacian[i], 'signed') for i in range(5)]
             + [(f'{name} coarse residual', laplacian[-1])])
    show([(f'Mask Gaussian level {i}', level)
          for i, level in enumerate(blend['gaussian_mask'])])
    """)
    md(r"""
    ### Oraple decomposition: Figure 3.42 (a)–(l)

    This twelve-panel construction belongs to Part 2.3. Its three columns
    show the masked apple, masked orange, and their sum. The first three rows
    show representative Laplacian bands 0, 2, and 4. Each row shares the
    symmetric display bound printed in its titles; neutral gray means zero.
    Contrast differs between rows to expose faint high-frequency detail, so
    brightness can be compared across a row, but not between rows.

    The bottom row sums **all six bands**, including the coarse residual,
    to show each fruit's full contribution and the reconstructed Oraple on
    the original intensity scale. The mask is one on the apple's left half
    and zero on the orange's right half; its Gaussian stack widens the
    transition at coarser levels. Part 2.4 explains the weighting formula.
    """)
    code("""
    decomposition = []
    keys = ['weighted_a', 'weighted_b', 'blended_stack']
    titles = ['Masked apple', 'Masked orange', 'Sum']
    for row, level in enumerate([0, 2, 4]):
        bound = max(max(float(np.max(np.abs(blend[key][level]))) for key in keys),
                    np.finfo(float).eps)
        for column, (key, title) in enumerate(zip(keys, titles)):
            label = chr(ord('a') + row * 3 + column)
            decomposition.append((f'({label}) {title}, L{level} (+/-{bound:.3f})',
                                  blend[key][level], 'signed', bound))
    decomposition.extend([
        ('(j) Sum of masked apple bands', blend['weighted_a'].sum(axis=0)),
        ('(k) Sum of masked orange bands', blend['weighted_b'].sum(axis=0)),
        ('(l) Reconstructed Oraple', blend['blended'])])
    show(decomposition, columns=3)
    """)

    md(r"""
    ## 2.4 Multiresolution blending

    A mask $M=1$ chooses the first image, and $M=0$ chooses the second.
    Build a Gaussian stack for the mask and Laplacian stacks for both images.
    Blend each band as $B_k=M_kL_{A,k}+(1-M_k)L_{B,k}$ and sum the bands.
    Fine bands get a narrow transition; coarse bands get a broad transition.
    That scale-dependent transition is what a hard cut lacks.

    The masks and image stacks must share the same blur schedule. In
    particular, the coarsest image residual must also be blended and included.
    The twelve-panel decomposition in Part 2.3 shows the weighted bands and
    their reconstruction; below, compare the final result with a hard cut.
    """)
    code("""
    hard_cut = mask[..., None] * apple + (1 - mask[..., None]) * orange
    show([('Apple', apple), ('Orange', orange), ('Mask', mask),
          ('Hard cut', hard_cut), ('Multiresolution oraple', blend['blended']),
          ('Coarsest mask', blend['gaussian_mask'][-1])])
    identity = f.multiresolution_blend(apple, orange, np.ones(mask.shape), levels=6)
    CHECKS['blend_mask_identity_error'] = float(np.max(np.abs(identity['blended'] - apple)))
    assert CHECKS['blend_mask_identity_error'] < 1e-12
    """)
    code("""
    # A curved mask demonstrates that the method is not limited to a straight seam.
    yy, xx = np.mgrid[:mask.shape[0], :mask.shape[1]]
    ellipse = (((xx - 0.5 * mask.shape[1]) / (0.30 * mask.shape[1])) ** 2
               + ((yy - 0.5 * mask.shape[0]) / (0.38 * mask.shape[0])) ** 2 < 1).astype(float)
    curved = f.multiresolution_blend(apple, orange, ellipse, levels=6, sigma=2)
    show([('Irregular (elliptical) mask', ellipse),
          ('Hard curved cut', ellipse[..., None] * apple + (1 - ellipse[..., None]) * orange),
          ('Blended curved transition', curved['blended'])])
    """)

    md(r"""
    ## Continue experimenting

    The report includes all three hybrid pairs, additional custom blends,
    complete stack panels, threshold sweeps, and source attribution. To
    regenerate that full set, run these commands from this directory:

    ```text
    python main.py
    python build_report.py
    python -m unittest discover -s tests -v
    ```

    Try changing one parameter at a time: edge threshold, Gaussian sigma,
    sharpening amount, hybrid frequency cutoff, or stack depth. The key lesson
    is that a filter changes the balance of frequencies, while the boundary
    rule and image alignment can materially change the visible result.
    """)
    code("""
    print('Numerical checks completed in this notebook:')
    for name, value in CHECKS.items():
        print(f'  {name}: {value:.3e}')
    report = ROOT / 'web' / 'index.html'
    if report.exists():
        display(Markdown('[Open the complete project webpage](web/index.html)'))
    else:
        print('Run main.py followed by build_report.py to create the full webpage.')
    """)

    result = nbformat.v4.new_notebook(cells=cells)
    result.metadata.update({
        "kernelspec": {"display_name": "Python 3 (ipykernel)",
                       "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="Execute a temporary notebook copy and record the check.")
    args = parser.parse_args()
    document = notebook()
    output = ROOT / "Project2.ipynb"
    nbformat.write(document, output)
    print(f"Wrote {output.name} ({len(document.cells)} cells; outputs cleared).")
    if args.check:
        from jupyter_client import KernelManager
        from nbclient import NotebookClient

        # Respect whichever Python launches this script, rather than a stale
        # machine-specific executable recorded in an installed kernelspec.
        manager = KernelManager(kernel_name="python3")
        manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher",
                                    "-f", "{connection_file}"]
        client = NotebookClient(document, km=manager, timeout=180,
                                resources={"metadata": {"path": str(ROOT)}})
        started = perf_counter()
        status, error = "passed", None
        try:
            client.execute(cleanup_kc=True)
        except Exception as exception:
            status, error = "failed", str(exception)
            raise
        finally:
            code_cells = [cell for cell in document.cells if cell.cell_type == "code"]
            record = {
                "status": status,
                "checked_at_utc": datetime.now(timezone.utc).isoformat(),
                "python": sys.version.split()[0],
                "elapsed_seconds": round(perf_counter() - started, 3),
                "total_cells": len(document.cells),
                "code_cells": len(code_cells),
                "executed_code_cells": sum(cell.execution_count is not None for cell in code_cells),
                "notebook_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                "error": error,
            }
            artifacts = ROOT / "artifacts"
            artifacts.mkdir(exist_ok=True)
            (artifacts / "notebook-checks.json").write_text(
                json.dumps(record, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
