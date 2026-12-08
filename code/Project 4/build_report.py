"""Build the public report, copying the established Projects 0-3 visual theme.

Only figures, theme assets and the report PDF belong in web/. Assignment code
and input point files remain in the private submission package.
"""
import html
import hashlib
import json
import shutil
from pathlib import Path
from PIL import Image
import numpy as np
from bs4 import BeautifulSoup
from point_provenance import manual_click_status, rectification_click_status

ROOT = Path(__file__).resolve().parent
WEB = ROOT/'web'
URL = 'https://musical-scone-86c87c.netlify.app/project4/'


def figure(name, caption, cls=''):
    src = ROOT/'results'/name
    target = WEB/'assets'/name
    shutil.copy2(src, target)
    with Image.open(src) as im:
        w, h = im.size
    return f'<figure class="report-figure {cls}"><a class="figure-link" href="assets/{name}" target="_blank" rel="noopener"><img src="assets/{name}" width="{w}" height="{h}" loading="lazy" decoding="async" alt="{html.escape(caption, quote=True)}"><span class="image-hint">View full size ↗</span></a><figcaption>{html.escape(caption)}</figcaption></figure>'


def section(id, title, body, label='', kind='project-section report-section'):
    return f'<section class="{kind}" id="{id}" aria-labelledby="{id}-title"><div class="container px-4 px-lg-5"><div class="report-section-heading"><p class="eyebrow text-accent section-label">{label}</p><h2 class="section-title" id="{id}-title">{title}</h2></div>{body}</div></section>'


def table(headers, rows):
    return '<div class="table-scroll"><table><thead><tr>'+''.join(f'<th scope="col">{html.escape(str(v))}</th>' for v in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{html.escape(str(v))}</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def matrix(H):
    return '<pre class="matrix">'+html.escape('\n'.join('[ '+'  '.join(f'{x: .6f}' for x in row)+' ]' for row in H))+'</pre>'


def build():
    (WEB/'assets').mkdir(parents=True, exist_ok=True)
    (WEB/'downloads').mkdir(exist_ok=True)
    theme = ROOT/'theme'
    if not theme.exists():
        shutil.copytree(ROOT.parent/'Project 3/theme', theme)
    for f in theme.rglob('*'):
        if f.is_file():
            t = WEB/f.relative_to(theme)
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, t)
    m = json.loads((ROOT/'results/metrics.json').read_text())
    cfg = json.loads((ROOT/'data/dataset.json').read_text())
    points = json.loads((ROOT/cfg['manual_points']).read_text())
    assert m.get('manual_points_sha256') == hashlib.sha256((ROOT/cfg['manual_points']).read_bytes()).hexdigest(), 'Correspondences changed; rerun main.py before rebuilding.'
    sources = json.loads((ROOT/'data/sources.json').read_text())
    # Fail closed: all reference scenes remain visibly marked until real capture
    # provenance is supplied. The renderer cannot infer photographer ownership.
    personal = all(s.get('personal_capture') is True for s in cfg['scenes'])
    clicked = manual_click_status(ROOT, cfg)
    rect_clicked = rectification_click_status(ROOT, cfg)
    assert {r['id']: r['corners'] for r in m['rectifications']} == {r['id']: r['corners'] for r in cfg['rectifications']}, 'Rectification corners changed; rerun main.py before rebuilding.'
    distinct_rectifications = len({r.get('object_id') for r in cfg['rectifications'] if r.get('object_id')}) >= 2
    technical = len(m['scenes']) >= 3 and len(m['rectifications']) >= 2 and all(s['ransac']['inliers'] >= 12 for s in m['scenes'].values())
    remaining = []
    if not clicked: remaining.append('Complete the interactive panorama correspondence collection.')
    if not rect_clicked: remaining.append('Click four corners for each rectification object using select_points.py --rectify.')
    if not distinct_rectifications: remaining.append('Provide rectifications of two different rectangular objects.')
    if not personal or not technical: remaining.append('Review missing source captures or numerical results.')
    status = {'complete': not remaining, 'technical_results_generated': technical, 'personal_panorama_sets_supplied': personal, 'manual_correspondences_user_clicked': clicked, 'rectification_corners_user_clicked': rect_clicked, 'distinct_rectification_objects': distinct_rectifications, 'remaining': remaining, 'url': URL}
    (ROOT/'completion.json').write_text(json.dumps(status, indent=2), encoding='utf-8')
    body = section('overview', 'Several photographs. One wider view.',
        '<p>A homography aligns overlapping views of a scene. Part A estimates it from visually selected landmarks and implements inverse warping and feather blending. Part B discovers correspondences automatically using Harris corners, adaptive non-maximal suppression, normalized patch descriptors, and RANSAC.</p>'
        '<div class="two"><a class="part overview-card" href="#a-photos"><span>PART A</span><strong>Build the geometry</strong><small>Correspondences · homographies · interpolation · rectification · blending</small></a><a class="part overview-card" href="#b-corners"><span>PART B</span><strong>Find the alignment</strong><small>Harris · ANMS · 8 × 8 descriptors · ratio test · RANSAC</small></a></div>'
        '<p class="fine">Both parts share this page.</p>', 'THE EXPERIMENT', 'overview-section')
    if not personal:
        body += '<aside class="status" role="note"><strong>Reference-data draft.</strong> The three panorama sets below are attributed OpenCV reference photographs. Personal panorama captures are still required. The two rectification inputs are existing personal photographs from Project 0. All figures shown here were generated by the implemented pipeline.</aside>'
    elif not clicked:
        body += '<aside class="status" role="note"><strong>Manual correspondences pending.</strong> Complete the interactive landmark collection and regenerate the results.</aside>'
    elif not rect_clicked:
        body += '<aside class="status" role="note"><strong>Rectification corners pending.</strong> Click the four corners of each object and regenerate the rectifications.</aside>'
    content = '<p>The panorama examples use six of my own photographs: the statue and stadium entrance, a building with autumn trees, and an interior hall. Each scene contains an overlapping left/right pair. The original files are 960 × 1280 pixels; after orientation handling and proportional resizing, the working images are 720 × 960 pixels. Landmark coordinates and feature measurements use those working-image coordinates.</p>'
    content += '<p>For personal capture, keep the camera’s center of projection approximately fixed and rotate between shots, targeting 40–70% overlap. Lock exposure and focus, avoid ultrawide distortion, and capture a static scene quickly. Translation causes parallax when scene depths differ; one homography cannot align all depths.</p>'
    for s in cfg['scenes']:
        content += '<h3>'+s['title']+'</h3>'+figure(s['id']+'-sources.jpg', s['provenance']+'. Working source pair; left photo is mapped into right-photo coordinates.')
    body += section('a-photos', 'A.1 · Capture overlapping views.', content, 'PART A · IMAGE WARPING AND MOSAICING')
    content = '<p>Coordinates are (x, y), with (0, 0) at the center of the top-left pixel. A 3 × 3 matrix H maps source points to reference coordinates, with homogeneous division after multiplication. Setting h₃₃ = 1 leaves eight unknowns. At least eight landmark pairs produce an overdetermined system.</p>'
    content += '<p>Correspondence counts in this run: '+html.escape('; '.join(f"{s['title']}: {s['manual_count']}" for s in m['scenes'].values()))+'.</p>'
    content += '<div class="equation">u = (h₁₁x + h₁₂y + h₁₃) / (h₃₁x + h₃₂y + 1)<br>v = (h₂₁x + h₂₂y + h₂₃) / (h₃₁x + h₃₂y + 1)</div>'
    content += '<p>For each point pair, append the following two rows to Ah = b. Solve the overdetermined system using least squares. Before constructing A, center each point set and scale its mean distance from the origin to √2; after solving, denormalize H = T₂⁻¹ H̃ T₁ and divide by h₃₃. Rank-deficient systems are rejected.</p>'
    if clicked:
        content += '<p>The source and target landmarks were clicked directly in the two photos. The homography is fitted to those raw clicks, without local patch refinement. The private code package records the mouse coordinates, source-image hashes and click events. The automatic Part B correspondences are generated separately.</p>'
    else:
        content += '<p>The interactive landmark collection is pending. Regenerate the results after recording corresponding points in both images.</p>'
    content += '<div class="equation equation-small">[x y 1 0 0 0 −ux −uy] h = u<br>[0 0 0 x y 1 −vx −vy] h = v</div>'
    for name, s in m['scenes'].items():
        audit = np.load(ROOT/'results'/f'{name}-audit.npz')
        point_kind = 'personally clicked landmarks' if clicked else 'preview landmarks awaiting interactive selection'
        content += '<h3>'+s['title']+'</h3>'+figure(name+'-manual-points.jpg', f"{s['manual_count']} {point_kind}. Identical numbers denote the same scene feature in the two images.")
        content += f'<p>Manual-fit forward reprojection RMSE: <strong>{s["manual_rmse_px"]:.3f} pixels</strong> across the selected landmarks. This is a fit residual on the selected points, rather than an independent accuracy measurement.</p>'
        if clicked:
            coordinate_table = table(['ID','Clicked source (x, y)','Clicked target (u, v)'], [(i+1,str(p),str(q)) for i,(p,q) in enumerate(zip(points[name]['left'],points[name]['right']))])
        else:
            coordinate_table = table(['ID','Source (x, y)','Raw target','Refined target'], [(i+1,str(p),str(q),str(r.tolist())) for i,(p,q,r) in enumerate(zip(points[name]['left'],points[name]['right'],audit['manual_target']))])
        content += '<details><summary>Recovered H and landmark coordinates</summary>'+matrix(s['H_manual'])+coordinate_table+'</details>'
    body += section('a-homography', 'A.2 · Recover a projective mapping.', content)
    content = '<p>Forward-project the four source corners to determine the destination bounds. A translation places any negative coordinates into the output array. For each output pixel center, evaluate H⁻¹, divide by its homogeneous coordinate, and sample the source. Sampling is vectorized in row chunks to limit memory use. A projective horizon crossing the source or an excessively large canvas is rejected.</p>'
    content += '<div class="equation">p = H⁻¹p′<br>Nearest: I(round(x), round(y))<br>Bilinear: Σᵢⱼ wᵢⱼ I(xᵢ, yⱼ)</div>'
    content += '<p>Nearest neighbor rounds to the nearest pixel, with half values rounded upward. Bilinear interpolation uses the four surrounding pixel centers with weights (1−dₓ)(1−dᵧ), dₓ(1−dᵧ), (1−dₓ)dᵧ, and dₓdᵧ. Exact last-row and last-column samples remain valid; the neighbor index is clamped at the border. Samples outside the pixel-center rectangle are invalid. A separate support mask keeps real black pixels valid.</p>'
    content += '<p>The two examples rectify different objects: the stadium gate opening in my Project 0 photograph, and a rectangular decorative ceiling bay in my hall photograph. The gate maps to a 480 × 480 square, and the ceiling bay to a 240 × 480 rectangle. These target aspect ratios are assumed; the physical dimensions were not measured, so the results demonstrate projective rectification rather than calibrated metric recovery. Other surfaces and recessed details need not become rectangular.</p>'
    if rect_clicked:
        content += '<p>I clicked the four corners of each object directly in the photographs. The saved corner list runs clockwise from top left; a recorded cyclic rotation preserves the raw click sequence without changing any coordinate. The private package retains the original mouse events, selected coordinates and image hashes; these clicked corners determine each rectifying homography.</p>'
    for r in m['rectifications']:
        name = r['id']
        content += '<h3>'+html.escape(r['title'])+'</h3>'
        content += figure(name+'-source.jpg', r['source_caption']+' Corners are ordered clockwise from top left.')
        content += figure(name+'-comparison.jpg', f"Rectified {r['output_shape'][1]} × {r['output_shape'][0]} output using nearest-neighbor and bilinear interpolation, computed from the same homography.")
        content += figure(name+'-detail.jpg', 'Identical output crops show sampling differences. Nearest neighbor preserves discrete values and can form jagged bars; bilinear interpolation smooths those edges.')
    content += table(['Rectification','Output width × height','Nearest, median ms','Bilinear, median ms'],[(r['title'],f"{r['output_shape'][1]} × {r['output_shape'][0]}",f"{r['nearest_ms']:.2f}",f"{r['bilinear_ms']:.2f}") for r in m['rectifications']])
    content += '<p>Timing is the median of three local warp calls per method at the output dimensions listed above, including inverse coordinate computation and mask generation. It excludes image loading and figure creation. Nearest requires one lookup; bilinear performs four weighted lookups, trading extra work for smoother subpixel transitions. Bilinear may soften detail and is not a full antialiasing filter for strong downsampling.</p>'
    body += section('a-warp', 'A.3 · Warp and rectify.', content)
    content = '<p>For each pair, the right image is the reference. Warp the left image with its fitted H and place the right image with the identity matrix on a shared canvas. Each valid pixel receives a weight equal to its distance from that warped image’s boundary. A zero-padded distance transform makes even a fully supported image fall toward its frame.</p><div class="equation">M(p) = Σᵢ wᵢ(p)Iᵢ(p) / Σᵢ wᵢ(p)</div><p>Normalize only where the summed weight is positive. Pixels covered by one source retain that source; uncovered canvas pixels remain black. The hard-overwrite baseline replaces overlap pixels outright, exposing abrupt seams. Feathering softens exposure and color transitions, but cannot repair misregistration or recover missing color.</p>'
    for name, s in m['scenes'].items():
        method = 'personally clicked landmarks' if clicked else 'preview landmarks awaiting interactive selection'
        content += '<h3>'+s['title']+' · manual mosaic</h3>'+figure(name+'-manual.jpg', s['title']+': '+method+', least-squares H, custom bilinear inverse warp, and distance-weighted feather blending.')
    content += '<div class="figure-grid">'+figure('statue-hard.jpg','Statue baseline: second image overwrites the overlap.')+figure('statue-manual.jpg','Same manual homography with distance-weighted feather blending.')+'</div>'
    content += '<p>The statue scene mixes foreground pavement and a scooter with more distant trees and architecture. A single homography is an approximation when camera translation introduces parallax across these depths. The building pair has substantial glare and an exposure difference, so feathering softens the seam without making the lighting identical. In the hall, the distant wall and nearby balcony railing occupy different depths, and small alignment differences can remain along the railing and hanging lamps.</p>'
    body += section('a-mosaics', 'A.4 · Blend three mosaics.', content)
    body += section('a-extension', 'A.5 · Explore a cylindrical projection.',
        '<p>For a wider field of view, cylindrical coordinates compress the horizontal periphery. With focal length f in pixel units, invert the cylindrical mapping directly into the original image: θ = (x′−cₓ)/f, x = f tan(θ)+cₓ, y = (y′−cᵧ)/cos(θ)+cᵧ. This uses the same custom bilinear sampler.</p>'+figure('cylindrical.jpg','Personal statue image before and after inverse cylindrical projection. The demonstration uses f = 720 pixels, chosen for illustration rather than camera calibration.')+'<p>This extension demonstrates the projection on one image. It does not claim a calibrated cylindrical mosaic or a full 360-degree panorama. The three mosaics above and below use planar homographies.</p>', 'PART A · OPTIONAL EXTENSION')
    content = '<p>Convert RGB to grayscale using weights (0.2126, 0.7152, 0.0722). The permitted scikit-image Harris detector uses k = 0.04 and Gaussian σ = 1.5. Retain positive 3 × 3 local maxima above 0.5% of the strongest response, excluding a 22-pixel border so descriptors have support. Cap the candidate pool at the 4,000 strongest responses.</p>'
    content += '<p>ANMS assigns each point its distance to the closest sufficiently stronger point. With c = 0.9, a neighbor j suppresses point i only when fᵢ &lt; 0.9fⱼ. Keep the 250 largest radii, or all candidates if fewer exist. The strongest point has infinite suppression radius. This spreads points across the image rather than clustering only around the strongest texture.</p><div class="equation">rᵢ = minⱼ ‖pᵢ − pⱼ‖, subject to fᵢ &lt; 0.9fⱼ</div>'
    for name, s in m['scenes'].items():
        content += figure(name+'-corners.jpg', s['title']+': Harris candidates on the left and the selected ANMS subset on the right. Counts are shown above the images.')
    body += section('b-corners', 'B.1 · Choose informative corners.', content, 'PART B · FEATURE MATCHING FOR AUTOSTITCHING')
    content = '<p>Blur the grayscale image with Gaussian σ = 2 and sample an axis-aligned 8 × 8 patch at five-pixel spacing. Sample offsets run from −17.5 to +17.5 around the interest point, corresponding to the centers of eight five-pixel cells in a 40 × 40 support. Use the custom bilinear sampler for fractional coordinates.</p><p>Flatten the patch into 64 values, subtract its mean, and divide by its population standard deviation. Reject constant patches with standard deviation ≤ 10⁻⁶. Each valid descriptor has mean zero and standard deviation one, giving invariance to positive affine intensity changes. No rotation compensation, wavelet transform, or multiscale detection is used in the baseline.</p>'
    content += figure('building-descriptors.jpg','Twelve normalized building descriptors. Coordinates identify their source centers. All patches share display range [−2, 2]; clipping is for display only.')
    content += figure('hall-descriptors.jpg','Normalized hall descriptors use the same 8 × 8 representation and display scale.')
    body += section('b-descriptors', 'B.2 · Describe a 40 × 40 neighborhood.', content)
    content = '<p>Compute all pairwise sum-of-squared differences (SSD) between normalized descriptor vectors. A match passes only when SSD₁ / SSD₂ &lt; 0.65, comparing the nearest and second-nearest target descriptors. The threshold applies to squared distances; its equivalent Euclidean-distance ratio is √0.65 ≈ 0.806. A mutual-nearest-neighbor check prevents several source features from claiming the same target feature. Equal or zero-distance duplicate alternatives are rejected as ambiguous.</p><p>This compares appearance only. Repeated windows, foliage, and similar ceiling ornaments can still produce incorrect correspondences; the next step checks geometric consistency.</p>'
    for name, s in m['scenes'].items():
        content += figure(name+'-matches.jpg', s['title']+': descriptor ratio and mutual-neighbor matches before RANSAC. At most 100 links are drawn to keep the plot readable; its title reports the full match count.')
    body += section('b-matching', 'B.3 · Match distinctive patches.', content)
    content = '<p>At each RANSAC trial, draw four unique correspondences, fit a normalized least-squares H, reject degenerate configurations, and count matches with forward reprojection error below 3 working-image pixels. Keep the largest consensus, breaking ties with lower median inlier error. Use seed 180 and at least 64 trials; adapt the stopping bound for 99.9% nominal confidence, with a maximum of 5,000 trials.</p><p>Refit using all current inliers and reclassify until the set stabilizes or eight refinement steps are reached. The reported mask and errors are recomputed from the final H. RANSAC selects correspondences; image resampling and blending reuse exactly the Part A implementation.</p>'
    content += table(['Scene','Matches','Inliers','Inlier fraction','Median inlier error, px','Trials'],[(s['title'],s['ransac']['matches'],s['ransac']['inliers'],f"{s['ransac']['inlier_fraction']:.1%}",f"{s['ransac']['median_error_px']:.3f}",s['ransac']['trials']) for s in m['scenes'].values()])
    content += '<p>These errors measure agreement with the fitted transform on its own inliers, not ground-truth camera accuracy. The manual RMSE uses a different landmark set and a different summary statistic, so the two numbers should not be compared directly. The manual branch uses the supplied landmark pairs; the automatic branch discovers the landmarks itself.</p>'
    for name, s in m['scenes'].items():
        content += '<h3>'+s['title']+' · geometric verification</h3>'+figure(name+'-inliers.jpg',s['title']+': green links pass the final 3-pixel reprojection test; red links are rejected. At most 100 links are displayed.')+'<details><summary>Automatic source-to-reference homography</summary>'+matrix(s['H_auto'])+'</details>'
        manual_method = 'personally clicked manual result' if clicked else 'approximate seeded and locally refined preview'
        content += figure(name+'-comparison.jpg',s['title']+': '+manual_method+' on the left, automatic result on the right. Each uses its own fitted canvas; these are full results, rather than pixel-aligned difference images.')
    content += '<p>The automatic statue result brings the sculpture, scooter and entrance into a common view. The building estimate uses fewer inliers than the other pairs: backlighting and an exposure change make many local patches less comparable. The hall has useful detail in its ceiling, pictures and doors, but the foreground railing may not align as well as the far wall. Across all three scenes, black outer regions represent unsupported projective canvas. A global homography and feather blend cannot remove every photometric or parallax difference.</p>'
    body += section('b-ransac', 'B.4 · Find consensus. Stitch automatically.', content)
    content = '<p>The optional extension recognizes panorama pairs from an unordered pool of all six inputs. Extract each image’s features once, test all fifteen pairs, run four-point RANSAC on pairs with at least twelve tentative matches, and form a graph whose edges represent accepted overlaps. Accept an edge with at least twelve inliers, at least 35% inlier fraction, and inlier bounding-box coverage exceeding 4% of each image. Connected components identify candidate panoramas.</p>'
    content += table(['Discovered group','Images'],[(i+1,', '.join(group)) for i,group in enumerate(m['recognition']['components'])])
    content += '<p>The executed six-image experiment recovered the three personal photo pairs without cross-scene links. This is a small demonstration, not a general retrieval benchmark: repeated textures or nearly collinear inliers can still cause false links. The extension groups image pairs; the three mosaics are rendered by the existing pipeline.</p>'
    body += section('b-extension', 'B.5 · Recognize unordered panorama pairs.', content, 'PART B · OPTIONAL EXTENSION')
    content = '<p>The most sensitive part of the manual pipeline is landmark placement. A low residual at a handful of points does not guarantee a plausible transform elsewhere, especially when the landmarks occupy a narrow strip. ANMS helps distribute candidate features; RANSAC then estimates a transform supported by many correspondences across the shared scene.</p><p>Geometric alignment and photometric consistency remain separate problems. The building example shows how glare and exposure changes can leave a visible transition even when the facade aligns. Foreground and background depths can also disagree, as in the hall. Planar mosaics retain irregular outer boundaries; black pixels outside source support are not treated as image content.</p>'
    content += table(['Requirement','Current evidence'], [('A.1 · source capture','Personal panorama captures still needed' if not personal else 'Three personal panorama sets'),('A.2 · homographies','Personally clicked landmark pairs, equations and fitted matrices' if clicked else 'Approximate seed preview; personally clicked correspondences pending'),('A.3 · interpolation / rectification','Custom nearest and bilinear samplers; stadium gate and decorative ceiling bay'),('A.4 · three manual mosaics','Statue, building and hall; support-aware feather blending'),('B.1–B.3 · feature pipeline','Harris and ANMS overlays, normalized descriptors, tentative matches'),('B.4 · three automatic mosaics','RANSAC inliers, fitted matrices, manual/automatic comparisons'),('Extensions','Single-image cylindrical projection; six-image panorama recognition')])
    body += section('discussion', 'What the results reveal.', content, 'OBSERVATIONS AND COVERAGE')
    content = '<p>The private code package contains the complete executable workflow, working-resolution source images, landmark coordinates, measured metrics, audit arrays, and numerical tests. Run <code>python main.py</code> to regenerate the experiments, followed by <code>python build_report.py</code> to rebuild this report. Runtime measurements depend on the local machine. The PDF includes all substantive figures; expand the matrix panels in the browser to inspect transforms and point coordinates.</p>'
    content += '<div class="downloads"><a href="downloads/Project4-report.pdf" download>Report PDF ↗</a></div><p>Code is supplied privately through Gradescope, following the course submission instructions.</p>'
    content += '<ul class="source-list"><li><a href="https://cal-cs180.github.io/fa26/hw/proj3/partA.html">Project 4 · Part A requirements</a></li><li><a href="https://cal-cs180.github.io/fa26/hw/proj3/partB.html">Project 4 · Part B requirements</a></li><li><a href="https://www.microsoft.com/en-us/research/wp-content/uploads/2005/06/cvpr05.pdf">Brown, Szeliski &amp; Winder (2005) · Multi-Image Matching using Multi-Scale Oriented Patches</a></li><li>My own photographs · all six panorama source images</li><li><a href="https://cal-cs180.github.io/fa26/hw/submitting.html">Course submission instructions</a></li><li><a href="../#part-2">My gate photograph · Project 0</a></li></ul>'
    content += '<p class="fine">Panorama source files: 6269377626585634145.jpg through 6269377626585634150.jpg. Rectification uses my existing Project 0 gate photograph and my hall photograph. Source filenames, original-file hashes and working dimensions are recorded privately with the code. The baseline follows the assignment simplifications: single-scale, axis-aligned descriptors and a nearest/second-nearest ratio test.</p>'
    body += section('downloads', 'Reproduce and inspect.', content, 'FILES AND SOURCES', 'sources-section')
    nav = [('Project 0','../'),('Project 1','../project1/'),('Project 2','../project2/'),('Project 3','../project3/'),('Project 4','#overview'),('A','#a-photos'),('B','#b-corners'),('Downloads','#downloads')]
    nav_html = ''.join(f'<li class="nav-item"><a class="nav-link" href="{url}">{label}</a></li>' for label,url in nav)
    markup = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="author" content="Ang Cheng Jun, Lucas"><meta name="color-scheme" content="light"><meta name="description" content="Projective geometry, image rectification, manual mosaics, and automatic panorama stitching with Harris features and RANSAC."><title>[Auto]Stitching Photo Mosaics | CS180 Project 4</title><link rel="icon" href="assets/favicon.ico"><link rel="stylesheet" href="css/styles.css"><link rel="stylesheet" href="css/project.css"><link rel="stylesheet" href="css/report.css"><link rel="stylesheet" href="styles.css"><link rel="stylesheet" href="css/project4.css"></head>'
    markup += '<body id="page-top"><a class="skip-link" href="#main-content">Skip to experiments</a><nav class="navbar navbar-expand-lg navbar-light fixed-top" id="mainNav" aria-label="Primary navigation"><div class="container px-4 px-lg-5"><a class="navbar-brand" href="#page-top">CS180 · Project 4</a><button class="navbar-toggler navbar-toggler-right" type="button" data-bs-toggle="collapse" data-bs-target="#navbarResponsive" aria-controls="navbarResponsive" aria-expanded="false" aria-label="Open navigation">Menu</button><div class="collapse navbar-collapse" id="navbarResponsive"><ul class="navbar-nav ms-auto">'+nav_html+'</ul></div></div></nav>'
    markup += '<header class="masthead report-masthead"><div class="hero-grid" aria-hidden="true"></div><div class="container px-4 px-lg-5 position-relative"><div class="hero-copy text-center mx-auto"><p class="eyebrow hero-eyebrow">CS180 · Intro to Computer Vision</p><h1>[Auto]Stitching<br>Photo Mosaics</h1><p class="hero-summary mx-auto">Find the overlap.<br>Build the bigger picture.</p><p class="hero-byline">Project 4 by <span class="editable">Ang Cheng Jun, Lucas</span></p><a class="btn btn-primary" href="#overview">Explore the experiments</a></div><div class="hero-preview hero-image">'+figure('statue-auto.jpg','Statue and stadium entrance · automatically aligned personal photographs.','hero-figure')+'</div></div></header>'
    markup += '<main id="main-content">'+body+'</main><footer class="footer bg-black text-center text-white-50"><div class="container px-4 px-lg-5"><p class="mb-2">Ang Cheng Jun, Lucas · CS180 · Fall 2026</p><a href="'+URL+'">'+URL+'</a><p class="template-credit mb-0">Adapted from <a href="https://startbootstrap.com/theme/grayscale/">Start Bootstrap Grayscale</a>, used under the <a href="licenses/startbootstrap-grayscale-MIT.txt">MIT License</a>.</p></div></footer><script src="js/bootstrap.bundle.min.js"></script><script src="js/scripts.js"></script></body></html>'
    (WEB/'index.html').write_text(markup, encoding='utf-8')
    # Retire stale draft images from the public tree while keeping private copies.
    soup = BeautifulSoup(markup, 'html.parser')
    used = {tag.get(attr) for tag in soup.find_all() for attr in ('href','src')
            if (tag.get(attr) or '').startswith('assets/')}
    retired = ROOT/'artifacts/retired-web-assets'
    for asset in (WEB/'assets').rglob('*'):
        if asset.is_file() and asset.relative_to(WEB).as_posix() not in used:
            assert asset.resolve().is_relative_to((WEB/'assets').resolve())
            target = retired/asset.relative_to(WEB/'assets')
            assert target.resolve().is_relative_to(retired.resolve())
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(asset, target)
            asset.unlink()
    (WEB/'css/project4.css').write_text('''details { margin: 1.5rem 0 2.5rem; border: 1px solid var(--project-line); padding: 1.2rem; background: var(--project-card); } summary { cursor: pointer; font-weight: 700; color: var(--project-accent-dark); } .matrix { color: var(--project-ink); margin: 1.5rem 0; padding: 1rem; background: #ebe7de; overflow-x: auto; } .equation-small { font-size: 1.05rem; } .report-figure { break-inside: avoid; } @media print { .report-figure img { max-height: 165mm; } details { break-inside: avoid; } .report-masthead { min-height: 0; } .report-section { padding: 1rem 0; } .report-section-heading .section-title { font-size: 1.8rem; } .status { break-inside: avoid; } }''', encoding='utf-8')
    print('Built', WEB/'index.html', 'with', markup.count('<figure '), 'embedded figures')
    return status


if __name__ == '__main__':
    build()
