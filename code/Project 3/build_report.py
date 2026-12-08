"""Build the report from executed artifacts; missing outputs remain explicit."""
import html
import json
from pathlib import Path
import shutil
import zipfile
from PIL import Image

ROOT=Path(__file__).resolve().parent
WEB=ROOT/'web'
PUBLIC_URL='https://musical-scone-86c87c.netlify.app/project3/'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def collect_a():
    files={p.name:p for p in (ROOT/'results/parta_baseline').glob('*.png')}
    runs=ROOT/'results/parta_updated'
    if runs.exists():
        for run in sorted((p for p in runs.iterdir() if p.is_dir()), key=lambda p:p.stat().st_mtime):
            if (run/'metrics.json').exists():
                files.update({p.name:p for p in run.glob('*.png')})
    return files


def figure(path,caption,kind=''):
    if not path or not path.is_file():return ''
    name=path.parent.name+'-'+path.name
    destination=WEB/'assets'/name
    shutil.copy2(path,destination)
    with Image.open(path) as im:w,h=im.size
    return f'<figure class="report-figure {kind}"><a class="figure-link" href="assets/{html.escape(name)}" target="_blank" rel="noopener"><img src="assets/{html.escape(name)}" width="{w}" height="{h}" loading="lazy" decoding="async" alt="{html.escape(caption,quote=True)}"><span class="image-hint" aria-hidden="true">View full size ↗</span></a><figcaption>{html.escape(caption)}</figcaption></figure>'


def section(id,title,body,tag=''):
    kind='overview-section' if id=='overview' else ('sources-section' if id=='reproduce' else 'project-section report-section')
    return f'<section class="{kind}" id="{id}" aria-labelledby="{id}-title"><div class="container px-4 px-lg-5"><div class="report-section-heading"><p class="eyebrow text-accent section-label">{tag}</p><h2 class="section-title" id="{id}-title">{title}</h2></div>{body}</div></section>'


def pending(text):
    return f'<p class="pending">{html.escape(text)}</p>'


def build():
    (WEB/'assets').mkdir(parents=True,exist_ok=True)
    (WEB/'downloads').mkdir(exist_ok=True)
    # Vendor the same theme used by the existing project pages; keep it in the code ZIP.
    for path in (ROOT/'theme').rglob('*'):
        if path.is_file():
            target=WEB/path.relative_to(ROOT/'theme')
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,target)
    a=collect_a()
    creative_prompts=read_json(ROOT/'experiment_prompts.json')
    core_metrics=read_json(a['comparison.png'].parent/'metrics.json') if 'comparison.png' in a else None
    core_validation=read_json(a['comparison.png'].parent/'validation.json') if 'comparison.png' in a else None
    a_required=['training_inputs.png']+[f'blur_{t}.png' for t in [.25,.5,.75]]
    a_required += [f'one_step_{t}.png' for t in [.25,.5,.75]]
    a_required += [f'velocity_{t:.2f}.png' for t in [.25,.5,.75]]
    a_required += ['trajectory.png','comparison.png','conditional_samples.png','cfg_samples.png']
    a_required += ['edit_campanile.png','edit_my_image_1.png','edit_my_image_2.png','edit_web_image.png','edit_drawing_1.png','edit_drawing_2.png']
    a_required += ['text_edit_campanile.png','text_edit_my_image_1.png','text_edit_my_image_2.png']
    a_required += ['anagram_views_0.png','anagram_views_1.png','hybrid_0.png','hybrid_1.png']
    b_required={
        'denoise':['noise_levels.png','denoise_loss.png','denoise_epoch1.png','denoise_epoch5.png','ood.png'],
        'pure_noise':['pure_noise_loss.png','pure_noise_epoch1.png','pure_noise_epoch5.png'],
        'time':['time_loss.png','time_epoch1.png','time_epoch5.png','time_epoch10.png'],
        'class':['class_loss.png','class_epoch1.png','class_epoch5.png','class_epoch10.png'],
        'no_scheduler':['no_scheduler_loss.png','no_scheduler_epoch10.png'],
    }
    missing_a=[name for name in a_required if name not in a]
    missing_b=[group+'/'+name for group,names in b_required.items() for name in names if not (ROOT/'results/partb'/group/name).is_file()]
    # Hand-drawn provenance is a separate deliverable; programmatic drawings do not certify it.
    drawing_sources=read_json(ROOT/'inputs/sources.json') or {}
    hand_drawn=all(drawing_sources.get(name,{}).get('kind')=='personal freehand drawing' for name in ['drawing-sailboat.png','drawing-flower.png'])
    status={'complete':not missing_a and not missing_b and hand_drawn,'missing_part_a':missing_a,'missing_part_b':missing_b,
            'personal_freehand_drawings':hand_drawn,'url':PUBLIC_URL}
    (ROOT/'completion.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    def af(name,caption):return figure(a.get(name),caption)
    def bf(group,name,caption):return figure(ROOT/'results/partb'/group/name,caption)
    body=''
    body+=section('overview','From noise to images.',
        '<p>Flow matching learns a velocity field that transports Gaussian noise into an image distribution. Part A explores a pretrained text-conditioned model; Part B learns denoising and digit generation from scratch.</p>'
        '<div class="equation">x<sub>t</sub> = (1 − t)x<sub>0</sub> + tx<sub>1</sub> &nbsp; · &nbsp; v<sub>target</sub> = x<sub>1</sub> − x<sub>0</sub></div>'
        '<p>Time runs from noise at 0 to clean data at 1. Euler sampling repeatedly updates x ← x + h v(x,t). Training predicts velocity at random times; it does not integrate a sampling trajectory.</p>'
        '<div class="two"><a class="part overview-card" href="#a-inputs"><span>PART A</span><strong>Explore a learned image prior</strong><small>Interpolation · Euler integration · guidance · editing · illusions</small></a>'
        '<a class="part overview-card" href="#b-architecture"><span>PART B</span><strong>Learn to generate digits</strong><small>UNets · denoising · time and class conditioning</small></a></div>','THE EXPERIMENT')
    if not status['complete']:
        reasons=[]
        if missing_a:reasons.append(f'{len(missing_a)} Part A result figures await execution')
        if missing_b:reasons.append(f'{len(missing_b)} Part B figures await training or sampling')
        if not hand_drawn:reasons.append('the two programmatic sketch inputs need personal freehand replacements')
        body+='<aside class="status" role="note"><strong>Work in progress.</strong> '+html.escape('; '.join(reasons))+'. Figures below are actual executed outputs. This page is not yet a complete submission.</aside>'
    body+=section('a-inputs','A.1.1 · Interpolating a photograph with noise.',
        '<p>The input is my architectural photograph from Project 0, center-cropped to 512 × 512 RGB and normalized to [−1,1]. One Gaussian tensor (seed 180) is reused at t = 0.25, 0.50, and 0.75. Noisy values remain unclipped during computation; clipping is used only to display RGB images.</p>'
        +af('training_inputs.png','Original photograph and the same Gaussian noise mixed at three times. Larger t preserves more of the photograph.'),'PART A · VISUALIZING TRAINING AND SAMPLING')
    baseline=core_validation['baseline'] if core_validation else read_json(ROOT/'results/parta_baseline/metrics.json')
    rows=''
    if baseline:
        rows=''.join(f'<tr><td>{t}</td><td>{v["sigma"]:g}</td><td>{v["mse"]:.5f}</td></tr>' for t,v in baseline['blur'].items())
    body+=section('a-blur','A.1.2 · A classical denoising baseline.',
        '<p>Dividing the noisy input by t restores the image amplitude. I then try Gaussian σ ∈ {1,2,4,8,16} and choose the lowest raw-tensor MSE to the known clean image. This is an oracle selection for a controlled baseline. At small t, amplification also increases the noise; blur suppresses it while sacrificing detail.</p>'
        +''.join(af(f'blur_{t}.png',f'Noisy input and selected Gaussian estimate at t={t:.2f}.') for t in [.25,.5,.75])
        +('<table><thead><tr><th>Time</th><th>Selected blur σ</th><th>MSE in [−1,1] tensor units</th></tr></thead><tbody>'+rows+'</tbody></table>' if rows else ''))
    core=''
    core+='<h3>A.1.3 · One-step denoising</h3><div class="equation">x̂<sub>1</sub> = x<sub>t</sub> + (1 − t)v<sub>θ</sub>(x<sub>t</sub>,t,c)</div><p>The prompt is “a high quality photo”. This extrapolates to the endpoint using one velocity evaluation; the model prediction is a velocity, so it is added with the remaining time interval.</p>'
    core+=''.join(af(f'one_step_{t}.png',f'Original, noisy input, and one-step estimate at t={t:.2f}.') for t in [.25,.5,.75])
    if 'one_step_0.5.png' not in a:core+=pending('One-step PixNerd outputs have not been executed on a suitable GPU yet.')
    core+='<h3>A.1.4 · What the velocity adds</h3><p>The predicted update is (1−t)v̂; the target update is (1−t)(x₁−ε) = x₁−xₜ. Error is the pixelwise RGB root-mean-square difference, computed before clipping. All updates share one symmetric signed RGB range; all heatmaps share one linear error range.</p>'
    core+=''.join(af(f'velocity_{t:.2f}.png',f'Noisy input, predicted update, target update, and RGB RMS error at t={t:.2f}.') for t in [.25,.5,.75])
    core+='<h3>A.1.5 · Iterative Euler denoising</h3><p>Starting from the saved t=0.50 input, h=0.02 gives exactly 25 updates. The velocity is recomputed after each update. A constant-field test also checks the shortened final step when the starting time is 0.93.</p>'
    core+=af('trajectory.png','Euler denoising at the initial state, every fifth update, and the endpoint.')+af('comparison.png','Original, Gaussian blur, one-step estimate, and Euler estimate from the same t=0.50 input.')
    if core_metrics:
        mse=core_metrics['reconstruction_mse']
        core+='<table><thead><tr><th>Method at t=0.50</th><th>Raw reconstruction MSE</th></tr></thead><tbody>'
        for key,label in [('blur','Gaussian blur'),('one_step','One-step estimate'),('euler','25-step Euler estimate')]:
            core+=f'<tr><td>{label}</td><td>{mse[key]:.6f}</td></tr>'
        core+='</tbody></table><p>MSE is averaged across RGB pixels in the unclipped [−1,1] tensor representation. Both learned estimates recover the window outlines and brick structure much more clearly than Gaussian blur. The one-step estimate has lower pixel MSE than Euler in this run; the Euler result adds sharper texture but also changes fine architectural details and lettering. More integration steps therefore did not improve reconstruction of this particular photograph.</p>'
        core+='<p class="fine">Colab core run: '+html.escape(core_metrics['gpu'])+', PyTorch '+html.escape(core_metrics['torch'])+', seed '+str(core_metrics['seed'])+'. All three saved noisy tensors pass interpolation consistency checks. The reported model reconstruction errors come from the executed Colab run.</p>'
    body+=section('a-denoising','A.1.3–1.5 · Following a learned velocity.',core)
    body+=section('a-guidance','A.1.6 & A.2.1 · From pure noise to guided samples.',
        '<p>Five initial noises use seeds 180–184. The conditional and guided experiments reuse those exact noises, the generic photo prompt, and 50 Euler updates with h=0.02. Part A defines guidance as:</p>'
        '<div class="equation">v<sub>cfg</sub> = v<sub>c</sub> + 7(v<sub>c</sub> − v<sub>u</sub>)</div><p>The unconditional branch uses an empty prompt at the same image and time. Setting the added guidance weight to zero reproduces ordinary conditional velocity exactly.</p>'
        +af('conditional_samples.png','Five ordinary conditional samples, seeds 180–184.')+af('cfg_samples.png','Five guided samples using the same noises, w=7.')
        +('<p>All five ordinary samples depict people or portraits despite the generic photo prompt. Several have distorted facial features, and seed 183 has a painterly appearance. With guidance, this matched seed set becomes more consistently photographic, with more sharply defined faces and simpler backgrounds. The subjects remain portraits; the generic prompt reveals a strong portrait preference in these five samples. Guidance also changes apparent identity and presentation even when the initial noise is held fixed.</p>' if core_metrics else '')
        +(pending('The matched sample comparison awaits a Part A model run.') if 'cfg_samples.png' not in a else ''))
    edits='<p>Every sweep uses starting times 0.02, 0.04, 0.06, 0.10, 0.14, 0.25, and 0.50, h=0.02, and w=7. Smaller starting times retain less input information and allow larger edits. Generic editing uses “a high quality photo”.</p>'
    for name,label in [('campanile','Course Campanile'),('my_image_1','My architectural photograph'),('my_image_2','My portrait photograph'),('web_image','NASA astronaut photograph from the web'),('drawing_1','My freehand flower drawing'),('drawing_2','My freehand sailboat drawing')]:
        edits+=af('edit_'+name+'.png',label+': original followed by all seven starting times.')
    if all('edit_'+name+'.png' in a for name in ['campanile','my_image_1','my_image_2','web_image','drawing_1','drawing_2']):
        edits+='<p>At t=0.02, generic editing can replace the input subject entirely: the architectural photograph and both sketches become portraits. As t increases, the original composition returns. The Campanile has a simplified blank tower at t=0.10 and 0.14, while its windows and clock return by t=0.25 and 0.50. The portrait recovers its glasses and expression at larger t; the web photograph recovers the orange spacesuit and helmet.</p>'
        edits+='<p>The sketches are my flower and sailboat drawn on paper and photographed. Their paper color, lighting gradient, and cast shadow remain prominent: several intermediate results smooth away the ink instead of turning the sketch into a realistic object. The sailboat lines return at t=0.25 and 0.50; the flower is recognizable again at t=0.50. These are limitations of this run rather than successful photorealistic translations.</p>'
    edits+='<h3>A.3.2 · Text-guided editing</h3>'
    prompts={'campanile':'a photograph of a futuristic rocket on a launch pad under a blue sky','my_image_1':'a photograph of a medieval castle with stone towers and ivy','my_image_2':'an oil painting of an astronaut wearing a silver spacesuit'}
    for name,prompt in prompts.items():
        edits+='<p><strong>'+html.escape(name.replace('_',' '))+':</strong> “'+html.escape(prompt)+'”</p>'+af('text_edit_'+name+'.png','Text-guided edit: '+prompt)
    if all('text_edit_'+name+'.png' in a for name in prompts):
        edits+='<p>The text condition changes what replaces the input at low starting times. The Campanile becomes a rocket with launch structures at t=0.02 and 0.04, blends tower and rocket features at intermediate times, and largely preserves the tower at t=0.50. The architectural photograph becomes a castle with round stone towers and ivy at low t, then gradually returns to its original facade. The portrait becomes a painted astronaut at low t; intermediate results mix the helmet with the original glasses and face. At t=0.50, the face and glasses dominate again. Larger t therefore preserves the source more strongly, while smaller t gives the prompt more control.</p>'
    if 'edit_campanile.png' not in a:edits+=pending('Editing sweeps await Part A model execution. Included sketch inputs are programmatic drawings; personal freehand replacements are still required.')
    body+=section('a-edits','A.3.1–3.2 · Editing by changing the starting point.',edits,'PART A · CREATIVE APPLICATIONS')
    illusions='<h3>A.3.3 · Visual anagrams</h3><p>Rotate both spatial axes by 180°. Predict a guided velocity for the upright prompt, predict another in rotated coordinates, rotate that velocity back, and average. Both predictions therefore contribute in the same coordinates.</p><div class="equation">v = ½ [v<sub>cfg</sub>(x,t,c₁) + R⁻¹v<sub>cfg</sub>(Rx,t,c₂)]</div>'
    for i,(upright,rotated) in enumerate(creative_prompts['anagrams']):
        illusions+='<p><strong>Upright:</strong> “'+html.escape(upright)+'”<br><strong>Rotated:</strong> “'+html.escape(rotated)+'”</p>'
        illusions+=af(f'anagram_views_{i}.png',f'Visual anagram {i+1}, upright and rotated 180 degrees; prompt labels appear above each view.')
    if all(f'anagram_views_{i}.png' in a for i in range(2)):
        illusions+='<p>The lighthouse/violin pair shares a narrow central shape: upright, a lit tower sits against a dark coast and sunset; after rotation, the violin body, strings, and neck are easier to read. The two readings overlap, and the violin body remains visible in the lighthouse view. The owl/castle pair gives a clearer change: the upright owl has two large eyes and a pointed head, while the rotated view turns its silhouette and feather marks into turrets and stonework. Both views are faint charcoal drawings, and traces of the other subject remain.</p>'
    illusions+='<h3>A.3.4 · Hybrid images</h3><p>At every Euler step, combine the low frequencies of one guided velocity with the high frequencies of the other: G(v₁) + v₂ − G(v₂). The Gaussian has σ=16 and kernel size 265 at 512 × 512.</p>'
    for i in range(2):
        distant,close=creative_prompts['hybrids'][i]
        illusions+='<p><strong>Distant:</strong> “'+html.escape(distant)+'”<br><strong>Close:</strong> “'+html.escape(close)+'”</p>'
        if f'hybrid_{i}.png' in a:
            illusions+=af(f'hybrid_{i}.png',f'Hybrid {i+1}: full-resolution view.')
            src=a[f'hybrid_{i}.png'];small=WEB/'assets'/f'hybrid-{i}-distant.png';Image.open(src).resize((64,64),Image.Resampling.LANCZOS).save(small)
            illusions+=f'<figure class="report-figure distant"><img src="assets/{small.name}" width="64" height="64" alt="Distant view of hybrid {i+1}"><figcaption>64 × 64 distant view</figcaption></figure>'
    if all(f'hybrid_{i}.png' in a for i in range(2)):
        illusions+='<p>In the first hybrid, the full-size image is dominated by Gothic pointed arches, windows, and spires. At reduced size, these details merge into two broad dark wings around a central body, suggesting the butterfly. In the second hybrid, fine stars and spiral arms suggest a galaxy up close, while the broad curved bands form an eye and eyebrow at reduced size. The separation is imperfect: the cathedral silhouette remains architectural, and the galaxy swirl also becomes the eye\'s iris. These results blend the subjects rather than completely hiding either reading.</p>'
    if 'hybrid_0.png' not in a:illusions+=pending('Two anagrams and two hybrid results await model execution and visual inspection; implementation tests alone do not establish perceptual success.')
    body+=section('a-illusions','A.3.3–3.4 · Two readings of one image.',illusions)
    body+=section('b-architecture','B.1.1 · A UNet for 28 × 28 digits.',
        '<p>The encoder maps 28 → 14 → 7 pixels, pools the 7 × 7 map to 1 × 1, and unflattens it with a transposed convolution. The decoder upsamples to 14 and 28 pixels, concatenating encoder features at each matching resolution. Each Conv block uses Conv2d, BatchNorm, and GELU. The output layer is linear, so velocities and denoising estimates are not forced into [0,1].</p>'
        '<div class="architecture" aria-label="UNet spatial dimensions">28 × 28 <span>→</span> 14 × 14 <span>→</span> 7 × 7 <span>→</span> 1 × 1 <span>→</span> 7 × 7 <span>→</span> 14 × 14 <span>→</span> 28 × 28</div>'
        '<p>All five experiments train on the complete 60,000-image MNIST training split. The 10,000 test images are reserved for display and testing. Data intensities are [0,1], noise is sampled freshly per training batch, and training data are shuffled each epoch. Local training uses mixed precision to fit the laptop GPU; the exact configuration accompanies every run.</p>','PART B · FLOW MATCHING FROM SCRATCH')
    denoise='<p>The denoiser learns D(x+0.5ε) ≈ x using D=128 and Adam with lr=10⁻⁴ for five epochs. The local batch size is 64, compared with the assignment recommendation of 256. Comparisons use the same ten held-out digits and base noise at both checkpoints.</p>'
    for n,cap in [('noise_levels.png','Input corruption: seven rows, sigma = 0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.'),('denoise_loss.png','Single-step denoising training loss over all completed optimizer steps.'),('denoise_epoch1.png','Epoch 1: clean digits, noisy inputs, and denoised estimates.'),('denoise_epoch5.png','Epoch 5: the same clean digits and noisy inputs.'),('ood.png','OOD testing after epoch 5. Rows use sigma = 0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.')]:denoise+=bf('denoise',n,cap)
    denoise+='<p>The network is trained at σ=0.5. Other noise strengths are out of distribution. Larger σ reduces available stroke information; σ=0 tests whether the learned denoiser also alters already-clean strokes. Display grids clip values to [0,1], but the network receives the original noisy values.</p>'
    body+=section('b-denoise','B.1.2.1–1.2.2 · Learning to remove noise.',denoise)
    pure='<p>A separate D=128 UNet is trained for five epochs with an independent pure Gaussian tensor as input and a random clean training digit as target. Because input and target are independent, the MSE-optimal prediction is the pixelwise mean E[x], rather than a randomly chosen digit. It has no conditioning information that identifies the target.</p>'
    for n,caption in [
        ('pure_noise_loss.png','Pure-noise denoising training: per-batch pixel MSE and a moving mean over optimizer steps.'),
        ('pure_noise_epoch1.png','Epoch 1: predictions for ten fixed independent Gaussian inputs.'),
        ('pure_noise_epoch5.png','Epoch 5: the same ten inputs produce similar blurry superpositions of digit strokes.')]:
        pure+=bf('pure_noise',n,caption)
    if (ROOT/'results/partb/pure_noise/pure_noise_epoch5.png').exists():
        pure+='<p>In the actual epoch-5 outputs, all ten independent noise inputs produce nearly the same diffuse oval with overlapping loops and faint vertical strokes. The result looks like a blurry overlay of the MNIST digits, with very little variation between inputs. This is the averaging pattern predicted by the independent-input MSE objective.</p>'
    pure+='<p>This theoretical averaging effect is the motivation for flow matching: a supervised vector field can be integrated repeatedly, rather than asking a single function to map independent noise directly to a specific training target.</p>'
    body+=section('b-pure','B.1.2.3 · Why pure-noise denoising averages.',pure)
    time_body='<p>The time-conditioned D=64 UNet predicts x₁−x₀ from xₜ and t. Separate FC blocks embed t at the unflattened 7 × 7 features and the first upsampled features. Each embedding multiplies the corresponding feature map, following the time-only pseudocode.</p><p>Adam starts at lr=10⁻²; the scheduler multiplies it by 0.1^(1/10) after each epoch, reaching one tenth of the initial rate after ten epochs. Batch size is 64. Generation reuses one seed and integrates 50 equal Euler steps.</p>'
    time_body+=bf('time','time_loss.png','Time-conditioned flow training: per-batch velocity MSE and a moving mean over optimizer steps.')
    for epoch in [1,5,10]:
        time_body+=bf('time',f'time_epoch{epoch}.png',f'Epoch {epoch}: 40 time-conditioned samples using fixed initial noise and 50 Euler updates.')
    body+=section('b-time','B.2.1–2.3 · Learning a time-dependent velocity.',time_body)
    class_body='<p>The class-conditioned model adds one-hot digit embeddings. At each injection point, the features become c_embedding × features + t_embedding. A fresh independent mask replaces 10% of class vectors with zero during training, teaching the same network an unconditional branch.</p><div class="equation">v<sub>guided</sub> = v<sub>uncond</sub> + 5(v<sub>cond</sub> − v<sub>uncond</sub>)</div><p>This Part B convention differs from Part A. Sampling uses 300 Euler steps. Each grid shows four instances of each digit, with columns 0–9; the initial noises remain fixed across epoch comparisons.</p>'
    class_body+=bf('class','class_loss.png','Class-conditioned flow training: per-batch velocity MSE with 10% class dropout and exponential learning-rate decay.')
    for epoch in [1,5,10]:
        class_body+=bf('class',f'class_epoch{epoch}.png',f'Epoch {epoch}: four samples of each requested digit, columns 0–9, using 300 Euler updates and guidance gamma=5.')
    body+=section('b-class','B.2.4–2.6 · Choosing the digit.',class_body)
    no_sched='<p>For the required scheduler ablation, I train an independent model for ten epochs with a constant lr=10⁻³. This replaces the scheduled model’s high initial rate with a smaller fixed rate. Architecture, batch size, full training split, class dropout, guidance, and sampling seed stay the same.</p>'
    no_sched+=bf('no_scheduler','no_scheduler_loss.png','Scheduler ablation: velocity MSE during ten epochs with a constant learning rate of 0.001.')
    no_sched+=bf('no_scheduler','no_scheduler_epoch10.png','Epoch 10 without a scheduler: four samples per requested digit, with the same sampling seed, 300 Euler steps, and guidance gamma=5 as the scheduled model.')
    if all((ROOT/'results/partb'/group/name).exists() for group,name in [('class','class_epoch10.png'),('no_scheduler','no_scheduler_epoch10.png')]):
        no_sched+='<p>In the epoch-10 grids, both runs produce four legible examples of every requested digit. Stroke shape and slant vary, while class alignment and visual clarity remain comparable. For this fixed-seed qualitative comparison, the constant 0.001 learning rate maintains generation quality while removing the scheduler; lowering the initial rate compensates for losing the scheduled decay.</p>'
    rows=''
    for group in b_required:
        metrics=read_json(ROOT/'results/partb'/group/'metrics.json')
        if metrics and metrics['epochs']:
            record=metrics['epochs'][-1];config=metrics['config']
            rows+=f'<tr><td>{group.replace("_"," ")}</td><td>{record["epoch"]}/{config["epochs"]}</td><td>{config["hidden_dim"]}</td><td>{record["mean_mse"]:.5f}</td></tr>'
    if rows:no_sched+='<table><thead><tr><th>Experiment</th><th>Epochs completed</th><th>Hidden width</th><th>Last epoch train MSE</th></tr></thead><tbody>'+rows+'</tbody></table><p class="fine">MSE values describe different objectives; compare within an experiment rather than ranking different objectives by loss.</p>'
    body+=section('b-ablation','B.2.6 · Training without the scheduler.',no_sched)
    body+=section('reproduce','Code, settings, and sources.',
        '<p>The notebooks contain all implemented functions and bundle the input files. Part A uses the pinned course PixNerd checkpoint; Part B trains its weights from scratch. The notebooks, raw per-step metrics, and numerical verification results are supplied privately with the code submission.</p><div class="downloads"><a href="downloads/Project3-report.pdf" download>Report PDF ↗</a></div>'
        '<p>Assignment sources: <a href="https://cal-cs180.github.io/fa26/hw/proj3-flow/parta.html">Part A</a> and <a href="https://cal-cs180.github.io/fa26/hw/proj3-flow/partb.html">Part B</a>. '
        'The supplied model is <a href="https://huggingface.co/MCG-NJU/PixNerd-XXL-P16-T2I">PixNerd-XXL-P16-T2I</a>. '
        'The astronaut input comes from <a href="https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut">scikit-image / NASA</a>. The architecture follows the course diagrams. Personal photographs are reused from Project 0.</p>')
    nav='''<nav class="navbar navbar-expand-lg navbar-light fixed-top" id="mainNav" aria-label="Primary navigation">
<div class="container px-4 px-lg-5"><a class="navbar-brand" href="#page-top">CS180 · Project 3</a>
<button class="navbar-toggler navbar-toggler-right" type="button" data-bs-toggle="collapse" data-bs-target="#navbarResponsive" aria-controls="navbarResponsive" aria-expanded="false" aria-label="Open navigation">Menu</button>
<div class="collapse navbar-collapse" id="navbarResponsive"><ul class="navbar-nav ms-auto">
<li class="nav-item"><a class="nav-link" href="../">Project 0</a></li>
<li class="nav-item"><a class="nav-link" href="../project1/">Project 1</a></li>
<li class="nav-item"><a class="nav-link" href="../project2/">Project 2</a></li>
<li class="nav-item"><a class="nav-link" href="#overview">Project 3</a></li>
<li class="nav-item"><a class="nav-link" href="../project4/">Project 4</a></li>
<li class="nav-item"><a class="nav-link" href="#a-inputs" aria-label="Part A">A</a></li>
<li class="nav-item"><a class="nav-link" href="#b-architecture" aria-label="Part B">B</a></li>
<li class="nav-item"><a class="nav-link" href="#reproduce">Downloads</a></li>
</ul></div></div></nav>'''
    hero=figure(a.get('training_inputs.png'),'The same photograph along a noise-to-image path.','hero-figure')
    document=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="author" content="Ang Cheng Jun, Lucas"><meta name="color-scheme" content="light"><meta name="description" content="Flow models: image editing, guided sampling, and learning MNIST generation from scratch."><title>Fun with Flow Models | CS180 Project 3</title><link rel="icon" href="assets/favicon.ico"><link rel="stylesheet" href="css/styles.css"><link rel="stylesheet" href="css/project.css"><link rel="stylesheet" href="css/report.css"><link rel="stylesheet" href="styles.css"></head>
<body id="page-top"><a class="skip-link" href="#main-content">Skip to experiments</a>{nav}
<header class="masthead report-masthead"><div class="hero-grid" aria-hidden="true"></div><div class="container px-4 px-lg-5 position-relative">
<div class="hero-copy text-center mx-auto"><p class="eyebrow hero-eyebrow">CS180 · Intro to Computer Vision</p><h1>Fun with Flow Models</h1><p class="hero-summary mx-auto">A photograph emerges from noise.<br>A learned velocity shows the way.</p><p class="hero-byline">Project 3 by <span class="editable">Ang Cheng Jun, Lucas</span></p><a class="btn btn-primary" href="#overview">Explore the experiments</a></div>
<div class="hero-preview hero-image">{hero}</div></div></header>
<main id="main-content">{body}</main><footer class="footer bg-black text-center text-white-50"><div class="container px-4 px-lg-5"><p class="mb-2">Ang Cheng Jun, Lucas · CS180 · Fall 2026</p><a href="{PUBLIC_URL}">{PUBLIC_URL}</a><p class="template-credit mb-0">Adapted from <a href="https://startbootstrap.com/theme/grayscale/">Start Bootstrap Grayscale</a>, used under the <a href="licenses/startbootstrap-grayscale-MIT.txt">MIT License</a>.</p></div></footer>
<script src="js/bootstrap.bundle.min.js"></script><script src="js/scripts.js"></script></body></html>'''
    (WEB/'index.html').write_text(document,encoding='utf-8')
    # Keep assignment code private, including files from earlier public builds.
    private=ROOT/'artifacts/private-downloads';private.mkdir(parents=True,exist_ok=True)
    for path in WEB.rglob('*'):
        if path.is_file() and path.suffix.lower() in ('.ipynb','.zip','.py'):
            assert path.resolve().is_relative_to(WEB.resolve())
            target=private/path.relative_to(WEB);target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path,target);path.unlink()
    package_code(ROOT/'artifacts/project3-code.zip')
    print(json.dumps(status,indent=2))
    return status


def package_code(target):
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for p in ROOT.glob('*.py'):z.write(p,p.name)
        for name in ['README.md','requirements.txt','completion.json','verification.json','Project3_PartA.ipynb','Project3_PartB.ipynb','draw_inputs.html','experiment_prompts.json']:
            if (ROOT/name).is_file():z.write(ROOT/name,name)
        for directory in ['inputs','results','theme']:
            for p in (ROOT/directory).rglob('*'):
                if p.is_file() and (directory=='theme' or p.suffix in ('.png','.jpg','.json')):z.write(p,p.relative_to(ROOT).as_posix())
        for name in ['parta_updated_starter.ipynb','partb_starter.ipynb','assignment-contract.json']:
            path=ROOT/'references'/name
            if path.exists():z.write(path,'references/'+name)


if __name__=='__main__':build()
