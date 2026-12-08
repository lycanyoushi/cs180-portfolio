"""Refresh local artifacts at checkpoints; publish once all Part B runs finish."""
import json
import time
import traceback
from pathlib import Path
from finish_report import finish
ROOT=Path(__file__).resolve().parent
GROUPS={'denoise':5,'pure_noise':5,'time':10,'class':10,'no_scheduler':10}


def snapshot():
    progress={}
    for group in GROUPS:
        path=ROOT/'results/partb'/group/'metrics.json'
        if path.exists():
            data=json.loads(path.read_text());progress[group]=len(data['epochs'])
        else:progress[group]=0
    return progress


if __name__=='__main__':
    previous=None;last_progress=time.monotonic()
    try:
        while True:
            progress=snapshot()
            if progress!=previous:
                # Training writes epoch metrics before checkpoint sample figures.
                time.sleep(20)
                finished=all(progress[k]>=v for k,v in GROUPS.items())
                if finished:
                    # Allow the final 300-step sampling and PNG exports to finish.
                    final=ROOT/'results/partb/no_scheduler/no_scheduler_epoch10.png'
                    while not final.exists():time.sleep(20)
                    time.sleep(10)
                status=finish(publish=finished)
                state={'state':'part_b_complete' if finished else 'training','epochs':progress,
                       'project_complete':status['complete'],'automatically_publish_when_part_b_finishes':True}
                (ROOT/'background-state.json').write_text(json.dumps(state,indent=2),encoding='utf-8')
                print(json.dumps(state),flush=True)
                previous=progress;last_progress=time.monotonic()
                if finished:break
            if time.monotonic()-last_progress>2700:
                raise RuntimeError('No new completed epoch for 45 minutes; inspect training logs')
            time.sleep(20)
    except BaseException:
        error=traceback.format_exc()
        (ROOT/'background-state.json').write_text(json.dumps({'state':'error','error':error,'epochs':snapshot()},indent=2),encoding='utf-8')
        raise
