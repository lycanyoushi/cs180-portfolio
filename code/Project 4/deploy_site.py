"""Publish Projects 3/4 and retire removed files while preserving other pages."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import quote
import time
import requests
ROOT=Path(__file__).resolve().parent
SITE_ID='f57bafda-ac54-44f3-9d41-31a2abd5ef80'
SITE_URL='https://musical-scone-86c87c.netlify.app'


def publish(publish=False):
    config=json.loads((Path(os.environ['APPDATA'])/'netlify/Config/config.json').read_text())
    token=config['users'][config['userId']]['auth']['token']
    session=requests.Session();session.headers['Authorization']='Bearer '+token
    session.headers['User-Agent']='CS180-Project4/1.0'
    def api(path,method='GET',**kwargs):
        r=session.request(method,'https://api.netlify.com/api/v1/'+path,timeout=90,**kwargs)
        if not r.ok:raise RuntimeError(f'Netlify {method} failed with HTTP {r.status_code}')
        return r.json() if r.content else {}
    site=api('sites/'+SITE_ID)
    if site.get('ssl_url')!=SITE_URL:raise RuntimeError('Existing site identity mismatch')
    previous=site['published_deploy']['id']
    live=api('sites/'+SITE_ID+'/files')
    # Inherit digests for all existing assets; no prior page is replaced from a stale local copy.
    digests={f['path']:f['sha'] for f in live}
    # Netlify's file inventory normalizes filename case. Reuse those paths so
    # an update cannot retain the old bytes under a second casing of a name.
    canonical={name.casefold():name for name in digests}
    files={}
    roots=[(ROOT/'web','/project4/')]
    if (ROOT.parent/'Project 3/web/index.html').is_file():
        roots.append((ROOT.parent/'Project 3/web','/project3/'))
    for directory,prefix in roots:
        for p in directory.rglob('*'):
            if p.is_file():
                if p.suffix.lower() in ('.py','.ipynb','.zip'):
                    raise RuntimeError('Assignment code must remain private: '+str(p))
                name=prefix+p.relative_to(directory).as_posix()
                files[canonical.get(name.casefold(),name)]=p.read_bytes()
    # Add navigation using current live HTML and preserve every other byte of these pages.
    for name in ['/index.html','/project1/index.html','/project2/index.html','/project3/index.html']:
        if name in files:continue
        response=requests.get(SITE_URL+name,timeout=30);response.raise_for_status()
        raw=response.content
        # Match the Grayscale navigation used by the previous reports.
        marker=b'</ul>'
        nav_end=raw.find(b'</nav>');nav_start=raw.find(b'<nav')
        if nav_start<0 or nav_end<nav_start:raise RuntimeError('Cannot find existing navigation: '+name)
        nav=raw[nav_start:nav_end]
        if b'Project 4</a>' not in nav:
            target=b'project4/' if name=='/index.html' else b'../project4/'
            addition=b'<li class="nav-item"><a class="nav-link" href="'+target+b'">Project 4</a></li>\n'
            if marker not in nav:raise RuntimeError('Cannot find navigation list: '+name)
            anchor=nav.find(b'<li class="nav-item"><a class="nav-link" href="#a-')
            updated=nav[:anchor]+addition+nav[anchor:] if anchor>=0 else nav.replace(marker,addition+marker,1)
            files[name]=raw[:nav_start]+updated+raw[nav_end:]
    original=dict(digests)
    scopes=tuple(prefix for _,prefix in roots)
    removed=sorted(name for name in original if name.startswith(scopes) and name not in files)
    for name in removed:del digests[name]
    for name,data in files.items():digests[name]=hashlib.sha1(data).hexdigest()
    if any(not name.startswith(scopes) for name in removed):raise AssertionError('Removal outside the selected projects')
    modified=[p for p in original if p in digests and digests[p]!=original[p]]
    if not set(modified)<={'/index.html','/project1/index.html','/project2/index.html'}|{p for p in original if p.startswith(scopes)}:
        raise AssertionError('Unexpected modification outside Projects 3/4/navigation')
    out=ROOT/'artifacts';out.mkdir(exist_ok=True)
    plan={'site_id':SITE_ID,'site_url':SITE_URL,'previous_deploy_id':previous,'preserved_file_count':len(original),
          'total_file_count':len(digests),'modified_existing_files':modified,'removed_files':removed,'new_files':sorted(set(digests)-set(original))}
    (out/'deployment-plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in plan.items() if k!='new_files'},indent=2),flush=True)
    if not publish:return plan
    fresh=api('sites/'+SITE_ID)
    if fresh['published_deploy']['id']!=previous:raise RuntimeError('Live deployment changed during preparation; rebuild the plan')
    deploy=api('sites/'+SITE_ID+'/deploys','POST',json={'files':digests,'draft':False,'title':'Projects 3/4: private code, current figures and corrected mosaics report'})
    receipt=dict(plan,deploy_id=deploy['id'],state=deploy['state'])
    receipt_path=out/'deployment.json'
    receipt_path.write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    by_sha={hashlib.sha1(data).hexdigest():(name,data) for name,data in files.items()}
    for i,sha in enumerate(deploy.get('required',[]),1):
        if sha not in by_sha:raise RuntimeError('Netlify requested a previously live asset that is not available locally')
        name,data=by_sha[sha]
        api('deploys/'+deploy['id']+'/files/'+quote(name.lstrip('/'),safe='/'),'PUT',data=data,
            headers={'Content-Type':'application/octet-stream'})
        print('Uploaded',i,flush=True)
    for _ in range(60):
        current=api('deploys/'+deploy['id']);receipt['state']=current['state']
        receipt_path.write_text(json.dumps(receipt,indent=2),encoding='utf-8')
        if current['state']=='ready':
            if api('sites/'+SITE_ID)['published_deploy']['id']!=deploy['id']:raise RuntimeError('Ready deployment was not published')
            receipt['published_url']=SITE_URL+'/project4/'
            receipt_path.write_text(json.dumps(receipt,indent=2),encoding='utf-8')
            print('Published:',receipt['published_url'],flush=True);return receipt
        if current['state'] in ('error','failed'):raise RuntimeError('Netlify deployment failed')
        time.sleep(2)
    raise RuntimeError('Deployment still processing; inspect saved deployment ID')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--publish',action='store_true');args=parser.parse_args();publish(args.publish)
