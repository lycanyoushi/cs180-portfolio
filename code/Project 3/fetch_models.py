"""Download pinned Part A weights without changing the user's global cache."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ['HF_HOME']=str(ROOT/'.cache/huggingface')
os.environ['HF_HUB_DISABLE_XET']='1'
from huggingface_hub import hf_hub_download, snapshot_download

if __name__=='__main__':
    p=hf_hub_download('MCG-NJU/PixNerd-XXL-P16-T2I','model.ckpt',
                      revision='9fa8836b553976b88a3b27649ed1628499e02bf9')
    print('Image model downloaded:',p,flush=True)
    p=snapshot_download('Qwen/Qwen3-1.7B',revision='70d244cc86ccca08cf5af4e1e306ecf908b1ad5e',
                         allow_patterns=['*.json','*.safetensors','merges.txt','vocab.json','*.model'])
    print('Text model downloaded:',p,flush=True)
