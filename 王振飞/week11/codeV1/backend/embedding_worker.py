"""Local-only JSONL embedding worker; stdout is reserved for protocol messages."""
import json
import os
import sys

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
sys.stdin.reconfigure(encoding='utf-8')
sys.stdout.reconfigure(encoding='utf-8')

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

model_path = os.environ['EMBEDDING_MODEL_PATH']
device = os.environ.get('EMBEDDING_DEVICE', 'auto')
automatic_device = device == 'auto'
if device == 'auto':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side='left')
model = AutoModel.from_pretrained(model_path, local_files_only=True,
    torch_dtype=torch.float16 if device.startswith('cuda') else torch.float32).eval()
try:
    model = model.to(device)
except RuntimeError as error:
    if not automatic_device or 'out of memory' not in str(error).lower():
        raise
    device = 'cpu'
    model = model.to('cpu').float()
    torch.cuda.empty_cache()

def encode(texts):
    batch = tokenizer(texts, padding=True, truncation=True, max_length=1024, return_tensors='pt').to(device)
    with torch.inference_mode():
        hidden = model(**batch, use_cache=False).last_hidden_state[:, -1]
        return F.normalize(hidden.float(), p=2, dim=1).cpu().tolist()

print(json.dumps({'ready': True, 'dimension': model.config.hidden_size, 'device': device}), flush=True)
for line in sys.stdin:
    request = None
    try:
        request = json.loads(line)
        texts = request['texts']
        if request.get('query'):
            texts = [f'Instruct: Retrieve user memories relevant to the current question.\nQuery:{text}' for text in texts]
        try:
            vectors = encode(texts)
        except RuntimeError as error:
            if not automatic_device or device == 'cpu' or 'out of memory' not in str(error).lower():
                raise
            device = 'cpu'
            model = model.to('cpu').float()
            torch.cuda.empty_cache()
            vectors = encode(texts)
        print(json.dumps({'id': request['id'], 'vectors': vectors, 'device': device}), flush=True)
    except Exception as error:
        print(json.dumps({'id': request.get('id') if request else None, 'error': str(error)}), flush=True)
