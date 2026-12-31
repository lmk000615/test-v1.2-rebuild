"""Offline frozen encoders for 4 s at 16 kHz. Keep one model per worker.

Call load() outside inference_mode to support later adapter injection. The returned
encode() keeps gradient tracking under caller control, including after thawing.
"""
import importlib
import json
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
if __package__:
    from .weights import ensure, INDEX, REPOS
else:
    from weights import ensure, INDEX, REPOS


@contextmanager
def _sed_imports():
    # Both pinned projects own the top-level names models and config.
    # Keep serial loads independent. Never load them concurrently in one worker.
    def owned(key):
        return key.partition('.')[0] in {'models', 'config', 'helpers'}
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if owned(k)}
    old_path = sys.path[:]
    try:
        yield
    finally:
        sys.path[:] = old_path
        for k in list(sys.modules):
            if owned(k):
                del sys.modules[k]
        sys.modules.update(saved)


def _blocked_download(*args, **kwargs):
    raise RuntimeError("Unexpected implicit download. First verify the runtime using weights.py.")


def _mel(extractor, y):
    # CED's extractor creates a CPU-only transform. Process on CPU for that model.
    # Preserve per-sample top_db behavior even when adjacent items have different gains.
    x = y.cpu() if extractor.__class__.__name__ == "CedFeatureExtractor" else y
    return torch.cat([extractor(row[None])["input_values"] for row in x]).to(y.device)


def sed(i,path):
    repo=path.parents[1]/REPOS[INDEX[i]['repo']][0]
    sys.path.insert(0,str(repo))
    if i==2:
        # The upstream wrapper imports Mamba2 globally even when only tf is selected.
        # Skip exactly that optional import. The tf branch and loading logic remain upstream.
        import ast
        source=repo/'models'/'prediction_wrapper.py'
        tree=ast.parse(source.read_text('utf8'))
        tree.body=[n for n in tree.body if not (isinstance(n,ast.ImportFrom) and n.module=='mamba_ssm')]
        wrap=types.ModuleType('preds_tf_only')
        exec(compile(tree,str(source),'exec'),wrap.__dict__)
        from models.efficient_cnns.fmn.fmn_wrapper import FrameMNWrapper
        from models.efficient_cnns.fmn.utils import NAME_TO_WIDTH
        base=FrameMNWrapper(NAME_TO_WIDTH('fmn10'))
        kw=dict(embed_dim=base.state_dict()['fmn.features.16.1.bias'].shape[0],seq_model_type='tf',seq_model_dim=256)
    else:
        from models import prediction_wrapper as wrap
        mod,cls={1:('atstframe.ATSTF_wrapper','ATSTWrapper'),3:('beats.BEATs_wrapper','BEATsWrapper'),
                 5:('frame_passt.fpasst_wrapper','FPaSSTWrapper'),6:('m2d.M2D_wrapper','M2DWrapper'),
                 10:('asit.ASIT_wrapper','ASiTWrapper')}[i]
        module=importlib.import_module('models.'+mod)
        if i==5:
            # Strictly load the complete strong checkpoint below. The ImageNet
            # initialization that would otherwise be fetched is overwritten.
            from functools import partial
            module.get_model=partial(module.get_model,pretrained=False)
        base=getattr(module,cls)()
        kw=dict(embed_dim=base.m2d.cfg.feature_d if i==6 else 768)
    wrap.RESOURCES_FOLDER=str(path)
    file=path/INDEX[i]['file']
    wrap.download_url_to_file = _blocked_download
    model=wrap.PredictionsWrapper(base,checkpoint=file.stem,**kw)
    model.head_type=None
    def encode(y):
        x=F.pad(y,(0,96000))
        mel = (torch.cat([model.mel_forward(row[None]) for row in x])
               if i == 1 else model.mel_forward(x))
        z=model(mel)
        if z.shape[1]!=250: raise ValueError(f'unexpected SED output {z.shape}')
        return z[:,:100]
    return model,encode

def unpack_hf(i,path):
    # Import explicitly reviewed files at the frozen revision. Disable removed docstring
    # decorators in legacy Transformers models without changing numerical code.
    import transformers.utils as utils
    from safetensors.torch import load_file
    if i in (4,9):
        for fn in ('add_code_sample_docstrings','add_start_docstrings','add_start_docstrings_to_model_forward'):
            if not hasattr(utils,fn):setattr(utils,fn,lambda *args,**kwargs:lambda x:x)
    pkg=types.ModuleType(f'hh_encoder_{i}')
    pkg.__path__=[str(path)]
    sys.modules[pkg.__name__]=pkg
    def sub(name):return importlib.import_module(pkg.__name__+'.'+name)
    cfg=json.loads((path/'config.json').read_text('utf8'))
    prep=json.loads((path/'preprocessor_config.json').read_text('utf8'))
    for k in ('auto_map','feature_extractor_type','model_input_names'):prep.pop(k,None)
    if i==9:
        # The encoder does not need the 527-class label table or classification head.
        cfg['outputdim']=0
        config=sub('configuration_ced').CedConfig(**cfg)
        model=sub('modeling_ced').CedModel(config)
        extractor=sub('feature_extraction_ced').CedFeatureExtractor(**prep)
        def encode(y):
            z=model(_mel(extractor,y)).logits
            return z.reshape(z.shape[0],model.patch_embed.grid_size[0],-1,z.shape[-1]).mean(1)
    if i==4:
        config=sub('configuration_dasheng').DashengConfig(**cfg)
        model=sub('modeling_dasheng').DashengModel(config)
        extractor=sub('feature_extraction_dasheng').DashengFeatureExtractor(**prep)
        def encode(y):
            z=model(_mel(extractor,y)).hidden_states
            return z[:,1:] if model.encoder.pooling=='token' else z
    if i==7:
        config=sub('configuration_audio').AudioEmbeddingConfig(**cfg)
        if config.extraction_preset!='native_one_phase': raise ValueError('wrong BEST-RQ preset')
        model=sub('modeling_audio').AudioEmbeddingModel(config)
        def encode(y):return model(input_values=y).last_hidden_state
    sd=load_file(str(path/'model.safetensors'))
    if i==9:
        sd={k.removeprefix('encoder.'):v for k,v in sd.items() if k.startswith('encoder.')}
    model.load_state_dict(sd,strict=True)
    return model,encode

def pe_audio(path):
    from transformers import PeAudioFeatureExtractor,PeAudioFrameLevelModel
    from torchaudio.functional import resample
    processor=PeAudioFeatureExtractor.from_pretrained(str(path),local_files_only=True)
    model,details=PeAudioFrameLevelModel.from_pretrained(str(path),local_files_only=True,output_loading_info=True,use_safetensors=True)
    for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'):
        if details.get(k):raise ValueError((k,list(details[k])[:10]))
    def encode(y):
        raw=resample(y.cpu(),16000,48000).numpy()
        inputs=processor([r for r in raw],sampling_rate=48000,return_tensors='pt',padding=False)
        values=inputs['input_values'].reshape(len(y),1,192000).to(y.device)
        return model.get_audio_embeds(input_values=values)
    return model,encode


# Native implementation for the pinned MIT EAT pretrain variant only.
# The fixed position tensor is supplied by the checkpoint and must be present.
class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(768, 2304)
        self.proj = nn.Linear(768, 768)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, 12, 64).permute(2, 0, 3, 1, 4).unbind(0)
        logits = (q * 0.125) @ k.transpose(-1, -2)
        probs = logits.softmax(-1, dtype=torch.float32).to(q.dtype)
        return self.proj((probs @ v).transpose(1, 2).reshape(b, n, d))


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(768, eps=1e-6)
        self.attn = _Attention()
        self.norm2 = nn.LayerNorm(768, eps=1e-6)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(768, 3072)
        self.mlp.fc2 = nn.Linear(3072, 768)

    def forward(self, x):
        x = self.norm1(x + self.attn(x))
        return self.norm2(x + self.mlp.fc2(F.gelu(self.mlp.fc1(x))))


class EATBase(nn.Module):
    def __init__(self):
        super().__init__()
        m = self.model = nn.Module()
        m.local_encoder = nn.Module()
        m.local_encoder.proj = nn.Conv2d(1, 768, 16, stride=16)
        m.extra_tokens = nn.Parameter(torch.zeros(1, 1, 768))
        m.fixed_positional_encoder = nn.Module()
        m.fixed_positional_encoder.positions = nn.Parameter(
            torch.zeros(1, 768 * 8, 768), requires_grad=False)
        m.pre_norm = nn.LayerNorm(768, eps=1e-6)
        m.blocks = nn.ModuleList(_Block() for _ in range(12))

    def forward(self, x):
        m = self.model
        patches = m.local_encoder.proj(x).flatten(2).transpose(1, 2)
        patches = patches + m.fixed_positional_encoder.positions[:, :patches.size(1)]
        tokens = m.pre_norm(torch.cat([m.extra_tokens.expand(len(x), -1, -1), patches], 1))
        for block in m.blocks:
            tokens = block(tokens)
        # Local projection flattens time-major then frequency-minor.
        return tokens[:, 1:].reshape(len(x), 25, 8, 768).mean(2)


def eat(path):
    from safetensors.torch import load_file
    from torchaudio.compliance.kaldi import fbank
    config = json.loads((path / "config.json").read_text("utf-8"))
    if config["model_variant"] != "pretrain" or config["layer_norm_first"]:
        raise ValueError("unexpected EAT configuration")
    model = EATBase()
    model.load_state_dict(load_file(str(path / "model.safetensors")), strict=True)

    def encode(y):
        spec = torch.stack([
            fbank((x - x.mean())[None], htk_compat=True, sample_frequency=16000,
                  use_energy=False, window_type="hanning", num_mel_bins=128,
                  dither=0., frame_shift=10.) for x in y])
        if spec.shape[1:] != (398, 128):
            raise ValueError(f"unexpected EAT fbank size {spec.shape}")
        # Two blank frames complete the last patch. Pad before normalization.
        mel = (F.pad(spec, (0, 0, 0, 2)) + 4.268) / (2 * 4.569)
        return model(mel[:, None])
    return model, encode


def load(i: int, device: str, runtime: Path):
    """Return (frozen_model, encode). Only verified local assets may be used."""
    path = ensure(runtime, i, offline=True)
    if i == 11:
        model, raw = eat(path)
    elif i == 8:
        model, raw = pe_audio(path)
    elif i in (4, 7, 9):
        model, raw = unpack_hf(i, path)
    else:
        with _sed_imports():
            model, raw = sed(i, path)
    model.requires_grad_(False).eval().to(device)
    target = next(model.parameters()).device

    def encode(y):
        if y.ndim != 2 or not len(y) or y.shape[1] != 64000 or y.dtype != torch.float32:
            raise ValueError("expected nonempty FP32 [B,64000] mono audio at 16 kHz")
        if y.device != target:
            raise ValueError(f"expected {target}, got {y.device}")
        z = raw(y)
        expected = (len(y), INDEX[i]["frames4"], INDEX[i]["dim"])
        if tuple(z.shape) != expected or z.device != target:
            raise ValueError(f"model {i}: expected {expected} on {target}, got {z.shape} on {z.device}")
        return z.float()

    return model, encode
