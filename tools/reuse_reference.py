"""PyTorch fp32 reference taps for RE-USE-laughter on one 10 s mono chunk (official model code, CPU loop scan).

  ~/works/scratch/pipeline-search/.venv-restore/bin/python -I tools/reuse_reference.py IN_STEREO.wav START_S OUT.safetensors
"""
import sys, os, numpy as np, soundfile as sf, torch
sys.path.insert(0, os.path.expanduser('~/works/scratch/pipeline-search/restore-work'))
from reuse import ReUse, make_even, RELU
from safetensors.torch import save_file

src, start_s, out_path = sys.argv[1], float(sys.argv[2]), sys.argv[3]
torch.set_num_threads(8)
y, sr = sf.read(src, dtype='float32', always_2d=True)
assert sr == 44100
s0 = int(start_s * sr)
x = torch.from_numpy((0.70710678 * y[s0:s0 + 10 * sr].sum(1)).astype(np.float32))[None]   # [1, 441000]
r = ReUse('reuse_laugh', device='cpu', scan='loop')
m = r.model
s = r.cfg['stft_cfg']
n_fft = make_even(s['n_fft'] * sr // s['sampling_rate']); hop = make_even(s['hop_size'] * sr // s['sampling_rate'])
win = make_even(s['win_size'] * sr // s['sampling_rate'])
print('n_fft', n_fft, 'hop', hop, 'win', win)
taps = {'input': x[0].clone()}
def grab(name):
    def h(mod, inp, out): taps[name] = out.detach().float().contiguous().clone()
    return h
m.dense_encoder.dense_conv_1.register_forward_hook(grab('enc.conv1'))
m.dense_encoder.dense_block.register_forward_hook(grab('enc.dense'))
m.dense_encoder.register_forward_hook(grab('enc'))
m.TSMamba[0].time_mamba.forward_blocks.register_forward_hook(grab('b0.time.fw'))
m.TSMamba[0].time_mamba.register_forward_hook(grab('b0.time'))
for i in (0, 1, 14, 29): m.TSMamba[i].register_forward_hook(grab(f'block{i}'))
m.mask_decoder.dense_block.register_forward_hook(grab('mag.dense'))
m.mask_decoder.up_conv1.register_forward_hook(grab('mag.up1'))
m.mask_decoder.register_forward_hook(grab('mag'))
m.phase_decoder.register_forward_hook(grab('pha'))
with torch.no_grad():
    cf = r.cfg['model_cfg']['compress_factor']
    mag, pha, _ = r.stfts.mag_phase_stft(x, n_fft=n_fft, hop_size=hop, win_size=win, compress_factor=cf, center=True, addeps=False)
    taps['stft.mag'] = mag[0].contiguous(); taps['stft.pha'] = pha[0].contiguous()
    amp_g, pha_g, _ = m(mag, pha)
    taps['amp_g'] = amp_g[0].contiguous(); taps['pha_g'] = pha_g[0].contiguous()
    out = r._chunk(x, n_fft, hop, win)
    taps['output'] = out[0].contiguous()
save_file({k: v.contiguous() for k, v in taps.items()}, out_path)
print({k: tuple(v.shape) for k, v in taps.items()})
