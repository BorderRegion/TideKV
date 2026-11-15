"""CPU audit of actual upstream history ownership and attention masks."""
import datetime
import hashlib
import json
import os
from pathlib import Path

import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from src.model.kv_cache import LayerKVCache

R = Path('/home/ws/work/kv_video_exp')
D = R / 'research'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def audit(window):
    # Keep the upstream sparse block size, but use small CPU head geometry.
    t = 128
    cache = LayerKVCache(1, 1, window*t, 2, torch.float32, t, 8)
    owners = {}
    records = []
    for frame in range(320):
        kv = torch.full((2, 1, 1, t, 2), float(frame))
        pos = TensorDict({'f_pos': torch.full((1, t), frame, dtype=torch.long)}, batch_size=[])
        slot = ((frame+7)//8) % (window//8)
        expected = set(owners) - ({slot} if frame % 8 == 0 else set())
        expected.add(window)  # The current frame lives in the physical tail.
        _, _, mask = cache.upsert(kv, pos, False)
        count = int(mask.full_kv_num_blocks[0, 0, 0])
        indices = mask.full_kv_indices[0, 0, 0, :count].tolist()
        assert set(indices) == expected and len(indices) == len(expected)
        assert torch.all(cache.kv[:, :, :, window*t:] == frame)
        if frame % 8 == 0:
            owners[slot] = frame
        assert int(cache.written.sum()) == (len(owners)+1)*t
        for bucket, owner in owners.items():
            assert torch.all(cache.kv[:, :, :, bucket*t:(bucket+1)*t] == owner)
        assert not cache.written[(window//8)*t:window*t].any()
        if frame in [0, 120, 136, 248, 249, 272, 319]:
            records.append(dict(frame=frame, persistent_blocks=len(owners),
                attended_blocks_including_tail=count,
                attended_history_frame_ids=sorted(owners[b] for b in expected if b != window),
                oldest_persistent_frame=min(owners.values())))
    assert len(owners) == window//8
    return dict(global_window=window, global_pinned_dilation=8,
        actual_persistent_slots=window//8, checked_frames=320,
        masked_unused_physical_slots=window-window//8, checkpoints=records)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized()
    cfg_path = R/'resources/waypoint_local_realtime_01/dit/config.yaml'
    cfg = OmegaConf.load(cfg_path)
    global_layers = [i for i in range(cfg.n_layers)
        if (i-cfg.global_attn_offset % cfg.global_attn_period) % cfg.global_attn_period == 0]
    assert global_layers == [3, 7, 11, 15, 19, 23]
    assert cfg.global_window == 128 and cfg.global_pinned_dilation == 8
    assert cfg.local_window == 16 and cfg.height*cfg.width == 512
    frame_bytes = 2*cfg.n_kv_heads*(cfg.height*cfg.width)*(cfg.d_model//cfg.n_heads)*2
    assert frame_bytes == 2*2**20
    results = [audit(128), audit(256)]
    memory = []
    for window in [128, 256]:
        memory.append(dict(global_window=window,
            allocated_KV_MiB=(18*17+6*(window+1))*frame_bytes/2**20,
            actual_persistent_KV_MiB=(18*16+6*(window//8))*frame_bytes/2**20,
            current_tail_KV_MiB=24*frame_bytes/2**20))
    files = [Path(__file__), cfg_path, D/'Waypoint_Official_Source_01/src/model/kv_cache.py',
        D/'Waypoint_Official_Source_01/src/model/attn.py']
    result = dict(status='passed_extended_history38_CPU_audit',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        results=results, full_model_memory=memory, global_layer_indices=global_layers,
        sources=[dict(path=str(p), sha256=sha(p)) for p in files], CUDA_initialized=False,
        generated_model_blocks=0, new_download_bytes=0, new_media_transfer_bytes=0,
        scope='Actual upstream CPU upsert/mask audit. Small head geometry, original sparse block size. No speed or quality measurement.',
        qualification='Global256 is an experimental inference history extension, not a validated training preset. n_frames512 is not evidence of trained history support.')
    assert not torch.cuda.is_initialized()
    target = D/'Waypoint_Extended_History_38_CPU_audit.json'
    with target.open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
