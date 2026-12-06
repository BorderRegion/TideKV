"""Identify exact code and packages used on the GPU host, without inheriting environment secrets."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys


root = Path.home()/"work/kv_video_exp"
src = Path(__file__).resolve().parent
out = Path(sys.argv[1])
def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

vllm = Path.home()/"vllm-repro/lib/python3.12/site-packages"
versions = {d.metadata["Name"].lower():d.version for d in importlib.metadata.distributions(path=[str(vllm)])
            if d.metadata["Name"].lower() in ("vllm","torch","flashinfer-python")}
ling_site = root/"envs/flashdreams-lingbot-01/lib/python3.12/site-packages"
ling_versions = {d.metadata["Name"].lower():d.version for d in importlib.metadata.distributions(path=[str(ling_site)])
                 if d.metadata["Name"].lower() in ("torch","triton","torchvision")}
public_files = ["vllm/v1/core/single_type_kv_cache_manager.py","vllm/v1/core/block_pool.py",
                "vllm/v1/kv_cache_interface.py","vllm/vllm_flash_attn/flash_attn_interface.py"]
probe_files = ["probe_lingbot_retry_102.py","lingbot_retry_ablation_102.py","probe_lingbot_grid97.py",
               "lingbot_grid97_recovery.py","lingbot_grid97_protocol.py","lingbot_cancellable_control_01.py",
               "analyze_lingbot_grid97.py","lingbot_timed_input_01.py"]
upstream = root/"src/flashdreams-lingbot-01"
result = dict(
    command="python3 src/launch.py paired01; python3 src/finalize.py paired01",
    run_relative_to_experiment_root="runs/lingbot_paged_comparison/paired01",
    gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,driver_version",
                                 "--format=csv,noheader"],text=True).strip(),
    vllm_packages=versions,video_packages=ling_versions,
    video_git=subprocess.check_output(["git","-C",upstream,"rev-parse","HEAD"],text=True).strip(),
    sources={p.name:fingerprint(p) for p in sorted(src.glob("*.py"))},
    official_vllm_modules={name:fingerprint(vllm/name) for name in public_files},
    previous_experiment_modules={name:fingerprint(root/"research"/name) for name in probe_files},
    video_modules={str(p.relative_to(upstream)):fingerprint(p) for p in (
        upstream/"integrations_v2/lingbot/impl/transformer/impl/modules.py",
        upstream/"flashdreams/flashdreams/core/attention/kvcache.py",
        upstream/"flashdreams/flashdreams/accelerated/multi_head_attention/triton/scaled_fp8_attention.py")},
    fixed_trace_sha256=fingerprint(root/"runs/tidekv_grid97_v2/scene00/formal_1_smooth_uniform_row.json")
)
out.write_text(json.dumps(result,indent=2)+"\n")
