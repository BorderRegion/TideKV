"""A separate correctness check with the official DMD 21-frame allocation and full attention."""
import gc
import json
import torch
from self_forcing_99 import BLOCK, CAP, DEVICE, DTYPE, RUN, copy_tree, decode, do_run, load, sample


def main():
    out = RUN / "default01"
    out.mkdir(exist_ok=False)
    torch.set_num_threads(4)
    with torch.inference_mode():
        gen, vae, ctx, steps, cls, native, _, weights = load()
        gen.model.local_attn_size = -1
        for block in gen.model.blocks:
            block.self_attn.local_attn_size = -1
            block.self_attn.max_attention_size = 32760
        # Both the no-candidate oracle and direct re-entry use unmodified native attention.
        env = (gen, vae, ctx, steps, cls, native, native, weights)
        kv = [{"k":torch.zeros((1,32760,12,128),device=DEVICE,dtype=DTYPE),
               "v":torch.zeros((1,32760,12,128),device=DEVICE,dtype=DTYPE),
               "global_end_index":torch.zeros(1,device=DEVICE,dtype=torch.long),
               "local_end_index":torch.zeros(1,device=DEVICE,dtype=torch.long)} for _ in range(30)]
        cross = [dict(is_init=False) for _ in kv]
        vae.model.clear_cache()
        for pos in (0,BLOCK):
            z,_ = sample(gen,ctx[:1],steps,kv,cross,pos,91801+pos,True)
            decode(vae,z)
        parent = copy_tree([kv,cross,vae.model._feat_map],"cpu")
        vae.model.clear_cache()
        del kv,cross,z
        gc.collect()
        records = []
        for arm in ("oracle","native"):
            row = do_run(env,parent,arm,91851,True)
            records.append(row)
            with (out/"rows.jsonl").open("a") as f:
                f.write(json.dumps(row)+"\n")
            print(arm,row["frames"],row["peak_allocated"],flush=True)
        for state in ("accepted","following"):
            assert records[0][state] == records[1][state], state
        assert records[1]["rejected_differs"]
        (out/"result.json").write_text(json.dumps(dict(rows=records,weights=weights,
               actual_default_attention=-1,cache_tokens=32760,accepted_start=CAP,
               accepted_history_frames=6,following_history_frames=9,all_exact=True),indent=2))
        print("default all exact",flush=True)


if __name__ == "__main__":
    main()
