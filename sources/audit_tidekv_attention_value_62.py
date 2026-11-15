"""CPU mathematics/source audit, recorded before the value61 result is read."""
import ast
import datetime
import hashlib
import json
import math
from pathlib import Path

R=Path('/home/ws/work/kv_video_exp');D=R/'research'
OUT=R/'reports/TideKV_Attention_Value_62'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def softmax(xs):
    maximum=max(xs);v=[math.exp(x-maximum) for x in xs];total=sum(v)
    return [x/total for x in v]


def main():
    assert not OUT.exists()
    # One fixed parent, one unchanged competing key, and three real queries.
    # Parent key changes from0to2, competing key1, values[1,0] unchanged.
    cases=[]
    for q in (-5.0,0.0,5.0):
        old=softmax([0.0*q,1.0*q]);new=softmax([2.0*q,1.0*q])
        y=old[0];yp=new[0]
        value_term=0.0
        routing_term=sum((an-ao)*v for an,ao,v in zip(new,old,[1.0,0.0]))
        assert abs(yp-y-value_term-routing_term)<1e-15
        cases.append(dict(query=q,old_parent_attention_mass=old[0],
            new_parent_attention_mass=new[0],old_output=y,new_output=yp,
            absolute_output_change=abs(yp-y),value_change_term=value_term,
            attention_routing_change_term=routing_term))
    minimum_mass=min(cases,key=lambda x:x['old_parent_attention_mass'])
    minimum_change=min(cases,key=lambda x:x['absolute_output_change'])
    assert minimum_mass['query']==5.0 and minimum_change['query']==0.0
    assert minimum_mass['absolute_output_change']>.98 and minimum_change['absolute_output_change']==0

    block=R/'src/Matrix-Game-4/matrix_game/inference/rtx5090/block.py'
    source=block.read_text();module=ast.parse(source)
    node=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='fused_block')
    cuts=[i for i,n in enumerate(node.body) if isinstance(n,ast.Assign) and isinstance(n.value,ast.Call)
          and isinstance(n.value.func,ast.Name) and n.value.func.id=='qk_rms_rope']
    assert len(cuts)==1;cut=cuts[0]
    prefix=ast.Module(body=node.body[:cut+1],type_ignores=[])
    prefix_names=[n.func.id for n in ast.walk(prefix) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)]
    assert 'project_qkv' in prefix_names and 'qk_rms_rope' in prefix_names
    assert 'self_attention' not in prefix_names and 'attention' not in prefix_names
    assert not any(isinstance(n,ast.Attribute) and n.attr=='ffn' for n in ast.walk(prefix))
    assignment=next(n for n in node.body[:cut+1] if isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
                    and isinstance(n.value.func,ast.Attribute) and n.value.func.attr=='copy_')
    assert 'cache_v' in ast.unparse(assignment)
    pair=(D/'matrix_consumer_query_59_r1.py').read_text()
    assert 'self.entry=(x,e,rotations,k,v,q,graph)' in pair
    assert "self.group('A',g,sa)" in pair and 'for g in (0,1)' in pair
    report=dict(
        schema='maintenance_value_reasoning62/v1',status='CPU_mathematical_and_source_boundary_audit_complete',
        created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_sha256=sha(Path(__file__)),
        source_files_sha256={str(block):sha(block),
            str(D/'matrix_consumer_query_59_r1.py'):sha(D/'matrix_consumer_query_59_r1.py'),
            str(D/'matrix_consumer_value_61.py'):sha(D/'matrix_consumer_value_61.py')},
        mathematical_model='Exact softmax attention for one query/head, not quantized Sage arithmetic or a model-Q bound.',
        exact_identity='a=softmax(qK^T/sqrt(d)), a_prime=softmax(qK_prime^T/sqrt(d)); y_prime-y=a_prime*(V_prime-V)+(a_prime-a)*V.',
        first_order_identity='delta_y approximately sum_parent a_i*delta_v_i + sum_parent a_i*(v_i-y)*(q*delta_k_i/sqrt(d)); only a small-perturbation interpretation.',
        fixed_keys_bound='Only if delta_K=0: norm(delta_y)<=old_parent_attention_mass*max_parent norm(delta_v). Attention mass alone does not provide this bound when K changes.',
        counterexample=dict(parent_old_key=0,parent_new_key=2,other_key=1,parent_value=1,other_value=0,
            cases=cases,lowest_old_attention_query=minimum_mass['query'],lowest_output_change_query=minimum_change['query'],
            conclusion='At one fixed parent, a query with very low old-parent attention can have very large update effect. Relative affinity is not a sufficient maintenance-value statistic.'),
        effect_on61='The frozen61score remains a legitimate empirical correlation screen, not a guarantee. Do not change its protocol, threshold or completed observations based on this audit. No61numerical outputs were read here.',
        boundary_candidate=dict(status='source_grounded_not_GPU_qualified_or_costed',
            available_parent_state='A clean activation/e0/rotations after complete layers0..19, already retained at the59query decision cut.',
            additional_work='Run only layer20 original modulation, bound QKV projection and qk normalization/rotation into owned scratch. This computes clean K/V for layer20 without executing layer20 attention/FFN or layers21..29.',
            retained_raw_KV_bytes=2*405*24*128*2,
            extra_memory_scope='Only two BF16K/V tensors, not total scratch, graph pools, query storage or deployment-memory increment.',
            potential_information='Actual first omitted layer producer change, paired with actual child query; separates maintenance magnitude from old-cache affinity.',
            excluded_claims=['Not a free feature','Not the full upper10layer KV delta','Not native Sage attention equivalence','Not a quality gate or measured speedup'],
            required_qualification=['Preserve the original three runtime hooks and prove scratch K/V equal native layer20clean writes.',
                'Measure the incremental producer-prefix and score cost against the remaining omission budget.',
                'Any attention-output comparison must account for actual child placement, sink rotation, parent move and Sage quantization/normalization.',
                'A change in first omitted layer attention is still a local predictor; complete downstream Q/acceptability remains separate.']),
        decision='Await61audit and compare its discrimination with its oracle opportunity. Keep the boundary candidate as a mechanistic alternative, not an automatic additional GPU experiment.',
        new_GPU_runs=0,model_download_bytes=0,media_or_tensor_transfer_bytes=0,
    )
    OUT.mkdir();(OUT/'analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':main()
