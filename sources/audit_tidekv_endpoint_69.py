"""Audit actual local browser callbacks, clock records and received label schemas.

Read existing on-host artifacts; no GPU run, no visual label inference, and no
rewrite of the original browser analyses.
"""
import collections
import csv
import datetime
import hashlib
import json
from pathlib import Path
import re
import statistics

R=Path('/home/ws/work/kv_video_exp');D=R/'research'
O=R/'reports/TideKV_Endpoint_Coverage_69'


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def read(p):return json.loads(p.read_text())


def span(rows):
    lower=max(r['host_start_ns']-r['browser_ms']*1e6-100000 for r in rows)
    upper=min(r['host_end_ns']-r['browser_ms']*1e6+100000 for r in rows)
    return dict(samples=len(rows),offset_lower_ns=lower,offset_upper_ns=upper,
        common_offset_intersection_valid=lower<=upper,width_ms=(upper-lower)/1e6,
        sample_half_RTT_ms_min=min((r['host_end_ns']-r['host_start_ns'])/2e6 for r in rows),
        sample_half_RTT_ms_max=max((r['host_end_ns']-r['host_start_ns'])/2e6 for r in rows),
        browser_rounding_allowance_ms=.1)


def main():
    p=read(D/'TideKV_Endpoint_69_protocol.json')
    for path,h in p['source_sha256'].items():assert sha(R/path)==h,path
    pilot=R/'runs/online_two_step_refresh_pilot_01'
    original=read(pilot/'protocol.json');status=read(pilot/'status.json')
    assert status['status']=='completed' and len(status['runs'])==4
    old_source_checks={}
    for n,h in original['source_sha256'].items():
        actual=sha(D/n);assert actual==h,n;old_source_checks[n]=actual
    browser_source=(D/'browser_quality_record.py').read_text()
    launcher=(D/'run_online_two_step_refresh_pilot.py').read_text()
    assert 'headless=True' in browser_source and "page.goto('http://127.0.0.1:8025/'" in browser_source
    assert "R/'.browser/bin/python'" in launcher and 'subprocess.Popen' in launcher
    runs=[]
    for old in status['runs']:
        name=old['run_id'];folder=R/'runs'/name
        obs=read(folder/'observation_summary.json')
        assert sha(folder/'observation_summary.json')==old['observation_sha256']
        quality=read(folder/'browser_quality_summary.json')
        assert sha(folder/'raw.json')==quality['raw_sha256']
        raw=read(folder/'raw.json')
        assert not raw['page_errors']
        frames=[e for e in raw['events'] if e['kind']=='frame_present']
        injected=[e for e in raw['events'] if e['kind']=='input_inject']
        assert len(injected)==6
        sends=[e for e in raw['events'] if e['kind']=='input_send'
               and isinstance(e.get('message'),dict) and e['message'].get('type')=='controls']
        metadata={}
        for e in raw['events']:
            if e['kind']=='server_message' and e['message'].get('type')=='webrtc_frames':
                for m in e['message']['frames']:metadata[m['rtp_timestamp']]=m
        proxies=[]
        for i,e in enumerate(injected):
            send=next((x for x in sends if x['browser_ms']>=e['browser_ms']),None)
            seq=None if send is None else send['message'].get('sequence')
            candidates=[x for x in frames if seq is not None and x['browser_ms']>=send['browser_ms']
                and metadata.get(x['meta'].get('rtpTimestamp'),{}).get('game',{}).get('input_sequence',-1)>=seq]
            first=candidates[0] if candidates else None
            proxies.append(dict(event_id=i,edge=e['type'],code=e['code'],input_sequence=seq,
                injection_jitter_ms=e['browser_ms']-e['planned_ms'],
                send_to_conditioned_callback_ms=None if first is None else first['browser_ms']-send['browser_ms'],
                injected_to_conditioned_callback_ms=None if first is None else first['browser_ms']-e['browser_ms'],
                first_RTP_timestamp=None if first is None else first['meta'].get('rtpTimestamp'),
                first_condition_frame=None if first is None else metadata[first['meta']['rtpTimestamp']].get('frame'),
                semantic_image_status='unresolved'))
        cal=collections.defaultdict(list)
        for x in raw['clock_calibration']:cal[x['phase']].append(x)
        per_phase={name:span(rows) for name,rows in cal.items()}
        both=span(raw['clock_calibration'])
        counts=collections.Counter(e['kind'] for e in raw['events'])
        callbacks_with_metadata=sum(e['meta'].get('rtpTimestamp') in metadata for e in frames)
        numeric_fields=collections.Counter(k for e in frames for k,v in e['meta'].items() if isinstance(v,(int,float)))
        runs.append(dict(run_id=name,scene=old['scene'],policy=old['policy'],
            raw_sha256=quality['raw_sha256'],raw_bytes=(folder/'raw.json').stat().st_size,
            browser_version=raw.get('browser_version'),browser_headless=True,
            browser_on_model_host=True,transport_endpoint='http://127.0.0.1:8025/',
            model_steps_raw=old['adapter_audit']['raw_steps'],
            actual_model_steps=old['adapter_audit']['warped_steps'],
            ROB_enabled=old['adapter_audit']['checkpoint_enabled'],
            Q_gate_enabled=old['adapter_audit']['quality_gate_enabled'],
            event_counts=dict(counts),callback_meta_numeric_field_counts=dict(numeric_fields),
            callbacks=len(frames),unique_callback_RTP_ids=len({x['meta'].get('rtpTimestamp') for x in frames}),
            callbacks_with_metadata=callbacks_with_metadata,
            unmatched_callbacks=len(frames)-callbacks_with_metadata,
            per_phase_clock_intersections=per_phase,all_phase_clock_intersection=both,
            clock_observation_within_1ms=both['common_offset_intersection_valid'] and both['width_ms']<=1,
            conditioned_callback_proxies=proxies,
            correct_visual_response_labels=0,
            retained_artifact_names=sorted(f.name for f in folder.iterdir() if f.is_file()),
            scope='Actual loopback native-engine/model/WebRTC/headless-browser runtime. Callback timestamps, not physical scanout. Controls/watermarks do not certify visual action correctness.'))
        del raw
    labels=[]
    for root_name in ['reviews/composite_q_human_received_01','reviews/composite_q_confirmation_received_01','received_reviews']:
        root=R/root_name
        if not root.exists():continue
        for f in sorted(root.rglob('*.csv')):
            if f.stat().st_size>2*1024**2:continue
            with f.open(encoding='utf-8-sig',newline='') as handle:
                reader=csv.DictReader(handle);headers=reader.fieldnames or [];rows=list(reader)
            response_fields=[h for h in headers if re.search(r'first.*(frame|time)|correct.*frame|latency|response_frame',h,re.I)]
            labels.append(dict(path=str(f),sha256=sha(f),bytes=f.stat().st_size,headers=headers,rows=len(rows),
                image_response_frame_or_time_fields=response_fields,
                populated_response_cells=sum(bool(str(row.get(h,'')).strip()) for row in rows for h in response_fields),
                no_quality_to_latency_conversion=True))
    result=dict(schema='tidekv_endpoint69/v1',status='completed_existing_runtime_coverage_audit',
        checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        protocol_sha256=sha(D/'TideKV_Endpoint_69_protocol.json'),source_sha256=p['source_sha256'],
        old_runtime_sources_unchanged=old_source_checks,runs=runs,received_label_schema_audit=labels,
        new_GPU_runs=0,new_human_labels=0,raw_network_bytes=0,
        conclusions={
            'actual_local_software_runtime_exists':True,
            'old_renderer_is_headless_not_intended_physical_scanout':True,
            'original_requires_photon_instrumentation':False,
            'absence_of_personal_desktop_is_not_proof_no_callback_measurement_possible':True,
            'old_controls_are_latest_TideKV67':False,
            'latest67_online_borrowed_recovery_with_callback_measured':False,
            'correct_response_labels_for_old_native_pilot':False,
            'all_actual_clock_samples_recomputed':True,
            'do_not_replace_missing_runtime_or_labels_with_review_UI':True,
            'label_scan_scope':'Only the listed received-review folders and returned CSV schemas; no claim about every folder or host.'})
    O.mkdir(exist_ok=False);(O/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(summary=str(O/'summary.json'),sha256=sha(O/'summary.json'),
        runs=len(runs),clock_calibrated_within1ms=sum(x['clock_observation_within_1ms'] for x in runs),
        received_CSV_files=len(labels))))


if __name__=='__main__':main()
