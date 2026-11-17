"""Run the existing CPU read-set/row/auxiliary test with native-position retries."""
import hashlib
import json
from pathlib import Path
import torch
import check_lingbot_fresh_controls_95 as controls
from lingbot_retry_position_95 import NativePositionRetryCheckpoint,RetainedRollRegistry


if __name__=='__main__':
    # Capture the structured original test result without changing its checks.
    import contextlib,io
    controls.FreshRetryCheckpoint=NativePositionRetryCheckpoint
    output=io.StringIO()
    with torch.no_grad(),RetainedRollRegistry(),contextlib.redirect_stdout(output):
        controls.main()
    result=json.loads(output.getvalue())
    result['status']='passed_CPU_native_position_retry_and_row_control'
    result['normalization_sources']={n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
        for n in ['check_lingbot_retry_position_95.py','lingbot_retry_position_95.py']}
    result['scope']+=' Retry preserves native curr==prev+1 compiled branch; only already-performed rolling is skipped.'
    print(json.dumps(result))
