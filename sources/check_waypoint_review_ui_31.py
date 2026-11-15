"""Local headless Firefox form test with synthetic labels and no experiment media."""
import base64
import functools
import http.server
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import traceback
import urllib.request

from build_waypoint_fixed_budget_review_31 import render


def main():
    out = Path(__file__).with_name('Waypoint_Review_31_UI_Check')
    out.mkdir(exist_ok=False)
    fixture = out / 'fixture'
    fixture.mkdir()
    data = dict(package_id='synthetic_ui31_no_experiment_media', cases=[
        dict(id=f'case{i:02d}', frames=876, fps=60,
             controls=[dict(buttons=[], mouse_dx=12 if k == 100 else 0) for k in range(219)],
             A='missing_test_A.mp4', B='missing_test_B.mp4', C='missing_test_C.mp4', D='missing_test_D.mp4') for i in [1, 2]])
    html = render(data)
    (fixture / 'index.html').write_text(html)
    (out / 'script.js').write_text(html.split('<script>', 1)[1].split('</script>', 1)[0])
    subprocess.run(['node', '--check', str(out / 'script.js')], check=True, capture_output=True)
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(Quiet, directory=str(fixture)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    profile = Path(tempfile.mkdtemp(prefix='kv-review31-', dir=Path.home() / 'snap/firefox/common'))
    log = (out / 'geckodriver.log').open('w')
    proc = subprocess.Popen(['/snap/bin/geckodriver', '--host', '127.0.0.1', '--port', str(port),
        '--profile-root', str(profile), '--log', 'error'], stdout=log, stderr=subprocess.STDOUT,
        env={**os.environ, 'DBUS_SESSION_BUS_ADDRESS': f'unix:path=/run/user/{os.getuid()}/bus'})
    base = f'http://127.0.0.1:{port}'
    session = None
    result = dict(status='running_UI_check31', scope='Synthetic form/weight/persistence/export checks only; no experiment media transferred or decoded.')
    def request(method, path, body=None):
        raw = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base + path, data=raw, method=method, headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=40) as response:
            value = json.load(response)['value']
        if isinstance(value, dict) and 'error' in value:
            raise RuntimeError(value)
        return value
    try:
        end = time.monotonic() + 12
        while True:
            try:
                request('GET', '/status')
                break
            except Exception:
                if time.monotonic() >= end:
                    raise
                time.sleep(.25)
        prefs = {'app.update.auto': False, 'toolkit.telemetry.enabled': False,
            'datareporting.healthreport.uploadEnabled': False, 'browser.newtabpage.enabled': False,
            'browser.startup.homepage': 'about:blank', 'browser.shell.checkDefaultBrowser': False,
            'network.captive-portal-service.enabled': False, 'network.connectivity-service.enabled': False,
            'extensions.update.enabled': False}
        created = request('POST', '/session', {'capabilities': {'alwaysMatch': {
            'browserName': 'firefox', 'pageLoadStrategy': 'eager',
            'moz:firefoxOptions': {'binary': '/snap/firefox/current/usr/lib/firefox/firefox',
                                   'args': ['-headless'], 'prefs': prefs}}}})
        session = created['sessionId']
        prefix = '/session/' + session
        request('POST', prefix + '/window/rect', dict(width=1500, height=1400))
        request('POST', prefix + '/url', {'url': f'http://127.0.0.1:{server.server_port}/index.html'})
        def execute(code):
            return request('POST', prefix + '/execute/sync', {'script': code, 'args': []})
        initial = execute("return {videos:document.querySelectorAll('video').length, cases:document.getElementById('case').options.length, q:exportPayload().cases.map(c=>c.derived_Q)}")
        assert initial['videos'] == 4 and initial['cases'] == 2
        assert all(v is None for c in initial['q'] for v in c.values())
        changed = execute("""
        const set=(id,v)=>{document.getElementById(id).value=v;document.getElementById(id).dispatchEvent(new Event(id.startsWith('w_')?'input':'change',{bubbles:true}))};
        set('A_visual','5');set('A_temporal','3');set('A_response','1');set('A_accept','no');
        set('w_visual','2');set('w_temporal','1');set('w_response','0');return exportPayload();
        """)
        assert math.isclose(changed['cases'][0]['derived_Q']['A'], 5 / 6)
        assert changed['cases'][0]['answers']['A_accept'] == 'no'
        invalid = execute("document.getElementById('A_response').value='unjudgeable';return exportPayload();")
        assert invalid['cases'][0]['derived_Q']['A'] is None
        invalid = execute("document.getElementById('A_response').value='1';for(const a of ['visual','temporal','response'])document.getElementById('w_'+a).value='0';return exportPayload();")
        assert invalid['weights_valid'] is False and invalid['cases'][0]['derived_Q']['A'] is None
        changed = execute("""
        document.getElementById('w_visual').value='2';document.getElementById('w_temporal').value='1';persist();
        document.getElementById('case').value='case02';document.getElementById('case').dispatchEvent(new Event('change'));
        const blank=document.getElementById('A_visual').value;
        for(const a of ['visual','temporal','response'])document.getElementById('B_'+a).value='5';
        document.getElementById('B_accept').value='yes';return {blank,payload:exportPayload()};
        """)
        assert changed['blank'] == ''
        assert math.isclose(changed['payload']['cases'][0]['derived_Q']['A'], 5 / 6)
        assert changed['payload']['cases'][1]['derived_Q']['B'] == 1
        request('POST', prefix + '/refresh', {})
        restored = execute("return {score:document.getElementById('A_visual').value, weights:weights(),payload:exportPayload()};")
        assert restored['score'] == '5' and restored['weights'] == dict(visual=2, temporal=1, response=0)
        assert restored['payload']['cases'][1]['derived_Q']['B'] == 1
        # Exercise the actual export button without downloading synthetic labels.
        exported = execute("""
        window.__clicked=false;const original=HTMLAnchorElement.prototype.click;
        HTMLAnchorElement.prototype.click=function(){window.__clicked=this.download==='waypoint_fixed_budget_review_31_labels.json'};
        document.getElementById('export').click();HTMLAnchorElement.prototype.click=original;
        return {clicked:window.__clicked,acceptOptions:Array.from(document.getElementById('A_accept').options).map(x=>x.value)};
        """)
        assert exported['clicked'] and all(x in exported['acceptOptions'] for x in ['yes', 'borderline', 'no', 'unjudgeable'])
        fourth = execute("document.getElementById('D_accept').value='borderline';document.getElementById('D_visual').value='unjudgeable';return exportPayload();")
        assert fourth['cases'][0]['answers']['D_accept']=='borderline'
        assert fourth['cases'][0]['derived_Q']['D'] is None
        assert fourth['schema']=='waypoint_fixed_budget_review_31/v1'
        screenshot = request('GET', prefix + '/screenshot')
        (out / 'desktop.png').write_bytes(base64.b64decode(screenshot))
        request('POST', prefix + '/window/rect', dict(width=800, height=1000))
        layout = execute("return {overflow:document.documentElement.scrollWidth>innerWidth, columns:getComputedStyle(document.querySelector('.videos')).gridTemplateColumns};")
        assert layout['overflow'] is False and len(layout['columns'].split()) == 1
        result.update(status='passed_UI_check31', browser=created['capabilities'].get('browserVersion'),
            checks=['four_anonymous_sides', 'fourth_side_export_and_unknown', 'missing_scores_not_imputed', 'adjustable_weighted_Q',
                    'unjudgeable_Q_null', 'zero_weights_invalid', 'acceptability_independent',
                    'case_switch_preserves_answers', 'reload_preserves_answers_and_weights',
                    'export_button_filename', 'all_acceptability_options', 'responsive_no_overflow'],
            screenshot=str(out / 'desktop.png'), no_experiment_media_transferred=True)
    except BaseException:
        result.update(status='failed_UI_check31', error=traceback.format_exc())
        raise
    finally:
        if session is not None:
            try:
                request('DELETE', '/session/' + session)
            except Exception:
                pass
        proc.terminate()
        proc.wait(timeout=10)
        log.close()
        server.shutdown()
        server.server_close()
        shutil.rmtree(profile)
        (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
