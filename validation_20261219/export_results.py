from pathlib import Path
import json, csv,zipfile,hashlib
root=Path(__file__).resolve().parent
out=root/'validation_snapshot.zip'
def read(name):
    return [json.loads(x) for x in (root/name).read_text().splitlines() if x]
def csvsave(file,raw):
    with (root/file).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
def main():
    windows=read('windows.jsonl');thresholds=read('thresholds.jsonl');current=read('current.jsonl')
    assert (len(windows),len(thresholds),len(current))==(1204,400,360)
    assert len({(r['seed'],r['load'],r['scale'],r['window']) for r in windows+current})==1564
    assert len({(r['seed'],r['load'],r['q'],r['rho']) for r in thresholds})==400
    assert all(r['masked_interventions']==0 for r in windows+current+thresholds)
    csvsave('anchor.csv',[r for r in windows if r['load']==9013])
    csvsave('threshold_trials.csv',thresholds)
    t=[]
    for arm in ('full','zero'):
        group=json.loads((root/f'{arm}_42'/'test_50000.json').read_text())
        assert len(group)==50
        t += [dict(seed=42,arm=arm,steps=50000,**r) for r in group]
    assert (root/'full_42/init.txt').read_bytes()==(root/'zero_42/init.txt').read_bytes()
    csvsave('pilot.csv',t)
    paths=[root/p for p in ('window_all.csv','window_paired.csv','window_trials_all.csv','threshold_summary.csv','anchor.csv','threshold_trials.csv','pilot.csv','versions.txt','windows_eval.py','current_only.py','paired_train.py','compare_windows.py','thresholds.py','summarize.py','export_results.py')]
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for p in paths:z.write(p,p.name)
    print(out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())
if __name__=='__main__':main()
