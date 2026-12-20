from pathlib import Path
import json,os,csv,time,sys,statistics,math
from collections import Counter
from datetime import datetime
folder=Path(__file__).resolve().parent
def save(file,rows):
    tmp=folder/(file+'.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
    tmp.replace(folder/file)
def read():
    p=folder/'windows.jsonl'
    if not p.exists():return []
    return [json.loads(x) for x in p.read_text().splitlines(keepends=True) if x.endswith('\n')]
metrics=['overall_p95','sfc3_p99','resource_cost','reconfig_cost','flapping_cost','migrate_pct','p_loss_max_peak']
def avg(rows):
    return dict(n=len(rows),events=sum(x['sla_violation_events'] for x in rows),bad=sum(x['violating_episode'] for x in rows),**{k:round(statistics.mean(x[k] for x in rows),6) for k in metrics[:-1]},peak=max(x[metrics[-1]] for x in rows))
def pair(a,b):
    assert len(a)==len(b) and all((x['seed'],x['load'])==(y['seed'],y['load']) for x,y in zip(a,b))
    d=[x['sla_violation_events']-y['sla_violation_events'] for x,y in zip(a,b)]
    return dict(fewer=sum(v<0 for v in d),same=sum(v==0 for v in d),more=sum(v>0 for v in d),delta=sum(d))
def run():
    rows=read()
    assert len(rows)==len({(r['seed'],r['load'],r['scale'],r['window']) for r in rows})
    lines=['# Kiểm chứng bổ sung NFV','',datetime.now().isoformat(timespec='seconds'),'','## Cửa sổ lịch sử SLA','',f'{len(rows)}/1204 lượt, gồm 4 lượt kiểm tra riêng với tải 9013. Bảng chỉ tổng hợp các khối đủ 4 cấu hình và 5 chính sách trên cả 3 mức tải.','', '|Tải|Cửa sổ|Lượt|Lượt vi phạm|Sự kiện|P95 chung (ms)|Chi phí|Ít/bằng/nhiều sự kiện hơn tắt|','|---|---|---|---|---|---|---|---|']
    counts=Counter(r['load'] for r in rows)
    raw=[r for r in rows if counts[r['load']]==60]
    results=[]
    if raw:
        for scale in [1,2,3]:
            for h in [0,3,6,10]:
                group=[r for r in raw if r['window']==h and r['scale']==scale]
                off=[r for r in raw if r['window']==0 and r['scale']==scale]
                a=avg(group);d=pair(group,off)
                results.append(dict(scale=scale,window=h,**a,**d))
                lines.append(f"|{scale}×|{h or 'Tắt'}|{len(group)}|{a['bad']}|{a['events']}|{a['overall_p95']:.3f}|{a['resource_cost']:.3f}|{d['fewer']}/{d['same']}/{d['more']}|")
        save('windows_summary.csv',results)
    lines+=['','## Huấn luyện cùng kiến trúc','', 'Mỗi cặp dùng cùng seed và trọng số ban đầu, cùng 50 tải 32000–32049. Nhánh zero đặt 20 giá trị quan hệ về 0. Chỉ ghép các cặp hoàn tất.','', '|Bước|Seed|Nhánh|Lượt|Lượt vi phạm|Sự kiện|P95 chung|Chi phí|Dao động|','|---|---|---|---|---|---|---|---|---|']
    ts=[];summary=[];pairs=0
    for phase in (50000,500000):
        data=[[],[]]
        for seed in (42,123,456,789,999):
            paths=[folder/f'{arm}_{seed}' for arm in ['full','zero']]
            test=[p/f'test_{phase}.json' for p in paths]
            if not all(x.exists() for x in test): continue
            assert (paths[0]/'init.txt').read_text()==(paths[1]/'init.txt').read_text()
            pairs+=1
            for i,path in enumerate(test):
                trial=[dict(seed=seed,arm=['full','zero'][i],steps=phase,**x) for x in json.loads(path.read_text())]
                assert [x['load'] for x in trial]==list(range(32000,32050))
                data[i].extend(trial);ts.extend(trial)
                summary.append(dict(steps=phase,seed=seed,arm=trial[0]['arm'],**avg(trial)))
        if data[0]:
            pair(*data)
            for arm,seq in zip(['full','zero'],data):summary.append(dict(steps=phase,seed='ALL',arm=arm,**avg(seq)))
    for a in summary:
        lines.append('|{steps}|{seed}|{arm}|{n}|{bad}|{events}|{overall_p95:.3f}|{resource_cost:.3f}|{flapping_cost:.3f}|'.format(**a))
    if ts:save('paired_trials.csv',ts);save('paired_summary.csv',summary)
    lines+=['',f'Đã hoàn thành {pairs}/10 cặp theo seed và mốc.','', 'Mỗi mức tải sử dụng lại 20 seed đầu vào. Các lượt trên cùng tải không độc lập. Các thống kê trên là mô tả, chưa kiểm định ý nghĩa. Tắt quy tắc đồng thời tắt điều kiện lịch sử và ngưỡng hệ số tải.']
    tmp=folder/'RESULTS.tmp';tmp.write_text('\n'.join(lines),encoding='utf-8-sig');tmp.replace(folder/'RESULTS.md')
    if 'watch' not in sys.argv:print('\n'.join(lines))
    return pairs==10 and len(rows)==1204
if __name__=='__main__':
    last=None;idle=time.monotonic()
    while True:
        try:
            if run() or 'watch' not in sys.argv:break
        except PermissionError:pass
        st=tuple((folder/(k+'.log')).stat().st_size for k in ['windows','full','zero'])
        if st!=last:last=st;idle=time.monotonic()
        if time.monotonic()-idle>1800:break
        time.sleep(20)
