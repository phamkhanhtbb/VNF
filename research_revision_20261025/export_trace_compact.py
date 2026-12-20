import csv, json, zlib, base64
from pathlib import Path
p = Path(r"D:\01_Workspaces\Cloud-DevOps\VNF\research_revision_20261025\episode_trace_seed9013.csv")
rows = list(csv.DictReader(p.open(encoding="utf-8")))
pols = ["B-v2-500k-seed42", "Dynamic-Threshold-Config1"]
indexed = {(int(r["step"]), r["policy"]): r for r in rows}
def n(r, k): return round(float(r[k]), 3)
out = []
for i in range(100):
    b = indexed[(i, pols[0])]
    h = indexed[(i, pols[1])]
    out.append({
        "step":i, "phase":b["phase"],
        "t1":n(b,"sfc1_traffic"), "t2":n(b,"sfc2_traffic"), "t3":n(b,"sfc3_traffic"),
        "b_cpu":n(b,"fw_alloc_cpu"), "h_cpu":n(h,"fw_alloc_cpu"),
        "b_p99":n(b,"sfc3_packet_p99_ms"), "h_p99":n(h,"sfc3_packet_p99_ms"),
        "b_h6":n(b,"h6_downscale_mask_ratio"), "h_h6":n(h,"h6_downscale_mask_ratio"),
        "b_masked":int(b["is_masked"]), "h_masked":int(h["is_masked"])
    })
payload = base64.b64encode(zlib.compress(json.dumps(out,separators=(",",":")).encode(),9)).decode()
print("ROWS=" + str(len(out)))
print("BASE64=" + payload)
