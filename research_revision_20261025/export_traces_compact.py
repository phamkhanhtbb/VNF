import csv,json,zlib,base64
from pathlib import Path
P=Path(r"D:\01_Workspaces\Cloud-DevOps\VNF\research_revision_20261025")
def read_csv(name):
 with (P/name).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def n(r,k):return round(float(r[k]),4)
# Standard trace: preserve exact measured p95 values so the local raw CSV is complete.
norm=read_csv("episode_trace_seed9013.csv")
indexed={(int(r["step"]),r["policy"]):r for r in norm}
normal_pairs=[]
for i in range(100):
 b=indexed[(i,"B-v2-500k-seed42")]; h=indexed[(i,"Dynamic-Threshold-Config1")]
 normal_pairs.append({"step":i,"b_sfc3_p95_ms":n(b,"sfc3_p95_ms"),"h_sfc3_p95_ms":n(h,"sfc3_p95_ms")})
# Stress trace, two policies joined on the same exogenous workload time index.
stress=read_csv("episode_trace_seed9013_stress3x.csv")
indexed2={(int(r["step"]),r["policy"]):r for r in stress}
stress_pairs=[]
for i in range(1,101):
 b=indexed2[(i,"B-v2-500k-seed42")]; h=indexed2[(i,"Dynamic-Threshold-Config1")]
 stress_pairs.append({
  "step":i,"phase":b["phase"],"t1":n(b,"sfc1_traffic"),"t2":n(b,"sfc2_traffic"),"t3":n(b,"sfc3_traffic"),
  "b_cpu":n(b,"fw_alloc_cpu"),"h_cpu":n(h,"fw_alloc_cpu"),
  "b_p99":n(b,"sfc3_packet_p99_ms"),"h_p99":n(h,"sfc3_packet_p99_ms"),
  "b_h6":n(b,"h6_downscale_mask_ratio"),"h_h6":n(h,"h6_downscale_mask_ratio"),
  "b_masked":int(b["is_masked"]),"h_masked":int(h["is_masked"]),
  "b_q1":n(b,"qmax_sfc1"),"b_q2":n(b,"qmax_sfc2"),"b_q3":n(b,"qmax_sfc3"),"b_rho":n(b,"rho_fw")
 })
payload1=base64.b64encode(zlib.compress(json.dumps(normal_pairs,separators=(",",":")).encode(),9)).decode()
payload2=base64.b64encode(zlib.compress(json.dumps(stress_pairs,separators=(",",":")).encode(),9)).decode()
# Build detailed metadata summary. P99>30ms counts are step exceedances, not SLA events.
summary={}
for pol in ["B-v2-500k-seed42","Dynamic-Threshold-Config1"]:
 subset=[r for r in stress if r["policy"]==pol]
 phase={}
 for ph in ["normal","burst","cooldown"]:
  rows=[r for r in subset if r["phase"]==ph]
  phase[ph]={"n_steps":len(rows),
   "h6_mask_coverage_pct":round(100*sum(float(r["h6_downscale_mask_ratio"]) for r in rows)/len(rows),3) if rows else 0,
   "max_h6_mask_coverage_pct":round(100*max([float(r["h6_downscale_mask_ratio"]) for r in rows],default=0),3),
   "selected_action_interception_pct":round(100*sum(int(r["is_masked"]) for r in rows)/len(rows),3) if rows else 0,
   "mean_fw_alloc_cpu":round(sum(float(r["fw_alloc_cpu"]) for r in rows)/len(rows),3) if rows else None,
   "mean_sfc3_packet_p99_ms":round(sum(float(r["sfc3_packet_p99_ms"]) for r in rows)/len(rows),3) if rows else None,
   "packet_p99_over_30ms_steps":sum(float(r["sfc3_packet_p99_ms"])>30 for r in rows)}
 summary[pol]={"steps":len(subset),"active_h6_steps":sum(float(r["h6_downscale_mask_ratio"])>0 for r in subset),
  "max_h6_mask_coverage_pct":round(100*max(float(r["h6_downscale_mask_ratio"]) for r in subset),3),
  "selected_action_interceptions":sum(int(r["is_masked"]) for r in subset),
  "sfc3_packet_p99_over_30ms_steps":sum(float(r["sfc3_packet_p99_ms"])>30 for r in subset),"phases":phase}
meta={"workload_seed":9013,"training_seed":42,"stress_multiplier":3.0,"episode_length":100,
 "canonical_env_sha256":"3e31b50b6d1ae4c99a6e07e7ca8ec71e94b7b2ae53fe3985442794b2673565c3",
 "method":"Controlled out-of-distribution stress test: generated SFC arrival rates multiplied by 3.0 after normal/burst/cooldown generation. Not an ordinary development workload; displayed separately from standard 1.0x Figure 5 trace."}
(P/"episode_trace_seed9013_stress3x.json").write_text(json.dumps({"metadata":meta,"summary":summary,"trace":stress},indent=2),encoding="utf-8")
print("NORMAL_PAIRS_B64="+payload1)
print("STRESS_PAIRS_B64="+payload2)
print("STRESS_SUMMARY="+json.dumps(summary,separators=(",",":")))
