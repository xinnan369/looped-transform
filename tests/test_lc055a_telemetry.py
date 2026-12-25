from scripts.lc055a_telemetry import BASIC,choose,summary,Sampler
import csv

def test_vendor_reason_aliases_are_discovered_not_assumed():
    fields,names=choose('"temperature.memory" OR "clocks_event_reasons.sw_thermal_slowdown" "clocks_throttle_reasons.hw_slowdown"')
    assert "temperature.memory" in fields and "memory_temperature" in names
    assert "hw_slowdown" in names and "sw_thermal_slowdown" in names and "hw_thermal_slowdown" not in names

def test_read_only_fixture_and_unavailable_junction(monkeypatch,tmp_path):
    import scripts.lc055a_telemetry as t
    calls=[]
    def mock(argv,**kwargs):
        calls.append(argv)
        if "--help-query-gpu" in argv:return '"clocks_event_reasons.hw_thermal_slowdown"'
        return '62, 94, 6780, 290.0, 333.0, 64, P2, 1740, 9500, Not Active'
    monkeypatch.setattr(t.subprocess,"check_output",mock)
    p=tmp_path/"sampling.csv";s=Sampler(p);s.sample();s.close()
    with p.open(newline="") as f:rows=list(csv.DictReader(f))
    out=summary(rows)
    assert out["gpu_peak_C"]==62 and out["peak_watts"]==290 and out["reported_limit_W"]==333 and out["hw_thermal_slowdown_samples"]==0
    assert out["memory_junction_peak_C"]=="" and out["sw_thermal_slowdown_samples"]==""
    assert len(calls)==2 and all(a[1].startswith(("--help-query","--query")) for a in calls)
