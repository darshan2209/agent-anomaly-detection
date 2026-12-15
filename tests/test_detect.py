import json, subprocess, sys
def test_detector_runs_and_counts():
    out=subprocess.check_output([sys.executable,"detect.py"],text=True)
    data=json.loads(out)
    assert data["tp"]+data["fp"]+data["tn"]+data["fn"]==data["n"]
    assert 0 <= data["precision"] <= 1
    assert 0 <= data["recall"] <= 1
def test_results_file_exists():
    data=json.load(open("results.json"))
    assert data["n"]==2000
