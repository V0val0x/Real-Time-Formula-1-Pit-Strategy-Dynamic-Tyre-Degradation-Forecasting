import sys
sys.path.insert(0, "notebooks/phase2/pair_a_human_only")
sys.path.insert(0, ".")
import joblib
from common import load_curated_telemetry
from d_reproduce_baseline import training_rows, predict, ARTIFACTS

train = training_rows(load_curated_telemetry())
model = joblib.load(ARTIFACTS + "/baseline_retrained.joblib")
sc = train[train["IsSafetyCar"]]
print("SC laps with label 0:", (sc["DegradationDelta"] == 0).sum(), "of", len(sc))
for flag in ["IsOutLap", "IsVSC", "IsSafetyCar"]:
    on = train[train[flag]]
    off = on.copy()
    off[flag] = False
    move = abs(predict(model, on) - predict(model, off)).mean()
    print(flag, len(on), round(predict(model, on).mean(), 2), round(predict(model, off).mean(), 2), round(move, 2))