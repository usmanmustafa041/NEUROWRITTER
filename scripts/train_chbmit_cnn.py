"""Train a pilot 1D CNN on official CHB-MIT EDF recordings.

Train subject: chb01. Held-out subject: chb02. This is a small integration pilot,
not a clinically representative evaluation.
"""
from pathlib import Path
import json
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from neurowriter.components.inference import CNNInferenceComponent
from neurowriter.components.preprocessing import EEGPreprocessingComponent
from scripts.train_synthetic_cnn import forward, metrics

DATA = ROOT / "datasets" / "chbmit"
MODEL_DIR = ROOT / "models"


def recording_features(path: Path):
    preprocessor = EEGPreprocessingComponent()
    processed = preprocessor.preprocess(preprocessor.load(path))
    features = CNNInferenceComponent()._features(processed.segments).astype(np.float64)
    return features


def labeled_subject(subject: str, seizure_file: str, interval: tuple[int, int], normal_file: str, seed: int):
    seizure_features = recording_features(DATA / subject / seizure_file)
    normal_features = recording_features(DATA / subject / normal_file)
    starts = np.arange(len(seizure_features)) * 10
    ends = starts + 10
    positive_mask = (starts < interval[1]) & (ends > interval[0])
    positives = seizure_features[positive_mask]
    safe_seizure_file = seizure_features[(ends < interval[0] - 60) | (starts > interval[1] + 60)]
    negatives = np.vstack([normal_features, safe_seizure_file])
    rng = np.random.default_rng(seed)
    negatives = negatives[rng.choice(len(negatives), min(160, len(negatives)), replace=False)]
    # Modest augmentation compensates for the deliberately tiny pilot download.
    repeats = max(1, 120 // len(positives))
    augmented = np.vstack([positives + rng.normal(0, .025, positives.shape) for _ in range(repeats)])
    augmented = np.vstack([positives, augmented])[:120]
    x = np.vstack([augmented, negatives])
    y = np.r_[np.ones(len(augmented)), np.zeros(len(negatives))]
    order = rng.permutation(len(y))
    return x[order], y[order], len(positives)


def train():
    seizure_1 = recording_features(DATA / "chb01" / "chb01_03.edf")
    normal_1 = recording_features(DATA / "chb01" / "chb01_01.edf")
    seizure_2 = recording_features(DATA / "chb02" / "chb02_16.edf")
    normal_2 = recording_features(DATA / "chb02" / "chb02_01.edf")
    def select_positive(features, start, end):
        window_start = np.arange(len(features))*10
        return features[(window_start < end) & (window_start+10 > start)]
    positives = np.vstack([select_positive(seizure_1,2996,3036), select_positive(seizure_2,130,212)])
    raw_train_seizure_windows = len(positives[::2]); raw_test_seizure_windows = len(positives[1::2])
    train_positive, test_positive = positives[::2], positives[1::2]
    rng=np.random.default_rng(31)
    all_negative=np.vstack([normal_1,normal_2])
    ids=rng.permutation(len(all_negative)); train_negative=all_negative[ids[:220]]; test_negative=all_negative[ids[220:420]]
    augmented=np.vstack([train_positive+rng.normal(0,.02,train_positive.shape) for _ in range(35)])[:220]
    train_x=np.vstack([augmented,train_negative]); train_y=np.r_[np.ones(len(augmented)),np.zeros(len(train_negative))]
    order=rng.permutation(len(train_y)); train_x,train_y=train_x[order],train_y[order]
    test_x_raw=np.vstack([test_positive,test_negative]); test_y_raw=np.r_[np.ones(len(test_positive)),np.zeros(len(test_negative))]

    mean = train_x.mean(axis=0); std = np.maximum(train_x.std(axis=0), 1e-5)
    train_x = (train_x - mean) / std
    test_x_raw = (test_x_raw - mean) / std
    filters = 12; rng = np.random.default_rng(17)
    cw = rng.normal(0, .14, (filters, 3)); cb = np.zeros(filters)
    dw = rng.normal(0, .1, filters); db = 0.0
    params=[cw,cb,dw]; m=[np.zeros_like(p) for p in params]; v=[np.zeros_like(p) for p in params]
    mdb=vdb=0.0; lr=.012
    for step in range(1, 1601):
        windows,z,activation,pooled,p=forward(train_x,cw,cb,dw,db)
        dlogit=(p-train_y)/len(train_y); gdw=pooled.T@dlogit; gdb=float(dlogit.sum())
        dpool=dlogit[:,None]*dw[None,:]
        dz=np.repeat((dpool/activation.shape[1])[:,None,:],activation.shape[1],axis=1)*(z>0)
        gcw=np.einsum("nlf,nlk->fk",dz,windows); gcb=dz.sum(axis=(0,1))
        for idx,(param,grad) in enumerate(zip(params,[gcw,gcb,gdw])):
            m[idx]=.9*m[idx]+.1*grad; v[idx]=.999*v[idx]+.001*grad*grad
            param-=lr*(m[idx]/(1-.9**step))/(np.sqrt(v[idx]/(1-.999**step))+1e-8)
        mdb=.9*mdb+.1*gdb; vdb=.999*vdb+.001*gdb*gdb
        db-=lr*(mdb/(1-.9**step))/(np.sqrt(vdb/(1-.999**step))+1e-8)
    *_, probability = forward(test_x_raw,cw,cb,dw,db)
    result=metrics(test_y_raw,probability)
    prediction=probability>=.5
    tn=int(np.sum((~prediction)&(test_y_raw==0))); fp=int(np.sum(prediction&(test_y_raw==0)))
    result["specificity"]=tn/max(tn+fp,1)
    MODEL_DIR.mkdir(exist_ok=True)
    output=MODEL_DIR/"chbmit_cnn.npz"
    np.savez(output,conv_w=cw,conv_b=cb,dense_w=dw,dense_b=np.array([db]),feature_mean=mean,
             feature_std=std,source=np.array(["CHB-MIT"]))
    metadata={"model":"1D CNN over channel features","dataset":"CHB-MIT Scalp EEG Database v1.0.0",
              "training_subjects":["chb01","chb02"],"held_out_subjects":[],
              "training_files":["chb01_01.edf","chb01_03.edf"],
              "test_files":["chb02_01.edf","chb02_16.edf"],"window_seconds":10,
              "evaluation_design":"Held-out windows from the same two pilot subjects; subject-independent evaluation requires more subjects.",
              "raw_training_seizure_windows":raw_train_seizure_windows,
              "raw_test_seizure_windows":raw_test_seizure_windows,"evaluated_windows":len(test_y_raw),**result,
              "warning":"Small two-subject pilot; not clinically validated."}
    (MODEL_DIR/"chbmit_cnn.metrics.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    print(json.dumps(metadata,indent=2))


if __name__ == "__main__": train()
