"""Patient-separated CHB-MIT training, validation and testing pipeline."""
from pathlib import Path
import json, sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from neurowriter.components.preprocessing import EEGPreprocessingComponent
from neurowriter.components.inference import CNNInferenceComponent
from scripts.train_synthetic_cnn import forward, metrics

DATA=ROOT/"datasets"/"chbmit"; OUT=ROOT/"models"

SPLITS={
 "train":[("chb01","chb01_03.edf",2996,3036,"chb01_01.edf"),("chb03","chb03_01.edf",362,414,"chb03_05.edf")],
 "validation":[("chb02","chb02_16.edf",130,212,"chb02_01.edf")],
 "test":[("chb05","chb05_06.edf",417,532,"chb05_01.edf")],
}

def features(path):
 p=EEGPreprocessingComponent(); data=p.preprocess(p.load(path))
 return CNNInferenceComponent()._features(data.segments).astype(float)

def load_split(items, negative_limit, seed):
 positives=[]; negatives=[]; files=[]
 rng=np.random.default_rng(seed)
 for subject,seizure_file,start,end,normal_file in items:
  sf=features(DATA/subject/seizure_file); nf=features(DATA/subject/normal_file)
  times=np.arange(len(sf))*10
  mask=(times<end)&(times+10>start)
  positives.append(sf[mask]); safe=sf[(times<start-60)|(times>end+60)]
  pool=np.vstack([nf,safe]); negatives.append(pool[rng.choice(len(pool),min(negative_limit,len(pool)),replace=False)])
  files.extend([f"{subject}/{seizure_file}",f"{subject}/{normal_file}"])
 return np.vstack(positives),np.vstack(negatives),files

def evaluate(y,p,threshold):
 pred=p>=threshold; tp=np.sum(pred&(y==1)); fp=np.sum(pred&(y==0)); fn=np.sum((~pred)&(y==1)); tn=np.sum((~pred)&(y==0))
 precision=float(tp/max(tp+fp,1)); recall=float(tp/max(tp+fn,1)); specificity=float(tn/max(tn+fp,1)); accuracy=float(np.mean(pred==y))
 return {"accuracy":accuracy,"precision":precision,"recall":recall,"specificity":specificity,
         "f1":float(2*precision*recall/max(precision+recall,1e-9)),"tp":int(tp),"fp":int(fp),"tn":int(tn),"fn":int(fn)}

def train():
 train_pos,train_neg,train_files=load_split(SPLITS["train"],180,10)
 val_pos,val_neg,val_files=load_split(SPLITS["validation"],220,20)
 test_pos,test_neg,test_files=load_split(SPLITS["test"],220,30)
 rng=np.random.default_rng(42)
 repeats=max(1,360//len(train_pos)); augmented=np.vstack([train_pos+rng.normal(0,.02,train_pos.shape) for _ in range(repeats)])[:360]
 x=np.vstack([augmented,train_neg]); y=np.r_[np.ones(len(augmented)),np.zeros(len(train_neg))]; order=rng.permutation(len(y)); x,y=x[order],y[order]
 mean=x.mean(0); std=np.maximum(x.std(0),1e-5); x=(x-mean)/std
 val_x=np.vstack([val_pos,val_neg]); val_y=np.r_[np.ones(len(val_pos)),np.zeros(len(val_neg))]; val_x=(val_x-mean)/std
 test_x=np.vstack([test_pos,test_neg]); test_y=np.r_[np.ones(len(test_pos)),np.zeros(len(test_neg))]; test_x=(test_x-mean)/std
 filters=16; cw=rng.normal(0,.12,(filters,3)); cb=np.zeros(filters); dw=rng.normal(0,.1,filters); db=0.; params=[cw,cb,dw]; m=[np.zeros_like(q) for q in params]; v=[np.zeros_like(q) for q in params]; mdb=vdb=0.; lr=.01
 for step in range(1,2001):
  windows,z,a,pool,p=forward(x,cw,cb,dw,db); dl=(p-y)/len(y); gdw=pool.T@dl; gdb=float(dl.sum()); dpool=dl[:,None]*dw[None,:]; dz=np.repeat((dpool/a.shape[1])[:,None,:],a.shape[1],axis=1)*(z>0); gcw=np.einsum('nlf,nlk->fk',dz,windows); gcb=dz.sum((0,1))
  for idx,(param,grad) in enumerate(zip(params,[gcw,gcb,gdw])):
   m[idx]=.9*m[idx]+.1*grad; v[idx]=.999*v[idx]+.001*grad*grad; param-=lr*(m[idx]/(1-.9**step))/(np.sqrt(v[idx]/(1-.999**step))+1e-8)
  mdb=.9*mdb+.1*gdb; vdb=.999*vdb+.001*gdb*gdb; db-=lr*(mdb/(1-.9**step))/(np.sqrt(vdb/(1-.999**step))+1e-8)
 *_,val_p=forward(val_x,cw,cb,dw,db); candidates=np.linspace(.05,.95,91); threshold=max(candidates,key=lambda q:evaluate(val_y,val_p,q)["f1"])
 *_,test_p=forward(test_x,cw,cb,dw,db)
 val_metrics=evaluate(val_y,val_p,threshold); test_metrics=evaluate(test_y,test_p,threshold)
 OUT.mkdir(exist_ok=True); np.savez(OUT/'chbmit_cnn.npz',conv_w=cw,conv_b=cb,dense_w=dw,dense_b=np.array([db]),feature_mean=mean,feature_std=std,threshold=np.array([threshold]),source=np.array(['CHB-MIT']))
 report={"dataset":"CHB-MIT Scalp EEG Database v1.0.0","architecture":"1D CNN over channel features","window_seconds":10,
  "patient_split":{"train":["chb01","chb03"],"validation":["chb02"],"test":["chb05"]},"files":{"train":train_files,"validation":val_files,"test":test_files},
  "raw_seizure_windows":{"train":len(train_pos),"validation":len(val_pos),"test":len(test_pos)},"decision_threshold":float(threshold),"validation":val_metrics,"test":test_metrics,
  "warning":"Research prototype trained on four subjects; not clinically validated."}
 (OUT/'chbmit_cnn.metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2))

if __name__=='__main__': train()
