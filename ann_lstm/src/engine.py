"""V1 sequence/static preprocessing and training, with S2 added for the V3 protocol."""
from __future__ import annotations
import random
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
from common import LABELS,metrics,resample_frame
from legacy_data import TabularPreprocessor
from models import build_model

WEEKS=[f'clicks_week_{i}' for i in range(1,5)]

def device_name(requested):
    if requested=='auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    if requested=='cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable')
    return requested

class WeeklyPreprocessor(TabularPreprocessor):
    def __init__(self,spec):
        if any(c not in spec['numeric'] for c in WEEKS):
            raise ValueError('Missing original weekly input columns')
        super().__init__({k:[c for c in spec[k] if c not in WEEKS] for k in ('numeric','binary','categorical')})

    @staticmethod
    def log_sequence(frame):
        raw=frame[WEEKS].to_numpy(dtype=np.float32)
        if not np.isfinite(raw).all() or (raw<0).any():
            raise ValueError('Invalid weekly click counts')
        return np.log1p(raw)

    def fit(self,frame):
        super().fit(frame)
        self.sequence_scale=float(self.log_sequence(frame).std()) or 1.0
        return self

    def transform_sequence(self,frame):
        return (self.log_sequence(frame)/self.sequence_scale)[:,:,None].astype(np.float32)

    def arrays(self,frame):
        nums,cats,_=self.transform(frame)
        return self.transform_sequence(frame),nums,cats

def encode(frame):
    from pandas import Categorical
    values=Categorical(frame.pa2_label,categories=LABELS).codes.astype(np.int64)
    if (values<0).any():
        raise ValueError('Unknown labels')
    return values

def probabilities(model,arrays,batch_size,device):
    model.eval();chunks=[]
    with torch.no_grad():
        for parts in DataLoader(TensorDataset(*(torch.from_numpy(x) for x in arrays)),batch_size=batch_size):
            probs=model.probabilities(model(*(x.to(device) for x in parts)))
            if probs.ndim!=2 or probs.shape[1]!=4 or not torch.isfinite(probs).all():
                raise ValueError('Invalid probabilities')
            chunks.append(probs.cpu().numpy())
    return np.concatenate(chunks)

def fit(name,params,condition,spec,frame,dev,stop,*,device='auto',epochs=None):
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.set_num_threads(2)
    device=device_name(device)
    fill=None;counts={str(k):int(v) for k,v in frame.pa2_label.value_counts().items()}
    if condition=='S2':
        frame,fill,counts=resample_frame(frame,spec)
    prep=WeeklyPreprocessor(spec).fit(frame)
    arrays=prep.arrays(frame)
    targets=torch.from_numpy(encode(frame))
    model,architecture=build_model(name,prep.numeric_width,prep.cardinalities,params=params)
    model=model.to(device)
    weights=None
    if condition=='S1':
        frequencies=torch.bincount(targets,minlength=4).float()
        if (frequencies==0).any():
            raise ValueError('Missing class in fit set')
        weights=(len(targets)/(4*frequencies)).to(device)
    elif condition not in ('S0','S2'):
        raise ValueError(condition)
    optimizer=torch.optim.AdamW(model.parameters(),lr=params['learning_rate'],weight_decay=params['weight_decay'])
    loader=DataLoader(TensorDataset(*(torch.from_numpy(x) for x in arrays),targets),
                      batch_size=int(params['batch_size']),shuffle=True,num_workers=0,
                      generator=torch.Generator().manual_seed(42))
    dev_arrays=prep.arrays(fill.transform(dev) if fill is not None else dev) if dev is not None else None
    maximum=int(stop['max_epochs'] if epochs is None else epochs)
    if maximum<1:
        raise ValueError('Epochs must be positive')
    best=None;history=[]
    for epoch in range(1,maximum+1):
        model.train();total=0.0
        for parts in loader:
            *x,y=[p.to(device) for p in parts]
            optimizer.zero_grad(set_to_none=True)
            loss=model.loss(model(*x),y,weights)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss')
            loss.backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError('Non-finite gradient')
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.0)
            optimizer.step();total+=float(loss.detach().cpu())*len(y)
        row={'epoch':epoch,'train_loss':total/len(targets)}
        if dev_arrays is not None:
            probs=probabilities(model,dev_arrays,int(params['batch_size']),device)
            score=metrics(dev.pa2_label,np.asarray(LABELS)[probs.argmax(1)]);row.update(score)
            improved=(best is None or score['macro_f1']>best['score']['macro_f1']+1e-12 or
                      (abs(score['macro_f1']-best['score']['macro_f1'])<=1e-12 and
                       score['risk_recall_mean']>best['score']['risk_recall_mean']+1e-12))
            if improved:
                best={'epoch':epoch,'score':score,'state':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}}
        history.append(row)
        print(f'{name} epoch={epoch}/{maximum} loss={row["train_loss"]:.6f}'+
              (f' dev_macro_f1={row["macro_f1"]:.6f}' if dev_arrays is not None else ''),flush=True)
        if dev_arrays is not None and epoch>=stop['min_epochs'] and epoch-best['epoch']>=stop['patience_epochs']:
            break
    if dev_arrays is None:
        best={'epoch':maximum,'state':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}}
    return {'name':name,'params':params,'prep':prep,'fill':fill,'state':best['state'],
            'best_epoch':best['epoch'],'history':history,'resampled_counts':counts,'architecture':architecture}

def predict(item,frame,device='auto'):
    device=device_name(device)
    model,_=build_model(item['name'],item['prep'].numeric_width,item['prep'].cardinalities,params=item['params'])
    model.load_state_dict(item['state']);model=model.to(device)
    frame=item['fill'].transform(frame) if item['fill'] is not None else frame
    probs=probabilities(model,item['prep'].arrays(frame),int(item['params']['batch_size']),device)
    return np.asarray(LABELS)[probs.argmax(1)],probs
