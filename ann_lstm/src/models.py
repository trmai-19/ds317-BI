"""Factory around the unchanged ANN-LSTM V1 adapter inherited from experiment V1."""
from ann_v1 import ModelAdapter
MODELS=('ANN-LSTM-v1',)

def build_model(name,numeric_width,cardinalities,*,smoke=False,params=None):
    if name!='ANN-LSTM-v1':
        raise ValueError(name)
    params=params or {'lstm_hidden':200,'dropout':0.5,'batch_size':128,'learning_rate':0.001,'weight_decay':0.0001}
    return ModelAdapter(numeric_width,cardinalities,params),{
        'variant':'ANN-LSTM-v1','temporal_shape':[4,1],'lstm_layers':1,'bidirectional':False,
        'lstm_hidden':params['lstm_hidden'],'dropout':params['dropout'],'recurrent_dropout':0.0,
        'static_fusion':'last hidden with dropout concatenated with static before Dense100/ReLU',
        'output_classes':4,'optimizer':'AdamW','gradient_clip_norm':5.0}
