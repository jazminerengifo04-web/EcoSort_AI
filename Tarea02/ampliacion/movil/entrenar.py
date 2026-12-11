"""MobileNetV2 congelada, regresión logística y exportación GraphModel para TF.js."""
import argparse
import base64
import csv
import json
import os
from pathlib import Path
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','3')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','2')
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from google.protobuf.json_format import MessageToDict
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'web' / 'movil'
OUT.mkdir(exist_ok=True)
LABELS = ['papel', 'plastico', 'carton']
SIDE = 160
rng = np.random.default_rng(528)
tf.keras.utils.set_random_seed(528)

def pixels(path):
    with Image.open(path) as im:
        return np.array(ImageOps.exif_transpose(im).convert('RGB').resize((SIDE,SIDE),Image.Resampling.BILINEAR))

def scene(images, background):
    # Composición de cuatro objetos con un fondo compartido. Máscara aproximada por color de borde.
    out = np.zeros((SIDE,SIDE,3),np.uint8)
    out[:] = background
    for i, img in enumerate(images):
        small = np.array(Image.fromarray(img).resize((SIDE//2,SIDE//2)))
        border = np.concatenate([small[0],small[-1],small[:,0],small[:,-1]])
        occupied = np.max(np.abs(small.astype(float)-np.median(border,axis=0)),axis=-1)>25
        y,x=divmod(i,2)
        tile=out[y*80:y*80+80,x*80:x*80+80]
        tile[occupied]=small[occupied]
    return out

def export(model):
    @tf.function(input_signature=[tf.TensorSpec([None,SIDE,SIDE,3],tf.float32,name='rgb')])
    def inference(rgb):
        return model(rgb,training=False)
    frozen=convert_variables_to_constants_v2(inference.get_concrete_function())
    graph=frozen.graph.as_graph_def()
    specs=[]; blob=bytearray()
    for node in graph.node:
        if node.op=='Const':
            tensor=node.attr['value'].tensor
            value=tf.make_ndarray(tensor)
            specs.append(dict(name=node.name,shape=list(value.shape),dtype=value.dtype.name))
            blob.extend(value.tobytes())
            tensor.ClearField('tensor_content')
            for k in ('float_val','int_val','bool_val','double_val','int64_val','half_val'):
                tensor.ClearField(k)
    doc={'format':'graph-model','modelTopology':MessageToDict(graph),'weightsManifest':[{'paths':['pesos.bin'],'weights':specs}]}
    (OUT/'model.json').write_text(json.dumps(doc,separators=(',',':')))
    (OUT/'pesos.bin').write_bytes(blob)
    pack=dict(json=doc,pesos=base64.b64encode(blob).decode(),clases=LABELS,lado=SIDE)
    (OUT/'local.js').write_text('const movil = '+json.dumps(pack,separators=(',',':'))+';')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--pesos',default='imagenet')
    parser.add_argument('--foto',type=Path)
    parser.add_argument('--taco', type=Path, help='Carpeta generada por importar_taco.py')
    args=parser.parse_args()
    if args.pesos=='imagenet':
        name='mobilenet_v2_weights_tf_dim_ordering_tf_kernels_0.35_224_no_top.h5'
        args.pesos=tf.keras.utils.get_file(name,'https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v2/'+name,cache_subdir='models')
    backbone=tf.keras.applications.MobileNetV2(alpha=.35,input_shape=(SIDE,SIDE,3),weights=args.pesos,include_top=False,pooling='avg')
    backbone.trainable=False
    def features(images):
        return np.concatenate([backbone(np.asarray(images[i:i+24],np.float32)/127.5-1,training=False).numpy() for i in range(0,len(images),24)])
    data=ROOT/'fotos_trashnet'
    def ruta_foto(nombre):
        nueva = data / nombre
        return nueva if nueva.is_file() else ROOT.parent / "fotos_trashnet" / nombre
    rows=list(csv.DictReader((data/'fuentes.csv').open()))
    train=[r for r in rows if r['grupo']=='entrenamiento']
    imgs=[pixels(ruta_foto(r['archivo'])) for r in train]
    labs=[LABELS.index(r['clase']) for r in train]
    palette=[[54,186,186],[226,199,120],[92,110,142],[190,135,175],[172,185,128]]
    if args.taco:
        with (args.taco/'recortes.csv').open() as fuente:
            for fila in csv.DictReader(fuente):
                imgs.append(pixels(args.taco/fila['archivo']))
                labs.append(LABELS.index(fila['clase']))
    reales = len(labs)
    for lab in range(3):
        ids=np.flatnonzero(np.array(labs[:reales])==lab)
        for n in range(50):
            imgs.append(scene([imgs[k] for k in rng.choice(ids,4,replace=False)],palette[n%5]))
            labs.append(lab)
    X=features(imgs); Y=np.eye(3)[labs]
    head=tf.keras.layers.Dense(3,kernel_regularizer=tf.keras.regularizers.l2(.003))
    opt=tf.keras.optimizers.Adam(.002)
    for epoch in range(32):
        for batch in np.array_split(rng.permutation(len(X)),16):
            with tf.GradientTape() as tape:
                logits=head(X[batch])
                loss=tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(labels=Y[batch],logits=logits))+sum(head.losses)
            opt.apply_gradients(zip(tape.gradient(loss,head.trainable_weights),head.trainable_weights))
    inp=tf.keras.Input((SIDE,SIDE,3))
    prob=tf.keras.layers.Softmax()(head(backbone(tf.keras.layers.Rescaling(1/127.5,offset=-1)(inp))))
    model=tf.keras.Model(inp,prob)
    export(model)
    for group in ('prueba','evaluacion','escenas','externa'):
        subset=[r for r in rows if r['grupo']==group]
        tests=[pixels(ruta_foto(r['archivo'])) for r in subset]
        if group=='escenas':
            for label in LABELS:
                ids=[r for r in rows if r['grupo']=='evaluacion' and r['clase']==label]
                for n in range(10):
                    items=ids[n*4:n*4+4]
                    tests.append(scene([pixels(ruta_foto(r['archivo'])) for r in items],palette[(n+1)%5]))
                    subset.append(dict(archivo='+'.join(Path(r['archivo']).name for r in items),clase=label))
        if group=='externa':
            if not args.foto: continue
            tests=[pixels(args.foto)]; subset=[dict(archivo=args.foto.name,clase='plastico')]
        probs=tf.nn.softmax(head(features(tests))).numpy()
        with (ROOT/'movil'/f'{group}.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['imagen','clase_esperada','prediccion','confianza_porcentaje','acierto','incierto'])
            for r,p in zip(subset,probs):
                label=LABELS[p.argmax()];w.writerow([r['archivo'],r['clase'],label,round(float(p.max())*100,3),int(label==r['clase']),int(p.max()<.70)])
        if group in ('prueba','evaluacion'):
            import shutil
            shutil.copyfile(ROOT/'movil'/f'{group}.csv',ROOT/f'resultados_{group}.csv')
        print(group, sum(LABELS[p.argmax()]==r['clase'] for r,p in zip(subset,probs)),len(tests),flush=True)
if __name__=='__main__': main()
