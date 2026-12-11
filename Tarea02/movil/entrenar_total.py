"""Entrena la versión de la web con todas las fotos de las tres clases."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import entrenar as base
from entrenar import ROOT, LABELS, SIDE, OUT, tf, np, pixels, export
from PIL import Image, ImageOps

def inventario():
    fuente = ROOT/'ampliacion/fotos_trashnet/fuentes.csv'
    with fuente.open() as f:
        rows = list(csv.DictReader(f))
    items = []
    for row in rows:
        ruta = next(p for p in (ROOT/'fotos_trashnet'/row['archivo'], ROOT/'ampliacion/fotos_trashnet'/row['archivo']) if p.exists())
        items.append((ruta,row['clase'],row['fuente']))
    real=ROOT.parent.parent/'realwaste-main'/'RealWaste'
    for carpeta,clase in [('Plastic','plastico'),('Paper','papel'),('Cardboard','carton')]:
        items.extend((f,clase,'RealWaste UCI 908 · '+str(f.relative_to(real))) for f in sorted((real/carpeta).glob('*.jpg')))
    taco=ROOT/'ampliacion/tacos'
    recortes=taco/'recortes.csv'
    if recortes.is_file():
        with recortes.open() as f:
            for row in csv.DictReader(f):
                items.append((taco/row['archivo'],row['clase'],'TACO · '+row['categoria']+' · '+row['licencia']+' · '+row['url_foto']))
    for nombre in ('plastic.jpeg','plastico.webp'):
        items.append((ROOT/'entrenamiento_total/aportadas'/nombre,'plastico','Foto aportada por el usuario'))
    return items

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--pesos',type=Path,required=True)
    parser.add_argument('--pixeles',type=Path,required=True,help='JSON temporal para el filtro de cobertura')
    args=parser.parse_args()
    items=inventario()
    huellas=set()
    imgs=[]; labs=[]; referencias=[]
    import base64
    with (ROOT/'entrenamiento_total/manifiesto.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['archivo','clase','fuente','sha256'])
        for path,label,source in items:
            sha=hashlib.sha256(path.read_bytes()).hexdigest()
            if sha in huellas: continue
            huellas.add(sha)
            try:
                ruta_relativa=path.relative_to(ROOT)
            except ValueError:
                ruta_relativa=Path('../..')/path.relative_to(ROOT.parents[1])
            w.writerow([ruta_relativa,label,source,sha])
            imgs.append(pixels(path));labs.append(LABELS.index(label))
            with Image.open(path) as im:
                arr=np.asarray(ImageOps.exif_transpose(im).convert('RGB'))
                ys=(2*np.arange(32)+1)*arr.shape[0]//64
                xs=(2*np.arange(32)+1)*arr.shape[1]//64
                rgb=arr[ys[:,None],xs].tobytes()
                referencias.append(dict(grupo='entrenamiento',rgb=base64.b64encode(rgb).decode()))
    args.pixeles.write_text(json.dumps(referencias))
    print('Fotos únicas por clase', Counter(labs),flush=True)
    red=tf.keras.applications.MobileNetV2(alpha=.35,input_shape=(SIDE,SIDE,3),weights=str(args.pesos),include_top=False,pooling='avg')
    red.trainable=False
    def features(imgs):
        return np.concatenate([red(np.asarray(imgs[i:i+24],np.float32)/127.5-1,training=False).numpy() for i in range(0,len(imgs),24)])
    orig=np.asarray(labs)
    for lab in range(3):
        indices=np.flatnonzero(orig==lab)
        for _ in range(50):
            imgs.append(base.scene([imgs[i] for i in base.rng.choice(indices,4,replace=False)],base.rng.integers(50,220,size=3)))
            labs.append(lab)
    X=features(imgs); Y=np.eye(3,dtype=np.float32)[labs]
    head=tf.keras.layers.Dense(3,kernel_regularizer=tf.keras.regularizers.l2(.003))
    opt=tf.keras.optimizers.Adam(.002)
    for epoch in range(32):
        for batch in np.array_split(base.rng.permutation(len(X)),20):
            with tf.GradientTape() as tape:
                loss=tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(labels=Y[batch],logits=head(X[batch])))+sum(head.losses)
            opt.apply_gradients(zip(tape.gradient(loss,head.trainable_weights),head.trainable_weights))
    inp=tf.keras.Input((SIDE,SIDE,3))
    model=tf.keras.Model(inp,tf.keras.layers.Softmax()(head(red(tf.keras.layers.Rescaling(1/127.5,offset=-1)(inp)))))
    export(model)
    print('Exportado',len(huellas),'fotos y recortes y 150 composiciones',flush=True)
    externos=[pixels(ROOT/'entrenamiento_total/aportadas'/n) for n in ('plastic.jpeg','plastico.webp')]
    p=tf.nn.softmax(head(features(externos))).numpy()
    print('Prueba de fotos aportadas',[(n,LABELS[int(v.argmax())],round(float(v.max())*100,2)) for n,v in zip(('plastic.jpeg','plastico.webp'),p)],flush=True)
if __name__=='__main__': main()
