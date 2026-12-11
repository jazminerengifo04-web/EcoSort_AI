import argparse, json, os
from pathlib import Path
os.environ.setdefault('TF_NUM_INTRAOP_THREADS','1')
os.environ.setdefault('TF_NUM_INTEROP_THREADS','1')
import cv2
import numpy as np
import tensorflow as tf

def main():
 p=argparse.ArgumentParser(); p.add_argument('--imagen',required=True); p.add_argument('--area',required=True,type=float); p.add_argument('--modelo',default='../Tarea01/peso_papel.keras'); p.add_argument('--salida',default='salidas'); a=p.parse_args()
 if not np.isfinite(a.area) or a.area<=0: p.error('El área debe ser un número positivo finito en cm²')
 img=cv2.imread(a.imagen)
 if img is None: p.error('No se pudo abrir la imagen indicada')
 out=Path(a.salida);out.mkdir(parents=True,exist_ok=True)
 red=cv2.resize(img,(640,480)); gris=cv2.cvtColor(red,cv2.COLOR_BGR2GRAY)
 cv2.imwrite(str(out/'redimensionada.png'),red);cv2.imwrite(str(out/'gris.png'),gris)
 model=tf.keras.models.load_model(a.modelo,compile=False)
 converter=tf.lite.TFLiteConverter.from_keras_model(model); data=converter.convert(); Path('peso_papel.tflite').write_bytes(data)
 interpreter=tf.lite.Interpreter(model_content=data);interpreter.allocate_tensors(); inp=interpreter.get_input_details()[0];op=interpreter.get_output_details()[0]
 def infer(area):
  interpreter.set_tensor(inp['index'],np.asarray([[area]],dtype=inp['dtype']));interpreter.invoke();return float(interpreter.get_tensor(op['index']).reshape(-1)[0])
 valor=infer(a.area);cv2.rectangle(red,(8,8),(630,90),(255,255,255),-1);cv2.putText(red,f'Area manual: {a.area:.1f} cm2',(18,38),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,0),2);cv2.putText(red,f'Peso estimado: {valor:.3f} g',(18,72),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,0),2);cv2.imwrite(str(out/'resultado.png'),red)
 comparacion=[]
 for area in [200.,500.,900.]:
  k=float(model(np.array([[area]],dtype=np.float32),training=False).numpy().ravel()[0]);l=infer(area);comparacion.append({'area_cm2':area,'keras_g':k,'tflite_g':l,'diferencia_absoluta_g':abs(k-l)})
 datos={'keras_bytes':Path(a.modelo).stat().st_size,'tflite_bytes':len(data),'forma_entrada':inp['shape'].tolist(),'tipo_entrada':str(inp['dtype']),'comparaciones':comparacion}
 (out/'comparacion.json').write_text(json.dumps(datos,indent=2),encoding='utf-8');print(json.dumps(datos,indent=2));print('Peso estimado:',valor,'g; área introducida manualmente')
if __name__=='__main__':main()
