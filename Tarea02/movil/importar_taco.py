"""Importa recortes de TACO desde su carpeta data (annotations.json y batch_*)."""
import argparse
import csv
import json
import math
from pathlib import Path
from PIL import Image

CATEGORIAS = {
    'Plastic film': 'plastico', 'Single-use carrier bag': 'plastico',
    'Garbage bag': 'plastico', 'Polypropylene bag': 'plastico',
    'Normal paper': 'papel', 'Paper bag': 'papel', 'Wrapping paper': 'papel',
    'Corrugated carton': 'carton', 'Other carton': 'carton',
}
FUENTE = 'https://github.com/pedropro/TACO'

def preparar(origen, destino):
    datos = json.loads((origen/'annotations.json').read_text())
    fotos = {f['id']: f for f in datos['images']}
    clases = {c['id']: c['name'] for c in datos['categories']}
    licencias = {l['id']: l for l in datos.get('licenses', [])}
    filas = []
    for anotacion in datos['annotations']:
        categoria = clases[anotacion['category_id']]
        if categoria not in CATEGORIAS or anotacion.get('iscrowd'):
            continue
        foto = fotos[anotacion['image_id']]
        ruta = (origen/foto['file_name']).resolve()
        if not ruta.is_relative_to(origen.resolve()):
            raise ValueError('Ruta externa al directorio de TACO')
        with Image.open(ruta) as img:
            x,y,w,h = anotacion['bbox']
            caja = (max(0,math.floor(x)),max(0,math.floor(y)),
                    min(img.width,math.ceil(x+w)),min(img.height,math.ceil(y+h)))
            if min(caja[2]-caja[0], caja[3]-caja[1]) < 32:
                continue
            relativo = Path(CATEGORIAS[categoria])/f"{foto['id']}_{anotacion['id']}.jpg"
            (destino/relativo).parent.mkdir(exist_ok=True,parents=True)
            img.crop(caja).convert('RGB').save(destino/relativo,quality=93)
        licencia = licencias.get(foto.get('license'),{})
        filas.append([relativo,CATEGORIAS[categoria],categoria,foto['file_name'],foto['id'],
                      foto.get('flickr_url',''),licencia.get('name',''),licencia.get('url',''),FUENTE])
    if not filas:
        raise ValueError('No se encontraron recortes de las categorías seleccionadas.')
    with (destino/'recortes.csv').open('w',newline='',encoding='utf-8') as archivo:
        tabla = csv.writer(archivo)
        tabla.writerow(['archivo','clase','categoria','foto_original','id_foto','url_foto','licencia','url_licencia','fuente'])
        tabla.writerows(filas)
    print(len(filas), 'recortes en', destino)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path)
    parser.add_argument('destino',type=Path)
    args=parser.parse_args()
    preparar(args.data,args.destino)
