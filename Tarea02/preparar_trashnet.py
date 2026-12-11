"""Prepara 1065 fotos públicas de TrashNet. Uso: python preparar_trashnet.py [dataset-resized.zip]"""
import argparse
import csv
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve
from zipfile import ZipFile

URL = 'https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip'
FUENTE = 'https://github.com/garythung/trashnet'


def preparar(archivo, destino):
    rng = random.Random(42)
    filas = []
    with ZipFile(archivo) as zip_fotos:
        for original, clase in [('paper', 'papel'), ('plastic', 'plastico'), ('cardboard', 'carton')]:
            candidatas = sorted(n for n in zip_fotos.namelist()
                                if Path(n).parent.name == original and Path(n).suffix.lower() == '.jpg'
                                and not Path(n).name.startswith('.') and '__MACOSX' not in n)
            iniciales = rng.sample(candidatas, 20)
            nuevas = random.Random(2026).sample(sorted(set(candidatas) - set(iniciales)), 335)
            grupos = [('entrenamiento', iniciales[:15] + nuevas[:285]),
                      ('prueba', iniciales[15:]), ('evaluacion', nuevas[285:])]
            for grupo, nombre in ((grupo, foto) for grupo, fotos in grupos for foto in fotos):
                ruta = Path(grupo, clase, Path(nombre).name)
                (destino / ruta).parent.mkdir(parents=True, exist_ok=True)
                (destino / ruta).write_bytes(zip_fotos.read(nombre))
                filas.append((ruta, grupo, clase, nombre, 'Gary Thung y Mindy Yang', FUENTE))
    with (destino / 'fuentes.csv').open('w', newline='', encoding='utf-8') as salida:
        tabla = csv.writer(salida)
        tabla.writerow(['archivo', 'grupo', 'clase', 'original', 'autores', 'fuente'])
        tabla.writerows(filas)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('zip_local', nargs='?', type=Path)
    args = parser.parse_args()
    destino = Path(__file__).resolve().parent / 'fotos_trashnet'
    with TemporaryDirectory() as temporal:
        archivo = args.zip_local
        if archivo is None:
            archivo = Path(temporal) / 'dataset-resized.zip'
            urlretrieve(URL, archivo)
        preparar(archivo, destino)
    print(f'900 fotos de entrenamiento, 15 de prueba original y 150 de evaluación adicional en {destino}')
