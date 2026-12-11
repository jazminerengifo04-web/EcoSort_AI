"""Entrega a Node una muestra RGB de 32 × 32 por foto, en el orden del manifiesto."""
import base64
import csv
import json
from pathlib import Path
from PIL import Image

base = Path(__file__).parent / "fotos_trashnet"
with (base / "fuentes.csv").open(encoding="utf8") as fuente:
    muestras = list(csv.DictReader(fuente))
for muestra in muestras:
    with Image.open(base / muestra["archivo"]) as imagen:
        rgb = imagen.convert("RGB")
        datos = bytearray()
        for y in range(32):
            for x in range(32):
                datos.extend(rgb.getpixel(((2*x+1)*rgb.width//64, (2*y+1)*rgb.height//64)))
        muestra["rgb"] = base64.b64encode(datos).decode()
print(json.dumps(muestras))
