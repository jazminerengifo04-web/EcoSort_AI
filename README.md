# EcoSort AI · PIAD-528

## Abrir la aplicación

Desde `Tarea02/web`, inicia el servidor local:

```bash
python -m http.server 8000
```

Abre [http://localhost:8000](http://localhost:8000) en Chromium o Firefox; no abras `index.html` con `file://`. Pulsa una foto de ejemplo o elige una imagen y pulsa «Analizar imagen». El modelo exportado está en `Tarea02/web/teachable_model`. La página carga `@teachablemachine/image` 0.8.5 desde jsDelivr, así que necesita Internet para iniciar; la inferencia usa los archivos del modelo incluidos.

## Reproducir

**Tarea01:** abre `Tarea01/tarea01.ipynb` en Jupyter o Google Colab y ejecuta sus celdas. Usa TensorFlow, NumPy, Pandas y Matplotlib. Entrena con 32 registros simulados y evalúa con 8.

**Tarea02:** abre `Tarea02/exportacion.ipynb` junto a `peso_papel.keras` para generar el modelo de peso HDF5. El clasificador principal de la web se exportó desde Teachable Machine; sus archivos `model.json`, `metadata.json` y pesos están en `Tarea02/web/teachable_model`. El modelo HDF5 de regresión es independiente. Se conserva MobileNetV2 0.35 como modelo adicional en `Tarea02/web/movil/` (`model.json`, `pesos.bin` y `local.js`); el manifiesto de 4.164 imágenes y el entrenador están en `Tarea02/entrenamiento_total/` y `Tarea02/movil/entrenar_total.py`. Los resultados anteriores de MobileNet no sirven como prueba independiente porque las 15 fotos de prueba quedaron incluidas en su entrenamiento.

Para reproducir ese modelo adicional desde `Tarea02`:

```bash
python movil/entrenar_total.py --pesos RUTA/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_0.35_224_no_top.h5 --pixeles pixeles_total.json
node preparar_cobertura.cjs pixeles_total.json
```

El entrenamiento requiere TensorFlow, Pillow, NumPy y pesos de ImageNet para MobileNetV2 0.35 sin capa superior. El filtro requiere Node.js. La página lleva el resultado exportado. Los datos base son de [TrashNet](https://github.com/garythung/trashnet) y las dos imágenes aportadas por el usuario se encuentran en `Tarea02/entrenamiento_total/aportadas`.

**Tarea03:** instala TensorFlow, opencv-python y NumPy. Desde `Tarea03` ejecuta:

```bash
python tarea03.py --imagen ../Tarea02/fotos_trashnet/prueba/papel/paper123.jpg --area 500 --salida demo_local
```

Escribe el área medida en cm². El resultado se guarda en `demo_local/resultado.png`.

## Alcance de la entrega

El clasificador de la web usa el modelo exportado desde Teachable Machine, con clases papel, plastico y carton. La aplicación realiza la inferencia en el navegador. La evaluación de 15 imágenes reservadas y sus capturas deben corresponder a este modelo. Las tablas `resultados_prueba.csv` y `resultados_evaluacion.csv` y el entrenador MobileNetV2 documentan versiones anteriores; no son resultados del modelo actual. El HDF5 es el segundo modelo independiente, para estimar peso.

Los datos identificatorios del estudiante no fueron proporcionados. El despliegue físico es una propuesta. Se empleó apoyo de IA. RealWaste se identificó como fuente adicional; no se utilizó en el experimento MobileNetV2 anterior.

## Fuentes para ampliar los datos

**TACO:** [github.com/pedropro/TACO](https://github.com/pedropro/TACO). Sigue sus instrucciones de descarga para obtener `data/annotations.json` y `data/batch_*` con las imágenes. Desde `Tarea02` ejecuta `python movil/importar_taco.py RUTA/data tacos` para extraer recortes etiquetados de bolsas, película plástica, papel y cartón. El CSV conserva la procedencia y la licencia disponible de cada foto. La carpeta `tacos` puede usarse con el entrenador experimental de `ampliacion` (ver `Tarea02/ampliacion/LEEME.txt`).

**RealWaste:** [archive.ics.uci.edu/dataset/908/realwaste](https://archive.ics.uci.edu/dataset/908/realwaste). Usa el botón Download. Incluye 921 fotos etiquetadas como plástico, 500 como papel y 461 como cartón, captadas en un vertedero. TACO y RealWaste son fuentes para la siguiente ampliación.

## Detector de objetos TACO

El código Mask R-CNN de TACO se integró bajo `Tarea02/taco_detector` con su licencia MIT y NOTICE. Sus dependencias antiguas van en un contenedor Python 3.7 aislado y no se mezclan con MobileNet. El conjunto completo TACO está disponible en `../TACO-master/taco_imagenes`. Se agregó un mapeo reproducible de sus categorías a papel, cartón y plástico, opciones de entrenamiento por etapas y una API local conectada a la web. El checkpoint de EcoSort todavía debe entrenarse; hasta entonces la segmentación se muestra como no disponible y no se afirma que detecta objetos reales. Comandos y límites en `Tarea02/taco_detector/README-EcoSort.md`.

## Historial de diseño e implementación

**Avance de diseño · 2026-12-08**

El usuario eligió la propuesta A, Banco de clasificación. La marca vectorial `ecosort-mark.svg` está aprobada para usar en el encabezado. Mockups comparativos en `Tarea02/web/propuestas/`. Punto previo a aplicar A en la interfaz: commit `27b4b2f`.

**Interfaz A aplicada · 2026-12-08**

La pantalla principal ahora usa la disposición Banco de clasificación: foto amplia a la izquierda, carga, ejemplos, resultado y acciones a la derecha. Se conservan los mismos IDs de controles para mantener la lógica de clasificación. Servidor local responde HTTP 200 y se verificó la sintaxis JS. Estado guardado antes de esta implementación en commit `489c804`.

**Ajuste visual A · 2026-12-08**

Tras observar que la primera aplicación no se diferenciaba suficientemente de la página anterior, se agregó una barra lateral visible de estado al mockup A y se conserva un panel de resultado separado. La hoja `styles.css` lleva versión de caché en el enlace HTML. Verificado por HTTP y sintaxis JavaScript.

**Punto de reanudación · 2026-12-09**

La interfaz conserva el diseño A, la marca propia, selección de ejemplos, carga de imagen y clasificador MobileNet local. Se añadió una acción opcional de segmentación que llama al servicio Mask R-CNN local cuando hay un checkpoint entrenado. Si no existe, la página lo informa y mantiene disponible la clasificación. Para iniciarlo, entrenar primero desde `Tarea02/taco_detector/README-EcoSort.md` y luego ejecutar `docker compose -f Tarea02/docker-compose.ecosort.yml up --build`. Las capturas de navegador para el informe siguen pendientes.

La imagen CPU `ecosort-taco` se construyó correctamente en este equipo el 09-12-2026. El usuario confirmó una NVIDIA RTX 2060 (6 GB). Se añadió una ruta reproducible de entrenamiento GPU con TensorFlow 1.15.5, Compose y `Tarea02/taco_detector/entrenar_gpu.sh`; el checkpoint y sus métricas todavía están pendientes de ejecutar con acceso al daemon NVIDIA del equipo.

El informe académico conserva los campos personales sin completar y documenta como pendientes los enlaces personales de Colab y la evidencia de Teachable Machine. Las dos fotos aportadas por el estudiante sí están incluidas en el conjunto de entrenamiento. No se debe presentar el detector como entrenado hasta generar y evaluar un checkpoint propio.

`Informe_EcoSort.pdf` incluye un anexo de actualización con las fotos aportadas y el estado real de los componentes y evidencias.