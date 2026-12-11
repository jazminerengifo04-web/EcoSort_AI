const input = document.querySelector('#imagen');
const vista = document.querySelector('#vista');
const boton = document.querySelector('#analizar');
const estado = document.querySelector('#estado');
const resultado = document.querySelector('#resultado');
const separar = document.querySelector('#separar');
const recortes = document.querySelector('#recortes');
const detectar = document.querySelector('#detectar');
const estadoDetector = document.querySelector('#estado-detector');
const revisarDetector = document.querySelector('#revisar-detector');
const listaDetecciones = document.querySelector('#lista-detecciones');
const lienzoDeteccion = document.querySelector('#deteccion');
let revision = 0;
let modelo;
let urlLocal;
let detectorDisponible = false;
let deteccionEnCurso = false;
let consultaDetectorEnCurso = false;
const apiDetector = (window.ECOSORT_API_BASE || 'http://localhost:8001').replace(/\/$/, '');

function actualizarAcciones() {
  const imagenLista = Boolean(modelo && vista.complete && vista.naturalWidth);
  boton.disabled = separar.disabled = !imagenLista;
  detectar.disabled = !imagenLista || !detectorDisponible || deteccionEnCurso;
}

async function iniciar() {
  try { await tf.setBackend('webgl'); } catch (_) { await tf.setBackend('cpu'); }
  await tf.ready();
  modelo = await tmImage.load('teachable_model/model.json', 'teachable_model/metadata.json');
  const clases = modelo.getClassLabels().map(nombre => nombre.trim().toLocaleLowerCase('es'));
  if (clases.length !== 3 || !['papel', 'plastico', 'carton'].every(nombre => clases.includes(nombre))) {
    throw new Error('El modelo debe incluir las clases papel, plastico y carton.');
  }
  estado.textContent = vista.naturalWidth ? 'Foto lista para analizar.' : 'Selecciona una foto o prueba un ejemplo.';
  actualizarAcciones();
}

function mostrar(src, descripcion, seleccionado) {
  document.querySelector('#pie').textContent = descripcion;
  for (const muestra of document.querySelectorAll('#ejemplos button')) {
    muestra.setAttribute('aria-pressed', String(muestra === seleccionado));
  }
  separar.disabled = boton.disabled = true;
  resultado.textContent = '';
  revision++;
  recortes.replaceChildren();
  listaDetecciones.replaceChildren();
  lienzoDeteccion.hidden = true;
  vista.hidden = false;
  estado.textContent = 'Leyendo imagen…';
  vista.src = src;
}
vista.onload = () => {
  actualizarAcciones();
  estado.textContent = 'Foto lista para analizar.';
};
vista.onerror = () => {
  actualizarAcciones();
  lienzoDeteccion.hidden = true;
  estado.textContent = 'Selecciona una imagen JPG, PNG o WebP que pueda abrir el navegador.';
};
input.onchange = () => {
  if (!input.files.length) return;
  if (urlLocal) URL.revokeObjectURL(urlLocal);
  urlLocal = URL.createObjectURL(input.files[0]);
  mostrar(urlLocal, input.files[0].name, null);
};
for (const [nombre, src] of Object.entries(ejemplos)) {
  const ejemplo = document.createElement('button');
  const material = nombre.startsWith('paper') ? 'Papel' : nombre.startsWith('plastic') ? 'Plástico' : 'Cartón';
  const miniatura = document.createElement('img');
  miniatura.src = src;
  miniatura.alt = '';
  ejemplo.append(miniatura, material);
  ejemplo.setAttribute('aria-pressed', 'false');
  ejemplo.onclick = () => { input.value = ''; mostrar(src, 'Ejemplo de ' + material.toLowerCase() + ' · TrashNet', ejemplo); };
  document.querySelector('#ejemplos').append(ejemplo);
}
document.querySelector('#ejemplos button')?.click();

async function comprobarDetector() {
  if (consultaDetectorEnCurso) return;
  consultaDetectorEnCurso = true;
  revisarDetector.disabled = true;
  estadoDetector.textContent = 'Comprobando el detector local…';
  try {
    const respuesta = await fetch(apiDetector + '/api/health', {cache:'no-store'});
    if (!respuesta.ok) throw new Error('Servicio local no disponible.');
    const estadoApi = await respuesta.json();
    detectorDisponible = estadoApi.available === true;
    estadoDetector.textContent = detectorDisponible
      ? 'Segmentación local lista para papel, cartón y plástico.'
      : 'Faltan los pesos entrenados del detector. La clasificación sigue disponible.';
  } catch (_) {
    detectorDisponible = false;
    estadoDetector.textContent = 'Servicio de segmentación apagado. La clasificación sigue disponible.';
  } finally {
    consultaDetectorEnCurso = false;
    revisarDetector.disabled = false;
    revisarDetector.hidden = detectorDisponible;
    actualizarAcciones();
  }
}
revisarDetector.onclick = comprobarDetector;

async function clasificar(foto) {
  const predicciones = await modelo.predict(foto, false);
  const mejor = predicciones.reduce((actual, candidata) =>
    candidata.probability > actual.probability ? candidata : actual
  );
  const confianza = mejor.probability;
  const nombres = {papel:'Papel', plastico:'Plástico', carton:'Cartón'};
  const clase = nombres[mejor.className.trim().toLocaleLowerCase('es')] || mejor.className;
  const incierto = confianza < 0.70;
  return {
    incierto,
    texto:(incierto ? 'Resultado incierto · ' : '') + clase + ' · ' + (100*confianza).toFixed(1) + ' %'
  };
}
boton.onclick = async () => {
  try {
    const dato = await clasificar(vista);
    resultado.dataset.incierto = String(dato.incierto);
    resultado.textContent = dato.texto;
    estado.textContent = 'Análisis terminado.';
  } catch (error) {
    estado.textContent = 'Error al analizar la imagen: ' + error.message;
  }
};
iniciar().catch(error => { estado.textContent = 'Error al cargar el modelo: ' + error.message; });
comprobarDetector();

separar.onclick = async () => {
  const version = revision;
  separar.disabled = true;
  recortes.replaceChildren();
  estado.textContent = 'Buscando regiones de color…';
  try {
    const mapa = document.createElement('canvas');
    const escala = 240 / Math.max(vista.naturalWidth, vista.naturalHeight);
    mapa.width = Math.max(1, Math.round(vista.naturalWidth * escala));
    mapa.height = Math.max(1, Math.round(vista.naturalHeight * escala));
    const ctx = mapa.getContext('2d');
    ctx.drawImage(vista,0,0,mapa.width,mapa.height);
    const cajas = proponerRegiones(ctx.getImageData(0,0,mapa.width,mapa.height).data,mapa.width,mapa.height);
    for (const [i,caja] of cajas.entries()) {
      await new Promise(requestAnimationFrame);
      if (revision !== version) return;
      const sx = vista.naturalWidth/mapa.width, sy = vista.naturalHeight/mapa.height;
      const x = Math.max(0,caja.x-2), y = Math.max(0,caja.y-2);
      const w = Math.min(mapa.width-x,caja.w+4), h = Math.min(mapa.height-y,caja.h+4);
      const foto = document.createElement('canvas');
      foto.width = Math.max(1,Math.round(w*sx));
      foto.height = Math.max(1,Math.round(h*sy));
      foto.getContext('2d').drawImage(vista,x*sx,y*sy,w*sx,h*sy,0,0,foto.width,foto.height);
      const item = document.createElement('figure'), pie = document.createElement('figcaption');
      const dato = await clasificar(foto);
      pie.textContent = 'Región '+(i+1)+' · '+dato.texto;
      item.append(foto,pie); recortes.append(item);
    }
    estado.textContent = cajas.length ? cajas.length+' recortes aproximados. Una región puede contener parte de una pieza o varias piezas juntas.' : 'Sin regiones distinguibles. Prueba con un fondo más uniforme.';
  } catch (error) {
    estado.textContent = 'No se pudieron analizar los recortes: '+error.message;
  } finally {
    if (revision === version) separar.disabled = !modelo;
  }
};

async function dibujarDetecciones(datos, version) {
  const anchoOriginal = vista.naturalWidth;
  const altoOriginal = vista.naturalHeight;
  const sx = anchoOriginal / datos.width;
  const sy = altoOriginal / datos.height;
  const contexto = lienzoDeteccion.getContext('2d');
  lienzoDeteccion.width = anchoOriginal;
  lienzoDeteccion.height = altoOriginal;
  contexto.drawImage(vista, 0, 0, anchoOriginal, altoOriginal);

  for (const deteccion of datos.detections) {
    if (revision !== version) return;
    const mascara = new Image();
    await new Promise((resolve, reject) => {
      mascara.onload = resolve;
      mascara.onerror = () => reject(new Error('No se pudo dibujar una máscara.'));
      mascara.src = 'data:image/png;base64,' + deteccion.mask_png;
    });

    const [x, y, ancho, alto] = deteccion.bbox;
    const px = x * sx, py = y * sy, pw = ancho * sx, ph = alto * sy;
    contexto.drawImage(mascara, px, py, pw, ph);
    contexto.strokeStyle = deteccion.color;
    contexto.lineWidth = Math.max(2, anchoOriginal / 700);
    contexto.strokeRect(px, py, pw, ph);

    const etiqueta = deteccion.label + ' ' + (deteccion.score * 100).toFixed(0) + '%';
    contexto.font = '600 16px system-ui, sans-serif';
    const etiquetaAncho = contexto.measureText(etiqueta).width + 14;
    const etiquetaY = Math.max(0, py - 26);
    contexto.fillStyle = deteccion.color;
    contexto.fillRect(px, etiquetaY, etiquetaAncho, 24);
    contexto.fillStyle = '#ffffff';
    contexto.fillText(etiqueta, px + 7, etiquetaY + 17);

    const fila = document.createElement('li');
    const color = document.createElement('span');
    const texto = document.createElement('span');
    color.className = 'deteccion-color';
    color.style.backgroundColor = deteccion.color;
    texto.textContent = deteccion.label + ' · ' + (deteccion.score * 100).toFixed(1) + ' %';
    fila.append(color, texto);
    listaDetecciones.append(fila);
  }

  lienzoDeteccion.setAttribute(
    'aria-label',
    datos.count
      ? datos.count + ' objetos segmentados en la imagen'
      : 'Imagen sin residuos detectados por el modelo'
  );
  vista.hidden = true;
  lienzoDeteccion.hidden = false;
}

detectar.onclick = async () => {
  const version = revision;
  deteccionEnCurso = true;
  actualizarAcciones();
  detectar.textContent = 'Segmentando…';
  estadoDetector.textContent = 'Buscando objetos y sus contornos…';
  listaDetecciones.replaceChildren();
  const fuente = document.createElement('canvas');
  const escala = Math.min(1, 1600 / Math.max(vista.naturalWidth, vista.naturalHeight));
  fuente.width = Math.max(1, Math.round(vista.naturalWidth * escala));
  fuente.height = Math.max(1, Math.round(vista.naturalHeight * escala));
  fuente.getContext('2d').drawImage(vista, 0, 0, fuente.width, fuente.height);

  try {
    const archivo = await new Promise(resolve => fuente.toBlob(resolve, 'image/jpeg', 0.9));
    if (!archivo) throw new Error('No se pudo preparar la imagen.');
    const formulario = new FormData();
    formulario.append('image', archivo, 'ecosort.jpg');
    const controlador = new AbortController();
    const temporizador = setTimeout(() => controlador.abort(), 120000);
    let respuesta;
    try {
      respuesta = await fetch(apiDetector + '/api/detect', {
        method: 'POST',
        body: formulario,
        signal: controlador.signal
      });
    } finally {
      clearTimeout(temporizador);
    }
    const datos = await respuesta.json();
    if (!respuesta.ok) throw new Error(datos.error || 'El detector no pudo procesar la imagen.');
    if (revision !== version) return;
    await dibujarDetecciones(datos, version);
    estadoDetector.textContent = datos.count
      ? datos.count + (datos.count === 1 ? ' objeto segmentado.' : ' objetos segmentados.')
      : 'No se detectaron residuos de papel, cartón o plástico en esta imagen.';
  } catch (error) {
    if (revision !== version) return;
    estadoDetector.textContent = error.name === 'AbortError'
      ? 'La segmentación tardó demasiado. Prueba con una imagen más pequeña.'
      : error.message;
  } finally {
    deteccionEnCurso = false;
    detectar.textContent = 'Segmentar objetos';
    actualizarAcciones();
  }
};
