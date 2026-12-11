const fs = require('node:fs');
const tf = require('./web/vendor/tf.min.js');
const rasgos = require('./web/rasgos.js');
process.chdir(__dirname);
const clases = ['papel','plastico','carton'];
const guardar = (ruta, objeto) => fs.writeFileSync(ruta, JSON.stringify(objeto,null,2));
async function ejecutar() {
  const muestras = JSON.parse(fs.readFileSync(process.argv[2] || 'pixeles.json','utf8'));
  const vector = m => rasgos(Buffer.from(m.rgb,'base64'));
  const train = muestras.filter(m => m.grupo === 'entrenamiento');
  // Intercalar clases antes de formar lotes reproducibles.
  const grupos = clases.map(clase => train.filter(m => m.clase === clase));
  train.splice(0, train.length, ...grupos[0].flatMap((_, i) => grupos.map(grupo => grupo[i])));
  const modelo = tf.sequential();
  modelo.add(tf.layers.dense({inputShape:[vector(train[0]).length], units:48, activation:'relu',
    kernelInitializer:tf.initializers.glorotUniform({seed:41})}));
  modelo.add(tf.layers.dense({units:3, activation:'softmax',
    kernelInitializer:tf.initializers.glorotUniform({seed:42})}));
  modelo.compile({optimizer:tf.train.adam(0.007),loss:'categoricalCrossentropy',metrics:['accuracy']});
  const historial = await modelo.fit(tf.tensor2d(train.map(vector)),
    tf.oneHot(tf.tensor1d(train.map(m => clases.indexOf(m.clase)),'int32'),3),
    {epochs:110,batchSize:90,shuffle:false,verbose:0});
  guardar('entrenamiento.json', historial.history);
  const dir = 'web/modelo/';
  await modelo.save(tf.io.withSaveHandler(async a => {
    const json = {format:'layers-model',modelTopology:a.modelTopology,
      weightsManifest:[{paths:['pesos.bin'],weights:a.weightSpecs}]};
    const pesos = Buffer.from(a.weightData);
    guardar(dir+'model.json',json);
    guardar(dir+'metadata.json',{labels:clases,origen:'TrashNet',entrenador:'TensorFlow.js'});
    fs.writeFileSync(dir+'pesos.bin',pesos);
    fs.writeFileSync(dir+'local.js','const paquete = '+JSON.stringify({json,clases,pesos:pesos.toString('base64')})+';');
    return {modelArtifactsInfo:tf.io.getModelArtifactsInfoForJSON(a)};
  }));
  const json = JSON.parse(fs.readFileSync(dir+'model.json'));
  const bytes = Uint8Array.from(fs.readFileSync(dir+'pesos.bin'));
  const exportado = await tf.loadLayersModel(tf.io.fromMemory({modelTopology:json.modelTopology,
    weightSpecs:json.weightsManifest[0].weights,weightData:bytes.buffer}));
  for (const grupo of ['prueba','evaluacion']) {
  const filas = ['imagen,clase_esperada,prediccion,confianza_porcentaje,acierto,incierto'];
  for (const m of muestras.filter(m => m.grupo === grupo)) {
    const p = exportado.predict(tf.tensor2d([vector(m)])).dataSync();
    const confianza = Math.max(...p);
    const clase = clases[p.indexOf(confianza)];
    filas.push(['fotos_trashnet/'+m.archivo,m.clase,clase,(confianza*100).toFixed(3),
      Number(clase === m.clase),Number(confianza < 0.7)].join(','));
  }
  fs.writeFileSync('movil/anterior_'+grupo+'.csv',filas.join('\n')+'\n');
  }
}
ejecutar().catch(error => {console.error(error); process.exitCode=1;});
