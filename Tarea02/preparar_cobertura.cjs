const fs = require('node:fs');
const rasgos = require('./web/rasgos.js');
const distancia = require('./web/cobertura.js');
const muestras = JSON.parse(fs.readFileSync(process.argv[2] || 'pixeles.json'));
const referencias = muestras.filter(m => m.grupo === 'entrenamiento')
  .map(m => rasgos(Buffer.from(m.rgb,'base64')).map(n => Number(n.toFixed(5))));
const distancias = referencias.map((v,i) => distancia(v, referencias, i)).sort((a,b) => a-b);
const limite = distancias[Math.ceil(0.99 * distancias.length)-1];
fs.writeFileSync(__dirname+'/web/modelo/cobertura-local.js',
  'const cobertura = '+JSON.stringify({limite,referencias})+';');
