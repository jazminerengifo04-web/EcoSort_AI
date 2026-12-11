// Distribuciones de color y contraste en el centro del encuadre.
function rasgos(rgb) {
  const hist = Array(48).fill(0);
  for (let y = 4; y < 28; y++) {
    for (let x = 4; x < 28; x++) {
      const i = 3 * (32 * y + x);
      const [r, g, b] = rgb.slice(i, i + 3);
      const canales = [r, g, b, (r-b+255)/2, Math.max(r,g,b)-Math.min(r,g,b), Math.abs(g-rgb[i-2])];
      canales.forEach((v,c) => hist[c*8 + Math.min(7, Math.floor(v/32))]++);
    }
  }
  const bordes = Array(32).fill(0);
  const textura = Array(16).fill(0);
  for (let y = 2; y < 30; y++) {
    for (let x = 2; x < 30; x++) {
      const i = 3 * (32 * y + x) + 1;
      const dx = rgb[i+3] - rgb[i-3];
      const dy = rgb[i+96] - rgb[i-96];
      const zona = Number(x >= 16) + 2 * Number(y >= 16);
      const angulo = (Math.atan2(dy, dx) + Math.PI) % Math.PI;
      bordes[8*zona + Math.floor(8*angulo/Math.PI)] += Math.hypot(dx, dy);
      const patron = [3,96,-3,-96].reduce((v,d,k) => v + ((rgb[i+d] > rgb[i]+5) << k), 0);
      textura[patron]++;
    }
  }
  return [...hist.map(n => Math.sqrt(n/576)),
          ...bordes.map(n => Math.sqrt(n/(196*64))),
          ...textura.map(n => Math.sqrt(n/784))];
}
if (typeof module !== 'undefined') module.exports = rasgos;
