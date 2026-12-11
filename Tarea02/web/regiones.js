// Propone recortes a partir de componentes contiguos de color parecido.
function proponerRegiones(rgba, ancho, alto) {
  const n = ancho * alto;
  const tonos = new Uint8Array(n);
  const borde = new Array(16).fill(0);
  for (let i = 0; i < n; i++) {
    const r = rgba[4*i], g = rgba[4*i+1], b = rgba[4*i+2];
    const max = Math.max(r,g,b), min = Math.min(r,g,b), delta = max-min;
    let tono;
    if (max < 40) tono = 12;
    else if (delta < 30 || delta < max*.22) tono = max < 105 ? 13 : max < 190 ? 14 : 15;
    else {
      const h = max === r ? (g-b)/delta : max === g ? 2+(b-r)/delta : 4+(r-g)/delta;
      tono = (Math.round(2*h)+12)%12;
    }
    tonos[i] = tono;
    if (i<ancho || i>=n-ancho || i%ancho===0 || i%ancho===ancho-1) borde[tono]++;
  }
  const fondo = borde.indexOf(Math.max(...borde));
  const cola = new Int32Array(n), vistos = new Uint8Array(n), cajas = [];
  for (let inicio=0; inicio<n; inicio++) {
    if (vistos[inicio] || tonos[inicio]===fondo) continue;
    let leer=0, fin=1, x0=ancho, y0=alto, x1=0, y1=0;
    cola[0]=inicio; vistos[inicio]=1;
    while (leer<fin) {
      const i=cola[leer++], x=i%ancho, y=Math.floor(i/ancho);
      x0=Math.min(x0,x); x1=Math.max(x1,x); y0=Math.min(y0,y); y1=Math.max(y1,y);
      for (const j of [x>0?i-1:-1,x+1<ancho?i+1:-1,i-ancho,i+ancho]) {
        if (j<0 || j>=n || vistos[j] || tonos[j]!==tonos[inicio]) continue;
        vistos[j]=1; cola[fin++]=j;
      }
    }
    const w=x1-x0+1, h=y1-y0+1;
    if (fin<n*.006 || w*h>n*.48 || Math.min(w,h)<5 || fin/(w*h)<.22) continue;
    cajas.push({x:x0,y:y0,w,h,area:fin});
  }
  return cajas.sort((a,b)=>b.area-a.area).slice(0,10);
}
if (typeof module !== 'undefined') module.exports = proponerRegiones;
