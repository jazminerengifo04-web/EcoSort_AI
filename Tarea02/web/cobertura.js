// Distancia al ejemplo de entrenamiento más cercano en el espacio de rasgos.
function distanciaMinima(vector, referencias, omitir = -1) {
  let minima = Infinity;
  for (let i = 0; i < referencias.length; i++) {
    if (i === omitir) continue;
    let suma = 0;
    for (let j = 0; j < vector.length && suma < minima; j++) {
      suma += (vector[j] - referencias[i][j]) ** 2;
    }
    minima = Math.min(minima, suma);
  }
  return minima;
}
if (typeof module !== 'undefined') module.exports = distanciaMinima;
