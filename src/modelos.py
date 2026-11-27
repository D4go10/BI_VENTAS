"""Modelos de pronóstico de un paso adelante (sin dependencias externas salvo NumPy)."""
import numpy as np

def ses_run(y, a):
    """Nivel final del suavizamiento exponencial simple con parámetro a (inicio en la primera observación)."""
    l = y[0]
    for x in y[1:]: l = a * x + (1 - a) * l
    return l
def ses_opt(y):
    """SES con a elegido en una malla para minimizar el error cuadrático de un paso dentro de la muestra de entrenamiento."""
    best, ba = None, None
    for a in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7):
        l = y[0]; e = 0.
        for x in y[1:]: e += (x - l) ** 2; l = a * x + (1 - a) * l
        if best is None or e < best: best, ba = e, a
    return ses_run(y, ba)
def tsb(y, a=0.1, b=0.1):
    """Teunter-Syntetos-Babai: pronóstico = probabilidad de demanda x tamaño medio (actualiza la probabilidad cada periodo)."""
    pr = (y > 0).astype(float); p = pr.mean()
    z = y[np.flatnonzero(y > 0)[0]] if pr.any() else 0.
    for i in range(len(y)):
        if y[i] > 0: z = a * y[i] + (1 - a) * z; p = b + (1 - b) * p
        else: p = (1 - b) * p
    return p * z

def croston_sba(y, a=0.1):
    """Croston clásico y su corrección SBA (Syntetos-Boylan). Devuelve (croston, sba)."""
    nzi = np.flatnonzero(y > 0)
    if len(nzi) == 0: return 0., 0.
    z = y[nzi[0]]; p = nzi[0] + 1.
    for k in range(1, len(nzi)):
        z = a * y[nzi[k]] + (1 - a) * z; p = a * (nzi[k] - nzi[k - 1]) + (1 - a) * p
    return z / p, z / p * (1 - a / 2)
