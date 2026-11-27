"""Módulo 5 · Pronóstico: compara modelos con validación de origen móvil y elige el ganador (pasos 27–33).

pronosticar(matriz, tabla_clasificacion, catalogo, opciones) -> Resultado

Validación (sin fuga de información): para cada mes de prueba t, cada modelo se ajusta solo con los meses < t
y pronostica el mes t. Meses de prueba según la historia disponible:
    menos de 18 meses -> 3 · de 18 a 35 -> 6 · 36 o más -> 12 (como en la tesis: carparts 12).
Modelos: Ingenuo, Media histórica, Media móvil (3), SES, Croston, SBA, TSB y LightGBM reentrenado con los datos
del propio dataset (hiperparámetros elegidos en carparts; se omite con menos de 8 meses o 30 productos).
Métricas por producto y modelo: RMSE, MAE, MASE, WAPE; del negocio: precisión del total mensual y del trimestre.
Pruebas: Wilcoxon con corrección de Holm frente al mejor y Friedman entre todos.
Regla de elección: menor RMSE medio; si gana un modelo complejo y el mejor modelo simple no es significativamente
peor (p de Holm ≥ 0,05), se elige el simple ("validar antes de complicar").
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

ALFAS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7)
SIMPLES = ['Ingenuo', 'Media histórica', 'Media móvil (3)', 'SES', 'Croston', 'SBA', 'TSB']
LGB_PARAMS = dict(num_leaves=15, learning_rate=0.03, n_estimators=400, min_child_samples=20, objective='tweedie',
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8)
DESCRIPCION = {
    'Ingenuo': 'Repite la venta del último mes.',
    'Media histórica': 'Promedio de todos los meses anteriores.',
    'Media móvil (3)': 'Promedio de los últimos 3 meses.',
    'SES': 'Suavizamiento exponencial simple: promedio que pesa más lo reciente.',
    'Croston': 'Para demanda intermitente: separa cuánto se vende y cada cuánto.',
    'SBA': 'Croston con corrección de sesgo (Syntetos-Boylan).',
    'TSB': 'Para intermitencia: actualiza la probabilidad de venta cada mes.',
    'LightGBM': 'Aprendizaje automático (árboles de decisión potenciados), reentrenado con estos datos.',
}


# ------------------------------------------------------------------ modelos vectorizados (todas las series a la vez)
def ses(Y):
    """SES con alfa elegido por serie en una malla (mínimo error cuadrático de un paso dentro de la muestra)."""
    T, N = Y.shape
    best_e, best_l = np.full(N, np.inf), np.zeros(N)
    for a in ALFAS:
        l, e = Y[0].copy(), np.zeros(N)
        for t in range(1, T):
            e += (Y[t] - l) ** 2
            l = a * Y[t] + (1 - a) * l
        mejor = e < best_e
        best_e[mejor], best_l[mejor] = e[mejor], l[mejor]
    return best_l


def croston_sba(Y, a=0.1):
    T, N = Y.shape
    z, p, ult = np.zeros(N), np.zeros(N), np.full(N, -1)
    for t in range(T):
        pos = Y[t] > 0
        prim = pos & (ult < 0)
        sig = pos & (ult >= 0)
        z[prim], p[prim] = Y[t, prim], t + 1.0
        z[sig] = a * Y[t, sig] + (1 - a) * z[sig]
        p[sig] = a * (t - ult[sig]) + (1 - a) * p[sig]
        ult[pos] = t
    c = np.where(ult >= 0, z / np.where(p > 0, p, 1), 0.0)
    return c, c * (1 - a / 2)


def tsb(Y, a=0.1, b=0.1):
    T, N = Y.shape
    pr = (Y > 0)
    p = pr.mean(0)
    idx = np.where(pr.any(0), pr.argmax(0), 0)
    z = np.where(pr.any(0), Y[idx, np.arange(N)], 0.0)
    for t in range(T):
        pos = Y[t] > 0
        z = np.where(pos, a * Y[t] + (1 - a) * z, z)
        p = np.where(pos, b + (1 - b) * p, (1 - b) * p)
    return p * z


def _feats(Y, t):
    n = Y.shape[1]
    lag = [Y[t - k] if t - k >= 0 else np.zeros(n) for k in range(1, 7)]
    h = Y[:t]
    return np.column_stack(lag + [h[-3:].mean(0), h[-6:].mean(0), h.mean(0), (h > 0).mean(0), h.std(0), np.full(n, float(min(t, 12)))])


def lightgbm(Y, semilla=42):
    import lightgbm as lgb
    T = Y.shape[0]
    X = np.vstack([_feats(Y, t) for t in range(1, T)])
    y = np.concatenate([Y[t] for t in range(1, T)])
    m = lgb.LGBMRegressor(random_state=semilla, verbose=-1, n_jobs=2, **LGB_PARAMS).fit(X, y)
    return np.maximum(m.predict(_feats(Y, T)), 0)


def un_paso(Y, modelo):
    """Pronóstico del mes siguiente para todas las series con los datos Y (meses × productos)."""
    if modelo == 'Ingenuo':
        return Y[-1].copy()
    if modelo == 'Media histórica':
        return Y.mean(0)
    if modelo == 'Media móvil (3)':
        return Y[-3:].mean(0)
    if modelo == 'SES':
        return ses(Y)
    if modelo in ('Croston', 'SBA'):
        c, s = croston_sba(Y)
        return c if modelo == 'Croston' else s
    if modelo == 'TSB':
        return tsb(Y)
    if modelo == 'LightGBM':
        return lightgbm(Y)
    raise ValueError(modelo)


# ------------------------------------------------------------------ resultado
@dataclass
class Resultado:
    metricas: pd.DataFrame
    pares: pd.DataFrame
    ganador: str
    razon: str
    meses_prueba: list
    total_prueba: pd.DataFrame            # mes, real y pronóstico total de cada modelo en la prueba
    por_clase: pd.DataFrame
    por_familia: pd.DataFrame | None
    pronostico: pd.DataFrame              # producto, pronostico_mensual, pronostico_periodo (horizonte)
    futuro: pd.DataFrame                  # mes futuro, unidades pronosticadas (total)
    friedman_p: float | None = None
    bitacora: list = field(default_factory=list)
    hallazgos: list = field(default_factory=list)
    segundos: float = 0.0


def _paso(bit, n, regla, encontrado, afectados, decision):
    bit.append({'paso': n, 'regla': regla, 'encontrado': encontrado, 'afectados': int(afectados), 'decision': decision})


def _c(x, d=2):
    return f'{x:.{d}f}'.replace('.', ',')


def meses_de_prueba(T):
    return 3 if T < 18 else (6 if T < 36 else 12)


def pronosticar(matriz: pd.DataFrame, tabla: pd.DataFrame | None = None, catalogo: pd.DataFrame | None = None,
                opciones: dict | None = None, avance=None) -> Resultado:
    op = {'horizonte': 3, 'usar_lightgbm': 'auto', **(opciones or {})}
    t0 = time.time()
    Y = matriz.values.astype(float)
    T, N = Y.shape
    nt = meses_de_prueba(T)
    prueba = list(range(T - nt, T))
    usar_lgb = (op['usar_lightgbm'] is True) or (op['usar_lightgbm'] == 'auto' and T >= 8 and N >= 30)
    modelos = SIMPLES + (['LightGBM'] if usar_lgb else [])
    bit, hall = [], []
    _paso(bit, 27, 'Validación de origen móvil',
          f'{nt} meses de prueba ({matriz.index[prueba[0]]} a {matriz.index[prueba[-1]]}) × {N:,} productos'.replace(',', '.'),
          nt * N, 'Cada pronóstico usa solo los meses anteriores: no hay fuga de información.')

    fc = {m: np.zeros((nt, N)) for m in modelos}
    pasos = len(prueba) * len(modelos)
    k = 0
    for r, o in enumerate(prueba):
        H = Y[:o]
        for m in modelos:
            fc[m][r] = un_paso(H, m)
            k += 1
            if avance:
                avance(k / pasos, f'Mes de prueba {r + 1} de {nt} · {m}')
    obs = Y[prueba]
    _paso(bit, 28, 'Modelos comparados', ', '.join(modelos), len(modelos),
          'LightGBM se reentrena con los datos de este archivo en cada mes de prueba.' if usar_lgb
          else 'LightGBM se omite: se necesitan al menos 8 meses y 30 productos.')

    # métricas
    escala = np.array([np.mean(np.abs(np.diff(Y[:prueba[0], j]))) if prueba[0] > 1 else np.nan for j in range(N)])
    escala[escala == 0] = np.nan
    costo = None
    if catalogo is not None and 'costo_unitario' in catalogo:
        costo = catalogo.set_index('producto')['costo_unitario'].reindex(matriz.columns).fillna(catalogo['costo_unitario'].median()).values
    filas, rmse_prod = [], {}
    for m in modelos:
        e = fc[m] - obs
        rm = np.sqrt((e ** 2).mean(0))
        rmse_prod[m] = rm
        err_tot = np.abs(fc[m].sum(1) - obs.sum(1)) / np.maximum(obs.sum(1), 1e-9) * 100
        ult3 = slice(max(0, nt - op['horizonte']), nt)
        err_per = (fc[m][ult3].sum() - obs[ult3].sum()) / max(obs[ult3].sum(), 1e-9) * 100
        fila = {'modelo': m, 'rmse': rm.mean(), 'mae': np.abs(e).mean(), 'mase': np.nanmean(np.abs(e).mean(0) / escala),
                'wape_pct': np.abs(e).sum() / max(obs.sum(), 1e-9) * 100, 'precision_total_pct': max(0.0, 100 - err_tot.mean()),
                'precision_periodo_pct': max(0.0, 100 - abs(err_per)), 'sesgo_periodo_pct': err_per}
        if costo is not None:
            va, vr = (fc[m] * costo).sum(1), (obs * costo).sum(1)
            fila['precision_valor_pct'] = max(0.0, 100 - (np.abs(va - vr) / np.maximum(vr, 1e-9) * 100).mean())
        filas.append(fila)
    met = pd.DataFrame(filas).sort_values('rmse').reset_index(drop=True)
    _paso(bit, 29, 'Métricas de error', 'RMSE, MAE, MASE y WAPE por producto; precisión del total por mes y del trimestre', len(modelos),
          'Se ordena por RMSE: penaliza los errores grandes, que son los que dejan sin inventario.')

    # pruebas estadísticas
    mejor = met.iloc[0]['modelo']
    pv = []
    for m in modelos:
        if m == mejor:
            continue
        d = rmse_prod[m] - rmse_prod[mejor]
        try:
            p = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        except ValueError:
            p = 1.0
        pv.append([m, float(d.mean()), float(p)])
    pv.sort(key=lambda x: x[2])
    prev = 0.0
    for i, x in enumerate(pv):
        x.append(min(1.0, max(prev, x[2] * (len(pv) - i))))
        prev = x[3]
    pares = pd.DataFrame(pv, columns=['modelo', 'dif_rmse', 'p', 'p_holm'])
    pares['decision'] = np.where(pares['p_holm'] < 0.05, 'Peor que el mejor', 'Equivalente')
    try:
        fr = float(stats.friedmanchisquare(*[rmse_prod[m] for m in modelos]).pvalue)
    except ValueError:
        fr = None
    equiv = pares.loc[pares['decision'] == 'Equivalente', 'modelo'].tolist()
    _paso(bit, 30, 'Pruebas estadísticas', f'Wilcoxon con Holm frente a {mejor}; Friedman p = ' + (f'{fr:.2g}' if fr is not None else '—'),
          len(equiv), ('Equivalentes al mejor: ' + ', '.join(equiv) + '.') if equiv else 'Todos los demás son significativamente peores.')

    # regla de elección
    ganador, razon = mejor, f'{mejor} tiene el menor RMSE ({_c(met.iloc[0]["rmse"])}).'
    if mejor == 'LightGBM':
        simples = met[met['modelo'].isin(SIMPLES)]
        s = simples.iloc[0]['modelo']
        ps = pares.set_index('modelo').loc[s, 'p_holm']
        if ps >= 0.05:
            ganador = s
            razon = (f'LightGBM tiene el menor RMSE, pero {s} no es significativamente peor (p de Holm = {_c(ps, 3)}); '
                     f'se elige el modelo simple: validar antes de complicar.')
    if ganador in SIMPLES and ganador != mejor:
        pass
    _paso(bit, 31, 'Modelo elegido', razon, 1, f'Se usa {ganador} para pronosticar y recomendar.')

    # desempeño por clase y familia
    i_g = modelos.index(ganador)
    por_clase, por_fam = [], None
    if tabla is not None:
        t = tabla.set_index('producto').reindex(matriz.columns)
        for c in ('A', 'B', 'C'):
            msk = (t['clase_abc'] == c).values
            if msk.any():
                e = fc[ganador][:, msk] - obs[:, msk]
                tot = obs[:, msk].sum(1)
                por_clase.append({'clase': c, 'productos': int(msk.sum()),
                                  'wape_pct': np.abs(e).sum() / max(obs[:, msk].sum(), 1e-9) * 100,
                                  'precision_total_pct': 100 - (np.abs(fc[ganador][:, msk].sum(1) - tot) / np.maximum(tot, 1e-9) * 100).mean()})
        if 'familia' in t and t['familia'].nunique() > 1:
            fil = []
            for f, g in t.groupby('familia'):
                msk = t['familia'].eq(f).values
                tot = obs[:, msk].sum(1)
                if tot.sum() <= 0:
                    continue
                fil.append({'familia': f, 'productos': int(msk.sum()),
                            'precision_total_pct': 100 - (np.abs(fc[ganador][:, msk].sum(1) - tot) / np.maximum(tot, 1e-9) * 100).mean()})
            por_fam = pd.DataFrame(fil).sort_values('productos', ascending=False).reset_index(drop=True)
    por_clase = pd.DataFrame(por_clase)
    _paso(bit, 32, 'Precisión por clase y familia', f'WAPE de {ganador} por clase ABC' + (' y precisión del total por familia' if por_fam is not None else ''),
          len(por_clase), 'Muestra dónde el pronóstico es más confiable.')

    # pronóstico futuro con todo el historial
    pm = un_paso(Y, ganador)
    h = op['horizonte']
    ult = matriz.index[-1]
    futuros = [str(ult + i) for i in range(1, h + 1)]
    pron = pd.DataFrame({'producto': matriz.columns, 'pronostico_mensual': pm.round(3), 'pronostico_periodo': (pm * h).round(2)})
    futuro = pd.DataFrame({'mes': futuros, 'unidades': [float(pm.sum())] * h})
    _paso(bit, 33, 'Pronóstico futuro', f'{futuros[0]} a {futuros[-1]}: {pm.sum() * h:,.0f} unidades'.replace(',', '.'), N,
          f'{ganador} ajustado con los {T} meses; el mismo nivel mensual para cada mes del horizonte.')

    total = pd.DataFrame({'mes': [str(matriz.index[o]) for o in prueba], 'Real': obs.sum(1)})
    for m in modelos:
        total[m] = fc[m].sum(1)

    g = met.set_index('modelo')
    hall.append(f'{ganador} es el modelo elegido: acierta el {_c(g.loc[ganador, "precision_total_pct"], 1)} % de la demanda total mensual '
                f'y el {_c(g.loc[ganador, "precision_periodo_pct"], 1)} % del total del último trimestre de prueba.')
    if 'LightGBM' in g.index:
        hall.append(f'LightGBM reentrenado: RMSE {_c(g.loc["LightGBM", "rmse"], 3)} frente a {_c(g.loc[ganador, "rmse"], 3)} de {ganador}.'
                    if ganador != 'LightGBM' else 'El aprendizaje automático supera a los métodos simples con estos datos.')
    hall.append(f'El error por producto sigue siendo alto (WAPE {_c(g.loc[ganador, "wape_pct"], 1)} %): es normal con demanda intermitente; '
                f'por eso la compra se decide con un margen de seguridad (módulo 6).')
    if len(por_clase):
        a = por_clase.set_index('clase')
        if 'A' in a.index and 'C' in a.index:
            hall.append(f'La clase A se pronostica mejor que la C (WAPE {_c(a.loc["A", "wape_pct"], 1)} % frente a {_c(a.loc["C", "wape_pct"], 1)} %).')
    return Resultado(metricas=met, pares=pares, ganador=ganador, razon=razon, meses_prueba=[str(matriz.index[o]) for o in prueba],
                     total_prueba=total, por_clase=por_clase, por_familia=por_fam, pronostico=pron, futuro=futuro,
                     friedman_p=fr, bitacora=bit, hallazgos=hall, segundos=time.time() - t0)
