"""Módulo de recomendación de compras de repuestos para un periodo de 3 meses (configurable).

Uso por línea de comandos:
    python src/recomendador.py --datos datos/ventas_completas.csv --nivel 0.95 --horizonte 3 [--inicio 2002-04]

Formatos de entrada aceptados:
  * Ancho: primera columna = mes (AAAA-MM), una columna por producto con unidades vendidas.
  * Largo: columnas fecha, producto, cantidad y, opcionalmente, existencia, costo_unitario.
    (también se aceptan los nombres Fecha/Codigo_Articulo/Cantidad usados en reportes de facturación).

Salida: tabla por producto con clase ABC, patrón de demanda, pronóstico del periodo, nivel de existencias
recomendado para cubrir la demanda con la probabilidad pedida (nivel de servicio por ciclo), cantidad a comprar
(si se conoce la existencia) y prioridad. Si no hay existencias, la cantidad a comprar equivale al nivel recomendado.
"""
import argparse, json, os
import numpy as np, pandas as pd
from scipy import stats
try:
    from modelos import ses_opt, tsb, croston_sba
except ImportError:  # importado desde la app
    from src.modelos import ses_opt, tsb, croston_sba

ALIAS = {'fecha': ['fecha', 'date', 'fecha_venta', 'mes'], 'producto': ['producto', 'codigo_articulo', 'codigo_producto', 'sku', 'item', 'referencia'],
         'cantidad': ['cantidad', 'unidades', 'qty', 'quantity'], 'existencia': ['existencia', 'stock', 'inventario'],
         'costo_unitario': ['costo_unitario', 'costo', 'precio_unitario_cop', 'precio_unitario', 'unit_cost']}

def _col(df, key):
    low = {c.lower(): c for c in df.columns}
    for a in ALIAS[key]:
        if a in low: return low[a]
    return None

def cargar(path_or_df):
    """Devuelve (matriz mensual DataFrame meses x productos, info extra por producto o None)."""
    df = path_or_df if isinstance(path_or_df, pd.DataFrame) else pd.read_csv(path_or_df, encoding='utf-8-sig')
    cf, cp, cq = _col(df, 'fecha'), _col(df, 'producto'), _col(df, 'cantidad')
    if cp and cq and cf:                                            # formato largo (transacciones)
        d = df.copy(); d['_m'] = pd.to_datetime(d[cf]).dt.to_period('M')
        w = d.pivot_table(index='_m', columns=cp, values=cq, aggfunc='sum', fill_value=0)
        w = w.reindex(pd.period_range(w.index.min(), w.index.max(), freq='M'), fill_value=0)
        extra = pd.DataFrame(index=w.columns)
        ce, cc = _col(df, 'existencia'), _col(df, 'costo_unitario')
        if ce: extra['existencia'] = d.sort_values(cf).groupby(cp)[ce].last()
        if cc: extra['costo_unitario'] = d.groupby(cp)[cc].median()
        return w.astype(float), (extra if len(extra.columns) else None)
    w = df.set_index(df.columns[0]); w.index = pd.PeriodIndex(w.index.astype(str), freq='M')   # formato ancho
    w = w.dropna(axis=1)                                            # solo series completas
    return w.astype(float), None

def clasificar(w, extra=None):
    Y = w.values; T = len(Y)
    valor = Y.sum(0) * (extra['costo_unitario'].reindex(w.columns).fillna(0).values if extra is not None and 'costo_unitario' in extra else 1)
    order = np.argsort(-valor); cum = np.cumsum(valor[order]) / max(valor.sum(), 1e-9)
    abc = np.empty(Y.shape[1], dtype='<U1'); abc[order] = np.where(cum <= 0.8, 'A', np.where(cum <= 0.95, 'B', 'C'))
    nz = (Y > 0).sum(0); adi = T / np.maximum(nz, 1)
    cv2 = np.array([(Y[Y[:, j] > 0, j].std() / Y[Y[:, j] > 0, j].mean()) ** 2 if nz[j] > 1 else 0 for j in range(Y.shape[1])])
    sbc = np.where(nz == 0, 'Sin ventas', np.where(adi < 1.32, np.where(cv2 <= 0.49, 'Suave', 'Errática'),
                                                   np.where(cv2 <= 0.49, 'Intermitente', 'Irregular (lumpy)')))
    return abc, sbc

def estacionalidad(w, meses_objetivo):
    """Índice estacional del total para los meses objetivo; se aplica solo si es significativo (Kruskal-Wallis, p < 0,05)."""
    tot = w.sum(1).values; t = np.arange(len(tot))
    if len(tot) < 24: return 1.0, None
    sl, ic = np.polyfit(t, tot, 1); base = ic + sl * t; dev = tot - base; ratio = tot / np.maximum(base, 1e-9)
    mes = np.array([p.month for p in w.index])
    grupos = [dev[mes == k] for k in range(1, 13) if (mes == k).sum() >= 2]
    p = stats.kruskal(*grupos).pvalue if len(grupos) >= 2 else 1.0
    if p >= 0.05: return 1.0, float(p)
    idx = {k: ratio[mes == k].mean() for k in range(1, 13) if (mes == k).any()}
    return float(np.mean([idx.get(m, 1.0) for m in meses_objetivo])), float(p)

def cuantil(mu, var, nivel):
    """Cuantil de la demanda del periodo: binomial negativa con media = pronóstico y varianza = varianza histórica
    de la demanda por periodo (Poisson si no hay sobredispersión). La calibración se comprueba con backtest()."""
    if mu <= 0: return 0
    if var > mu:
        k = mu ** 2 / (var - mu)                    # parámetro de tamaño de la binomial negativa
        return int(stats.nbinom.ppf(nivel, k, k / (k + mu)))
    return int(stats.poisson.ppf(nivel, mu))

LGB_PARAMS = dict(num_leaves=15, learning_rate=0.03, n_estimators=400, min_child_samples=20, objective='tweedie',
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8)   # elegidos con validación interna (src/mejora.py)

def lightgbm_bloques(Ym, horizonte):
    """Modelo global LightGBM sobre bloques de `horizonte` meses: entrena con toda la historia y pronostica el siguiente bloque."""
    import lightgbm as lgb
    T, N = Ym.shape; nb = T // horizonte; Y = Ym[T - nb * horizonte:]; Yb = Y.reshape(nb, horizonte, N).sum(1)
    def X(t):                                   # atributos para el bloque t con información hasta t-1
        lag = [Yb[t - k] if t - k >= 0 else np.zeros(N) for k in range(1, 5)]
        mm = [Y[horizonte * t - k] for k in range(1, min(6, horizonte * t) + 1)] + [np.zeros(N)] * max(0, 6 - horizonte * t)
        h = Yb[:t]
        return np.column_stack(lag + mm + [h[-2:].mean(0), h[-4:].mean(0), h.mean(0), (Y[:horizonte * t] > 0).mean(0), h.std(0), np.full(N, float(t))])
    t0 = min(4, nb - 1)
    if nb - t0 < 2: return Yb.mean(0)
    Xtr = np.vstack([X(t) for t in range(t0, nb)]); ytr = np.concatenate([Yb[t] for t in range(t0, nb)])
    m = lgb.LGBMRegressor(random_state=42, verbose=-1, n_jobs=2, **LGB_PARAMS).fit(Xtr, ytr)
    return np.maximum(m.predict(X(nb)), 0)

_FUENTE = os.path.join(os.path.dirname(__file__), '..', 'datos', 'ventas_completas.csv')
_CACHE = {}
def _x_transfer(Y, Yb, t, h):
    """Atributos de bloque con el número de bloques de historia disponibles (permite historias cortas)."""
    N = Y.shape[1]; lag = [Yb[t - k] if t - k >= 0 else np.zeros(N) for k in range(1, 5)]
    mm = [Y[h * t - k] if h * t - k >= 0 else np.zeros(N) for k in range(1, 7)]
    hist = Yb[:t]
    return np.column_stack(lag + mm + [hist[-2:].mean(0), hist.mean(0), (Y[:h * t] > 0).mean(0), Y[:h * t].mean(0), Y[:h * t].std(0),
                                       np.full(N, float(min(t, 4)))])

def modelo_transferido(h):
    """LightGBM entrenado SOLO con carparts (bloques de h meses), con historias truncadas de 1 a 4 bloques."""
    if h in _CACHE: return _CACHE[h]
    import lightgbm as lgb
    src = pd.read_csv(_FUENTE, index_col=0).values.astype(float); T = len(src); nb = T // h
    Y = src[T - nb * h:]; Yb = Y.reshape(nb, h, -1).sum(1)
    Xtr = np.vstack([_x_transfer(Y, Yb, t, h) for t in range(1, nb)]); ytr = np.concatenate([Yb[t] for t in range(1, nb)])
    _CACHE[h] = lgb.LGBMRegressor(random_state=42, verbose=-1, n_jobs=2, **LGB_PARAMS).fit(Xtr, ytr); return _CACHE[h]

def lightgbm_transferido(Ym, h):
    T = len(Ym); nb = T // h; Y = Ym[T - nb * h:]; Yb = Y.reshape(nb, h, -1).sum(1)
    return np.maximum(modelo_transferido(h).predict(_x_transfer(Y, Yb, nb, h)), 0)

METODOS = {'SES': lambda y: ses_opt(y), 'TSB': lambda y: tsb(y), 'Media histórica': lambda y: y.mean(),
           'Croston': lambda y: croston_sba(y)[0], 'SBA': lambda y: croston_sba(y)[1]}

def recomendar(w, extra=None, nivel=0.95, horizonte=3, metodo='LightGBM', inicio=None):
    """Pronostica la demanda de los próximos `horizonte` meses agregando la historia en bloques del mismo tamaño."""
    T = len(w); nb = T // horizonte; Y = w.values[T - nb * horizonte:]           # bloques completos que terminan en el último mes
    Yb = Y.reshape(nb, horizonte, -1).sum(axis=1)
    abc, sbc = clasificar(w, extra)
    ultimo = w.index[-1]; inicio = pd.Period(inicio, 'M') if inicio else ultimo + 1
    meses = [(inicio + i).month for i in range(horizonte)]
    fac, p_est = estacionalidad(w, meses)
    if metodo == 'LightGBM': f = lightgbm_bloques(w.values, horizonte) * fac
    elif metodo == 'LightGBM transferido': f = lightgbm_transferido(w.values, horizonte) * fac
    else: f = np.array([METODOS[metodo](Yb[:, j]) for j in range(Yb.shape[1])]) * fac
    if nb >= 4: var = Yb.var(axis=0, ddof=1)                                     # varianza histórica por bloque
    else: var = horizonte * w.values.var(axis=0, ddof=1)                          # historia corta: varianza mensual × horizonte
    q = np.array([cuantil(f[j], var[j], nivel) for j in range(Yb.shape[1])])
    r = pd.DataFrame({'producto': w.columns, 'clase_abc': abc, 'patron_demanda': sbc, 'ventas_ultimo_periodo': Yb[-1],
                      'pronostico_periodo': np.round(f, 2), 'nivel_recomendado': q})
    if extra is not None and 'existencia' in extra:
        r['existencia'] = extra['existencia'].reindex(w.columns).fillna(0).values
        r['cantidad_a_comprar'] = np.maximum(r.nivel_recomendado - r.existencia, 0)
    else:
        r['cantidad_a_comprar'] = r.nivel_recomendado            # sin existencias: nivel objetivo a tener disponible
    if extra is not None and 'costo_unitario' in extra:
        r['costo_estimado'] = r.cantidad_a_comprar * extra['costo_unitario'].reindex(w.columns).fillna(0).values
    r['prioridad'] = r.clase_abc.map({'A': 1, 'B': 2, 'C': 3})
    r = r.sort_values(['prioridad', 'pronostico_periodo'], ascending=[True, False]).reset_index(drop=True)
    resumen = {'periodo': f'{inicio} a {inicio + horizonte - 1}', 'nivel_servicio': nivel, 'metodo': metodo,
               'factor_estacional': round(fac, 3), 'p_estacionalidad': p_est,
               'productos': int(len(r)), 'productos_a_comprar': int((r.cantidad_a_comprar > 0).sum()),
               'unidades_a_comprar': int(r.cantidad_a_comprar.sum()), 'unidades_pronosticadas': float(r.pronostico_periodo.sum())}
    return r, resumen

def backtest(w, nivel=0.95, horizonte=3, metodo='LightGBM', n_periodos=4):
    """Valida el recomendador: corta la historia en el pasado, recomienda y compara con la demanda que de verdad ocurrió."""
    filas = []
    for k in range(n_periodos, 0, -1):
        corte = len(w) - k * horizonte
        if corte < horizonte + 1: continue
        r, _ = recomendar(w.iloc[:corte], None, nivel, horizonte, metodo)
        real = w.iloc[corte:corte + horizonte].sum(0).reindex(r.producto).values
        rec = r.nivel_recomendado.values
        filas.append({'periodo': f'{w.index[corte]} a {w.index[corte + horizonte - 1]}', 'productos': len(r),
                      'cobertura_%': float((real <= rec).mean() * 100),                           # nivel de servicio por ciclo logrado
                      'tasa_llenado_%': float(np.minimum(real, rec).sum() / max(real.sum(), 1) * 100),  # unidades atendidas
                      'unidades_recomendadas': int(rec.sum()), 'unidades_reales': int(real.sum()),
                      'sobrante_medio_unid': float(np.maximum(rec - real, 0).mean())})
    return pd.DataFrame(filas)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--datos', default=os.path.join(os.path.dirname(__file__), '..', 'datos', 'ventas_completas.csv'))
    ap.add_argument('--nivel', type=float, default=0.95); ap.add_argument('--horizonte', type=int, default=3)
    ap.add_argument('--metodo', default='LightGBM', choices=['LightGBM', 'LightGBM transferido'] + list(METODOS)); ap.add_argument('--inicio', default=None)
    ap.add_argument('--salida', default=os.path.join(os.path.dirname(__file__), '..', 'salidas'))
    a = ap.parse_args()
    w, extra = cargar(a.datos)
    r, res = recomendar(w, extra, a.nivel, a.horizonte, a.metodo, a.inicio)
    bt = backtest(w, a.nivel, a.horizonte, a.metodo)
    r.to_csv(os.path.join(a.salida, 'recomendacion_compras.csv'), index=False); bt.to_csv(os.path.join(a.salida, 'backtest_recomendador.csv'), index=False)
    res['backtest'] = bt.to_dict('records')
    sens = []                                                       # costo de servicio: unidades frente a cobertura
    for nv in (0.80, 0.90, 0.95):
        b = backtest(w, nv, a.horizonte, a.metodo)
        sens.append({'nivel': nv, 'cobertura_%': b['cobertura_%'].mean(), 'tasa_llenado_%': b['tasa_llenado_%'].mean(),
                     'unidades_recomendadas_prom': b.unidades_recomendadas.mean(), 'unidades_reales_prom': b.unidades_reales.mean()})
    pd.DataFrame(sens).to_csv(os.path.join(a.salida, 'sensibilidad_nivel_servicio.csv'), index=False); res['sensibilidad'] = sens
    json.dump(res, open(os.path.join(a.salida, 'recomendacion_resumen.json'), 'w'), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str)); print(r.head(15).to_string())
