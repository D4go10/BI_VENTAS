"""ETL del dataset carparts (ventas mensuales de repuestos, ene-1998 a mar-2002).
Entrada: datos/carparts_wide.csv (51 meses x 2674 series; extraído de expsmooth, Hyndman et al., 2008).
Salida: modelo dimensional en estrella (dim_producto, dim_tiempo, fact_ventas) y reporte de calidad."""
import json, os
import numpy as np, pandas as pd
D = os.path.join(os.path.dirname(__file__), '..', 'datos'); S = os.path.join(os.path.dirname(__file__), '..', 'salidas')

def cargar():
    w = pd.read_csv(os.path.join(D, 'carparts_wide.csv'), index_col=0)
    w.index = pd.PeriodIndex(w.index, freq='M')
    return w

def calidad(w):
    r = {'meses': int(w.shape[0]), 'series': int(w.shape[1]), 'celdas': int(w.size),
         'nulos': int(w.isna().sum().sum()), 'series_con_nulos': int(w.isna().any().sum()),
         'negativos': int((w < 0).sum().sum()), 'no_enteros': int(((w.dropna() % 1) != 0).sum().sum()),
         'series_completas': int(w.notna().all().sum()),
         'porcentaje_ceros_completas': float((w.dropna(axis=1) == 0).mean().mean() * 100),
         'maximo_mensual': float(w.max().max()), 'columnas_duplicadas': int(w.T.duplicated().sum())}
    return r

def estrella(wc):
    meses = wc.index
    dim_t = pd.DataFrame({'id_mes': range(1, len(meses) + 1), 'mes': meses.astype(str), 'anio': meses.year, 'num_mes': meses.month,
                          'trimestre': meses.quarter})
    dim_p = pd.DataFrame({'id_producto': range(1, wc.shape[1] + 1), 'codigo': wc.columns})
    f = wc.copy(); f.index = range(1, len(meses) + 1); f.index.name = 'id_mes'
    fact = f.stack().rename('unidades').reset_index().rename(columns={'level_1': 'codigo'})
    fact = fact.merge(dim_p, on='codigo')[['id_mes', 'id_producto', 'unidades']]
    fact['unidades'] = fact['unidades'].astype(int)
    return dim_t, dim_p, fact

if __name__ == '__main__':
    w = cargar(); q = calidad(w)
    wc = w.dropna(axis=1)           # series con los 51 meses observados
    dim_t, dim_p, fact = estrella(wc)
    dim_t.to_csv(os.path.join(D, 'dim_tiempo.csv'), index=False); dim_p.to_csv(os.path.join(D, 'dim_producto.csv'), index=False)
    fact.to_csv(os.path.join(D, 'fact_ventas.csv'), index=False)
    wc.to_csv(os.path.join(D, 'ventas_completas.csv'))
    q['series_analizadas'] = int(wc.shape[1]); q['filas_fact'] = int(len(fact))
    json.dump(q, open(os.path.join(S, 'calidad.json'), 'w'), indent=1); print(q)
