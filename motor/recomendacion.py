"""Módulo 6 · Recomendación de compras (pasos 34–39 del proceso de referencia).

recomendar(matriz, catalogo, tabla, metodo, nivel, horizonte, existencias=None, inicio=None) -> Resultado

  34 validar con meses ya vendidos: se corta la historia en el pasado, se recomienda y se compara con lo que se vendió
  35 pronóstico del periodo con el modelo elegido en el módulo 5, sobre bloques de `horizonte` meses
  36 estacionalidad: se aplica solo con 24 meses o más y Kruskal-Wallis p < 0,05
  37 nivel a tener = cuantil `nivel` de una binomial negativa (media = pronóstico; varianza = histórica por bloque,
     o varianza mensual × horizonte si hay menos de 4 bloques)
  38 costo estimado y prioridad por clase ABC
  39 cantidad a comprar = nivel − existencia (si hay existencias; si no, el nivel)

Usa las mismas fórmulas de src/recomendador.py (las de la tesis) con modelos vectorizados para todas las series.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import recomendador as rec  # noqa: E402

from motor.pronostico import croston_sba, ses, tsb  # noqa: E402

NIVELES = (0.80, 0.90, 0.95, 0.99)


def _modelo_bloques(Yb, metodo, Ym, h):
    if metodo == 'SES':
        return ses(Yb)
    if metodo == 'TSB':
        return tsb(Yb)
    if metodo in ('Croston', 'SBA'):
        c, s = croston_sba(Yb)
        return c if metodo == 'Croston' else s
    if metodo == 'Media histórica':
        return Yb.mean(0)
    if metodo == 'Ingenuo':
        return Yb[-1].copy()
    if metodo == 'Media móvil (3)':
        return Yb[-3:].mean(0)
    if metodo == 'LightGBM':
        return rec.lightgbm_bloques(Ym, h)
    raise ValueError(metodo)


def niveles(matriz: pd.DataFrame, metodo: str, nivel: float, h: int, inicio=None):
    """Pronóstico del periodo y nivel recomendado por producto (fórmulas de la tesis)."""
    Ym = matriz.values.astype(float)
    T, N = Ym.shape
    nb = T // h
    Y = Ym[T - nb * h:]
    Yb = Y.reshape(nb, h, N).sum(1)
    ini = pd.Period(inicio, 'M') if inicio else matriz.index[-1] + 1
    fac, p_est = rec.estacionalidad(matriz, [(ini + i).month for i in range(h)])
    f = _modelo_bloques(Yb, metodo, Ym, h) * fac
    var = Yb.var(axis=0, ddof=1) if nb >= 4 else h * Ym.var(axis=0, ddof=1)
    q = np.array([rec.cuantil(f[j], var[j], nivel) for j in range(N)])
    return f, q, Yb[-1], fac, p_est, ini, nb


def validar(matriz, metodo, nivel, h, n_periodos=4):
    filas = []
    for k in range(n_periodos, 0, -1):
        corte = len(matriz) - k * h
        if corte < h + 1:
            continue
        _, q, *_ = niveles(matriz.iloc[:corte], metodo, nivel, h)
        real = matriz.iloc[corte:corte + h].sum(0).values
        filas.append({'periodo': f'{matriz.index[corte]} a {matriz.index[corte + h - 1]}', 'productos': len(q),
                      'cobertura_pct': float((real <= q).mean() * 100),
                      'unidades_atendidas_pct': float(np.minimum(real, q).sum() / max(real.sum(), 1) * 100),
                      'unidades_recomendadas': int(q.sum()), 'unidades_reales': float(real.sum()),
                      'inventario_sobre_demanda': float(q.sum() / max(real.sum(), 1))})
    return pd.DataFrame(filas)


@dataclass
class Resultado:
    lista: pd.DataFrame
    validacion: pd.DataFrame
    sensibilidad: pd.DataFrame
    resumen: dict = field(default_factory=dict)
    bitacora: list = field(default_factory=list)
    acciones: list = field(default_factory=list)
    por_familia: pd.DataFrame | None = None
    por_clase: pd.DataFrame | None = None


def _paso(bit, n, regla, encontrado, afectados, decision):
    bit.append({'paso': n, 'regla': regla, 'encontrado': encontrado, 'afectados': int(afectados), 'decision': decision})


def _m(x):
    return f'{x:,.0f}'.replace(',', '.')


def _dinero(moneda, v):
    """En millones solo si la cifra lo amerita; si no, el valor completo (evita «0 millones»)."""
    return f'{moneda} {_m(v / 1e6)} millones' if abs(v) >= 1e7 else f'{moneda} {_m(v)}'


def _p(x):
    return f'{x:.1f}'.replace('.', ',') + ' %'


def recomendar(matriz: pd.DataFrame, catalogo: pd.DataFrame, tabla: pd.DataFrame | None, metodo: str = 'SES', nivel: float = 0.95,
               horizonte: int = 3, existencias: pd.Series | None = None, inicio=None, sensibilidad: bool = True,
               moneda: str = 'COP') -> Resultado:
    bit, acc = [], []
    h = horizonte

    # 34. validación con meses ya vendidos
    val = validar(matriz, metodo, nivel, h)
    if len(val):
        _paso(bit, 34, 'Validación con meses ya vendidos',
              f'{len(val)} periodos: cobertura {_p(val.cobertura_pct.min())}–{_p(val.cobertura_pct.max())}; '
              f'unidades atendidas {_p(val.unidades_atendidas_pct.min())}–{_p(val.unidades_atendidas_pct.max())}',
              len(val), f'Meta de cobertura: {nivel:.0%}. ' + ('Se cumple.' if val.cobertura_pct.mean() >= nivel * 100 - 1
                                                              else 'No se alcanza: la historia corta y los productos nuevos limitan el resultado.'))
    else:
        _paso(bit, 34, 'Validación con meses ya vendidos', 'Historia insuficiente para simular periodos pasados', 0, 'Se omite.')
    sens = pd.DataFrame()
    if sensibilidad and len(val):
        filas = []
        for nv in NIVELES:
            v = val if abs(nv - nivel) < 1e-9 else validar(matriz, metodo, nv, h)
            filas.append({'nivel_pct': int(round(nv * 100)), 'cobertura_pct': v.cobertura_pct.mean(),
                          'unidades_atendidas_pct': v.unidades_atendidas_pct.mean(), 'inventario_sobre_demanda': v.inventario_sobre_demanda.mean()})
        sens = pd.DataFrame(filas)

    # 35–37. pronóstico, estacionalidad, nivel
    f, q, ult, fac, p_est, ini, nb = niveles(matriz, metodo, nivel, h, inicio)
    periodo = f'{ini} a {ini + h - 1}'
    _paso(bit, 35, 'Pronóstico del periodo', f'{metodo} sobre {nb} bloques de {h} meses: {_m(f.sum())} unidades para {periodo}',
          len(f), 'Se usa el modelo elegido en el módulo 5.')
    if p_est is None:
        _paso(bit, 36, 'Estacionalidad', f'{len(matriz)} meses de historia (se requieren 24)', 0, 'No se aplica (factor 1).')
    else:
        _paso(bit, 36, 'Estacionalidad', f'Kruskal-Wallis p = {p_est:.3f}'.replace('.', ','), 0,
              f'Factor {fac:.3f} aplicado.'.replace('.', ',') if p_est < 0.05 else 'No es significativa: factor 1.')
    _paso(bit, 37, 'Nivel a tener', f'Cuantil {nivel:.0%} de una binomial negativa; varianza ' +
          ('histórica por bloque' if nb >= 4 else f'mensual × {h} (menos de 4 bloques)'), int((q > 0).sum()),
          f'{_m(q.sum())} unidades en {_m((q > 0).sum())} productos.')

    lista = pd.DataFrame({'producto': matriz.columns, 'ventas_ultimo_periodo': ult, 'pronostico_periodo': np.round(f, 2), 'nivel_recomendado': q})
    if tabla is not None:
        cols = [c for c in ('producto', 'descripcion', 'familia', 'clase_abc', 'patron') if c in tabla]
        lista = lista.merge(tabla[cols], on='producto', how='left')
    cat = catalogo.set_index('producto')
    tiene_costo = 'costo_unitario' in cat
    if 'unidad' in cat:
        lista['unidad'] = cat['unidad'].reindex(lista['producto']).values

    # 39 (antes que el costo). existencias
    if existencias is not None and len(existencias):
        ex = existencias.reindex(lista['producto']).fillna(0).clip(lower=0).values
        lista['existencia'] = ex
        lista['cantidad_a_comprar'] = np.maximum(lista['nivel_recomendado'] - ex, 0)
        con = int((existencias.reindex(lista['producto']).notna()).sum())
        dec = f'{_m((lista.cantidad_a_comprar > 0).sum())} productos necesitan compra; {_m(((q > 0) & (lista.cantidad_a_comprar == 0)).sum())} ya tienen suficiente.'
        enc = f'Existencias de {_m(con)} productos'
    else:
        lista['cantidad_a_comprar'] = lista['nivel_recomendado']
        enc, dec = 'No hay existencias', 'La cantidad a comprar se toma igual al nivel: resta lo que haya en bodega antes de pedir.'

    # 38. costo y prioridad
    if tiene_costo:
        cu = cat['costo_unitario'].reindex(lista['producto']).fillna(cat['costo_unitario'].median()).values
        lista['costo_unitario'] = np.round(cu, 0)
        lista['costo_estimado'] = np.round(lista['cantidad_a_comprar'] * cu, 0)
    if 'clase_abc' in lista:
        lista['prioridad'] = lista['clase_abc'].map({'A': 'Alta', 'B': 'Media', 'C': 'Baja'})
        orden = lista['clase_abc'].map({'A': 1, 'B': 2, 'C': 3})
        lista = lista.assign(_o=orden).sort_values(['_o', 'costo_estimado' if tiene_costo else 'cantidad_a_comprar'],
                                                   ascending=[True, False]).drop(columns='_o').reset_index(drop=True)
    comprar = lista[lista['cantidad_a_comprar'] > 0]
    inv = float(comprar['costo_estimado'].sum()) if tiene_costo else None
    _paso(bit, 38, 'Costo y prioridad', (f'Inversión estimada {_dinero(moneda, inv)}' if tiene_costo else 'Sin costo unitario')
          + ' · prioridad por clase ABC', len(comprar), 'Primero la clase A (alta), luego B y C.')
    _paso(bit, 39, 'Cantidad a comprar', enc, len(comprar), dec)

    por_fam = por_cla = None
    agg = {'productos': ('producto', 'size'), 'unidades': ('cantidad_a_comprar', 'sum')}
    if tiene_costo:
        agg['inversion'] = ('costo_estimado', 'sum')
    if 'familia' in comprar and len(comprar):
        por_fam = comprar.groupby('familia').agg(**agg).sort_values('inversion' if tiene_costo else 'unidades', ascending=False).reset_index()
    if 'clase_abc' in comprar and len(comprar):
        por_cla = comprar.groupby('clase_abc').agg(**agg).reindex(list('ABC')).dropna(how='all').reset_index()
        campo = 'inversion' if tiene_costo else 'unidades'
        por_cla['participacion_pct'] = por_cla[campo] / max(por_cla[campo].sum(), 1e-9) * 100

    # acciones en lenguaje del comprador
    if por_cla is not None and 'A' in set(por_cla['clase_abc']):
        a = por_cla.set_index('clase_abc').loc['A']
        acc.append(f'Asegura primero los {_m(a["productos"])} productos de clase A: son el {_p(a["participacion_pct"])} de la '
                   + ('inversión.' if tiene_costo else 'cantidad recomendada.'))
    if por_fam is not None and len(por_fam):
        top = por_fam[~por_fam['familia'].isin(['OTROS', 'SIN FAMILIA'])].head(1)
        if len(top):
            t = top.iloc[0]
            acc.append(f'La familia con mayor ' + ('inversión' if tiene_costo else 'cantidad') + f' es {t["familia"].lower()}: '
                       + (_dinero(moneda, t["inversion"]) if tiene_costo else f'{_m(t["unidades"])} unidades') + '.')
    if 'existencia' in lista:
        acc.append(f'Con las existencias actuales, solo {_m(len(comprar))} productos necesitan pedido.')
    else:
        acc.append('Antes de pedir, resta lo que ya hay en bodega: la cifra es el nivel a tener, no la compra.')
    if por_cla is not None and 'C' in set(por_cla['clase_abc']):
        c = por_cla.set_index('clase_abc').loc['C']
        acc.append(f'Los {_m(c["productos"])} productos de clase C se piden en pocas unidades: solo el {_p(c["participacion_pct"])} del total.')
    if len(val):
        acc.append(f'En la validación con meses pasados, este nivel cubrió la venta real en el {_p(val.cobertura_pct.mean())} de los productos '
                   f'y atendió el {_p(val.unidades_atendidas_pct.mean())} de las unidades.')

    resumen = {'periodo': periodo, 'metodo': metodo, 'nivel': nivel, 'horizonte': h, 'productos_a_comprar': int(len(comprar)),
               'unidades_a_comprar': float(comprar['cantidad_a_comprar'].sum()), 'unidades_pronosticadas': float(f.sum()),
               'inversion': inv, 'con_existencias': 'existencia' in lista, 'factor_estacional': fac,
               'cobertura_validada': float(val.cobertura_pct.mean()) if len(val) else None,
               'atendidas_validadas': float(val.unidades_atendidas_pct.mean()) if len(val) else None}
    return Resultado(lista=lista, validacion=val, sensibilidad=sens, resumen=resumen, bitacora=bit, acciones=acc,
                     por_familia=por_fam, por_clase=por_cla)


def leer_existencias(df: pd.DataFrame) -> pd.Series:
    """De un archivo de existencias (producto + cantidad) a una serie indexada por producto."""
    from motor.ingesta import norm
    cp = next((c for c in df.columns if any(k in norm(c) for k in ('referencia', 'codigo', 'sku', 'producto', 'item', 'articulo'))), df.columns[0])
    ce = next((c for c in df.columns if any(k in norm(c) for k in ('existencia', 'stock', 'saldo', 'inventario', 'cantidad', 'disponible'))), df.columns[-1])
    s = pd.to_numeric(df[ce], errors='coerce')
    p = df[cp].astype(str).str.strip().str.upper()
    return pd.Series(s.values, index=p.values).groupby(level=0).sum()


def elegir_metodo(matriz: pd.DataFrame, ganador: str, nivel: float = 0.95, h: int = 3):
    """Compara, con meses ya vendidos, el modelo ganador del módulo 5 y LightGBM por bloques (si hay al menos 6 bloques
    para entrenarlo). Elige el de mayor cobertura + unidades atendidas. Con pocos bloques se usa el ganador del módulo 5;
    en carparts (17 bloques) se elige LightGBM."""
    cand = [ganador]
    if ganador != 'LightGBM' and len(matriz) // h >= 6 and matriz.shape[1] >= 30:
        cand.append('LightGBM')
    filas = []
    for m in cand:
        v = validar(matriz, m, nivel, h)
        if len(v):
            filas.append({'metodo': m, 'cobertura_pct': v.cobertura_pct.mean(), 'unidades_atendidas_pct': v.unidades_atendidas_pct.mean(),
                          'inventario_sobre_demanda': v.inventario_sobre_demanda.mean()})
    comp = pd.DataFrame(filas)
    if comp.empty:
        return ganador, comp, 'No hay historia suficiente para comparar; se usa el modelo del módulo 5.'
    comp['puntaje'] = comp['cobertura_pct'] + comp['unidades_atendidas_pct']
    mejor = comp.sort_values('puntaje', ascending=False).iloc[0]['metodo']
    if len(comp) == 1:
        razon = f'Se usa {mejor}, el modelo elegido en el módulo 5' + (
            ' (LightGBM por bloques necesita al menos 6 bloques de historia).' if ganador != 'LightGBM' else '.')
    else:
        c = comp.set_index('metodo')
        razon = (f'{mejor} cubre más en la validación ({_p(c.loc[mejor, "cobertura_pct"])} de productos y '
                 f'{_p(c.loc[mejor, "unidades_atendidas_pct"])} de unidades).')
    return mejor, comp, razon
