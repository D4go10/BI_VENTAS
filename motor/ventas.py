"""Módulo 3 · Ventas netas: de los movimientos limpios a la serie mensual por producto.

sugerir_tipos(tipos) -> (ventas, devoluciones)
    Propone qué tipos de movimiento son ventas y cuáles devoluciones en ventas, por su nombre.
ventas_netas(df, ventas, devoluciones, opciones) -> Resultado
    df            salida del módulo 2 (columnas estándar)
    ventas        tipos que suman (si no hay columna de tipo, se ignora)
    devoluciones  tipos que restan
    opciones      {'mes_incompleto': 'auto' | 'conservar', 'dias_tolerancia': 3}

Pasos (12–18 del proceso de referencia):
  12 seleccionar movimientos de venta y devolución   13 venta neta = ventas − devoluciones
  14 matriz mes × producto con ceros                  15 excluir meses incompletos (inicio y fin)
  16 meses con venta neta negativa → 0                17 solo productos con alguna venta
  18 catálogo: descripción, familia, unidad, costo mediano y última existencia
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

OPCIONES = {'mes_incompleto': 'auto', 'dias_tolerancia': 3}


@dataclass
class Resultado:
    larga: pd.DataFrame                 # fecha, producto, cantidad (neta, con signo), costo_unitario, familia
    matriz: pd.DataFrame                # índice mes (Period M) × producto, unidades netas ≥ 0
    catalogo: pd.DataFrame              # producto, descripcion, familia, unidad, costo_unitario, existencia
    bitacora: list = field(default_factory=list)
    resumen: dict = field(default_factory=dict)
    meses_excluidos: list = field(default_factory=list)
    total_mensual: pd.DataFrame | None = None   # todos los meses, incluidos los excluidos, para graficar


def _n(s: str) -> str:
    return re.sub(r'[^A-Z0-9 ]', ' ', unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().upper())


def sugerir_tipos(tipos) -> tuple[list, list]:
    ventas, devol = [], []
    for t in tipos:
        n = f' {_n(t)} '
        es_dev = re.search(r'\b(DEV|DEVOL\w*|NOTA CREDITO|NC|RETURN\w*|REINTEGRO)\b', n)
        es_venta = re.search(r'\b(VENTA\w*|VEN|FACTURA\w*|FACT|SALE\w*|REMISION\w*|DESPACHO\w*|SALIDA POR VENTA)\b', n)
        es_compra = re.search(r'\b(COMPRA\w*|PURCHASE\w*|PROVEEDOR\w*)\b', n)
        if es_dev and es_venta and not es_compra:
            devol.append(t)
        elif es_venta and not es_dev and not es_compra:
            ventas.append(t)
    return ventas, devol


def _paso(bit, n, regla, encontrado, afectados, decision):
    bit.append({'paso': n, 'regla': regla, 'encontrado': encontrado, 'afectados': int(afectados), 'decision': decision})


def ventas_netas(df: pd.DataFrame, ventas=None, devoluciones=None, opciones: dict | None = None) -> Resultado:
    op = {**OPCIONES, **(opciones or {})}
    bit = []
    d = df.copy()
    tiene_tipo = 'tipo_movimiento' in d.columns

    # 12. selección de movimientos
    if tiene_tipo:
        ventas, devoluciones = list(ventas or []), list(devoluciones or [])
        sel = d['tipo_movimiento'].isin(ventas + devoluciones)
        fuera = d.loc[~sel, 'tipo_movimiento'].value_counts()
        _paso(bit, 12, 'Movimientos de venta',
              f'Ventas: {", ".join(ventas) or "—"} · Devoluciones: {", ".join(devoluciones) or "—"}',
              int((~sel).sum()),
              ('Se excluyen ' + ', '.join(f'{k} ({v:,})'.replace(',', '.') for k, v in fuera.head(6).items()) + '.') if len(fuera) else 'No se excluye nada.')
        d = d[sel].copy()
        signo = np.where(d['tipo_movimiento'].isin(devoluciones), -1.0, 1.0)
        d['cantidad'] = signo * d['cantidad'].abs()
        n_dev = int(np.sum(signo < 0))
    else:
        n_dev = int((d['cantidad'] < 0).sum())
        _paso(bit, 12, 'Movimientos de venta', 'No hay columna de tipo de movimiento', 0,
              'Todas las filas son ventas; las cantidades negativas son devoluciones.')

    # 13. venta neta
    _paso(bit, 13, 'Venta neta', f'{n_dev:,} movimientos de devolución'.replace(',', '.'), n_dev, 'Restan de las ventas del mismo producto y mes.')
    cols = [c for c in ('fecha', 'producto', 'cantidad', 'costo_unitario', 'familia', 'descripcion', 'unidad', 'existencia') if c in d.columns]
    larga = d[cols].reset_index(drop=True)

    # 14. matriz mensual
    larga['mes'] = larga['fecha'].dt.to_period('M')
    m = larga.pivot_table(index='mes', columns='producto', values='cantidad', aggfunc='sum', fill_value=0)
    m = m.reindex(pd.period_range(m.index.min(), m.index.max(), freq='M'), fill_value=0)
    ceros = float((m == 0).to_numpy().mean() * 100)
    _paso(bit, 14, 'Serie mensual', f'{len(m)} meses × {m.shape[1]:,} productos'.replace(',', '.'), m.size,
          f'Los meses sin venta quedan en cero ({ceros:.1f} % de las celdas).'.replace('.', ',', 1))
    total = pd.DataFrame({'mes': m.index.astype(str), 'unidades': m.sum(axis=1).values})

    # 15. meses incompletos
    excl = []
    mensual = bool((larga['fecha'].dt.day == larga['fecha'].dt.day.iloc[0]).all())   # datos ya agregados por mes
    if op['mes_incompleto'] == 'auto' and mensual:
        _paso(bit, 15, 'Meses incompletos', 'Los datos ya vienen agregados por mes (una fecha por mes)', 0,
              'No se puede saber si un mes está incompleto; se conservan todos.')
    elif op['mes_incompleto'] == 'auto' and len(m) > 2:
        fmin, fmax = larga['fecha'].min(), larga['fecha'].max()
        if fmin.day > 1 + op['dias_tolerancia']:
            excl.append(str(fmin.to_period('M')))
        if fmax.day < fmax.days_in_month - op['dias_tolerancia']:
            excl.append(str(fmax.to_period('M')))
        m = m.loc[[str(p) not in excl for p in m.index]]
        detalle = []
        if str(fmin.to_period('M')) in excl:
            detalle.append(f'{fmin.to_period("M")} empieza el día {fmin.day}')
        if str(fmax.to_period('M')) in excl:
            detalle.append(f'{fmax.to_period("M")} llega hasta el día {fmax.day}')
        _paso(bit, 15, 'Meses incompletos', '; '.join(detalle) or 'El primer y el último mes están completos', len(excl),
              'Se excluyen del modelado para no subestimar la demanda.' if excl else 'No se excluye ningún mes.')
    else:
        _paso(bit, 15, 'Meses incompletos', 'Revisión desactivada por el usuario', 0, 'Se conservan todos los meses.')
    total['incluido'] = ~total['mes'].isin(excl)

    # 16. negativos
    neg = int((m < 0).sum().sum())
    m = m.clip(lower=0)
    _paso(bit, 16, 'Meses con venta neta negativa', 'Devoluciones mayores que las ventas del mes', neg, 'Se llevan a cero.')

    # 17. productos activos
    activos = m.columns[m.sum() > 0]
    sin = m.shape[1] - len(activos)
    m = m[activos].astype(float)
    _paso(bit, 17, 'Productos con venta', f'{sin:,} productos sin venta neta en los meses modelados'.replace(',', '.'), sin,
          'Se excluyen: no hay demanda que pronosticar.')

    # 18. catálogo
    agg = {}
    if 'descripcion' in larga:
        agg['descripcion'] = ('descripcion', lambda s: s.mode().iat[0] if s.notna().any() else None)
    if 'familia' in larga:
        agg['familia'] = ('familia', lambda s: s.mode().iat[0] if s.notna().any() else 'OTROS')
    if 'unidad' in larga:
        agg['unidad'] = ('unidad', lambda s: s.mode().iat[0] if s.notna().any() else None)
    if 'costo_unitario' in larga:
        agg['costo_unitario'] = ('costo_unitario', 'median')
    base = df.copy()
    cat = base.groupby('producto').agg(**agg) if agg else pd.DataFrame(index=base['producto'].unique())
    if 'existencia' in base:
        cat['existencia'] = base.sort_values('fecha').groupby('producto')['existencia'].last()
    cat = cat.reindex(activos)
    cat.index.name = 'producto'
    cat = cat.reset_index()
    sin_costo = int(cat['costo_unitario'].isna().sum()) if 'costo_unitario' in cat else len(cat)
    if 'costo_unitario' in cat and sin_costo:
        cat['costo_unitario'] = cat['costo_unitario'].fillna(cat['costo_unitario'].median())
    _paso(bit, 18, 'Catálogo de productos', f'{len(cat):,} productos'.replace(',', '.') +
          (f'; {sin_costo} sin costo válido' if 'costo_unitario' in cat else '; sin costo'),
          sin_costo if 'costo_unitario' in cat else 0,
          'Costo = mediana del producto; sin costo se usa la mediana general.' if 'costo_unitario' in cat else 'ABC será por unidades.')

    unidades = float(m.to_numpy().sum())
    resumen = {'meses': int(len(m)), 'desde': str(m.index.min()) if len(m) else '—', 'hasta': str(m.index.max()) if len(m) else '—',
               'productos': int(m.shape[1]), 'unidades': unidades, 'meses_excluidos': excl,
               'ceros_pct': float((m == 0).to_numpy().mean() * 100) if m.size else 0.0}
    if 'costo_unitario' in cat:
        c = cat.set_index('producto')['costo_unitario'].reindex(m.columns).values
        resumen['valor_costo'] = float((m.values * c).sum())
    if 'existencia' in cat:
        resumen['con_existencia'] = int(cat['existencia'].notna().sum())
    return Resultado(larga=larga.drop(columns='mes'), matriz=m, catalogo=cat, bitacora=bit, resumen=resumen,
                     meses_excluidos=excl, total_mensual=total)
