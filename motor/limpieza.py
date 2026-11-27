"""Módulo 2 · Limpieza genérica de un dataset de ventas.

limpiar(df, config, opciones) -> Resultado
  df       datos leídos en el módulo 1 (con sus nombres de columna originales)
  config   {'formato', 'mapeo', 'personales'} confirmados en el módulo 1
  opciones {'quitar_duplicados', 'costo_minimo', 'fuente_familia', 'min_productos_familia', 'sal'}

Devuelve un DataFrame con columnas estándar
  fecha, producto, cantidad, tipo_movimiento, descripcion, familia, costo_unitario, existencia, unidad, + seudónimos
y una bitácora con cada regla aplicada: qué se encontró, cuántas filas o celdas afectó y qué se decidió.
"""
from __future__ import annotations

import hashlib
import os
import re
import secrets
import unicodedata
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

OPCIONES = {'quitar_duplicados': 'auto', 'costo_minimo': 1.0, 'fuente_familia': 'auto', 'min_productos_familia': 5, 'sal': None}

UNIDADES = {
    'UND': ['94', 'UND', 'UN', 'U', 'UNID', 'UNIDAD', 'UNIDADES', 'EA', 'PZA', 'PZ', 'PCS', 'PC', 'PIEZA', 'NIU'],
    'MTR': ['MTR', 'MT', 'M', 'METRO', 'METROS', 'MTS'],
    'LTR': ['LTR', 'LT', 'L', 'LITRO', 'LITROS'],
    'GAL': ['GAL', 'GALON', 'GALONES'],
    'KG': ['KG', 'KGM', 'KILO', 'KILOS'],
    'JGO': ['JGO', 'JUEGO', 'KIT', 'SET'],
    'PAR': ['PAR', 'PR', 'PARES'],
}
_UNI = {alias: std for std, al in UNIDADES.items() for alias in al}

# Sinónimos de la primera palabra de la descripción -> familia (repuestos automotores). Lo que no esté aquí
# usa su propia primera palabra como familia; las familias con muy pocos productos pasan a OTROS.
FAMILIAS = {
    'EMP': 'EMPAQUE', 'EMPAQUE': 'EMPAQUE', 'EMPAQUES': 'EMPAQUE', 'RETENEDOR': 'EMPAQUE', 'SELLO': 'EMPAQUE', 'ORING': 'EMPAQUE',
    'FILTRO': 'FILTRO', 'FILTROS': 'FILTRO', 'ELEMENTO': 'FILTRO',
    'BALINERA': 'BALINERA', 'RODAMIENTO': 'BALINERA', 'COJINETE': 'BALINERA',
    'BANDA': 'BANDA', 'CORREA': 'BANDA',
    'BOMBILLO': 'ILUMINACIÓN Y ELÉCTRICO', 'FUSIBLE': 'ILUMINACIÓN Y ELÉCTRICO', 'CABLE': 'ILUMINACIÓN Y ELÉCTRICO',
    'SWICHE': 'ILUMINACIÓN Y ELÉCTRICO', 'SWITCH': 'ILUMINACIÓN Y ELÉCTRICO', 'SENSOR': 'ILUMINACIÓN Y ELÉCTRICO',
    'TOMA': 'ILUMINACIÓN Y ELÉCTRICO', 'RELE': 'ILUMINACIÓN Y ELÉCTRICO', 'FARO': 'ILUMINACIÓN Y ELÉCTRICO', 'STOP': 'ILUMINACIÓN Y ELÉCTRICO',
    'BUJE': 'SUSPENSIÓN Y DIRECCIÓN', 'AMORTIGUADOR': 'SUSPENSIÓN Y DIRECCIÓN', 'HOJA': 'SUSPENSIÓN Y DIRECCIÓN',
    'SOPORTE': 'SUSPENSIÓN Y DIRECCIÓN', 'CRUCETA': 'SUSPENSIÓN Y DIRECCIÓN', 'CAUCHO': 'SUSPENSIÓN Y DIRECCIÓN',
    'CORBATIN': 'SUSPENSIÓN Y DIRECCIÓN', 'PASADOR': 'SUSPENSIÓN Y DIRECCIÓN', 'TERMINAL': 'SUSPENSIÓN Y DIRECCIÓN', 'ROTULA': 'SUSPENSIÓN Y DIRECCIÓN',
    'BOMBONA': 'FRENOS', 'PASTA': 'FRENOS', 'PASTILLA': 'FRENOS', 'DIAFRAGMA': 'FRENOS', 'CAMPANA': 'FRENOS', 'VALVULA': 'FRENOS',
    'RODILLO': 'FRENOS', 'RODAJA': 'FRENOS', 'BANDAS': 'FRENOS', 'DISCO': 'FRENOS', 'ZAPATA': 'FRENOS',
    'KIT': 'KITS DE REPARACIÓN', 'JUEGO': 'KITS DE REPARACIÓN', 'REPUESTO': 'KITS DE REPARACIÓN', 'GUAYA': 'TRANSMISIÓN Y MANDOS', 'CASQUETES': 'MOTOR', 'ANILLOS': 'MOTOR', 'PISTON': 'MOTOR',
    'ACEITE': 'LUBRICANTES', 'GRASA': 'LUBRICANTES', 'LUBRICANTE': 'LUBRICANTES',
}


@dataclass
class Resultado:
    df: pd.DataFrame
    bitacora: list = field(default_factory=list)
    resumen: dict = field(default_factory=dict)
    seudonimos: dict = field(default_factory=dict)   # columna original -> nombre de la columna seudónima


def _sin_tildes(s: str) -> str:
    return unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode()


def _paso(bit, regla, encontrado, afectados, decision):
    bit.append({'paso': len(bit) + 1, 'regla': regla, 'encontrado': encontrado, 'afectados': int(afectados), 'decision': decision})


def seudonimo(valor, prefijo: str, sal: str):
    if pd.isna(valor) or str(valor).strip() == '':
        return None
    return prefijo + hashlib.sha256((sal + str(valor).strip()).encode()).hexdigest()[:8].upper()


def familia_de(descripcion) -> str:
    p = re.sub(r'[^A-Z ]', ' ', _sin_tildes(str(descripcion)).upper()).split()
    p = [w for w in p if len(w) > 1]
    if not p:
        return 'OTROS'
    return FAMILIAS.get(p[0], p[0])


def _fechas(s: pd.Series) -> pd.Series:
    from motor.ingesta import parsear_fechas
    return parsear_fechas(s)


def _ancho_a_largo(df: pd.DataFrame) -> pd.DataFrame:
    """Una fila por mes y una columna por producto -> una fila por producto y mes.
    Usa nombres internos para que ninguna columna del archivo choque con 'producto' o 'cantidad' (pandas ≥ 3 lo prohíbe)."""
    d = df.copy()
    d.columns = ['__mes__'] + [str(c) for c in d.columns[1:]]
    d = d.loc[:, ~pd.Index(d.columns).duplicated()]
    lg = d.melt(id_vars='__mes__', var_name='__prod__', value_name='__cant__')
    lg = lg.rename(columns={'__mes__': 'fecha', '__prod__': 'producto', '__cant__': 'cantidad'})
    lg['fecha'] = pd.to_datetime(lg['fecha'].astype(str), errors='coerce', format='mixed')
    return lg


def limpiar(df: pd.DataFrame, config: dict, opciones: dict | None = None) -> Resultado:
    op = {**OPCIONES, **(opciones or {})}
    sal = op['sal'] or os.environ.get('BI_SAL') or secrets.token_hex(8)
    bit, d = [], df.copy()
    n0 = len(d)
    formato, mapeo, personales = config.get('formato', 'largo'), dict(config.get('mapeo', {})), list(config.get('personales', []))

    if formato == 'ancho':
        d = _ancho_a_largo(d)
        _paso(bit, 'Formato ancho a largo', f'{df.shape[1] - 1} columnas de producto × {len(df)} meses', len(d),
              'Se convierte a una fila por producto y mes.')
        mapeo = {'fecha': 'fecha', 'producto': 'producto', 'cantidad': 'cantidad'}
        personales = []

    # 1. columnas vacías
    vacias = [c for c in d.columns if d[c].isna().all()]
    d = d.drop(columns=vacias)
    _paso(bit, 'Columnas vacías', ', '.join(map(str, vacias)) if vacias else 'Ninguna', len(vacias), 'Se eliminan.')

    # 2. espacios sobrantes en textos
    por_col = {}
    for c in d.select_dtypes(include=['object', 'string']).columns:
        s = d[c]
        es_txt = s.map(lambda v: isinstance(v, str))
        limpio = s.where(~es_txt, s[es_txt].str.replace('_x000d_', '', regex=False).str.replace(r'\s+', ' ', regex=True).str.strip())
        n = int((limpio[es_txt] != s[es_txt]).sum())
        if n:
            por_col[c] = n
        d[c] = limpio.replace({'': np.nan})
    clave = [mapeo.get(r) for r in ('producto', 'descripcion', 'tipo_movimiento', 'categoria') if mapeo.get(r) in por_col]
    detalle = ', '.join(f'{c}: {por_col[c]:,}'.replace(',', '.') for c in clave) or 'Ninguna en las columnas del análisis'
    otras = sum(v for c, v in por_col.items() if c not in clave)
    _paso(bit, 'Espacios y caracteres sobrantes', detalle + (f' · otras columnas: {otras:,}'.replace(',', '.') if otras else ''),
          sum(por_col[c] for c in clave), 'Se recortan los espacios en todos los textos.')

    # 3. duplicados exactos
    dup = int(d.duplicated().sum())
    from motor.ingesta import norm
    ident = [c for c in d.columns if re.search(r'\b(documento|doc|factura|pedido|order|orden|remision|consecutivo|invoice|no|numero|id)\b',
                                                 norm(c)) and not re.search(r'\b(product|producto|customer|cliente|stock)\b', norm(c))
             and c not in mapeo.values()]
    quitar = op['quitar_duplicados'] if op['quitar_duplicados'] != 'auto' else bool(ident)
    if quitar:
        d = d.drop_duplicates()
        motivo = f'hay número de documento ({ident[0]}), así que una fila idéntica es una exportación repetida' if ident else 'decisión del usuario'
        _paso(bit, 'Filas duplicadas', 'Filas idénticas en todas las columnas', dup, f'Se eliminan: {motivo}.')
    else:
        motivo = 'no hay número de documento: pueden ser ventas distintas del mismo día' if op['quitar_duplicados'] == 'auto' else 'decisión del usuario'
        _paso(bit, 'Filas duplicadas', 'Filas idénticas en todas las columnas', dup, f'Se conservan: {motivo}.' if dup else 'No hay.')

    # 4. fechas
    f = _fechas(d[mapeo['fecha']])
    malas = int(f.isna().sum())
    d[mapeo['fecha']] = f
    d = d[f.notna()]
    _paso(bit, 'Fechas', 'Fechas que no se pudieron interpretar', malas, 'Se descartan esas filas.' if malas else 'Todas válidas.')

    # 5. producto
    p = d[mapeo['producto']].astype(str).str.strip().str.upper().replace({'NAN': np.nan, '': np.nan})
    sinp = int(p.isna().sum())
    d[mapeo['producto']] = p
    d = d[p.notna()]
    _paso(bit, 'Código de producto', 'Filas sin código de producto', sinp, 'Se descartan.' if sinp else 'Todas tienen código.')

    # 6. cantidad
    q = pd.to_numeric(d[mapeo['cantidad']], errors='coerce')
    sinq = int(q.isna().sum())
    if formato == 'ancho':
        q = q.fillna(0)
        _paso(bit, 'Cantidad', 'Celdas vacías o no numéricas', sinq, 'Se toman como cero (mes sin venta).')
    else:
        d = d[q.notna()]
        q = q[q.notna()]
        _paso(bit, 'Cantidad', 'Cantidades vacías o no numéricas', sinq, 'Se descartan esas filas.' if sinq else 'Todas numéricas.')
    d[mapeo['cantidad']] = q
    frac = int((q % 1 != 0).sum())
    _paso(bit, 'Cantidades fraccionarias', 'Cantidades con decimales (metros, litros, kilos)', frac, 'Se conservan.')

    # 7. unidad de medida
    if mapeo.get('unidad'):
        u = d[mapeo['unidad']].astype(str).str.strip().str.upper().str.replace(r'\.0$', '', regex=True)
        std = u.map(_UNI)
        otras = sorted(u[std.isna()].unique().tolist())[:8]
        d[mapeo['unidad']] = std.fillna(u)
        no_und = int((d[mapeo['unidad']] != 'UND').sum())
        resumen_u = ', '.join(f'{k}: {v}' for k, v in d[mapeo['unidad']].value_counts().head(5).items())
        _paso(bit, 'Unidad de medida', f'{resumen_u}' + (f' · sin equivalencia: {", ".join(otras)}' if otras else ''), no_und,
              'Se normalizan los códigos (por ejemplo 94 → UND, MT → MTR).')

    # 8. costo unitario
    if mapeo.get('costo_unitario'):
        c = pd.to_numeric(d[mapeo['costo_unitario']], errors='coerce')
        simb = int(((c <= op['costo_minimo']) & c.notna()).sum())
        nnum = int(c.isna().sum())
        c = c.where(c > op['costo_minimo'])
        d[mapeo['costo_unitario']] = c
        _paso(bit, 'Costo unitario', f'Costos simbólicos o negativos (≤ {op["costo_minimo"]:g}) y {nnum} vacíos', simb,
              'Se dejan vacíos para no distorsionar el valor; se usará la mediana del producto.')

    # 9. existencia
    if mapeo.get('existencia'):
        e = pd.to_numeric(d[mapeo['existencia']], errors='coerce')
        neg = int((e < 0).sum())
        d[mapeo['existencia']] = e.clip(lower=0)
        _paso(bit, 'Existencia', 'Existencias negativas', neg, 'Se llevan a cero.')

    # 10. datos personales
    seud = {}
    for i, c in enumerate([c for c in personales if c in d.columns]):
        pref = _sin_tildes(str(c)).strip()[:1].upper() or 'P'
        nuevo = f'seud_{re.sub(r"[^a-z0-9]+", "_", _sin_tildes(str(c)).lower()).strip("_")}'
        d[nuevo] = d[c].map(lambda v, pref=pref: seudonimo(v, pref, sal))
        d = d.drop(columns=[c])
        seud[c] = nuevo
    if personales:
        detalle = ', '.join(f'{c} ({d[n].nunique()} códigos)' for c, n in seud.items())
        _paso(bit, 'Datos personales', detalle, len(d), 'Se reemplazan por códigos seudónimos (SHA-256 con sal) y se borran los originales.')
    else:
        _paso(bit, 'Datos personales', 'No se marcaron columnas personales', 0, 'Sin cambios.')

    # 11. familia
    fuente = op['fuente_familia']
    if fuente == 'auto':
        fuente = 'columna' if mapeo.get('categoria') else ('descripcion' if mapeo.get('descripcion') else 'ninguna')
    if fuente == 'columna' and mapeo.get('categoria'):
        fam = d[mapeo['categoria']].astype(str).str.strip().str.upper().replace({'NAN': 'OTROS'})
        origen = f'columna «{mapeo["categoria"]}»'
    elif fuente == 'descripcion' and mapeo.get('descripcion'):
        fam = d[mapeo['descripcion']].map(familia_de)
        origen = 'primera palabra de la descripción'
    else:
        fam = pd.Series('SIN FAMILIA', index=d.index)
        origen = 'no hay descripción ni categoría'
    prod_por_fam = pd.DataFrame({'f': fam, 'p': d[mapeo['producto']]}).drop_duplicates().groupby('f').size()
    raras = prod_por_fam[prod_por_fam < op['min_productos_familia']].index
    fam = fam.where(~fam.isin(raras), 'OTROS')
    d['familia'] = fam
    _paso(bit, 'Familia de producto', f'{fam.nunique()} familias desde {origen}', len(raras),
          f'Las familias con menos de {op["min_productos_familia"]} productos se agrupan en OTROS.')

    # columnas estándar
    std = {'fecha': mapeo['fecha'], 'producto': mapeo['producto'], 'cantidad': mapeo['cantidad']}
    for rol in ('tipo_movimiento', 'descripcion', 'costo_unitario', 'existencia', 'unidad'):
        if mapeo.get(rol):
            std[rol] = mapeo[rol]
    out = pd.DataFrame({k: d[v].values for k, v in std.items()})
    out['familia'] = d['familia'].values
    for n in seud.values():
        out[n] = d[n].values
    if 'tipo_movimiento' in out:
        out['tipo_movimiento'] = out['tipo_movimiento'].astype(str).str.strip()
    out = out.sort_values(['fecha', 'producto'], kind='stable').reset_index(drop=True)

    resumen = {'filas_entrada': int(n0 if formato == 'largo' else len(_ancho_a_largo(df))), 'filas_limpias': int(len(out)),
               'productos': int(out['producto'].nunique()), 'familias': int(out['familia'].nunique()),
               'desde': str(out['fecha'].min().date()) if len(out) else '—', 'hasta': str(out['fecha'].max().date()) if len(out) else '—',
               'columnas_estandar': list(out.columns)}
    if 'tipo_movimiento' in out:
        resumen['tipos'] = out['tipo_movimiento'].value_counts().to_dict()
    return Resultado(df=out, bitacora=bit, resumen=resumen, seudonimos=seud)
