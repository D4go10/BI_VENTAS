"""Módulo 1 · Carga y mapeo de un dataset de ventas cualquiera.

Funciones:
  leer_archivo(origen, nombre, hoja=None, fila_encabezado=None) -> Lectura
      Lee CSV (detecta separador y codificación) o Excel, y detecta en qué fila empieza el encabezado
      (los reportes de ERP suelen traer filas de título antes de la tabla).
  detectar_formato(df) -> 'largo' | 'ancho'
      Largo: una fila por movimiento. Ancho: una fila por mes y una columna por producto.
  sugerir_mapeo(df) -> dict rol -> columna
      Propone qué columna cumple cada rol (fecha, producto, cantidad, ...) por su nombre y su contenido.
  detectar_personales(df) -> list
      Columnas que parecen datos personales (Ley 1581 de 2012): documento, cliente, correo, teléfono, operador.
  validar_mapeo(df, mapeo) -> (errores, avisos, resumen)
      Comprueba que los roles obligatorios existan y que su contenido se pueda interpretar.
"""
from __future__ import annotations

import csv
import io
import re
import unicodedata
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ roles
ROLES = {
    'fecha': {'nombre': 'Fecha del movimiento', 'obligatorio': True,
              'ayuda': 'Día de la venta o del documento.'},
    'producto': {'nombre': 'Código del producto', 'obligatorio': True,
                 'ayuda': 'Referencia, SKU o código del repuesto.'},
    'cantidad': {'nombre': 'Cantidad', 'obligatorio': True,
                 'ayuda': 'Unidades vendidas (o devueltas) en el movimiento.'},
    'tipo_movimiento': {'nombre': 'Tipo de movimiento', 'obligatorio': False,
                        'ayuda': 'Venta, devolución, compra… Si no existe, las cantidades negativas se toman como devoluciones.'},
    'descripcion': {'nombre': 'Descripción del producto', 'obligatorio': False,
                    'ayuda': 'Nombre del repuesto; sirve para agrupar por familia.'},
    'categoria': {'nombre': 'Familia o categoría', 'obligatorio': False,
                  'ayuda': 'Si no existe, la familia se deduce de la descripción.'},
    'costo_unitario': {'nombre': 'Costo o precio unitario', 'obligatorio': False,
                       'ayuda': 'Permite la clasificación ABC por valor y estimar la inversión.'},
    'existencia': {'nombre': 'Existencia en bodega', 'obligatorio': False,
                   'ayuda': 'Si existe, la salida es la cantidad a comprar y no solo el nivel a tener.'},
    'unidad': {'nombre': 'Unidad de medida', 'obligatorio': False,
               'ayuda': 'Unidades, metros, litros…'},
}

# Palabras clave por rol (sin tildes, en minúscula). Cuanto antes aparece en la lista, más peso tiene.
CLAVES = {
    'fecha': ['fecha doc', 'fecha documento', 'fecha venta', 'fecha factura', 'fecha pedido', 'fecha', 'invoice date', 'order date', 'date', 'mes', 'periodo', 'dia'],
    'producto': ['referencia', 'codigo producto', 'codigo articulo', 'cod producto', 'sku', 'stock code', 'product id', 'producto', 'product code', 'product',
                 'item', 'articulo', 'codigo', 'part number', 'parte'],
    'cantidad': ['cantidad x und', 'cantidad und', 'cantidad', 'unidades', 'qty', 'quantity', 'cant', 'unidades vendidas'],
    'tipo_movimiento': ['nombre tipo movimiento', 'tipo movimiento', 'tipo de movimiento', 'tipo documento', 'movimiento',
                        'tipo', 'transaction type', 'concepto'],
    'descripcion': ['nombre referencia', 'descripcion', 'nombre producto', 'nombre articulo', 'nombre', 'product name', 'description', 'detalle', 'item name'],
    'categoria': ['familia', 'categoria', 'linea', 'grupo', 'category', 'product line', 'subcategoria'],
    'costo_unitario': ['costo unitario', 'valor und emp', 'valor unitario', 'precio unitario', 'costo', 'precio', 'unit cost',
                       'unit price', 'price', 'valor und'],
    'existencia': ['existencia', 'stock', 'inventario', 'saldo', 'on hand'],
    'unidad': ['unidad de emp', 'unidad de medida', 'unidad', 'um', 'unit'],
}
# Palabras que descartan una columna para un rol aunque contenga la clave
EXCLUYE = {
    'fecha': ['vencimiento', 'operacion', 'version', 'creacion', 'modific', 'required', 'shipped', 'envio', 'entrega'],
    'cantidad': ['valor', 'costo', 'precio'],
    'costo_unitario': ['total', 'usd', 'trm'],
    'producto': ['nombre', 'name', 'descripcion', 'description', 'tipo', 'centro', 'cliente', 'customer', 'moneda', 'formulario', 'documento', 'costos', 'category', 'categoria'],
    'descripcion': ['tipo', 'cliente', 'operador'],
    'tipo_movimiento': ['moneda'],
}

PERSONALES = ['cedula', 'nit', 'documento identidad', 'identificacion', 'cliente', 'customer', 'tercero', 'correo', 'email',
              'telefono', 'celular', 'phone', 'direccion', 'address', 'operador', 'usuario', 'vendedor', 'estacion', 'ip']


def norm(s) -> str:
    s = re.sub(r'([a-z])([A-Z])', r'\1 \2', str(s))          # StockCode -> Stock Code, CustomerID -> Customer ID
    s = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1 \2', s)
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode().lower()
    return re.sub(r'[^a-z0-9]+', ' ', s).strip()


# ------------------------------------------------------------------ lectura
@dataclass
class Lectura:
    df: pd.DataFrame
    tipo: str                       # 'csv' | 'excel'
    fila_encabezado: int            # índice (0) de la fila usada como encabezado
    titulo: list = field(default_factory=list)   # líneas de título encontradas antes del encabezado
    hojas: list = field(default_factory=list)
    hoja: str | None = None
    separador: str | None = None
    codificacion: str | None = None
    crudo: pd.DataFrame | None = None            # primeras filas sin encabezado, para mostrarlas


def _detectar_encabezado(crudo: pd.DataFrame) -> int:
    """La fila del encabezado es la primera con muchas celdas de texto, seguida de filas con datos."""
    if crudo.empty:
        return 0
    llenas = crudo.notna().sum(axis=1).values
    ancho = max(llenas.max(), 1)
    for i in range(min(len(crudo), 40)):
        fila = crudo.iloc[i]
        n = fila.notna().sum()
        if n < max(2, 0.5 * ancho):
            continue
        textos = sum(isinstance(v, str) and not re.fullmatch(r'[\d.,\-/ :]+', v.strip()) for v in fila.dropna())
        if textos / n < 0.7:
            continue
        siguientes = llenas[i + 1:i + 6]
        if len(siguientes) == 0 or siguientes.mean() >= 0.5 * n:
            return i
    return 0


def _leer_csv_crudo(datos: bytes):
    for cod in ('utf-8-sig', 'latin-1'):
        try:
            texto = datos.decode(cod)
            break
        except UnicodeDecodeError:
            continue
    texto = texto.replace('\r\n', '\n').replace('\r', '\n')   # finales de línea de Windows y de Mac antiguo
    muestra = texto[:20000]
    try:
        sep = csv.Sniffer().sniff(muestra, delimiters=',;\t|').delimiter
    except csv.Error:
        sep = max([',', ';', '\t', '|'], key=muestra.count)
    crudo = pd.read_csv(io.StringIO(texto), sep=sep, header=None, dtype=str, keep_default_na=True,
                        skip_blank_lines=False, on_bad_lines='skip', engine='python')
    return texto, sep, cod, crudo


def leer_archivo(origen, nombre: str, hoja: str | None = None, fila_encabezado: int | None = None) -> Lectura:
    """origen: bytes, ruta o archivo subido (tiene .read())."""
    if hasattr(origen, 'read'):
        datos = origen.read()
    elif isinstance(origen, (bytes, bytearray)):
        datos = bytes(origen)
    else:
        with open(origen, 'rb') as f:
            datos = f.read()
    ext = nombre.lower().rsplit('.', 1)[-1]
    if ext in ('xlsx', 'xlsm', 'xls'):
        libro = pd.ExcelFile(io.BytesIO(datos))
        hojas = libro.sheet_names
        hoja = hoja if hoja in hojas else hojas[0]
        crudo = libro.parse(hoja, header=None, nrows=60)
        fe = _detectar_encabezado(crudo) if fila_encabezado is None else fila_encabezado
        df = libro.parse(hoja, header=fe)
        lect = Lectura(df=df, tipo='excel', fila_encabezado=fe, hojas=hojas, hoja=hoja, crudo=crudo)
    elif ext in ('csv', 'txt', 'tsv'):
        texto, sep, cod, crudo = _leer_csv_crudo(datos)
        fe = _detectar_encabezado(crudo.head(60)) if fila_encabezado is None else fila_encabezado
        df = pd.read_csv(io.StringIO(texto), sep=sep, header=fe, engine='python', on_bad_lines='skip')
        lect = Lectura(df=df, tipo='csv', fila_encabezado=fe, separador=sep, codificacion=cod, crudo=crudo.head(60))
    else:
        raise ValueError(f'Formato no soportado: .{ext}. Usa CSV o Excel (.xlsx).')
    lect.titulo = [str(v).strip() for v in lect.crudo.iloc[:lect.fila_encabezado].values.ravel().tolist()
                   if pd.notna(v) and str(v).strip() and str(v).strip().lower() != 'nan']
    df = lect.df
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, [not (c.startswith('Unnamed') and df[c].isna().all()) for c in df.columns]]
    lect.df = df.dropna(how='all').reset_index(drop=True)
    return lect



def parsear_fechas(serie: pd.Series) -> pd.Series:
    """Convierte a fecha decidiendo si el formato es día/mes o mes/día por los datos (un primer número > 12 indica día/mes;
    un segundo número > 12 indica mes/día, como en archivos de EE. UU.). Si es ambiguo, usa día/mes (formato colombiano)."""
    if pd.api.types.is_datetime64_any_dtype(serie):
        return serie
    txt = serie.astype(str).str.strip()
    m = txt.str.extract(r'^(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})')
    dayfirst = False                      # año primero (ISO 2026-01-05) o texto: nunca invertir día y mes
    if m[0].notna().mean() > 0.5:
        dayfirst = True
        a, b = pd.to_numeric(m[0], errors='coerce'), pd.to_numeric(m[1], errors='coerce')
        if (b > 12).any() and not (a > 12).any():
            dayfirst = False
    return pd.to_datetime(txt, errors='coerce', format='mixed', dayfirst=dayfirst)


# ------------------------------------------------------------------ formato
def _es_mes(serie: pd.Series) -> float:
    v = pd.to_datetime(serie.astype(str), errors='coerce', format='mixed')
    return float(v.notna().mean())


def detectar_formato(df: pd.DataFrame) -> str:
    """Ancho: primera columna de meses y casi todas las demás numéricas, con más de 20 columnas."""
    if df.shape[1] > 20 and _es_mes(df.iloc[:, 0]) > 0.9:
        num = df.iloc[:, 1:].apply(pd.to_numeric, errors='coerce').notna().mean().mean()
        if num > 0.95:
            return 'ancho'
    return 'largo'


# ------------------------------------------------------------------ mapeo
def _puntaje_nombre(col: str, rol: str) -> float:
    c = norm(col)
    if any(x in c for x in EXCLUYE.get(rol, [])):
        return 0.0
    claves = CLAVES[rol]
    for i, k in enumerate(claves):
        if c == k:
            return 3.0 - i * 0.02
        if re.search(r'\b' + re.escape(k) + r'\b', c):
            return 2.0 - i * 0.02
    return 0.0


def _ajuste_contenido(s: pd.Series, rol: str) -> float:
    """Multiplica el puntaje según si el contenido encaja con el rol."""
    s = s.dropna()
    if s.empty:
        return 0.0
    m = s.head(500)
    if rol == 'fecha':
        if pd.api.types.is_datetime64_any_dtype(m):
            return 1.2
        return 1.0 if _es_mes(m) > 0.8 else 0.1
    num = pd.to_numeric(m, errors='coerce').notna().mean()
    if rol in ('cantidad', 'costo_unitario', 'existencia'):
        return 1.0 if num > 0.9 else 0.1
    if rol == 'producto':
        card = m.nunique() / len(m)
        if s.nunique() < 20:                          # 7 tipos de empaque no son 7 productos
            return 0.2
        v = pd.to_numeric(m, errors='coerce')
        if v.notna().mean() > 0.9 and (v.dropna() % 1 != 0).mean() > 0.2:   # márgenes o precios con decimales
            return 0.1
        return 1.0 if card > 0.005 else 0.3
    if rol in ('descripcion', 'categoria'):
        return 1.0 if num < 0.5 else 0.2
    if rol == 'tipo_movimiento':
        return 1.1 if m.nunique() <= 30 and num < 0.5 else (0.9 if m.nunique() <= 30 else 0.2)
    return 1.0


def sugerir_mapeo(df: pd.DataFrame) -> dict:
    usados, mapeo = set(), {}
    orden = ['fecha', 'producto', 'cantidad', 'descripcion', 'tipo_movimiento', 'costo_unitario', 'existencia', 'categoria', 'unidad']
    for rol in orden:
        mejores = []
        for c in df.columns:
            if c in usados:
                continue
            p = _puntaje_nombre(c, rol)
            if p > 0:
                p *= _ajuste_contenido(df[c], rol)
            if p >= 0.5:
                mejores.append((p, c))
        if mejores:
            col = max(mejores)[1]
            mapeo[rol] = col
            usados.add(col)
    # sin código de producto: usar el nombre del producto si identifica suficientes artículos
    if 'producto' not in mapeo:
        otros = {c for r, c in mapeo.items() if r != 'descripcion'}
        cand = [(df[c].nunique(), c) for c in df.columns if c not in otros
                and re.search(r'\b(product|producto|articulo|item)\b', norm(c)) and df[c].nunique() >= 20
                and pd.to_numeric(df[c].dropna().head(500), errors='coerce').notna().mean() < 0.5]
        if cand:
            col = max(cand)[1]
            if mapeo.get('descripcion') == col:
                mapeo.pop('descripcion')
            mapeo['producto'] = col; usados.add(col)
    # sin nombre reconocible: deducir fecha, cantidad y producto por contenido
    if 'fecha' not in mapeo:
        cand = [c for c in df.columns if c not in usados and _es_mes(df[c].dropna().head(300)) > 0.9
                and not pd.api.types.is_numeric_dtype(df[c])]
        if cand:
            mapeo['fecha'] = cand[0]; usados.add(cand[0])
    return mapeo


def detectar_personales(df: pd.DataFrame, mapeo: dict | None = None) -> list:
    roles = set((mapeo or {}).values())
    out = []
    for c in df.columns:
        if c in roles:
            continue
        n = norm(c)
        por_nombre = any(re.search(r'\b' + re.escape(k) + r'\b', n) for k in PERSONALES) and not re.search(
            r'\b(segment|segmento|tipo|type|category|categoria|region|clase|grupo)\b', n)
        m = df[c].dropna().astype(str).head(300)
        correo = m.str.contains(r'^[^@\s]+@[^@\s]+\.[a-z]{2,}$', case=False).mean() > 0.5 if len(m) else False
        if por_nombre or correo:
            out.append(c)
    return out


def validar_mapeo(df: pd.DataFrame, mapeo: dict, formato: str = 'largo'):
    errores, avisos, resumen = [], [], {}
    if formato == 'ancho':
        fechas = pd.to_datetime(df.iloc[:, 0].astype(str), errors='coerce', format='mixed')
        if fechas.isna().mean() > 0.05:
            errores.append('La primera columna debe tener los meses (por ejemplo 2026-01).')
        resto = df.iloc[:, 1:].apply(pd.to_numeric, errors='coerce')
        if df.shape[1] < 3 or resto.notna().mean().mean() < 0.9:
            errores.append('Este archivo no tiene una columna numérica por producto: parece tener una fila por venta. '
                           'Elige «Una fila por venta» en Formato.')
        if fechas.duplicated().mean() > 0.2:
            errores.append('Los meses se repiten en muchas filas: el archivo tiene una fila por venta, no una por mes. '
                           'Elige «Una fila por venta» en Formato.')
        resumen = {'filas': len(df), 'productos': df.shape[1] - 1, 'desde': str(fechas.min().date()) if fechas.notna().any() else '—',
                   'hasta': str(fechas.max().date()) if fechas.notna().any() else '—', 'meses': int(fechas.dt.to_period('M').nunique())}
        avisos.append('Formato ancho: no hay tipo de movimiento, costo ni descripción; la clasificación ABC será por unidades.')
        return errores, avisos, resumen
    for rol, info in ROLES.items():
        if info['obligatorio'] and not mapeo.get(rol):
            errores.append(f'Falta indicar la columna de «{info["nombre"]}».')
    elegidas = [c for c in mapeo.values() if c]
    if len(elegidas) != len(set(elegidas)):
        errores.append('Una misma columna está asignada a dos roles.')
    if errores:
        return errores, avisos, resumen
    f = df[mapeo['fecha']]
    fechas = parsear_fechas(f)
    pct_f = fechas.notna().mean()
    if pct_f < 0.5:
        errores.append(f'Solo el {pct_f:.0%} de «{mapeo["fecha"]}» se reconoce como fecha.')
    elif pct_f < 0.98:
        avisos.append(f'{(1 - pct_f):.1%} de las fechas no se reconocen; esas filas se descartarán.')
    q = pd.to_numeric(df[mapeo['cantidad']], errors='coerce')
    if q.notna().mean() < 0.9:
        errores.append(f'«{mapeo["cantidad"]}» no es numérica en el {1 - q.notna().mean():.0%} de las filas.')
    neg = float((q < 0).mean())
    if neg > 0 and not mapeo.get('tipo_movimiento'):
        avisos.append(f'{neg:.1%} de las cantidades son negativas; se tomarán como devoluciones.')
    if mapeo.get('costo_unitario'):
        c = pd.to_numeric(df[mapeo['costo_unitario']], errors='coerce')
        if c.notna().mean() < 0.8:
            avisos.append('El costo no es numérico en muchas filas; la clasificación ABC podría ser por unidades.')
    else:
        avisos.append('Sin costo: la clasificación ABC será por unidades y no se estimará la inversión.')
    if not mapeo.get('existencia'):
        avisos.append('Sin existencias: la recomendación será el nivel a tener en bodega, no la cantidad a comprar.')
    meses = fechas.dt.to_period('M').nunique() if fechas.notna().any() else 0
    if 0 < meses < 6:
        errores.append(f'Solo hay {meses} meses de historia; se necesitan al menos 6 para pronosticar.')
    elif meses < 12:
        avisos.append(f'{meses} meses de historia: se usarán modelos simples (como SES) y no se medirá estacionalidad.')
    elif meses < 24:
        avisos.append(f'{meses} meses de historia: no alcanza para medir estacionalidad (se requieren 24).')
    resumen = {'filas': int(len(df)), 'productos': int(df[mapeo['producto']].nunique()),
               'desde': str(fechas.min().date()) if fechas.notna().any() else '—',
               'hasta': str(fechas.max().date()) if fechas.notna().any() else '—', 'meses': int(meses)}
    if mapeo.get('tipo_movimiento'):
        resumen['tipos'] = df[mapeo['tipo_movimiento']].astype(str).str.strip().value_counts().head(15).to_dict()
    return errores, avisos, resumen
