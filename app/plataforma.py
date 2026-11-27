"""BI · Repuestos — plataforma genérica: de cualquier dataset de ventas a la recomendación de compras.

Ejecutar:  streamlit run app/plataforma.py
Módulos listos: 1 · Carga y mapeo, 2 · Limpieza, 3 · Ventas netas, 4 · Clasificación, 5 · Pronóstico, 6 · Recomendación, 7 · Resultados.
"""
import base64
import json
import secrets
import hashlib
import os
import sys

import numpy as np
import pandas as pd
import streamlit as st

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, RAIZ)
from motor.ingesta import ROLES, detectar_formato, detectar_personales, leer_archivo, sugerir_mapeo, validar_mapeo  # noqa: E402
from motor.limpieza import limpiar  # noqa: E402
from motor.ventas import sugerir_tipos, ventas_netas  # noqa: E402
from motor.clasificacion import clasificar  # noqa: E402
from motor.pronostico import DESCRIPCION as DESCRIPCION_MODELOS, meses_de_prueba, pronosticar  # noqa: E402
from motor.recomendacion import elegir_metodo, leer_existencias, recomendar as recomendar_compras  # noqa: E402

ASSETS = os.path.join(os.path.dirname(__file__), 'assets')
EJEMPLOS = {
    'carparts (público, formato ancho, 2.509 repuestos)': os.path.join(RAIZ, 'datos', 'ventas_completas.csv'),
    'Olist autopartes (público, formato largo, 2017–2018)': os.path.join(RAIZ, 'datos', 'olist', 'olist_automotivo_largo.csv'),
    'Northwind (empresa ficticia de ejemplo, alimentos)': os.path.join(RAIZ, 'datos', 'pruebas', 'northwind_ventas.csv'),
}
MODULOS = ['Carga y mapeo', 'Limpieza', 'Ventas netas', 'Clasificación', 'Pronóstico', 'Recomendación', 'Resultados']
SIN = '— Sin asignar —'

st.set_page_config(page_title='BI · Repuestos', page_icon=os.path.join(ASSETS, 'tuerqui_icono.png'), layout='wide')


def b64(nombre):
    with open(os.path.join(ASSETS, nombre), 'rb') as f:
        return base64.b64encode(f.read()).decode()


st.markdown(f"""
<style>
:root {{ --rojo:#A3161A; --rojo-suave:#FBEDED; --rojo-tenue:#FDF6F6; --tinta:#1F2328; --gris:#6B6F76; --linea:#EEE6E6; }}
.stApp {{ background:#FFFFFF; color:var(--tinta); }}
[data-testid="stSidebar"] {{ background:#FFFFFF; border-right:1px solid var(--linea); }}
h1, h2, h3 {{ color:var(--tinta); letter-spacing:-0.3px; }}
.bi-head {{ display:flex; align-items:center; justify-content:space-between; gap:16px; padding-bottom:14px; border-bottom:3px solid var(--rojo); margin-bottom:8px; }}
.bi-brand {{ display:flex; align-items:center; gap:14px; }}
.bi-brand img {{ width:48px; height:48px; }}
.bi-eyebrow {{ font-size:12px; font-weight:700; letter-spacing:.14em; text-transform:uppercase; color:var(--rojo); margin:0; }}
.bi-title {{ font-size:28px; font-weight:700; margin:0; line-height:1.15; }}
.bi-card {{ background:#FFFFFF; border:1px solid var(--linea); border-radius:16px; padding:16px 18px; box-shadow:0 4px 14px rgba(163,22,26,.05); height:100%; }}
.bi-card .k {{ font-size:12px; font-weight:700; letter-spacing:.06em; text-transform:uppercase; color:var(--gris); }}
.bi-card .v {{ font-size:26px; font-weight:700; color:var(--tinta); font-variant-numeric:tabular-nums; }}
.bi-card .n {{ font-size:13px; color:var(--gris); }}
.bi-h2 {{ display:flex; align-items:center; gap:10px; font-size:20px; font-weight:700; margin:18px 0 6px; }}
.bi-h2::before {{ content:""; width:6px; height:22px; border-radius:3px; background:var(--rojo); }}
.bi-paso {{ display:flex; align-items:center; gap:10px; padding:8px 10px; border-radius:10px; font-size:14px; margin-bottom:4px; color:var(--gris); }}
.bi-paso .num {{ width:24px; height:24px; border-radius:50%; display:grid; place-items:center; font-size:12px; font-weight:700; border:1.5px solid var(--linea); }}
.bi-paso.activo {{ background:var(--rojo-suave); color:var(--rojo); font-weight:700; }}
.bi-paso.activo .num {{ background:var(--rojo); border-color:var(--rojo); color:#FFFFFF; }}
.bi-paso.hecho {{ color:var(--tinta); }}
.bi-paso.hecho .num {{ background:#FFFFFF; border-color:var(--rojo); color:var(--rojo); }}
.bi-msg {{ border-radius:12px; padding:10px 14px; margin:6px 0; font-size:14px; }}
.bi-msg.err {{ background:var(--rojo-suave); border:1px solid #F1C9CA; color:#7E0E12; }}
.bi-msg.av {{ background:#FFF8E8; border:1px solid #F3DFB0; color:#6A4B00; }}
.bi-msg.ok {{ background:#EEF7EF; border:1px solid #CBE6CE; color:#1E5B27; }}
.bi-tag {{ display:inline-block; padding:2px 10px; border-radius:999px; font-size:12px; font-weight:700; background:var(--rojo-suave); color:var(--rojo); margin:2px 4px 2px 0; }}
.stButton > button[kind="primary"] {{ background:var(--rojo); border-color:var(--rojo); border-radius:999px; font-weight:700; }}
.stButton > button[kind="primary"]:hover {{ background:#7E0E12; border-color:#7E0E12; }}
.stButton > button {{ border-radius:999px; }}
[data-testid="stFileUploaderDropzone"] {{ border:2px dashed #E3BDBE; background:var(--rojo-tenue); border-radius:16px; }}
[data-testid="stDataFrame"] {{ border:1px solid var(--linea); border-radius:12px; }}
.bi-bit {{ width:100%; border-collapse:collapse; font-size:14px; border:1px solid var(--linea); border-radius:12px; overflow:hidden; }}
.bi-bit th {{ background:var(--rojo); color:#FFFFFF; text-align:left; padding:9px 12px; font-weight:700; }}
.bi-bit td {{ padding:9px 12px; border-top:1px solid var(--linea); vertical-align:top; }}
.bi-bit tr:nth-child(even) td {{ background:var(--rojo-tenue); }}
.bi-bit td.n {{ text-align:right; font-variant-numeric:tabular-nums; font-weight:700; color:var(--rojo); white-space:nowrap; }}
.bi-bit td.num {{ width:34px; color:var(--gris); font-weight:700; }}
.bi-tq {{ display:flex; align-items:flex-end; gap:14px; margin:8px 0 14px; }}
.bi-tq img {{ flex:none; }}
.bi-globo {{ position:relative; background:#FFFFFF; border:1.5px solid #F1C9CA; border-radius:18px; padding:12px 16px; font-size:15px; line-height:1.5;
             color:var(--tinta); box-shadow:0 6px 18px rgba(163,22,26,.08); max-width:860px; margin-bottom:12px; }}
.bi-globo::before {{ content:""; position:absolute; left:-9px; bottom:16px; width:16px; height:16px; background:#FFFFFF;
                     border-left:1.5px solid #F1C9CA; border-bottom:1.5px solid #F1C9CA; transform:rotate(45deg); }}
.bi-globo b {{ color:var(--rojo); }}
.bi-globo .quien {{ display:block; font-size:11px; font-weight:700; letter-spacing:.12em; text-transform:uppercase; color:var(--rojo); margin-bottom:2px; }}
</style>
<div class="bi-head">
  <div class="bi-brand"><img src="data:image/svg+xml;base64,{b64('tuerqui_icono.svg')}" alt="Tuerqui, la mascota de BI · Repuestos">
    <div><p class="bi-eyebrow">BI · Repuestos</p><p class="bi-title">De tus ventas a la lista de compras</p></div></div>
</div>
""", unsafe_allow_html=True)


def tarjeta(col, k, v, n=''):
    col.markdown(f'<div class="bi-card"><div class="k">{k}</div><div class="v">{v}</div><div class="n">{n}</div></div>', unsafe_allow_html=True)


def msg(texto, tipo):
    st.markdown(f'<div class="bi-msg {tipo}">{texto}</div>', unsafe_allow_html=True)


def tuerqui(texto, tam=72, completo=True):
    """Tuerqui, la mascota de la plataforma, con un globo de diálogo."""
    img = b64('tuerqui.svg' if completo else 'tuerqui_icono.svg')
    st.markdown(f'<div class="bi-tq"><img src="data:image/svg+xml;base64,{img}" width="{tam}" height="{tam}" alt="Tuerqui">'
                f'<div class="bi-globo"><span class="quien">Tuerqui</span>{texto}</div></div>', unsafe_allow_html=True)


def miles(n):
    return f'{n:,.0f}'.replace(',', '.')


def dinero(v):
    """Millones solo cuando la cifra es grande; si no, el valor completo (evita «1 M» o «0 M»)."""
    return f'{miles(v / 1e6)} M' if abs(v) >= 1e7 else miles(v)


ss = st.session_state
ss.setdefault('modulo', 1)
ss.setdefault('sal', secrets.token_hex(8))      # sal de seudonimización: fija durante la sesión, nunca se exporta


def ir(n):
    ss['modulo'] = n
    ss['subir'] = True
    st.rerun()


def subir_al_inicio():
    """Al cambiar de módulo, la página empieza arriba (Streamlit conserva el desplazamiento anterior)."""
    if ss.pop('subir', False):
        import streamlit.components.v1 as components
        components.html('<script>const d=window.parent.document;'
                        'for (const s of [\'[data-testid="stMain"]\', \'section.main\', \'[data-testid="stAppViewContainer"]\']) '
                        '{const e=d.querySelector(s); if (e) e.scrollTo(0,0);} window.parent.scrollTo(0,0);</script>', height=0)


# ------------------------------------------------------------------ barra lateral: avance por módulos
hechos = 7 if ss.get('modulo') == 7 and ss.get('reco') else 6 if ss.get('reco') else 5 if ss.get('pron') else 4 if ss.get('clasif') else 3 if ss.get('netas') else (2 if ss.get('limpio') else (1 if ss.get('config') else 0))
with st.sidebar:
    st.markdown('<p class="bi-eyebrow">Proceso</p>', unsafe_allow_html=True)
    for i, m in enumerate(MODULOS, 1):
        clase = 'activo' if i == ss['modulo'] else ('hecho' if i <= hechos else '')
        marca = '✓ ' if i <= hechos and i != ss['modulo'] else ''
        st.markdown(f'<div class="bi-paso {clase}"><span class="num">{i}</span>{marca}{m}</div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def leer(datos: bytes, nombre: str, hoja, fila):
    return leer_archivo(datos, nombre, hoja=hoja, fila_encabezado=fila)


@st.cache_data(show_spinner=False)
def limpiar_cache(datos: bytes, nombre: str, config_json: str, opciones_json: str, sal: str):
    cfg = json.loads(config_json)
    lect = leer_archivo(datos, nombre, hoja=cfg['hoja'], fila_encabezado=cfg['fila_encabezado'])
    return limpiar(lect.df, cfg, {**json.loads(opciones_json), 'sal': sal})


# ================================================================== MÓDULO 1 · CARGA Y MAPEO
def modulo_1():
    st.markdown('<div class="bi-h2">1 · Carga tu dataset de ventas</div>', unsafe_allow_html=True)
    st.caption('CSV o Excel exportado de tu sistema (ERP, facturación o inventario). Basta con que tenga fecha, producto y cantidad.')
    c1, c2 = st.columns([3, 2])
    subido = c1.file_uploader('Archivo de ventas', type=['csv', 'xlsx', 'xls', 'txt'], label_visibility='collapsed')
    ejemplo = c2.selectbox('O prueba con un dataset de ejemplo', ['—'] + list(EJEMPLOS))
    st.caption('🔒 Privacidad: el archivo se procesa en la memoria de tu sesión y no se guarda. Las columnas con datos personales '
               '(cédula, NIT, cliente, correo, teléfono) se reemplazan por códigos antes de cualquier análisis (Ley 1581 de 2012). '
               'Si la plataforma está publicada en internet, el procesamiento ocurre en un servidor externo: sube solo datos que '
               'estés autorizado a usar.')

    if subido is not None:
        datos, nombre = subido.getvalue(), subido.name
    elif ejemplo != '—':
        with open(EJEMPLOS[ejemplo], 'rb') as f:
            datos = f.read()
        nombre = os.path.basename(EJEMPLOS[ejemplo])
    elif ss.get('datos'):
        datos, nombre = ss['datos'], ss['nombre']
        msg(f'Trabajando con <b>{nombre}</b>, cargado antes. Sube otro archivo para reemplazarlo.', 'ok')
    else:
        tuerqui('¡Hola! Soy <b>Tuerqui</b>. Súbeme el archivo de ventas tal como sale de tu sistema y te digo '
                '<b>qué comprar el próximo trimestre</b> para no quedarte sin inventario ni llenar la bodega.', tam=130)
        st.markdown('<div class="bi-card"><div class="k">Cómo funciona</div><div class="n" style="font-size:14px;line-height:1.6;">'
                    '1. Sube el archivo tal como sale de tu sistema, aunque tenga filas de título.<br>'
                    '2. Revisa qué columna es la fecha, el producto y la cantidad; el sistema las propone.<br>'
                    '3. Marca las columnas con datos personales: se seudonimizan antes de cualquier análisis.<br>'
                    '4. El sistema limpia, clasifica, pronostica y te entrega la lista de compras.</div></div>', unsafe_allow_html=True)
        st.stop()

    huella = hashlib.md5(datos).hexdigest()
    if ss.get('huella') != huella:          # archivo nuevo: reiniciar todo lo que dependía del anterior
        for k in [k for k in ss if k.startswith(('rol_', 'aj_', 'personales', 'lp_', 'vn_', 'cl_', 'pr_', 'rc_'))] + ['config', 'limpio', 'netas', 'clasif', 'pron', 'pron_cache', 'reco', 'rec_cache']:
            ss.pop(k, None)
        ss['huella'] = huella
    previo = ss.get('config') or {}

    try:
        base = leer(datos, nombre, None, None)
    except Exception as e:  # noqa: BLE001
        msg(f'No se pudo leer el archivo: {e}', 'err')
        st.stop()

    st.markdown('<div class="bi-h2">2 · Lectura del archivo</div>', unsafe_allow_html=True)
    a1, a2, a3 = st.columns(3)
    hojas = base.hojas if base.tipo == 'excel' else []
    hoja = (a1.selectbox('Hoja', hojas, index=hojas.index(previo['hoja']) if previo.get('hoja') in hojas else 0, key=f'aj_hoja_{huella[:8]}')
            if len(hojas) > 1 else base.hoja)
    fila = a2.number_input('Fila del encabezado', min_value=1, max_value=60, key=f'aj_fila_{huella[:8]}',
                           value=previo.get('fila_encabezado', base.fila_encabezado) + 1,
                           help='Detectada automáticamente. Cámbiala si los nombres de columna no son los correctos.')
    lect = leer(datos, nombre, hoja, int(fila) - 1)
    df = lect.df
    fmt_auto = detectar_formato(df)
    fmt_def = previo.get('formato', fmt_auto)
    formato = a3.radio('Formato', ['largo', 'ancho'], index=0 if fmt_def == 'largo' else 1, horizontal=True, key=f'aj_formato_{huella[:8]}',
                       format_func=lambda x: 'Una fila por venta' if x == 'largo' else 'Una fila por mes', help=f'Detectado: {fmt_auto}.')

    t1, t2, t3, t4 = st.columns(4)
    nom = nombre if len(nombre) < 40 else nombre[:37] + '…'
    tarjeta(t1, 'Archivo', f'<span style="font-size:18px;word-break:break-all;">{nom}</span>',
            'Excel' if lect.tipo == 'excel' else f'CSV · separador «{lect.separador}»')
    tarjeta(t2, 'Filas', miles(len(df)), 'Sin contar título ni encabezado')
    tarjeta(t3, 'Columnas', miles(df.shape[1]), 'Se quitan las vacías en la limpieza')
    tarjeta(t4, 'Encabezado', f'Fila {lect.fila_encabezado + 1}',
            f'{len(lect.titulo)} línea(s) de título antes' if lect.titulo else 'Sin filas de título')
    if lect.titulo:
        st.markdown('Título del reporte: ' + ' '.join(f'<span class="bi-tag">{t}</span>' for t in lect.titulo[:6]), unsafe_allow_html=True)

    if formato == 'largo':
        st.markdown('<div class="bi-h2">3 · ¿Qué es cada columna?</div>', unsafe_allow_html=True)
        st.caption('El sistema propone la columna para cada dato según su nombre y su contenido. Las marcadas con * son obligatorias.')
        sugerido = previo.get('mapeo') or sugerir_mapeo(df)
        opciones = [SIN] + list(df.columns)
        mapeo, cols = {}, st.columns(3)
        for i, (rol, info) in enumerate(ROLES.items()):
            defecto = sugerido.get(rol, SIN) if sugerido.get(rol, SIN) in opciones else SIN
            val = cols[i % 3].selectbox(info['nombre'] + (' *' if info['obligatorio'] else ''), opciones,
                                        index=opciones.index(defecto), key=f'rol_{rol}_{huella[:8]}', help=info['ayuda'])
            if val != SIN:
                mapeo[rol] = val
    else:
        mapeo = {}
        st.markdown('<div class="bi-h2">3 · Columnas</div>', unsafe_allow_html=True)
        msg(f'Formato ancho: la primera columna (<b>{df.columns[0]}</b>) son los meses y cada una de las otras '
            f'{miles(df.shape[1] - 1)} columnas es un producto.', 'ok')

    st.markdown('<div class="bi-h2">4 · Datos personales</div>', unsafe_allow_html=True)
    st.caption('Las columnas marcadas se reemplazan por códigos seudónimos antes del análisis (Ley 1581 de 2012) y nunca se muestran ni se exportan.')
    restantes = [c for c in df.columns if c not in mapeo.values()]
    detectadas = previo.get('personales', detectar_personales(df, mapeo))
    personales = st.multiselect('Columnas con datos personales', restantes, default=[c for c in detectadas if c in restantes],
                                key=f'personales_{huella[:8]}', placeholder='Ninguna')

    st.markdown('<div class="bi-h2">Vista previa</div>', unsafe_allow_html=True)
    vista = df.head(12).copy()
    for c in personales:
        vista[c] = '••••••'
    for c in vista.columns:
        if pd.api.types.is_datetime64_any_dtype(vista[c]):
            vista[c] = vista[c].dt.strftime('%Y-%m-%d')
    orden = list(mapeo.values()) + [c for c in vista.columns if c not in mapeo.values()]
    vista = vista[orden] if formato == 'largo' else vista.iloc[:, :12]
    st.dataframe(vista.rename(columns={v: f'{ROLES[k]["nombre"]} ← {v}' for k, v in mapeo.items()}), width='stretch', hide_index=True)

    st.markdown('<div class="bi-h2">5 · Validación</div>', unsafe_allow_html=True)
    errores, avisos, resumen = validar_mapeo(df, mapeo, formato)
    if errores:
        tuerqui('Hay algo que corregir antes de seguir: revisa los mensajes en rojo. Casi siempre es una columna mal asignada o el formato.')
    elif resumen:
        tuerqui(f'Leí <b>{miles(resumen["productos"])}</b> productos y <b>{resumen["meses"]}</b> meses de ventas. '
                'Si las columnas están bien, confirma y yo me encargo de limpiar los datos.')
    if resumen:
        r1, r2, r3, r4 = st.columns(4)
        tarjeta(r1, 'Productos', miles(resumen['productos']), 'Códigos distintos')
        tarjeta(r2, 'Desde', resumen['desde'], 'Primer movimiento')
        tarjeta(r3, 'Hasta', resumen['hasta'], 'Último movimiento')
        tarjeta(r4, 'Meses de historia', resumen['meses'], 'Se pronostica con 6 o más')
    for e in errores:
        msg('✕ ' + e, 'err')
    for a in avisos:
        msg('! ' + a, 'av')
    if resumen.get('tipos'):
        st.caption('Tipos de movimiento encontrados (en el módulo 3 indicarás cuáles son ventas y cuáles devoluciones):')
        st.markdown(' '.join(f'<span class="bi-tag">{k} · {miles(v)}</span>' for k, v in resumen['tipos'].items()), unsafe_allow_html=True)
    if not errores:
        msg('✓ El archivo se puede procesar.', 'ok')
    if st.button('Confirmar y continuar a la limpieza →', type='primary', disabled=bool(errores)):
        nuevo = {'nombre': nombre, 'tipo': lect.tipo, 'hoja': lect.hoja, 'fila_encabezado': lect.fila_encabezado,
                 'titulo': lect.titulo, 'formato': formato, 'mapeo': mapeo, 'personales': personales, 'resumen': resumen}
        if nuevo != ss.get('config'):
            for k in ('limpio', 'netas', 'clasif', 'pron', 'reco'):
                ss.pop(k, None)
        ss.update({'config': nuevo, 'datos': datos, 'nombre': nombre})
        ir(2)


# ================================================================== MÓDULO 2 · LIMPIEZA
def modulo_2():
    cfg = ss.get('config')
    if not cfg or not ss.get('datos'):
        msg('Primero carga y confirma un archivo en el módulo 1.', 'av')
        if st.button('← Ir al módulo 1'):
            ir(1)
        st.stop()

    st.markdown('<div class="bi-h2">Limpieza de los datos</div>', unsafe_allow_html=True)
    st.caption(f'Archivo: {cfg["nombre"]}. Las reglas se aplican en orden; cada una deja constancia de lo que encontró y lo que decidió.')

    with st.expander('Ajustar las reglas de limpieza'):
        o1, o2, o3, o4 = st.columns(4)
        dup = o1.selectbox('Filas duplicadas', ['auto', 'quitar', 'conservar'], key='lp_dup',
                           format_func={'auto': 'Automático', 'quitar': 'Eliminar', 'conservar': 'Conservar'}.get,
                           help='Automático: se eliminan solo si el archivo tiene número de documento; sin él, dos filas iguales pueden ser dos ventas reales.')
        cmin = o2.number_input('Costo mínimo válido', min_value=0.0, value=1.0, step=1.0, key='lp_cmin',
                               help='Costos menores o iguales se consideran simbólicos y no se usan para valorar.')
        fuente = o3.selectbox('Familia desde', ['auto', 'columna', 'descripcion'], key='lp_fam',
                              format_func={'auto': 'Automático', 'columna': 'Columna de categoría', 'descripcion': 'Descripción del producto'}.get)
        minp = o4.slider('Productos mínimos por familia', 1, 20, 5, key='lp_minp',
                         help='Las familias con menos productos se agrupan en OTROS.')
    opciones = {'quitar_duplicados': {'auto': 'auto', 'quitar': True, 'conservar': False}[dup], 'costo_minimo': cmin,
                'fuente_familia': fuente, 'min_productos_familia': minp}

    with st.spinner('Limpiando…'):
        cfg_json = json.dumps({k: cfg[k] for k in ('hoja', 'fila_encabezado', 'formato', 'mapeo', 'personales')}, sort_keys=True)
        res = limpiar_cache(ss['datos'], cfg['nombre'], cfg_json, json.dumps(opciones, sort_keys=True), ss['sal'])
    d, r = res.df, res.resumen
    dup = next((b['afectados'] for b in res.bitacora if b['regla'] == 'Filas duplicadas'), 0)
    tuerqui(f'Ya limpié tus datos: quedaron <b>{miles(r["filas_limpias"])}</b> filas'
            + (f', quité <b>{miles(dup)}</b> repetidas' if dup and 'eliminan' in next(b['decision'] for b in res.bitacora if b['regla'] == 'Filas duplicadas') else '')
            + (f' y protegí <b>{len(res.seudonimos)}</b> ' + ('columna' if len(res.seudonimos) == 1 else 'columnas') + ' con datos personales' if res.seudonimos else '')
            + '. Abajo te cuento cada decisión.')

    k1, k2, k3, k4 = st.columns(4)
    tarjeta(k1, 'Filas de entrada', miles(r['filas_entrada']), cfg['nombre'][:30])
    tarjeta(k2, 'Filas limpias', miles(r['filas_limpias']), f'{miles(r["filas_entrada"] - r["filas_limpias"])} filas descartadas')
    tarjeta(k3, 'Productos', miles(r['productos']), f'{r["familias"]} familias')
    tarjeta(k4, 'Datos personales', miles(len(res.seudonimos)), 'columnas seudonimizadas' if res.seudonimos else 'no se marcaron')

    st.markdown('<div class="bi-h2">Bitácora de limpieza</div>', unsafe_allow_html=True)
    filas = ''.join(f'<tr><td class="num">{b["paso"]}</td><td><b>{b["regla"]}</b></td><td>{b["encontrado"]}</td>'
                    f'<td class="n">{miles(b["afectados"])}</td><td>{b["decision"]}</td></tr>' for b in res.bitacora)
    st.markdown(f'<div style="overflow-x:auto;"><table class="bi-bit"><thead><tr><th>#</th><th>Regla</th><th>Qué se encontró</th>'
                f'<th>Afectados</th><th>Decisión</th></tr></thead><tbody>{filas}</tbody></table></div>', unsafe_allow_html=True)

    g1, g2 = st.columns([3, 2])
    with g1:
        st.markdown('<div class="bi-h2">Familias de producto</div>', unsafe_allow_html=True)
        fam = (d.groupby('familia').agg(productos=('producto', 'nunique'), movimientos=('producto', 'size'))
               .sort_values('productos', ascending=False).reset_index())
        import altair as alt
        graf = (alt.Chart(fam.head(15)).mark_bar(cornerRadiusEnd=5, color='#A3161A')
                .encode(x=alt.X('productos:Q', title='Productos'), y=alt.Y('familia:N', sort='-x', title=None),
                        tooltip=[alt.Tooltip('familia', title='Familia'), alt.Tooltip('productos', title='Productos'),
                                 alt.Tooltip('movimientos', title='Movimientos')])
                .properties(height=max(160, 26 * min(len(fam), 15))).configure_view(stroke=None)
                .configure_axis(labelColor='#1F2328', titleColor='#6B6F76', gridColor='#EEE6E6', labelLimit=260))
        st.altair_chart(graf, width='stretch')
        if len(fam) > 15:
            st.caption(f'Se muestran las 15 familias con más productos de {len(fam)}.')
    with g2:
        if r.get('tipos'):
            st.markdown('<div class="bi-h2">Tipos de movimiento</div>', unsafe_allow_html=True)
            tip = pd.DataFrame({'Tipo': list(r['tipos']), 'Filas': list(r['tipos'].values())})
            st.dataframe(tip, hide_index=True, width='stretch')
            st.caption('En el módulo 3 indicarás cuáles son ventas y cuáles devoluciones.')
        else:
            st.markdown('<div class="bi-h2">Movimientos</div>', unsafe_allow_html=True)
            msg('No hay columna de tipo de movimiento: todas las filas se tratarán como ventas y las cantidades negativas como devoluciones.', 'av')

    st.markdown('<div class="bi-h2">Datos limpios (vista previa)</div>', unsafe_allow_html=True)
    vista = d.head(15).copy()
    vista['fecha'] = vista['fecha'].dt.strftime('%Y-%m-%d')
    if 'costo_unitario' in vista:
        vista['costo_unitario'] = vista['costo_unitario'].round(0)
    st.dataframe(vista, width='stretch', hide_index=True)
    st.caption('Columnas estándar: ' + ', '.join(r['columnas_estandar']) + '. Las columnas seud_… son códigos, no los datos originales.')

    b1, b2, _ = st.columns([1, 1, 2])
    b1.download_button('Descargar datos limpios (CSV)', d.to_csv(index=False).encode('utf-8-sig'),
                       file_name='datos_limpios.csv', mime='text/csv')
    b2.download_button('Descargar bitácora (CSV)', pd.DataFrame(res.bitacora).to_csv(index=False).encode('utf-8-sig'),
                       file_name='bitacora_limpieza.csv', mime='text/csv')

    n1, n2, _ = st.columns([1, 2, 2])
    if n1.button('← Volver al módulo 1'):
        ir(1)
    if n2.button('Confirmar y continuar a ventas netas →', type='primary'):
        if (ss.get('limpio') or {}).get('opciones') != opciones:
            for k in ('netas', 'clasif', 'pron', 'reco'):
                ss.pop(k, None)
        ss['limpio'] = {'opciones': opciones, 'resumen': r}
        ir(3)


# ================================================================== MÓDULO 3 · VENTAS NETAS
def bitacora_html(bit):
    filas = ''.join(f'<tr><td class="num">{b["paso"]}</td><td><b>{b["regla"]}</b></td><td>{b["encontrado"]}</td>'
                    f'<td class="n">{miles(b["afectados"])}</td><td>{b["decision"]}</td></tr>' for b in bit)
    st.markdown(f'<div style="overflow-x:auto;"><table class="bi-bit"><thead><tr><th>#</th><th>Regla</th><th>Qué se encontró</th>'
                f'<th>Afectados</th><th>Decisión</th></tr></thead><tbody>{filas}</tbody></table></div>', unsafe_allow_html=True)


def resultado_limpieza():
    cfg = ss['config']
    cfg_json = json.dumps({k: cfg[k] for k in ('hoja', 'fila_encabezado', 'formato', 'mapeo', 'personales')}, sort_keys=True)
    return limpiar_cache(ss['datos'], cfg['nombre'], cfg_json, json.dumps(ss['limpio']['opciones'], sort_keys=True), ss['sal'])


@st.cache_data(show_spinner=False)
def netas_cache(datos: bytes, nombre: str, cfg_json: str, op_limpieza: str, sal: str, ventas: tuple, devol: tuple, op_json: str):
    cfg = json.loads(cfg_json)
    lect = leer_archivo(datos, nombre, hoja=cfg['hoja'], fila_encabezado=cfg['fila_encabezado'])
    limpio = limpiar(lect.df, cfg, {**json.loads(op_limpieza), 'sal': sal})
    return ventas_netas(limpio.df, list(ventas), list(devol), json.loads(op_json))


def modulo_3():
    if not ss.get('limpio'):
        msg('Primero confirma la limpieza en el módulo 2.', 'av')
        if st.button('← Ir al módulo 2'):
            ir(2)
        st.stop()
    cfg, previo = ss['config'], ss.get('netas') or {}
    limpio = resultado_limpieza()
    d = limpio.df

    st.markdown('<div class="bi-h2">¿Qué movimientos son ventas?</div>', unsafe_allow_html=True)
    if 'tipo_movimiento' in d.columns:
        conteo = d['tipo_movimiento'].value_counts()
        tipos = conteo.index.tolist()
        sv, sd = sugerir_tipos(tipos)
        st.caption('Solo las ventas y sus devoluciones forman la demanda. Compras, traslados y ajustes de inventario no son demanda de clientes.')
        c1, c2 = st.columns(2)
        ventas = c1.multiselect('Suman como venta', tipos, default=[t for t in previo.get('ventas', sv) if t in tipos], key='vn_ventas')
        devol = c2.multiselect('Restan como devolución en ventas', [t for t in tipos if t not in ventas],
                               default=[t for t in previo.get('devoluciones', sd) if t in tipos and t not in ventas], key='vn_devol')
        rol = {t: ('Venta' if t in ventas else 'Devolución' if t in devol else 'Se excluye') for t in tipos}
        st.markdown(' '.join(f'<span class="bi-tag" style="{"" if rol[t] != "Se excluye" else "background:#F1F1F2;color:#6B6F76;"}">'
                             f'{t} · {miles(conteo[t])} · {rol[t]}</span>' for t in tipos), unsafe_allow_html=True)
        if not ventas:
            msg('✕ Elige al menos un tipo de movimiento que sea venta.', 'err')
            st.stop()
    else:
        ventas, devol = [], []
        msg('El archivo no tiene tipo de movimiento: todas las filas son ventas y las cantidades negativas se toman como devoluciones.', 'ok')

    mes_inc = st.radio('Meses incompletos al inicio o al final', ['auto', 'conservar'], horizontal=True, key='vn_mes',
                       index=0 if previo.get('opciones', {}).get('mes_incompleto', 'auto') == 'auto' else 1,
                       format_func={'auto': 'Excluir automáticamente', 'conservar': 'Conservar todos'}.get,
                       help='Un mes que solo tiene parte de sus días subestima la demanda; por ejemplo, un reporte exportado el día 24 de un mes.')
    op = {'mes_incompleto': mes_inc}

    with st.spinner('Calculando ventas netas…'):
        cfg_json = json.dumps({k: cfg[k] for k in ('hoja', 'fila_encabezado', 'formato', 'mapeo', 'personales')}, sort_keys=True)
        res = netas_cache(ss['datos'], cfg['nombre'], cfg_json, json.dumps(ss['limpio']['opciones'], sort_keys=True), ss['sal'],
                          tuple(ventas), tuple(devol), json.dumps(op, sort_keys=True))
    r = res.resumen
    if r['meses'] < 6:
        msg(f'✕ Quedan {r["meses"]} meses completos; se necesitan al menos 6 para pronosticar.', 'err')
        tuerqui('Necesito al menos 6 meses completos de ventas para pronosticar. Prueba con un archivo con más historia.')
    else:
        tuerqui(f'Tus ventas netas: <b>{miles(r["unidades"])}</b> unidades de <b>{miles(r["productos"])}</b> productos en <b>{r["meses"]}</b> meses'
                + (f'. Dejé por fuera {", ".join(r["meses_excluidos"])} porque estaba incompleto.' if r['meses_excluidos'] else '.'))

    k1, k2, k3, k4 = st.columns(4)
    tarjeta(k1, 'Meses para el modelo', r['meses'], f'{r["desde"]} a {r["hasta"]}')
    tarjeta(k2, 'Productos con venta', miles(r['productos']), f'{r["ceros_pct"]:.1f} % de meses sin venta'.replace('.', ','))
    tarjeta(k3, 'Unidades netas', miles(r['unidades']), 'Ventas menos devoluciones')
    if 'valor_costo' in r:
        tarjeta(k4, 'Valor a costo', dinero(r['valor_costo']), 'Unidades × costo mediano')
    else:
        tarjeta(k4, 'Valor a costo', '—', 'El archivo no trae costo')

    st.markdown('<div class="bi-h2">Bitácora de ventas netas</div>', unsafe_allow_html=True)
    bitacora_html(res.bitacora)

    import altair as alt
    st.markdown('<div class="bi-h2">Unidades netas por mes</div>', unsafe_allow_html=True)
    tm = res.total_mensual.copy()
    tm['estado'] = tm['incluido'].map({True: 'Usado en el modelo', False: 'Excluido (incompleto)'})
    base = alt.Chart(tm).encode(x=alt.X('mes:N', title=None, sort=None, axis=alt.Axis(labelAngle=-45 if len(tm) > 14 else 0)),
                                y=alt.Y('unidades:Q', title='Unidades'))
    linea = base.transform_filter('datum.incluido').mark_line(color='#A3161A', strokeWidth=2.5)
    puntos = base.mark_circle(size=70).encode(
        color=alt.Color('estado:N', scale=alt.Scale(domain=['Usado en el modelo', 'Excluido (incompleto)'], range=['#A3161A', '#B9BBC0']),
                        legend=alt.Legend(title=None, orient='top')),
        tooltip=[alt.Tooltip('mes', title='Mes'), alt.Tooltip('unidades', title='Unidades', format=',.0f'), alt.Tooltip('estado', title='Estado')])
    st.altair_chart((linea + puntos).properties(height=280).configure_view(stroke=None)
                    .configure_axis(labelColor='#1F2328', titleColor='#6B6F76', gridColor='#EEE6E6'), width='stretch')

    st.markdown('<div class="bi-h2">Los 10 productos más vendidos</div>', unsafe_allow_html=True)
    top = res.matriz.sum().sort_values(ascending=False).head(10).rename('unidades').reset_index()
    top = top.merge(res.catalogo, on='producto', how='left')
    top['unidades'] = top['unidades'].round(0)
    if 'costo_unitario' in top:
        top['costo_unitario'] = top['costo_unitario'].round(0)
    mostrar = [c for c in ('producto', 'descripcion', 'familia', 'unidades', 'costo_unitario') if c in top]
    st.dataframe(top[mostrar].rename(columns={'producto': 'Producto', 'descripcion': 'Descripción', 'familia': 'Familia',
                                              'unidades': 'Unidades netas', 'costo_unitario': 'Costo unitario'}),
                 hide_index=True, width='stretch')
    with st.expander('Ver la serie mensual por producto'):
        vista = res.matriz.iloc[:, :12].copy()
        vista.index = vista.index.astype(str)
        st.dataframe(vista.round(1), width='stretch')
        st.caption(f'Primeros 12 de {miles(res.matriz.shape[1])} productos. Cada celda: unidades netas del mes.')

    serie = res.matriz.copy()
    serie.index = serie.index.astype(str)
    serie.index.name = 'mes'
    b1, b2, b3, _ = st.columns([1, 1, 1, 1])
    b1.download_button('Ventas netas (CSV)', res.larga.to_csv(index=False).encode('utf-8-sig'), file_name='ventas_netas.csv', mime='text/csv')
    b2.download_button('Serie mensual (CSV)', serie.to_csv().encode('utf-8-sig'), file_name='serie_mensual.csv', mime='text/csv')
    b3.download_button('Catálogo (CSV)', res.catalogo.to_csv(index=False).encode('utf-8-sig'), file_name='catalogo.csv', mime='text/csv')

    n1, n2, _ = st.columns([1, 2, 2])
    if n1.button('← Volver a la limpieza'):
        ir(2)
    if n2.button('Confirmar y continuar a la clasificación →', type='primary', disabled=r['meses'] < 6):
        nuevo = {'ventas': ventas, 'devoluciones': devol, 'opciones': op, 'resumen': r}
        if {k: v for k, v in (ss.get('netas') or {}).items() if k != 'resumen'} != {k: v for k, v in nuevo.items() if k != 'resumen'}:
            ss.pop('clasif', None)
            ss.pop('pron', None)
            ss.pop('reco', None)
        ss['netas'] = nuevo
        ir(4)


# ================================================================== MÓDULO 4 · CLASIFICACIÓN
def resultado_netas():
    cfg, nt = ss['config'], ss['netas']
    cfg_json = json.dumps({k: cfg[k] for k in ('hoja', 'fila_encabezado', 'formato', 'mapeo', 'personales')}, sort_keys=True)
    return netas_cache(ss['datos'], cfg['nombre'], cfg_json, json.dumps(ss['limpio']['opciones'], sort_keys=True), ss['sal'],
                       tuple(nt['ventas']), tuple(nt['devoluciones']), json.dumps(nt['opciones'], sort_keys=True))


@st.cache_data(show_spinner=False)
def clasif_cache(_netas, huella_netas: str, op_json: str):
    return clasificar(_netas.matriz, _netas.catalogo, json.loads(op_json))


def tabla_calor(df, titulo_filas, color='163,22,26'):
    mx = max(df.to_numpy().max(), 1)
    cab = ''.join(f'<th style="text-align:center">{c}</th>' for c in df.columns)
    filas = ''
    for i, fila in df.iterrows():
        celdas = ''
        for v in fila.values:
            a = v / mx
            celdas += (f'<td style="text-align:center;font-weight:700;background:rgba({color},{0.06 + 0.8 * a:.2f});'
                       f'color:{"#FFFFFF" if a > 0.45 else "#1F2328"}">{miles(v)}</td>')
        filas += f'<tr><td><b>{titulo_filas} {i}</b></td>{celdas}</tr>'
    st.markdown(f'<div style="overflow-x:auto;"><table class="bi-bit"><thead><tr><th></th>{cab}</tr></thead><tbody>{filas}</tbody></table></div>',
                unsafe_allow_html=True)


def modulo_4():
    if not ss.get('netas'):
        msg('Primero confirma las ventas netas en el módulo 3.', 'av')
        if st.button('← Ir al módulo 3'):
            ir(3)
        st.stop()
    import altair as alt
    netas = resultado_netas()
    previo = (ss.get('clasif') or {}).get('opciones', {})
    tiene_costo = 'costo_unitario' in netas.catalogo

    st.markdown('<div class="bi-h2">Clasificación de la demanda</div>', unsafe_allow_html=True)
    st.caption('Cada producto recibe tres etiquetas: cuánto pesa (ABC), qué tan variable es (XYZ) y cómo se vende en el tiempo (patrón de demanda).')
    with st.expander('Ajustar los criterios'):
        o1, o2, o3 = st.columns(3)
        bases = ['auto', 'valor', 'unidades'] if tiene_costo else ['unidades']
        base = o1.selectbox('ABC según', bases, key='cl_base', index=bases.index(previo.get('base_abc', bases[0])) if previo.get('base_abc', bases[0]) in bases else 0,
                            format_func={'auto': 'Automático (valor si hay costo)', 'valor': 'Valor a costo', 'unidades': 'Unidades'}.get)
        ca = o2.slider('Corte de la clase A (%)', 50, 90, int(previo.get('corte_a', 0.8) * 100), key='cl_a')
        cb = o3.slider('Corte de la clase B (%)', ca + 1, 99, max(ca + 1, int(previo.get('corte_b', 0.95) * 100)), key='cl_b')
        st.caption('El patrón de demanda usa los cortes de Syntetos, Boylan y Croston (ADI 1,32 y CV² 0,49) y la variabilidad XYZ usa 0,5 y 1.')
    op = {'base_abc': base, 'corte_a': ca / 100, 'corte_b': cb / 100}
    with st.spinner('Clasificando…'):
        c = clasif_cache(netas, json.dumps([ss['huella'], ss['limpio']['opciones'], ss['netas']['ventas'], ss['netas']['devoluciones'],
                                            ss['netas']['opciones']], sort_keys=True, default=str), json.dumps(op, sort_keys=True))
    R = c.resumen
    del_base = 'del valor' if R['base_abc'] == 'valor' else 'de las unidades'
    tuerqui(f'Tus <b>{miles(R["abc"]["A"])}</b> productos de clase A son el <b>{R["abc_part"]["A"]:.0f} %</b> {del_base}: '
            'esos no pueden faltar en la bodega.')

    k1, k2, k3, k4 = st.columns(4)
    tarjeta(k1, 'Pareto 80/20', f'{R["pareto_20"]:.1f} %'.replace('.', ','), f'{"Sí" if R["hay_pareto"] else "No"} se cumple: lo aporta el 20 % de productos')
    tarjeta(k2, 'Clase A', miles(R['abc']['A']), f'{R["abc_part"]["A"]:.1f} % {del_base}'.replace('.', ','))
    tarjeta(k3, 'Demanda difícil', f'{R["dificil_pct"]:.1f} %'.replace('.', ','), 'Intermitente, irregular o errática')
    tarjeta(k4, 'Tendencia', R['tendencia'].capitalize(), f'τ = {R["tau"]:.2f} · cambio {R["cambio_pct"]:+.1f} %'.replace('.', ','))

    st.markdown('<div class="bi-h2">Qué dicen los datos</div>', unsafe_allow_html=True)
    st.markdown('<div class="bi-card"><ul style="margin:0;padding-left:20px;line-height:1.7;font-size:15px;">'
                + ''.join(f'<li>{h}</li>' for h in c.hallazgos) + '</ul></div>', unsafe_allow_html=True)

    st.markdown('<div class="bi-h2">Bitácora de clasificación</div>', unsafe_allow_html=True)
    bitacora_html(c.bitacora)

    g1, g2 = st.columns(2)
    with g1:
        st.markdown('<div class="bi-h2">Curva de Pareto</div>', unsafe_allow_html=True)
        st.caption(f'Porcentaje acumulado {del_base} según el porcentaje de productos, de mayor a menor.')
        curva = alt.Chart(c.pareto).mark_line(color='#A3161A', strokeWidth=2.5).encode(
            x=alt.X('pct_productos:Q', title='% de productos', scale=alt.Scale(domain=[0, 100])),
            y=alt.Y('pct_acumulado:Q', title=f'% acumulado {del_base}', scale=alt.Scale(domain=[0, 100])),
            tooltip=[alt.Tooltip('pct_productos', title='% productos', format='.1f'), alt.Tooltip('pct_acumulado', title='% acumulado', format='.1f')])
        ref = alt.Chart(pd.DataFrame({'x': [20], 'y': [R['pareto_20']]})).mark_point(color='#1F2328', size=90, filled=True).encode(x='x:Q', y='y:Q')
        v20 = alt.Chart(pd.DataFrame({'x': [20]})).mark_rule(color='#B9BBC0', strokeDash=[4, 4]).encode(x='x:Q')
        h80 = alt.Chart(pd.DataFrame({'y': [80]})).mark_rule(color='#B9BBC0', strokeDash=[4, 4]).encode(y='y:Q')
        st.altair_chart((v20 + h80 + curva + ref).properties(height=300).configure_view(stroke=None)
                        .configure_axis(labelColor='#1F2328', titleColor='#6B6F76', gridColor='#EEE6E6'), width='stretch')
    with g2:
        st.markdown('<div class="bi-h2">Patrón de demanda (ADI y CV²)</div>', unsafe_allow_html=True)
        st.caption('Cada punto es un producto. ADI: meses promedio entre ventas. CV²: variabilidad de la cantidad cuando hay venta.')
        pts = c.tabla.assign(cv2_v=c.tabla['cv2'].clip(lower=0.01), adi_v=c.tabla['adi'].clip(lower=1))
        pal = alt.Scale(domain=['Suave', 'Errática', 'Intermitente', 'Irregular'], range=['#1F2328', '#8A8F98', '#A3161A', '#E8A3A5'])
        tt = [alt.Tooltip('producto', title='Producto'), alt.Tooltip('patron', title='Patrón'), alt.Tooltip('clase_abc', title='Clase'),
              alt.Tooltip('adi', title='ADI'), alt.Tooltip('cv2', title='CV²')]
        if 'descripcion' in pts:
            tt.insert(1, alt.Tooltip('descripcion', title='Descripción'))
        sc = alt.Chart(pts).mark_circle(size=28, opacity=0.65).encode(
            x=alt.X('adi_v:Q', title='ADI (escala log)', scale=alt.Scale(type='log')),
            y=alt.Y('cv2_v:Q', title='CV² (escala log)', scale=alt.Scale(type='log')),
            color=alt.Color('patron:N', scale=pal, legend=alt.Legend(title=None, orient='top')), tooltip=tt)
        lx = alt.Chart(pd.DataFrame({'x': [1.32]})).mark_rule(color='#6B6F76', strokeDash=[4, 4]).encode(x='x:Q')
        ly = alt.Chart(pd.DataFrame({'y': [0.49]})).mark_rule(color='#6B6F76', strokeDash=[4, 4]).encode(y='y:Q')
        st.altair_chart((sc + lx + ly).properties(height=300).configure_view(stroke=None)
                        .configure_axis(labelColor='#1F2328', titleColor='#6B6F76', gridColor='#EEE6E6'), width='stretch')

    m1, m2 = st.columns(2)
    with m1:
        st.markdown('<div class="bi-h2">Productos por clase ABC y patrón</div>', unsafe_allow_html=True)
        tabla_calor(pd.DataFrame(R['abc_sbc']).reindex(index=list('ABC'), columns=['Suave', 'Errática', 'Intermitente', 'Irregular']).fillna(0).astype(int), 'Clase')
        st.caption('La clase A suave es la más fácil de planear; la A intermitente o irregular necesita más inventario de seguridad.')
    with m2:
        st.markdown('<div class="bi-h2">Productos por clase ABC y XYZ</div>', unsafe_allow_html=True)
        tabla_calor(pd.DataFrame(R['abc_xyz']).reindex(index=list('ABC'), columns=list('XYZ')).fillna(0).astype(int), 'Clase')
        st.caption('X: venta mensual estable (CV ≤ 0,5) · Y: variable (≤ 1) · Z: muy variable (> 1).')

    if c.familias is not None and len(c.familias) > 1:
        st.markdown('<div class="bi-h2">Familias</div>', unsafe_allow_html=True)
        f = c.familias.copy()
        campo = 'valor' if R['base_abc'] == 'valor' else 'unidades'
        graf = (alt.Chart(f).mark_bar(cornerRadiusEnd=5, color='#A3161A')
                .encode(x=alt.X('participacion_pct:Q', title=f'% {del_base}'), y=alt.Y('familia:N', sort='-x', title=None),
                        tooltip=[alt.Tooltip('familia', title='Familia'), alt.Tooltip('productos', title='Productos'),
                                 alt.Tooltip('clase_a', title='Clase A'), alt.Tooltip('participacion_pct', title='%', format='.1f'),
                                 alt.Tooltip(campo, title=campo.capitalize(), format=',.0f')])
                .properties(height=max(160, 24 * len(f))).configure_view(stroke=None)
                .configure_axis(labelColor='#1F2328', titleColor='#6B6F76', gridColor='#EEE6E6', labelLimit=260))
        st.altair_chart(graf, width='stretch')

    st.markdown('<div class="bi-h2">Productos clasificados</div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns([1, 1, 2])
    fc = f1.multiselect('Clase ABC', list('ABC'), key='cl_fc', placeholder='Todas')
    fp = f2.multiselect('Patrón', ['Suave', 'Errática', 'Intermitente', 'Irregular'], key='cl_fp', placeholder='Todos')
    q = f3.text_input('Buscar producto o descripción', key='cl_q', placeholder='Ej.: filtro, 02FA031')
    t = c.tabla
    if fc:
        t = t[t['clase_abc'].isin(fc)]
    if fp:
        t = t[t['patron'].isin(fp)]
    if q:
        texto = t['producto'].astype(str) + ' ' + (t['descripcion'].astype(str) if 'descripcion' in t else '')
        t = t[texto.str.contains(q, case=False, regex=False)]
    cols = [x for x in ('producto', 'descripcion', 'familia', 'clase_abc', 'clase_xyz', 'patron', 'unidades', 'valor_costo',
                        'meses_con_venta', 'adi', 'cv2', 'pct_acumulado') if x in t and not (x == 'valor_costo' and not tiene_costo)]
    st.dataframe(t[cols].head(500), hide_index=True, width='stretch', column_config={
        'producto': 'Producto', 'descripcion': 'Descripción', 'familia': 'Familia', 'clase_abc': 'ABC', 'clase_xyz': 'XYZ', 'patron': 'Patrón',
        'unidades': st.column_config.NumberColumn('Unidades', format='%.0f'), 'valor_costo': st.column_config.NumberColumn('Valor a costo', format='%.0f'),
        'meses_con_venta': 'Meses con venta', 'adi': 'ADI', 'cv2': 'CV²', 'pct_acumulado': st.column_config.NumberColumn('% acumulado', format='%.1f')})
    st.caption(f'{miles(len(t))} productos con los filtros' + (' (se muestran los primeros 500).' if len(t) > 500 else '.'))
    st.download_button('Descargar clasificación (CSV)', c.tabla.to_csv(index=False).encode('utf-8-sig'), file_name='clasificacion.csv', mime='text/csv')

    n1, n2, _ = st.columns([1, 2, 2])
    if n1.button('← Volver a ventas netas'):
        ir(3)
    if n2.button('Confirmar y continuar al pronóstico →', type='primary'):
        if (ss.get('clasif') or {}).get('opciones') != op:
            ss.pop('pron', None)
            ss.pop('reco', None)
        ss['clasif'] = {'opciones': op, 'resumen': {k: v for k, v in R.items() if k not in ('abc_sbc', 'abc_xyz')}}
        ir(5)


# ================================================================== MÓDULO 5 · PRONÓSTICO
def resultado_clasif(netas):
    return clasif_cache(netas, json.dumps([ss['huella'], ss['limpio']['opciones'], ss['netas']['ventas'], ss['netas']['devoluciones'],
                                           ss['netas']['opciones']], sort_keys=True, default=str),
                        json.dumps(ss['clasif']['opciones'], sort_keys=True))


def clave_pron(op):
    return json.dumps([ss['huella'], ss['limpio']['opciones'], ss['netas']['ventas'], ss['netas']['devoluciones'], ss['netas']['opciones'],
                       ss['clasif']['opciones'], op], sort_keys=True, default=str)


def calcular_pronostico(netas, clasif, op):
    """Guarda el resultado en la sesión (la comparación puede tardar; se muestra el avance)."""
    clave = clave_pron(op)
    cache = ss.setdefault('pron_cache', {})
    if clave not in cache:
        barra = st.progress(0.0, text='Comparando modelos…')
        res = pronosticar(netas.matriz, clasif.tabla, netas.catalogo, op, avance=lambda f, t: barra.progress(min(f, 1.0), text=t))
        barra.empty()
        cache.clear()
        cache[clave] = res
    return cache[clave]


def modulo_5():
    if not ss.get('clasif'):
        msg('Primero confirma la clasificación en el módulo 4.', 'av')
        if st.button('← Ir al módulo 4'):
            ir(4)
        st.stop()
    import altair as alt
    netas = resultado_netas()
    clasif = resultado_clasif(netas)
    T, N = netas.matriz.shape
    previo = (ss.get('pron') or {}).get('opciones', {})

    st.markdown('<div class="bi-h2">Pronóstico de la demanda</div>', unsafe_allow_html=True)
    nt = meses_de_prueba(T)
    st.caption(f'Se compara cada modelo sobre los últimos {nt} meses como si fueran futuros: cada pronóstico usa solo los meses anteriores. '
               f'Gana el de menor error.')
    with st.expander('Ajustar la comparación'):
        o1, o2 = st.columns(2)
        lgb_op = o1.selectbox('Aprendizaje automático (LightGBM)', ['auto', 'no'], key='pr_lgb',
                              index=0 if previo.get('usar_lightgbm', 'auto') == 'auto' else 1,
                              format_func={'auto': 'Incluir si hay datos suficientes', 'no': 'No incluir (más rápido)'}.get)
        hz = o2.slider('Meses a pronosticar', 1, 6, int(previo.get('horizonte', 3)), key='pr_h',
                       help='El periodo de compra. En la tesis se usaron 3 meses (un trimestre).')
    op = {'usar_lightgbm': lgb_op if lgb_op == 'auto' else False, 'horizonte': hz}
    res = calcular_pronostico(netas, clasif, op)
    g = res.metricas.set_index('modelo')
    G = res.ganador
    pct = f'{g.loc[G, "precision_total_pct"]:.1f}'.replace('.', ',')
    tuerqui(f'Probé <b>{len(g)}</b> modelos con tus meses pasados y el más acertado fue <b>{G}</b>: '
            f'acierta el <b>{pct} %</b> de la demanda total del mes.')

    k1, k2, k3, k4 = st.columns(4)
    tarjeta(k1, 'Modelo elegido', G, DESCRIPCION_MODELOS.get(G, ''))
    tarjeta(k2, 'Precisión del total mensual', f'{g.loc[G, "precision_total_pct"]:.1f} %'.replace('.', ','), f'Prueba {res.meses_prueba[0]} a {res.meses_prueba[-1]}')
    tarjeta(k3, f'Precisión del total ({min(hz, len(res.meses_prueba))} meses)', f'{g.loc[G, "precision_periodo_pct"]:.1f} %'.replace('.', ','),
            f'Sesgo {g.loc[G, "sesgo_periodo_pct"]:+.1f} %'.replace('.', ','))
    tarjeta(k4, 'Error por producto', f'RMSE {g.loc[G, "rmse"]:.2f}'.replace('.', ','), f'WAPE {g.loc[G, "wape_pct"]:.0f} % · {len(g)} modelos comparados')

    st.markdown('<div class="bi-h2">Por qué este modelo</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="bi-card"><p style="margin:0 0 8px;font-size:15px;"><b>{res.razon}</b></p><ul style="margin:0;padding-left:20px;line-height:1.7;font-size:15px;">'
                + ''.join(f'<li>{h}</li>' for h in res.hallazgos) + '</ul></div>', unsafe_allow_html=True)

    st.markdown('<div class="bi-h2">Bitácora del pronóstico</div>', unsafe_allow_html=True)
    bitacora_html(res.bitacora)

    g1, g2 = st.columns(2)
    with g1:
        st.markdown('<div class="bi-h2">Error de cada modelo (RMSE)</div>', unsafe_allow_html=True)
        st.caption('Menor es mejor. En rojo, el modelo elegido.')
        m = res.metricas.copy()
        m['tipo'] = np.where(m['modelo'] == G, 'Elegido', 'Otros')
        graf = (alt.Chart(m).mark_bar(cornerRadiusEnd=5).encode(
            x=alt.X('rmse:Q', title='RMSE (unidades por mes y producto)'), y=alt.Y('modelo:N', sort='x', title=None),
            color=alt.Color('tipo:N', scale=alt.Scale(domain=['Elegido', 'Otros'], range=['#A3161A', '#E8A3A5']), legend=None),
            tooltip=[alt.Tooltip('modelo', title='Modelo'), alt.Tooltip('rmse', title='RMSE', format='.3f'),
                     alt.Tooltip('precision_total_pct', title='Precisión del total %', format='.1f')])
            .properties(height=34 * len(m)).configure_view(stroke=None)
            .configure_axis(labelColor='#1F2328', titleColor='#6B6F76', gridColor='#EEE6E6'))
        st.altair_chart(graf, width='stretch')
    with g2:
        st.markdown('<div class="bi-h2">Total real y pronosticado en la prueba</div>', unsafe_allow_html=True)
        otros = [x for x in res.metricas['modelo'] if x != G][:2]
        tp = res.total_prueba[['mes', 'Real', G] + otros].melt('mes', var_name='serie', value_name='unidades')
        dom = ['Real', G] + otros
        graf = (alt.Chart(tp).mark_line(point=True, strokeWidth=2.5).encode(
            x=alt.X('mes:N', title=None, sort=None, axis=alt.Axis(labelAngle=0)), y=alt.Y('unidades:Q', title='Unidades (total)', scale=alt.Scale(zero=False)),
            color=alt.Color('serie:N', scale=alt.Scale(domain=dom, range=['#1F2328', '#A3161A', '#E8A3A5', '#B9BBC0'][:len(dom)]),
                            legend=alt.Legend(title=None, orient='top')),
            strokeDash=alt.condition(alt.datum.serie == 'Real', alt.value([1, 0]), alt.value([5, 4])),
            tooltip=[alt.Tooltip('mes', title='Mes'), alt.Tooltip('serie', title='Serie'), alt.Tooltip('unidades', title='Unidades', format=',.0f')])
            .properties(height=34 * len(res.metricas)).configure_view(stroke=None)
            .configure_axis(labelColor='#1F2328', titleColor='#6B6F76', gridColor='#EEE6E6'))
        st.altair_chart(graf, width='stretch')

    st.markdown('<div class="bi-h2">Comparación completa</div>', unsafe_allow_html=True)
    tab = res.metricas.merge(res.pares[['modelo', 'p_holm', 'decision']], on='modelo', how='left')
    tab['decision'] = tab['decision'].fillna('Mejor')
    tab.insert(1, 'como_funciona', tab['modelo'].map(DESCRIPCION_MODELOS))
    cols = ['modelo', 'como_funciona', 'rmse', 'mae', 'mase', 'wape_pct', 'precision_total_pct', 'precision_periodo_pct'] + \
           (['precision_valor_pct'] if 'precision_valor_pct' in tab else []) + ['p_holm', 'decision']
    st.dataframe(tab[cols], hide_index=True, width='stretch', column_config={
        'modelo': 'Modelo', 'como_funciona': st.column_config.TextColumn('Cómo funciona', width='large'),
        'rmse': st.column_config.NumberColumn('RMSE', format='%.3f'), 'mae': st.column_config.NumberColumn('MAE', format='%.3f'),
        'mase': st.column_config.NumberColumn('MASE', format='%.2f'), 'wape_pct': st.column_config.NumberColumn('WAPE %', format='%.1f'),
        'precision_total_pct': st.column_config.NumberColumn('Precisión total mes %', format='%.1f'),
        'precision_periodo_pct': st.column_config.NumberColumn('Precisión periodo %', format='%.1f'),
        'precision_valor_pct': st.column_config.NumberColumn('Precisión valor %', format='%.1f'),
        'p_holm': st.column_config.NumberColumn('p (Holm)', format='%.4f'), 'decision': 'Frente al mejor'})
    st.caption('RMSE y MAE: error medio por producto y mes. MASE < 1: mejor que repetir el mes anterior. WAPE: error absoluto sobre lo vendido. '
               'Precisión del total: qué tanto se acierta la suma de todos los productos. '
               + (f'Friedman p = {res.friedman_p:.2g}: los modelos difieren.' if res.friedman_p is not None else ''))

    c1, c2 = st.columns(2)
    with c1:
        if len(res.por_clase):
            st.markdown('<div class="bi-h2">Precisión por clase ABC</div>', unsafe_allow_html=True)
            st.dataframe(res.por_clase, hide_index=True, width='stretch', column_config={
                'clase': 'Clase', 'productos': 'Productos', 'wape_pct': st.column_config.NumberColumn('WAPE %', format='%.1f'),
                'precision_total_pct': st.column_config.NumberColumn('Precisión del total %', format='%.1f')})
    with c2:
        if res.por_familia is not None and len(res.por_familia):
            st.markdown('<div class="bi-h2">Precisión por familia</div>', unsafe_allow_html=True)
            st.dataframe(res.por_familia.head(12), hide_index=True, width='stretch', column_config={
                'familia': 'Familia', 'productos': 'Productos',
                'precision_total_pct': st.column_config.ProgressColumn('Precisión del total %', format='%.1f', min_value=0, max_value=100)})

    st.markdown(f'<div class="bi-h2">Pronóstico: {res.futuro["mes"].iloc[0]} a {res.futuro["mes"].iloc[-1]}</div>', unsafe_allow_html=True)
    hist = pd.DataFrame({'mes': netas.matriz.index.astype(str), 'unidades': netas.matriz.sum(1).values, 'serie': 'Ventas reales'})
    fut = res.futuro.assign(serie=f'Pronóstico ({G})')
    puente = pd.DataFrame({'mes': [hist['mes'].iloc[-1]], 'unidades': [hist['unidades'].iloc[-1]], 'serie': [f'Pronóstico ({G})']})
    serie = pd.concat([hist, puente, fut])
    graf = (alt.Chart(serie).mark_line(point=True, strokeWidth=2.5).encode(
        x=alt.X('mes:N', title=None, sort=None, axis=alt.Axis(labelAngle=-45 if len(hist) > 14 else 0)),
        y=alt.Y('unidades:Q', title='Unidades por mes'),
        color=alt.Color('serie:N', scale=alt.Scale(domain=['Ventas reales', f'Pronóstico ({G})'], range=['#1F2328', '#A3161A']), legend=alt.Legend(title=None, orient='top')),
        strokeDash=alt.condition(alt.datum.serie == 'Ventas reales', alt.value([1, 0]), alt.value([6, 5])),
        tooltip=[alt.Tooltip('mes', title='Mes'), alt.Tooltip('serie', title='Serie'), alt.Tooltip('unidades', title='Unidades', format=',.0f')])
        .properties(height=280).configure_view(stroke=None).configure_axis(labelColor='#1F2328', titleColor='#6B6F76', gridColor='#EEE6E6'))
    st.altair_chart(graf, width='stretch')
    top = res.pronostico.merge(clasif.tabla[[c for c in ('producto', 'descripcion', 'familia', 'clase_abc', 'patron') if c in clasif.tabla]],
                               on='producto', how='left').sort_values('pronostico_periodo', ascending=False)
    st.caption(f'Productos con mayor demanda esperada en los próximos {hz} meses:')
    st.dataframe(top.head(15), hide_index=True, width='stretch', column_config={
        'producto': 'Producto', 'descripcion': 'Descripción', 'familia': 'Familia', 'clase_abc': 'ABC', 'patron': 'Patrón',
        'pronostico_mensual': st.column_config.NumberColumn('Por mes', format='%.1f'),
        'pronostico_periodo': st.column_config.NumberColumn(f'Próximos {hz} meses', format='%.1f')})
    b1, b2, _ = st.columns([1, 1, 2])
    b1.download_button('Pronóstico por producto (CSV)', top.to_csv(index=False).encode('utf-8-sig'), file_name='pronostico.csv', mime='text/csv')
    b2.download_button('Comparación de modelos (CSV)', tab.to_csv(index=False).encode('utf-8-sig'), file_name='comparacion_modelos.csv', mime='text/csv')

    n1, n2, _ = st.columns([1, 2, 2])
    if n1.button('← Volver a la clasificación'):
        ir(4)
    if n2.button('Confirmar y continuar a la recomendación →', type='primary'):
        if (ss.get('pron') or {}).get('opciones') != op:
            ss.pop('reco', None)
        ss['pron'] = {'opciones': op, 'ganador': G, 'resumen': res.metricas.set_index('modelo').loc[G].to_dict()}
        ir(6)


# ================================================================== MÓDULO 6 · RECOMENDACIÓN
def resultado_pron(netas, clasif):
    return calcular_pronostico(netas, clasif, ss['pron']['opciones'])


def calcular_recomendacion(netas, clasif, ganador, op, existencias):
    clave = json.dumps([clave_pron(ss['pron']['opciones']), op, None if existencias is None else existencias.round(3).to_dict()],
                       sort_keys=True, default=str)
    cache = ss.setdefault('rec_cache', {})
    if clave not in cache:
        with st.spinner('Validando con meses ya vendidos y calculando la lista de compras…'):
            if op['metodo'] == 'auto':
                metodo, comp, razon = elegir_metodo(netas.matriz, ganador, op['nivel'], op['horizonte'])
            else:
                metodo, comp, razon = op['metodo'], pd.DataFrame(), f'Método elegido por el usuario: {op["metodo"]}.'
            res = recomendar_compras(netas.matriz, netas.catalogo, clasif.tabla, metodo, op['nivel'], op['horizonte'],
                                     existencias=existencias, inicio=op['inicio'], moneda=op['moneda'])
        cache.clear()
        cache[clave] = (res, comp, razon)
    return cache[clave]


def excel_compras(res, resumen_txt):
    import io
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine='openpyxl') as xw:
        res.lista[res.lista['cantidad_a_comprar'] > 0].to_excel(xw, sheet_name='Lista de compras', index=False)
        pd.DataFrame({'Indicador': list(resumen_txt), 'Valor': list(resumen_txt.values())}).to_excel(xw, sheet_name='Resumen', index=False)
        res.validacion.to_excel(xw, sheet_name='Validación', index=False)
        if res.por_familia is not None:
            res.por_familia.to_excel(xw, sheet_name='Por familia', index=False)
    return buf.getvalue()


def modulo_6():
    if not ss.get('pron'):
        msg('Primero confirma el pronóstico en el módulo 5.', 'av')
        if st.button('← Ir al módulo 5'):
            ir(5)
        st.stop()
    import altair as alt
    netas = resultado_netas()
    clasif = resultado_clasif(netas)
    pron = resultado_pron(netas, clasif)
    ganador, h = pron.ganador, ss['pron']['opciones']['horizonte']
    previo = (ss.get('reco') or {}).get('opciones', {})
    tiene_costo = 'costo_unitario' in netas.catalogo

    st.markdown('<div class="bi-h2">Recomendación de compras</div>', unsafe_allow_html=True)
    st.caption(f'Para cada producto: cuánto conviene tener en bodega para cubrir los próximos {h} meses con el nivel de servicio elegido, '
               'cuánto comprar y cuánto cuesta.')
    o1, o2, o3, o4 = st.columns(4)
    nivel = o1.slider('Nivel de servicio (%)', 80, 99, int(previo.get('nivel', 0.95) * 100), key='rc_nivel',
                      help='Probabilidad de que el inventario alcance para la demanda del periodo. Más servicio exige más inventario.') / 100
    metodos = ['auto'] + list(pron.metricas['modelo'])
    metodo = o2.selectbox('Método', metodos, index=metodos.index(previo.get('metodo', 'auto')) if previo.get('metodo', 'auto') in metodos else 0,
                          key='rc_met', format_func=lambda m: f'Automático ({ganador} o LightGBM)' if m == 'auto' else m)
    prox = [str(netas.matriz.index[-1] + i) for i in range(1, 7)]
    inicio = o3.selectbox('Primer mes del periodo', prox, index=prox.index(previo['inicio']) if previo.get('inicio') in prox else 0, key='rc_ini')
    moneda = o4.text_input('Moneda', previo.get('moneda', 'COP'), key='rc_mon', max_chars=5)

    existencias = None
    if 'existencia' in netas.catalogo and netas.catalogo['existencia'].notna().any():
        existencias = netas.catalogo.set_index('producto')['existencia']
        msg(f'✓ Se usan las existencias del archivo ({miles(existencias.notna().sum())} productos): la salida es la cantidad a comprar.', 'ok')
    else:
        with st.expander('¿Tienes las existencias actuales? Súbelas para calcular la cantidad exacta a comprar'):
            st.caption('Un CSV o Excel con dos columnas: código del producto y existencia (cantidad en bodega).')
            fx = st.file_uploader('Archivo de existencias', type=['csv', 'xlsx'], key='rc_exist', label_visibility='collapsed')
            if fx is not None:
                try:
                    lx = leer_archivo(fx.getvalue(), fx.name)
                    existencias = leer_existencias(lx.df)
                    cruzan = existencias.index.isin(netas.matriz.columns).sum()
                    msg(f'✓ {miles(len(existencias))} productos leídos; {miles(cruzan)} coinciden con las ventas.', 'ok' if cruzan else 'err')
                    if not cruzan:
                        existencias = None
                except Exception as e:  # noqa: BLE001
                    msg(f'No se pudo leer el archivo de existencias: {e}', 'err')
    op = {'nivel': nivel, 'metodo': metodo, 'inicio': inicio, 'moneda': moneda.strip() or 'COP', 'horizonte': h}
    res, comp, razon = calcular_recomendacion(netas, clasif, ganador, op, existencias)
    R = res.resumen
    mon = op['moneda']
    tuerqui(f'Esta es tu lista para <b>{R["periodo"]}</b>: <b>{miles(R["productos_a_comprar"])}</b> productos y '
            f'<b>{miles(R["unidades_a_comprar"])}</b> unidades. Empieza por la prioridad alta'
            + ('.' if R['con_existencias'] else ' y resta lo que ya tengas en bodega.'))

    k1, k2, k3, k4 = st.columns(4)
    tarjeta(k1, 'Productos a comprar', miles(R['productos_a_comprar']), f'Periodo {R["periodo"]}')
    tarjeta(k2, 'Unidades', miles(R['unidades_a_comprar']), 'Cantidad a comprar' if R['con_existencias'] else 'Nivel a tener en bodega')
    inv_txt = '—' if R['inversion'] is None else (f'{mon} {miles(R["inversion"] / 1e6)} M' if R['inversion'] >= 1e7 else f'{mon} {miles(R["inversion"])}')
    tarjeta(k3, 'Inversión estimada', inv_txt,
            'A costo unitario mediano' if R['inversion'] is not None else 'El archivo no trae costo')
    tarjeta(k4, 'Cobertura validada', f'{R["cobertura_validada"]:.1f} %'.replace('.', ',') if R['cobertura_validada'] is not None else '—',
            f'{R["atendidas_validadas"]:.1f} % de las unidades atendidas'.replace('.', ',') if R['atendidas_validadas'] is not None else 'Historia insuficiente')

    st.markdown('<div class="bi-h2">Qué hacer este periodo</div>', unsafe_allow_html=True)
    pasos = ''.join(f'<div style="display:flex;gap:12px;align-items:flex-start;padding:12px 14px;background:var(--rojo-tenue);border:1px solid var(--rojo-suave);'
                    f'border-radius:14px;"><span style="flex:none;width:28px;height:28px;border-radius:50%;background:var(--rojo);color:#fff;font-weight:700;'
                    f'display:grid;place-items:center;font-size:14px;">{i}</span><span style="font-size:15px;line-height:1.5;">{a}</span></div>'
                    for i, a in enumerate(res.acciones, 1))
    st.markdown(f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;">{pasos}</div>', unsafe_allow_html=True)

    st.markdown('<div class="bi-h2">Método de recomendación</div>', unsafe_allow_html=True)
    msg(f'<b>{R["metodo"]}</b> · {razon}', 'ok')
    if len(comp) > 1:
        st.dataframe(comp.drop(columns='puntaje'), hide_index=True, width='stretch', column_config={
            'metodo': 'Método', 'cobertura_pct': st.column_config.NumberColumn('Cobertura %', format='%.1f'),
            'unidades_atendidas_pct': st.column_config.NumberColumn('Unidades atendidas %', format='%.1f'),
            'inventario_sobre_demanda': st.column_config.NumberColumn('Inventario / demanda', format='%.2f')})

    st.markdown('<div class="bi-h2">Bitácora de la recomendación</div>', unsafe_allow_html=True)
    bitacora_html(res.bitacora)

    v1, v2 = st.columns(2)
    with v1:
        st.markdown('<div class="bi-h2">Validación con meses ya vendidos</div>', unsafe_allow_html=True)
        st.caption('Se corta la historia en el pasado, se recomienda y se compara con lo que de verdad se vendió.')
        st.dataframe(res.validacion, hide_index=True, width='stretch', column_config={
            'periodo': 'Periodo', 'productos': 'Productos', 'cobertura_pct': st.column_config.NumberColumn('Cobertura %', format='%.1f'),
            'unidades_atendidas_pct': st.column_config.NumberColumn('Unidades atendidas %', format='%.1f'),
            'unidades_recomendadas': st.column_config.NumberColumn('Recomendado', format='%d'),
            'unidades_reales': st.column_config.NumberColumn('Vendido', format='%.0f'),
            'inventario_sobre_demanda': st.column_config.NumberColumn('Inventario / demanda', format='%.2f')})
    with v2:
        st.markdown('<div class="bi-h2">Cuánto cuesta más servicio</div>', unsafe_allow_html=True)
        if len(res.sensibilidad):
            sb = res.sensibilidad.melt('nivel_pct', ['cobertura_pct', 'unidades_atendidas_pct'], 'medida', 'pct')
            sb['medida'] = sb['medida'].map({'cobertura_pct': 'Cobertura de productos', 'unidades_atendidas_pct': 'Unidades atendidas'})
            graf = (alt.Chart(sb).mark_line(point=True, strokeWidth=2.5).encode(
                x=alt.X('nivel_pct:O', title='Nivel de servicio (%)', axis=alt.Axis(labelAngle=0)), y=alt.Y('pct:Q', title='%', scale=alt.Scale(zero=False)),
                color=alt.Color('medida:N', scale=alt.Scale(range=['#A3161A', '#1F2328']), legend=alt.Legend(title=None, orient='top')),
                tooltip=[alt.Tooltip('nivel_pct', title='Nivel %'), alt.Tooltip('medida', title='Medida'), alt.Tooltip('pct', title='%', format='.1f')])
                .properties(height=230).configure_view(stroke=None).configure_axis(labelColor='#1F2328', titleColor='#6B6F76', gridColor='#EEE6E6'))
            st.altair_chart(graf, width='stretch')
            s = res.sensibilidad.set_index('nivel_pct')
            st.caption('Inventario sobre demanda media: ' + ' · '.join(f'{i} % → {s.loc[i, "inventario_sobre_demanda"]:.2f}×'.replace('.', ',') for i in s.index))

    f1, f2 = st.columns([3, 2])
    campo = 'inversion' if tiene_costo else 'unidades'
    with f1:
        if res.por_familia is not None and len(res.por_familia):
            st.markdown('<div class="bi-h2">' + ('Inversión' if tiene_costo else 'Unidades') + ' por familia</div>', unsafe_allow_html=True)
            pf = res.por_familia.copy()
            pf['valor'] = pf[campo] / (1e6 if tiene_costo else 1)
            graf = (alt.Chart(pf).mark_bar(cornerRadiusEnd=5, color='#A3161A').encode(
                x=alt.X('valor:Q', title=f'Millones de {mon}' if tiene_costo else 'Unidades'), y=alt.Y('familia:N', sort='-x', title=None),
                tooltip=[alt.Tooltip('familia', title='Familia'), alt.Tooltip('productos', title='Productos'),
                         alt.Tooltip('unidades', title='Unidades', format=',.0f'), alt.Tooltip('valor', title='Valor', format=',.1f')])
                .properties(height=max(160, 24 * len(pf))).configure_view(stroke=None)
                .configure_axis(labelColor='#1F2328', titleColor='#6B6F76', gridColor='#EEE6E6', labelLimit=260))
            st.altair_chart(graf, width='stretch')
    with f2:
        if res.por_clase is not None and len(res.por_clase):
            st.markdown('<div class="bi-h2">Por prioridad</div>', unsafe_allow_html=True)
            pc = res.por_clase.copy()
            pc['clase_abc'] = pc['clase_abc'].map({'A': 'A · Alta', 'B': 'B · Media', 'C': 'C · Baja'})
            if tiene_costo:
                pc['inversion'] = pc['inversion'] / 1e6
            st.dataframe(pc, hide_index=True, width='stretch', column_config={
                'clase_abc': 'Clase', 'productos': 'Productos', 'unidades': st.column_config.NumberColumn('Unidades', format='%.0f'),
                'inversion': st.column_config.NumberColumn(f'Inversión (M {mon})', format='%.1f'),
                'participacion_pct': st.column_config.ProgressColumn('% del total', format='%.1f', min_value=0, max_value=100)})

    st.markdown('<div class="bi-h2">Lista de compras</div>', unsafe_allow_html=True)
    L = res.lista
    g1, g2, g3, g4 = st.columns([1, 1, 2, 1])
    fc = g1.multiselect('Prioridad', ['Alta', 'Media', 'Baja'], key='rc_fc', placeholder='Todas') if 'prioridad' in L else []
    fams = sorted(L['familia'].dropna().unique()) if 'familia' in L else []
    ff = g2.multiselect('Familia', fams, key='rc_ff', placeholder='Todas') if fams else []
    q = g3.text_input('Buscar', key='rc_q', placeholder='Código o descripción')
    solo = g4.toggle('Solo con compra', True, key='rc_solo')
    t = L
    if solo:
        t = t[t['cantidad_a_comprar'] > 0]
    if fc:
        t = t[t['prioridad'].isin(fc)]
    if ff:
        t = t[t['familia'].isin(ff)]
    if q:
        texto = t['producto'].astype(str) + ' ' + (t['descripcion'].astype(str) if 'descripcion' in t else '')
        t = t[texto.str.contains(q, case=False, regex=False)]
    cols = [c for c in ('prioridad', 'producto', 'descripcion', 'familia', 'patron', 'ventas_ultimo_periodo', 'pronostico_periodo',
                        'nivel_recomendado', 'existencia', 'cantidad_a_comprar', 'unidad', 'costo_unitario', 'costo_estimado') if c in t]
    st.dataframe(t[cols].head(1000), hide_index=True, width='stretch', column_config={
        'prioridad': 'Prioridad', 'producto': 'Producto', 'descripcion': 'Descripción', 'familia': 'Familia', 'patron': 'Patrón',
        'ventas_ultimo_periodo': st.column_config.NumberColumn(f'Vendido últimos {h} meses', format='%.0f'),
        'pronostico_periodo': st.column_config.NumberColumn('Pronóstico', format='%.1f'),
        'nivel_recomendado': st.column_config.NumberColumn('Nivel a tener', format='%d'),
        'existencia': st.column_config.NumberColumn('Existencia', format='%.0f'),
        'cantidad_a_comprar': st.column_config.NumberColumn('Comprar', format='%d'), 'unidad': 'Unidad',
        'costo_unitario': st.column_config.NumberColumn('Costo unitario', format='%.0f'),
        'costo_estimado': st.column_config.NumberColumn(f'Costo estimado ({mon})', format='%.0f')})
    tot_u = t['cantidad_a_comprar'].sum()
    st.caption(f'{miles(len(t))} productos · {miles(tot_u)} unidades' +
               (f' · {mon} {miles(t["costo_estimado"].sum())}' if 'costo_estimado' in t else '') + ' con los filtros.')
    resumen_txt = {'Periodo': R['periodo'], 'Método': R['metodo'], 'Nivel de servicio': f'{nivel:.0%}',
                   'Productos a comprar': R['productos_a_comprar'], 'Unidades': R['unidades_a_comprar'],
                   'Inversión estimada': R['inversion'], 'Moneda': mon, 'Con existencias': 'Sí' if R['con_existencias'] else 'No (nivel a tener)',
                   'Cobertura validada %': R['cobertura_validada'], 'Unidades atendidas validadas %': R['atendidas_validadas']}
    b1, b2, _ = st.columns([1, 1, 2])
    b1.download_button('Lista de compras (Excel)', excel_compras(res, resumen_txt), file_name='lista_de_compras.xlsx',
                       mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', type='primary')
    b2.download_button('Lista completa (CSV)', L.to_csv(index=False).encode('utf-8-sig'), file_name='recomendacion.csv', mime='text/csv')

    n1, n2, _ = st.columns([1, 2, 2])
    if n1.button('← Volver al pronóstico'):
        ir(5)
    if n2.button('Confirmar y ver los resultados →', type='primary'):
        ss['reco'] = {'opciones': op, 'resumen': R, 'existencias': existencias}
        ir(7)


# ================================================================== MÓDULO 7 · RESULTADOS
def excel_completo(partes):
    import io
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine='openpyxl') as xw:
        for hoja, df in partes.items():
            if df is not None and len(df):
                df.to_excel(xw, sheet_name=hoja[:31], index=False)
    return buf.getvalue()


def grafico(ch, alto):
    return (ch.properties(height=alto).configure_view(stroke=None)
            .configure_axis(labelColor='#1F2328', titleColor='#6B6F76', gridColor='#EEE6E6', labelLimit=240))


def modulo_7():
    if not ss.get('reco'):
        msg('Primero confirma la recomendación en el módulo 6.', 'av')
        if st.button('← Ir al módulo 6'):
            ir(6)
        st.stop()
    import altair as alt
    cfg = ss['config']
    limpio = resultado_limpieza()
    netas = resultado_netas()
    clasif = resultado_clasif(netas)
    pron = resultado_pron(netas, clasif)
    op = ss['reco']['opciones']
    res, comp, razon = calcular_recomendacion(netas, clasif, pron.ganador, op, ss['reco'].get('existencias'))
    RN, RC, R = netas.resumen, clasif.resumen, res.resumen
    G = pron.ganador
    g = pron.metricas.set_index('modelo')
    mon = op['moneda']
    tiene_costo = 'costo_unitario' in netas.catalogo
    accion = 'comprar' if R['con_existencias'] else 'tener en bodega'

    st.markdown(f'<p class="bi-eyebrow" style="margin-top:6px;">Resultados · {cfg["nombre"]}</p>', unsafe_allow_html=True)
    frase = (f'Entre {RN["desde"]} y {RN["hasta"]} se vendieron <b>{miles(RN["unidades"])}</b> unidades de <b>{miles(RN["productos"])}</b> productos. '
             f'Para {R["periodo"]} se recomienda {accion} <b>{miles(R["unidades_a_comprar"])}</b> unidades de '
             f'<b>{miles(R["productos_a_comprar"])}</b> productos'
             + ((f', con un costo estimado de <b>{mon} {miles(R["inversion"] / 1e6)} millones</b>.' if R['inversion'] >= 1e7
                 else f', con un costo estimado de <b>{mon} {miles(R["inversion"])}</b>.') if R['inversion'] else '.'))
    st.markdown(f'<p style="font-size:18px;line-height:1.6;max-width:85ch;margin:4px 0 14px;">{frase}</p>', unsafe_allow_html=True)

    tuerqui('¡Listo! Aquí está todo en una sola página. Descarga el informe en Excel al final y compártelo con quien hace las compras.')
    c = st.columns(6)
    tarjeta(c[0], 'Unidades vendidas', miles(RN['unidades']), f'{RN["meses"]} meses')
    tarjeta(c[1], 'Valor a costo', dinero(RN['valor_costo']) if RN.get('valor_costo') else '—', mon if RN.get('valor_costo') else 'Sin costo')
    tarjeta(c[2], 'Precisión del pronóstico', f'{g.loc[G, "precision_total_pct"]:.1f} %'.replace('.', ','), f'Demanda total · {G}')
    tarjeta(c[3], 'Unidades a ' + ('comprar' if R['con_existencias'] else 'tener'), miles(R['unidades_a_comprar']), R['periodo'])
    tarjeta(c[4], 'Inversión', dinero(R['inversion']) if R['inversion'] else '—', f'{mon} · servicio {op["nivel"]:.0%}')
    tarjeta(c[5], 'Cobertura validada', f'{R["cobertura_validada"]:.1f} %'.replace('.', ',') if R['cobertura_validada'] is not None else '—',
            'Con meses ya vendidos')

    st.markdown('<div class="bi-h2">Qué hacer este periodo</div>', unsafe_allow_html=True)
    pasos = ''.join(f'<div style="display:flex;gap:12px;align-items:flex-start;padding:12px 14px;background:var(--rojo-tenue);border:1px solid var(--rojo-suave);'
                    f'border-radius:14px;"><span style="flex:none;width:28px;height:28px;border-radius:50%;background:var(--rojo);color:#fff;font-weight:700;'
                    f'display:grid;place-items:center;font-size:14px;">{i}</span><span style="font-size:15px;line-height:1.5;">{a}</span></div>'
                    for i, a in enumerate(res.acciones, 1))
    st.markdown(f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;">{pasos}</div>', unsafe_allow_html=True)

    st.markdown('<div class="bi-h2">Comportamiento de la demanda</div>', unsafe_allow_html=True)
    a1, a2 = st.columns(2)
    with a1:
        st.markdown('**Ventas mensuales y pronóstico**')
        hist = pd.DataFrame({'mes': netas.matriz.index.astype(str), 'unidades': netas.matriz.sum(1).values, 'serie': 'Ventas reales'})
        mens = R['unidades_pronosticadas'] / op['horizonte']
        ini = pd.Period(op['inicio'], 'M')
        fut = pd.DataFrame({'mes': [str(ini + i) for i in range(op['horizonte'])], 'unidades': [mens] * op['horizonte'], 'serie': 'Pronóstico'})
        puente = pd.DataFrame({'mes': [hist['mes'].iloc[-1]], 'unidades': [hist['unidades'].iloc[-1]], 'serie': ['Pronóstico']})
        d = pd.concat([hist, puente, fut])
        st.altair_chart(grafico(alt.Chart(d).mark_line(point=True, strokeWidth=2.5).encode(
            x=alt.X('mes:N', title=None, sort=None, axis=alt.Axis(labelAngle=-45 if len(d) > 14 else 0)),
            y=alt.Y('unidades:Q', title='Unidades'),
            color=alt.Color('serie:N', scale=alt.Scale(domain=['Ventas reales', 'Pronóstico'], range=['#1F2328', '#A3161A']),
                            legend=alt.Legend(title=None, orient='top')),
            strokeDash=alt.condition(alt.datum.serie == 'Ventas reales', alt.value([1, 0]), alt.value([6, 5])),
            tooltip=[alt.Tooltip('mes', title='Mes'), alt.Tooltip('serie', title='Serie'), alt.Tooltip('unidades', title='Unidades', format=',.0f')]), 260),
            width='stretch')
        st.caption(f'Pronóstico: promedio mensual del periodo con {R["metodo"]}.')
    with a2:
        campo = 'valor' if RC['base_abc'] == 'valor' else 'unidades'
        st.markdown('**' + ('Valor vendido' if campo == 'valor' else 'Unidades vendidas') + ' por familia**')
        if clasif.familias is not None and len(clasif.familias) > 1:
            f = clasif.familias.head(12).copy()
            f['v'] = f[campo] / (1e6 if campo == 'valor' else 1)
            st.altair_chart(grafico(alt.Chart(f).mark_bar(cornerRadiusEnd=5).encode(
                x=alt.X('v:Q', title=f'Millones de {mon}' if campo == 'valor' else 'Unidades'), y=alt.Y('familia:N', sort='-x', title=None),
                color=alt.condition(alt.datum.familia == f['familia'].iloc[0], alt.value('#A3161A'), alt.value('#E8A3A5')),
                tooltip=[alt.Tooltip('familia', title='Familia'), alt.Tooltip('productos', title='Productos'),
                         alt.Tooltip('participacion_pct', title='%', format='.1f')]), max(260, 24 * len(f))), width='stretch')
        else:
            msg('El archivo no tiene descripción ni categoría para agrupar por familia.', 'av')

    b1, b2 = st.columns(2)
    with b1:
        st.markdown('**Productos por clase ABC y patrón de demanda**')
        tabla_calor(pd.DataFrame(RC['abc_sbc']).reindex(index=list('ABC'), columns=['Suave', 'Errática', 'Intermitente', 'Irregular']).fillna(0).astype(int), 'Clase')
        st.caption(f'Pareto: el 20 % de los productos aporta el {RC["pareto_20"]:.1f} %. '.replace('.', ',', 1)
                   + f'Tendencia {RC["tendencia"]}.')
    with b2:
        st.markdown('**' + ('Inversión' if tiene_costo else 'Unidades') + ' recomendada por familia**')
        if res.por_familia is not None and len(res.por_familia):
            pf = res.por_familia.head(12).copy()
            cp = 'inversion' if tiene_costo else 'unidades'
            pf['v'] = pf[cp] / (1e6 if tiene_costo else 1)
            st.altair_chart(grafico(alt.Chart(pf).mark_bar(cornerRadiusEnd=5).encode(
                x=alt.X('v:Q', title=f'Millones de {mon}' if tiene_costo else 'Unidades'), y=alt.Y('familia:N', sort='-x', title=None),
                color=alt.condition(alt.datum.familia == pf['familia'].iloc[0], alt.value('#A3161A'), alt.value('#E8A3A5')),
                tooltip=[alt.Tooltip('familia', title='Familia'), alt.Tooltip('productos', title='Productos'),
                         alt.Tooltip('unidades', title='Unidades', format=',.0f')]), max(260, 24 * len(pf))), width='stretch')

    st.markdown('<div class="bi-h2">Qué tan confiable es</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('**Error de cada modelo (RMSE, menor es mejor)**')
        m = pron.metricas.copy()
        st.altair_chart(grafico(alt.Chart(m).mark_bar(cornerRadiusEnd=5).encode(
            x=alt.X('rmse:Q', title='RMSE'), y=alt.Y('modelo:N', sort='x', title=None),
            color=alt.condition(alt.datum.modelo == G, alt.value('#A3161A'), alt.value('#E8A3A5')),
            tooltip=[alt.Tooltip('modelo', title='Modelo'), alt.Tooltip('rmse', title='RMSE', format='.3f'),
                     alt.Tooltip('precision_total_pct', title='Precisión del total %', format='.1f')]), 30 * len(m)), width='stretch')
    with c2:
        st.markdown('**Validación de la recomendación con meses ya vendidos**')
        st.dataframe(res.validacion[['periodo', 'cobertura_pct', 'unidades_atendidas_pct', 'inventario_sobre_demanda']], hide_index=True, width='stretch',
                     column_config={'periodo': 'Periodo', 'cobertura_pct': st.column_config.ProgressColumn('Cobertura %', format='%.1f', min_value=0, max_value=100),
                                    'unidades_atendidas_pct': st.column_config.ProgressColumn('Unidades atendidas %', format='%.1f', min_value=0, max_value=100),
                                    'inventario_sobre_demanda': st.column_config.NumberColumn('Inventario / demanda', format='%.2f')})
        st.caption(razon)

    st.markdown(f'<div class="bi-h2">Lista de compras prioritaria · {R["periodo"]}</div>', unsafe_allow_html=True)
    L = res.lista[res.lista['cantidad_a_comprar'] > 0]
    cols = [x for x in ('prioridad', 'producto', 'descripcion', 'familia', 'pronostico_periodo', 'nivel_recomendado', 'existencia',
                        'cantidad_a_comprar', 'costo_estimado') if x in L]
    st.dataframe(L[cols].head(25), hide_index=True, width='stretch', column_config={
        'prioridad': 'Prioridad', 'producto': 'Producto', 'descripcion': 'Descripción', 'familia': 'Familia',
        'pronostico_periodo': st.column_config.NumberColumn('Pronóstico', format='%.1f'),
        'nivel_recomendado': st.column_config.NumberColumn('Nivel a tener', format='%d'),
        'existencia': st.column_config.NumberColumn('Existencia', format='%.0f'),
        'cantidad_a_comprar': st.column_config.NumberColumn('Comprar', format='%d'),
        'costo_estimado': st.column_config.NumberColumn(f'Costo ({mon})', format='%.0f')})
    st.caption(f'Los 25 primeros de {miles(len(L))}. La lista completa, con filtros, está en el módulo 6 y en la descarga.')

    st.markdown('<div class="bi-h2">Trazabilidad del proceso</div>', unsafe_allow_html=True)
    traza = [
        ('Carga y mapeo', f'{cfg["nombre"]} · {miles(cfg["resumen"].get("filas", 0))} filas · {len(cfg["mapeo"])} columnas asignadas'),
        ('Limpieza', f'{miles(limpio.resumen["filas_limpias"])} filas limpias · ' + (f'{len(limpio.seudonimos)} columna personal seudonimizada' if len(limpio.seudonimos) == 1 else f'{len(limpio.seudonimos)} columnas personales seudonimizadas')),
        ('Ventas netas', f'{RN["meses"]} meses · {miles(RN["productos"])} productos · ' + (f'meses excluidos: {", ".join(RN["meses_excluidos"])}' if RN['meses_excluidos'] else 'sin meses excluidos')),
        ('Clasificación', f'A {RC["abc"]["A"]} · B {RC["abc"]["B"]} · C {RC["abc"]["C"]} · {RC["dificil_pct"]:.1f} % demanda difícil'.replace('.', ',')),
        ('Pronóstico', f'{G} entre {len(pron.metricas)} modelos · prueba {pron.meses_prueba[0]} a {pron.meses_prueba[-1]}'),
        ('Recomendación', f'{R["metodo"]} · servicio {op["nivel"]:.0%} · {miles(R["productos_a_comprar"])} productos'),
    ]
    st.markdown('<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px;">' + ''.join(
        f'<div class="bi-card"><div class="k">{i} · {t}</div><div class="n" style="font-size:13px;margin-top:6px;">{d}</div></div>'
        for i, (t, d) in enumerate(traza, 1)) + '</div>', unsafe_allow_html=True)

    bit = pd.DataFrame(limpio.bitacora + netas.bitacora + clasif.bitacora + pron.bitacora + res.bitacora)
    with st.expander('Ver la bitácora completa del proceso'):
        bitacora_html(bit.to_dict('records'))

    serie = netas.matriz.copy()
    serie.index = serie.index.astype(str)
    resumen = pd.DataFrame({'Indicador': ['Archivo', 'Periodo analizado', 'Meses', 'Productos', 'Unidades vendidas', f'Valor a costo ({mon})',
                                          'Modelo de pronóstico', 'Precisión del total %', 'Método de recomendación', 'Nivel de servicio',
                                          'Periodo recomendado', 'Productos con recomendación', 'Unidades', f'Inversión ({mon})', 'Cobertura validada %'],
                            'Valor': [cfg['nombre'], f'{RN["desde"]} a {RN["hasta"]}', RN['meses'], RN['productos'], round(RN['unidades']),
                                      round(RN['valor_costo']) if RN.get('valor_costo') else None, G, round(g.loc[G, 'precision_total_pct'], 1),
                                      R['metodo'], f'{op["nivel"]:.0%}', R['periodo'], R['productos_a_comprar'], round(R['unidades_a_comprar']),
                                      round(R['inversion']) if R['inversion'] else None,
                                      round(R['cobertura_validada'], 1) if R['cobertura_validada'] is not None else None]})
    partes = {'Resumen': resumen, 'Lista de compras': L, 'Clasificación': clasif.tabla, 'Pronóstico': pron.pronostico,
              'Comparación de modelos': pron.metricas, 'Validación': res.validacion, 'Familias': clasif.familias,
              'Bitácora': bit, 'Serie mensual': serie.reset_index().rename(columns={'index': 'mes'})}
    st.markdown('<div class="bi-h2">Descargas</div>', unsafe_allow_html=True)
    d1, d2, d3 = st.columns([1.3, 1, 1])
    d1.download_button('Informe completo (Excel, 9 hojas)', excel_completo(partes), file_name='informe_bi_repuestos.xlsx',
                       mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', type='primary')
    d2.download_button('Lista de compras (CSV)', L.to_csv(index=False).encode('utf-8-sig'), file_name='lista_de_compras.csv', mime='text/csv')
    if d3.button('Empezar un análisis nuevo'):
        for k in list(ss.keys()):
            if k != 'sal':
                ss.pop(k, None)
        ir(1)

    n1, _ = st.columns([2, 3])
    if n1.button('← Volver a la recomendación'):
        ir(6)


def pendiente(n):
    st.markdown(f'<div class="bi-h2">{n} · {MODULOS[n - 1]}</div>', unsafe_allow_html=True)
    msg('Este módulo es el siguiente en construirse.', 'av')
    if st.button('← Volver al módulo anterior'):
        ir(n - 1)


subir_al_inicio()
try:
    {1: modulo_1, 2: modulo_2, 3: modulo_3, 4: modulo_4, 5: modulo_5, 6: modulo_6, 7: modulo_7}.get(ss['modulo'], lambda: pendiente(ss['modulo']))()
except Exception as e:  # noqa: BLE001  (st.stop y st.rerun no son Exception y siguen funcionando)
    import traceback
    tuerqui('Ups, algo no salió bien en este paso. Revisa en el módulo 1 el formato y las columnas; si sigue pasando, descarga el detalle.')
    msg(f'<b>No se pudo completar este paso.</b> {type(e).__name__}: {e}', 'err')
    st.caption('Revisa en el módulo 1 que el formato y las columnas sean correctos. Si el problema sigue, descarga el detalle y compártelo.')
    st.download_button('Descargar detalle del error', traceback.format_exc().encode('utf-8'), file_name='detalle_error.txt')
    if ss.get('modulo', 1) > 1 and st.button('← Volver al módulo anterior', key='err_volver'):
        ir(ss['modulo'] - 1)
