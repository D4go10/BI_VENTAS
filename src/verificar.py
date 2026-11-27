"""Verificación técnica automatizada de la plataforma: carga de la interfaz (AppTest de Streamlit), ejecución del motor
con los conjuntos públicos de ejemplo y reproducibilidad. Uso: python src/verificar.py"""
import os, sys, json, time
R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')); sys.path.insert(0, R)
from streamlit.testing.v1 import AppTest
from motor.ingesta import leer_archivo, detectar_formato, sugerir_mapeo, detectar_personales
from motor.limpieza import limpiar
from motor.ventas import sugerir_tipos, ventas_netas
from motor.clasificacion import clasificar
from motor.pronostico import pronosticar
from motor.recomendacion import elegir_metodo, recomendar

out = {}
t0 = time.time(); at = AppTest.from_file(os.path.join(R, 'app', 'plataforma.py'), default_timeout=60).run()
out['interfaz'] = {'sin_excepciones': not at.exception, 'carga_s': round(time.time() - t0, 2)}

def correr(ruta):
    l = leer_archivo(ruta, os.path.basename(ruta)); f = detectar_formato(l.df); m = sugerir_mapeo(l.df) if f == 'largo' else {}
    li = limpiar(l.df, {'formato': f, 'mapeo': m, 'personales': detectar_personales(l.df, m)}, {'sal': 'verificacion'})
    tipos = li.df['tipo_movimiento'].unique().tolist() if 'tipo_movimiento' in li.df else []
    v, dv = sugerir_tipos(tipos); n = ventas_netas(li.df, v, dv); c = clasificar(n.matriz, n.catalogo)
    p = pronosticar(n.matriz, c.tabla, n.catalogo); met, _, _ = elegir_metodo(n.matriz, p.ganador)
    r = recomendar(n.matriz, n.catalogo, c.tabla, met)
    return {'productos': int(n.resumen['productos']), 'ganador': p.ganador, 'cobertura': r.resumen.get('cobertura_validada')}

D = os.path.join(R, 'datos')
casos = {'carparts': os.path.join(D, 'ventas_completas.csv'), 'olist': os.path.join(D, 'olist', 'olist_automotivo_largo.csv'),
         'northwind': os.path.join(D, 'pruebas', 'northwind_ventas.csv'), 'adventureworks': os.path.join(D, 'pruebas', 'adventureworks_ventas.xlsx')}
out['motor'] = {k: correr(v) for k, v in casos.items()}
out['reproducible'] = correr(casos['northwind']) == out['motor']['northwind']
json.dump(out, open(os.path.join(R, 'salidas', 'verificacion_plataforma.json'), 'w'), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
