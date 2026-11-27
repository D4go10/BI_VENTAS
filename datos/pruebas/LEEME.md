# Archivos de prueba de la plataforma

Empresas ficticias de ejemplo (no son datos reales de una empresa); sirven solo para probar la plataforma.

| Archivo | Origen | Licencia |
|---|---|---|
| adventureworks_ventas.xlsx | Base AdventureWorks de Microsoft (bicicletas, componentes y accesorios), github.com/microsoft/sql-server-samples | MIT |
| northwind_ventas.csv | Base Northwind (distribuidora de alimentos), github.com/graphql-compose/graphql-compose-examples | MIT |

`preparar_pruebas.py` une las tablas originales (pedidos, detalle y productos) en un solo archivo, como lo exportaría un sistema de ventas.
Datos reales para probar a gran escala: Online Retail (UCI, CC BY 4.0), 541.909 filas:
https://raw.githubusercontent.com/databricks/Spark-The-Definitive-Guide/master/data/retail-data/all/online-retail-dataset.csv
