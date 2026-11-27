"""Arma, a partir de las tablas públicas, archivos como los que exportaría un sistema de ventas."""
import sys, pandas as pd
D, O = sys.argv[1], sys.argv[2]
# AdventureWorks (Microsoft, empresa ficticia de bicicletas y repuestos): Excel con título, como un reporte de ERP
h = pd.read_csv(f'{D}/aw_SalesOrderHeader.csv', sep='\t', header=None, usecols=[0, 2, 7, 10])
h.columns = ['SalesOrderID', 'Fecha pedido', 'Número de orden', 'Cliente']
dt = pd.read_csv(f'{D}/aw_SalesOrderDetail.csv', sep='\t', header=None, usecols=[0, 3, 4, 6])
dt.columns = ['SalesOrderID', 'Cantidad', 'ProductID', 'Precio unitario']
p = pd.read_csv(f'{D}/aw_Product.csv', sep='\t', header=None, usecols=[0, 1, 2, 18], encoding='latin-1')
p.columns = ['ProductID', 'Descripción', 'Código', 'SubcatID']
sc = pd.read_csv(f'{D}/aw_ProductSubcategory.csv', sep='\t', header=None, usecols=[0, 1, 2]); sc.columns = ['SubcatID', 'CatID', 'Subcategoría']
c = pd.read_csv(f'{D}/aw_ProductCategory.csv', sep='\t', header=None, usecols=[0, 1]); c.columns = ['CatID', 'Categoría']
aw = dt.merge(h, on='SalesOrderID').merge(p, on='ProductID').merge(sc, on='SubcatID', how='left').merge(c, on='CatID', how='left')
aw['Fecha pedido'] = pd.to_datetime(aw['Fecha pedido']).dt.strftime('%d/%m/%Y')
aw = aw[['Fecha pedido', 'Número de orden', 'Código', 'Descripción', 'Categoría', 'Subcategoría', 'Cantidad', 'Precio unitario', 'Cliente']]
with pd.ExcelWriter(f'{O}/adventureworks_ventas.xlsx', engine='openpyxl') as xw:
    pd.DataFrame([['Adventure Works Cycles - Reporte de ventas por artículo'], ['Generado desde la base de ejemplo de Microsoft (empresa ficticia)'], ['']]).to_excel(xw, header=False, index=False)
    aw.to_excel(xw, startrow=3, index=False)
print('AW', aw.shape, aw['Fecha pedido'].min(), aw['Fecha pedido'].max())
# Northwind (Microsoft, distribuidora ficticia de alimentos): CSV con punto y coma
o = pd.read_csv(f'{D}/nw_orders.csv'); od = pd.read_csv(f'{D}/nw_order_details.csv'); pr = pd.read_csv(f'{D}/nw_products.csv'); ca = pd.read_csv(f'{D}/nw_categories.csv')
nw = od.merge(o[['orderID', 'customerID', 'orderDate']], on='orderID').merge(pr[['productID', 'productName', 'categoryID']], on='productID').merge(ca[['categoryID', 'categoryName']], on='categoryID')
nw['orderDate'] = pd.to_datetime(nw['orderDate']).dt.strftime('%Y-%m-%d')
nw = nw.rename(columns={'orderDate': 'OrderDate', 'orderID': 'OrderID', 'productID': 'ProductID', 'productName': 'ProductName', 'categoryName': 'Category',
                        'quantity': 'Quantity', 'unitPrice': 'UnitPrice', 'customerID': 'CustomerID'})[['OrderDate', 'OrderID', 'ProductID', 'ProductName', 'Category', 'Quantity', 'UnitPrice', 'CustomerID']]
nw.to_csv(f'{O}/northwind_ventas.csv', sep=';', index=False)
print('NW', nw.shape, nw.OrderDate.min(), nw.OrderDate.max())
