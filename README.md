# ML_Business_Proposal

## Objetivo
Construir un modelo que ayude a evaluar **propuestas comerciales antes de negociarlas**, aprendiendo de decisiones históricas de negocio.

- El histórico refleja decisiones reales.  
- La aceptación depende de precio, volumen y tipo de cliente.  
- El modelo aprende patrones pasados de negociación.

## Dataset

- Filas: 1,000 (demo) / Full: 302,010  
- Columnas: 25–30 (ventas, clientes, productos, fechas, montos)  
- Observaciones: valores nulos, columnas categóricas como `Income` y `Customer_Segment` vienen como objetos.

## Exploración de datos

- Estadísticas descriptivas básicas: edad, ingresos, total de ventas.  
- Distribución de clientes y segmentos.  
- Visualización inicial: histogramas y boxplots.

## Limpieza y preparación

- Manejo de nulos críticos.  
- Conversión de columnas categóricas a numéricas (OneHotEncoder).  
- Escalado de columnas numéricas para KNN.  
- Dataset final limpio: `retail_data_clean.csv`

## Modelado – KNN Regressor

- Pipeline: preprocesamiento → KNN  
- Hiperparámetros óptimos:  
  - `n_neighbors`: 7  
  - `p`: 1 (distancia Manhattan)  
  - `weights`: uniform  
- Resultados demo (1k filas):  
  - RMSE ≈ 1,188  
  - R² ≈ -0.14  

> Observación: resultados negativos indican que el modelo no predice bien el `Total_Amount`.  
> Posibles causas: variables categóricas no codificadas, outliers, dataset pequeño.

## Contratiempos y limitaciones

1. Dataset demo pequeño → patrones raros no se capturan.  
2. Variables categóricas con texto → errores si no se transforman.  
3. Datos incompletos → NaN manejados con medianas, aún afectan resultados.  
4. R² negativo → KNN no supera la media como predictor simple.

## Estrategia de mejora

- Codificación completa de categóricas  
- Escalado de variables numéricas  
- Feature Engineering avanzado: combinar categorías, ratios, transformar fechas  
- Optimización KNN: cross-validation con distintos `n_neighbors`  
- Considerar RandomForest o LightGBM con más datos

## Presentación visual

- Matriz de confusión y predicciones de ejemplo para targets sintéticos.  
- Gráficos de distribución de ventas y segmentos.  
- Ejemplo de pipeline: preprocesamiento → entrenamiento → predicción

## Conclusiones

- KNN funciona pero requiere mejor preprocesamiento y feature engineering  
- Con datos completos, se puede mostrar flujo completo de ML  
- Presentación demuestra metodología, pipeline y potencial, aunque no performance final

