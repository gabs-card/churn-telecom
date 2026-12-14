# Churn en telecomunicaciones: análisis, modelo y propuesta de retención

Proyecto del **GCI World 2026 Winter** (Empresa A, telecom). Va de los datos al problema de negocio, luego al modelo de ML y termina con una estimación del beneficio económico de un programa de retención.

> La pregunta de negocio: **¿a qué clientes conviene contactar ahora, y con qué oferta, para frenar su abandono con retorno económico positivo?**

## Qué hace el notebook

1. **Ingeniería de variables**: tasas de llamadas caídas y bloqueadas, proporción de la factura que es excedente, tendencia de uso, ventana de renovación (meses 10–12), antigüedad del equipo.
2. **EDA orientado a anomalías**: un "muro" de churn a los 11–12 meses, un pico en equipos de ~300 días, clientes con fallas de red que no llaman a soporte, clientes que pagan excedente.
3. **Chequeos de calidad**: fuga de información (AUC univariado máximo de 0.574, sin señales de fuga) y variables casi duplicadas (19 pares con correlación > 0.95).
4. **Modelos**: regresión logística y LightGBM, comparados contra el baseline del tutorial (XGBoost + LabelEncoder).
5. **Interpretabilidad con SHAP** y tabla de qué variables son realmente intervenibles.
6. **Beneficio económico**: recalibración de probabilidades a la tasa real de churn, política de contacto por valor esperado (`probabilidad × valor del cliente`), escenarios, sensibilidad y punto de equilibrio.
7. **Segmentos y acciones**: el modelo decide *a quién*, el EDA decide *con qué oferta*.

## Resultados principales

| Modelo | AUC-ROC | AUC-PR | Accuracy |
|---|---|---|---|
| Regresión logística | 0.656 | 0.640 | 0.613 |
| Baseline GCI (XGBoost) | 0.693 | – | 0.639 |
| **LightGBM (variables nuevas)** | **0.699** | **0.687** | **0.641** |

- El decil de mayor riesgo tiene un **lift de 1.60x**; el top 20% captura ~30% de quienes se irían.
- Al quitar la variable más importante (`eqpdays`) el AUC baja solo de 0.699 a 0.694: la señal no depende de una sola variable.

### Impacto económico (por ciclo de campaña, base de 100,000 clientes)

| Escenario (éxito de retención) | % óptimo a contactar | Beneficio neto |
|---|---|---|
| Conservador (10%) | 12% | $6,461 |
| **Base (20%)** | **30%** | **$28,943** (ROI 0.88) |
| Optimista (30%) | 44% | $63,515 |

Con estos supuestos, la campaña no pierde dinero si la tasa de éxito es al menos **10.4%**.

## Supuestos y limitaciones (importante)

- La muestra está **balanceada** (~50% de churn); la tasa real asumida es **2%**, y los clientes se re-ponderan para representarla.
- Margen (40%), horizonte (12 meses), costo de contacto ($0.50) y costo del incentivo ($10) son **supuestos editables** en la sección 7.1, no datos de la empresa.
- El dataset no distingue churn voluntario de involuntario (falta de pago); el modelo solo puede incidir en el voluntario.
- El poder predictivo es moderado (AUC ≈ 0.70). El valor del proyecto está en la priorización y la propuesta, no en una predicción perfecta.

## Cómo ejecutarlo

1. Abre `churn_analysis.ipynb` en Google Colab o Jupyter.
2. Coloca `Client.csv` y `Record.csv` en la carpeta del notebook (o en `telecom/`), o súbelos cuando Colab lo pida. **Los datos no están incluidos en este repo** (son del programa GCI).
3. Ejecuta todas las celdas en orden.

```bash
pip install pandas numpy matplotlib scikit-learn lightgbm xgboost shap
```

## Tecnologías

Python · pandas · scikit-learn · LightGBM · XGBoost · SHAP · matplotlib
