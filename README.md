# Caudal del Aconcagua

¿Cuándo mejora TimesFM el pronóstico de caudal del Aconcagua y cuándo basta un modelo sencillo?

Este tablero reproduce pronósticos históricos del caudal diario en **Río Aconcagua en Chacabuquito** (estación DGA 05410002-7, Región de Valparaíso). La vista principal compara el caudal observado con un modelo entrenado para esta estación. La comparación opcional muestra también TimesFM 2.5, su banda P10–P90 y los modelos de referencia disponibles. Se puede seleccionar un horizonte de **7, 14, 30, 60, 90 o 360 días**.

## Ejecutar el tablero

Con Python 3.12:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

El tablero lee los resultados incluidos en `data/`. Funciona sin PyTorch, GPU, credenciales o descarga de pesos.

GitHub Pages sirve `index.html`. La demo carga el mismo tablero en el navegador con Stlite y los CSV incluidos en el repositorio. La primera carga descarga el entorno de Python del navegador.

## Evaluación histórica

- **Modelo entrenado** aprende directamente el cambio de caudal desde la última medición para cada día futuro. Usa gradient boosting con pérdida absoluta, rezagos, cambios y estadísticas de ventanas pasadas, y estacionalidad anual. Se eligió la configuración comparando errores de trayectoria en 76 cortes de 2012–2014, con modelos ajustados antes de 2012. El modelo final se ajustó con observaciones anteriores a 2015. Para plazos superiores a 14 días, incorpora el caudal de 365 días antes de la fecha pronosticada, que ya se conocía al corte incluso para el plazo más largo.
- **Persistencia** repite la última observación para cada día futuro.
- **Mediana estacional** usa la mediana histórica del caudal para cada fecha del calendario, calculada con mediciones anteriores a 2015.
- **Gradient boosting original** entrena un modelo de histogramas por horizonte con rezagos del caudal y una codificación cíclica del día del año. Todos los datos de entrenamiento, incluidas las observaciones objetivo, terminan antes de 2015. Esta versión de referencia se muestra hasta 14 días.
- **TimesFM 2.5** usa los últimos 736 días de caudal de cada corte, con inferencia *zero-shot* y sin ajuste local. El modelo interpola sus faltantes dentro de la ventana histórica. Los cuantiles negativos se limitan a cero.

Se prueba cada 14 días a partir del 1 de enero de 2015. Cada corte exige observación ese día, al menos 95% de valores presentes en la ventana de entrada y observaciones posteriores completas para el horizonte elegido. Los modelos reciben únicamente información disponible hasta el corte. La tabla distingue el error absoluto medio de toda la trayectoria del error en el último día. En plazos mayores de 14 días las ventanas se solapan y los cortes comparten observaciones. Para comparar los modelos, cada fila de la tabla usa las mismas fechas elegibles. La cobertura indica la fracción de observaciones que cae entre P10 y P90. El gráfico incluye el caudal medido en el día 0 como punto de unión. El error y la banda usan solo los días futuros.

El experimento cubre una estación y una época histórica. Se desconoce si parte del historial público apareció en el preentrenamiento de TimesFM. Los resultados corresponden a esta muestra y el tablero funciona como evaluación retrospectiva.

## Resultados

A 7 y 14 días se evaluaron 83 cortes, del 1 de enero de 2015 al 22 de febrero de 2018. Errores en m³/s.

| Modelo | MAE días 1–14 | MAE día 7 | MAE día 14 |
| --- | ---: | ---: | ---: |
| **Modelo entrenado** | **4,343** | **4,530** | **5,021** |
| Persistencia | 5,175 | 5,349 | 6,452 |
| Gradient boosting original | 4,901 | 5,205 | 5,543 |
| TimesFM 2.5 | 4,979 | 5,411 | 6,343 |

El modelo entrenado redujo el MAE de trayectoria un 12,8 % frente a TimesFM en los 83 cortes (intervalo de 95 % por bootstrap pareado por corte: 2,4 % a 21,8 %). Los cortes se solapan (uno cada 14 días con ventanas de 14 días), por lo que el intervalo es probablemente optimista. En el corte del 14 de diciembre de 2017, al día 14 pronosticó 40,98 m³/s y la observación fue 34,22 m³/s. En el corte del 8 de febrero de 2018, al día 7 pronosticó 19,90 m³/s y la observación fue 25,08 m³/s. Ambos ejemplos muestran que siguen existiendo errores relevantes.

La banda nominal del 80 % de TimesFM cubrió el 81,9 % de las observaciones al día 7 y el 78,3 % al día 14.

| Horizonte | Cortes | MAE del modelo entrenado | MAE de TimesFM 2.5 | MAE de la mediana estacional |
| --- | ---: | ---: | ---: | ---: |
| 7 días | 83 | 3,37 | 3,79 | 8,67 |
| 14 días | 83 | 4,34 | 4,98 | 8,27 |
| 30 días | 81 | 4,94 | 6,56 | 8,22 |
| 60 días | 79 | 5,58 | 8,54 | 8,08 |
| 90 días | 77 | 6,11 | 9,89 | 7,94 |
| 360 días | 58 | 8,43 | 15,30 | 7,98 |

Esta tabla promedia los errores sobre todos los días del horizonte. A 360 días la mediana estacional obtuvo el menor error medio. Los 58 cortes a ese plazo se solapan y cubren un conjunto acotado de años hidrológicos.

## Reproducir

```bash
python -m pip install -r requirements-benchmark.txt
python scripts/import_camels.py
python benchmark.py
python -m unittest discover -s tests -v
```

La versión `timesfm[torch]==2.0.2` es intencional: esa publicación incluye la API de TimesFM 2.5 (`TimesFM_2p5_200M_torch`).

Para reentrenar el modelo local a partir de los datos incluidos, usa `python benchmark.py --solo-local`. La regeneración completa descarga el checkpoint público de TimesFM 2.5 (aprox. 882 MiB). Se puede pasar una carpeta con el checkpoint con `python benchmark.py --checkpoint /ruta/al/modelo`.

## Licencias y atribución

- **Código del proyecto** bajo [Apache 2.0](LICENSE).
- **TimesFM 2.5** y sus [pesos oficiales](https://huggingface.co/google/timesfm-2.5-200m-pytorch) bajo Apache 2.0. El proyecto usa el paquete y descarga el checkpoint de Google para reproducir el experimento. El repositorio incluye las predicciones generadas y el código que las reproduce. [Repositorio oficial](https://github.com/google-research/timesfm).
- **TimesFM 3.0** cuenta con una licencia de pesos distinta para investigación, pruebas y evaluación no comercial. La licencia excluye usos con usuarios finales y sistemas de producción. Google indica que **BigQuery ML** permite esos usos bajo las condiciones de Google Cloud. [Licencia de los pesos 3.0](https://huggingface.co/google/timesfm-3.0-pytorch/blob/main/LICENSE) · [BigQuery ML](https://docs.cloud.google.com/bigquery/docs/timesfm-model).
- **CAMELS-CL** por Alvarez-Garreton et al. (2018), [PANGAEA.894885](https://doi.org/10.1594/PANGAEA.894885), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `data/caudal.csv` extrae la estación 5410002 desde 1990, normaliza las fechas a una cuadrícula diaria y deja como faltantes los valores ausentes o negativos. `data/pronosticos.csv` añade pronósticos a observaciones del mismo conjunto. [Artículo y metodología](https://doi.org/10.5194/hess-22-5817-2018) · [Ficha de la estación](https://climatologia.meteochile.gob.cl/application/informacion/fichaDeEstacion/320074).
