# Caudal del Aconcagua

¿Cuándo mejora TimesFM el pronóstico de caudal del Aconcagua y cuándo basta un modelo sencillo?

Este tablero reproduce pronósticos históricos del caudal diario en **Río Aconcagua en Chacabuquito** (estación DGA 05410002-7, Región de Valparaíso). Elige una fecha de corte y un horizonte de 7 o 14 días para ver el caudal observado, los tres pronósticos y la banda P10–P90 de TimesFM.

## Ejecutar el tablero

Con Python 3.12:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

El tablero lee los resultados incluidos en `data/`. Funciona sin PyTorch, GPU, credenciales o descarga de pesos.

## Evaluación histórica

- **Persistencia** repite la última observación para cada día futuro.
- **Gradient boosting** entrena un modelo de histogramas por horizonte con rezagos del caudal y una codificación cíclica del día del año. Todos los datos de entrenamiento, incluidas las observaciones objetivo, terminan antes de 2015.
- **TimesFM 2.5** usa los últimos 736 días de caudal de cada corte, con inferencia *zero-shot* y sin ajuste local. El modelo interpola sus faltantes dentro de la ventana histórica. Los cuantiles negativos se limitan a cero.

Se prueba cada 14 días a partir del 1 de enero de 2015. Cada corte exige observación ese día, al menos 95% de valores presentes en la ventana de entrada y 14 observaciones posteriores completas. Los modelos reciben únicamente información disponible hasta el corte. El MAE y RMSE se calculan en el día 7 o 14, según la selección, y la cobertura indica la fracción de observaciones que cae entre P10 y P90.

El experimento cubre una estación y una época histórica. Se desconoce si parte del historial público apareció en el preentrenamiento de TimesFM. Los resultados corresponden a esta muestra y el tablero funciona como evaluación retrospectiva.

## Resultados

83 fechas de corte, del 1 de enero de 2015 al 22 de febrero de 2018. Errores en m³/s.

| Modelo | MAE día 7 | RMSE día 7 | MAE día 14 | RMSE día 14 |
| --- | ---: | ---: | ---: | ---: |
| Persistencia | 5,349 | 9,551 | 6,452 | 10,090 |
| Gradient boosting | **5,205** | **8,798** | **5,543** | **8,730** |
| TimesFM 2.5 | 5,411 | 9,115 | 6,343 | 9,589 |

Gradient boosting obtuvo el menor MAE en ambos horizontes. TimesFM mejoró ligeramente el MAE de persistencia al día 14. Su banda nominal del 80% cubrió el 81,9% de las observaciones al día 7 y el 78,3% al día 14. El sesgo de TimesFM fue de −1,856 y −2,323 m³/s, respectivamente.

## Reproducir

```bash
python -m pip install -r requirements-benchmark.txt
python scripts/import_camels.py
python benchmark.py
python -m unittest discover -s tests -v
```

La primera regeneración descarga el checkpoint público de TimesFM 2.5 (aprox. 882 MiB). Se puede pasar una carpeta con el checkpoint con `python benchmark.py --checkpoint /ruta/al/modelo`.

## Licencias y atribución

- **Código del proyecto** bajo [Apache 2.0](LICENSE).
- **TimesFM 2.5** y sus [pesos oficiales](https://huggingface.co/google/timesfm-2.5-200m-pytorch) bajo Apache 2.0. El proyecto usa el paquete y descarga el checkpoint de Google para reproducir el experimento. El repositorio incluye las predicciones generadas y el código que las reproduce. [Repositorio oficial](https://github.com/google-research/timesfm).
- **TimesFM 3.0** cuenta con una licencia de pesos distinta para investigación, pruebas y evaluación no comercial. La licencia excluye usos con usuarios finales y sistemas de producción. Google indica que **BigQuery ML** permite esos usos bajo las condiciones de Google Cloud. [Licencia de los pesos 3.0](https://huggingface.co/google/timesfm-3.0-pytorch/blob/main/LICENSE) · [BigQuery ML](https://docs.cloud.google.com/bigquery/docs/timesfm-model).
- **CAMELS-CL** por Alvarez-Garreton et al. (2018), [PANGAEA.894885](https://doi.org/10.1594/PANGAEA.894885), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). `data/caudal.csv` extrae la estación 5410002 desde 1990, normaliza las fechas a una cuadrícula diaria y deja como faltantes los valores ausentes o negativos. `data/pronosticos.csv` añade pronósticos a observaciones del mismo conjunto. [Artículo y metodología](https://doi.org/10.5194/hess-22-5817-2018) · [Ficha de la estación](https://climatologia.meteochile.gob.cl/application/informacion/fichaDeEstacion/320074).
