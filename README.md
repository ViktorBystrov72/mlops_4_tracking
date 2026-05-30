# MLOps: трекинг экспериментов с MLflow

Сравнение **Logistic Regression** и **Decision Tree** на датасете Digits с логированием параметров и метрик в [MLflow](https://mlflow.org/) 3.12.

## Что логируется

| Модель | Параметры | Метрики |
|--------|-----------|---------|
| Logistic Regression (`model1.py`) | коэффициенты (гистограмма + JSON), регуляризация (C, penalty, solver, max_iter) | accuracy, F1, confusion matrix, AUC-ROC |
| Decision Tree (`model2.py`) | глубина дерева, число листьев, критерий разбиения | accuracy, F1, confusion matrix, AUC-ROC |

## Требования

- Docker и Docker Compose
- Python 3.12

## 1. Запуск MLflow Tracking Server

```bash
docker compose up -d
```

UI: http://localhost:5000

Данные сервера (SQLite + артефакты) хранятся в `mlflow-data/`.

Сервер настроен с `--artifacts-destination`: артефакты загружаются через HTTP-прокси сервера, а не напрямую в файловую систему контейнера. Это нужно, когда скрипты запускаются локально, а MLflow — в Docker.

Остановка:

```bash
docker compose down
```

## 2. Настройка клиента

```bash
cp .env.example .env
```

Переменная `MLFLOW_TRACKING_URI` подхватывается автоматически через `load_env.py`.

## 3. Запуск экспериментов

### Локально (venv)

```bash
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # один раз

python model1.py   # Logistic Regression
python model2.py   # Decision Tree
```

### Через Docker

```bash
docker build -t mlflow .

docker run --rm mlflow model1.py
docker run --rm mlflow model2.py
```

## 4. Просмотр результатов

Откройте http://localhost:5000 → эксперимент **Digits**. Два run:

- **Logistic Regression**
- **Decision Tree**

В каждом run:

- **Parameters** — гиперпараметры и параметры модели после обучения
- **Metrics** — accuracy, f1, auc_roc
- **Artifacts** — confusion matrix (PNG + JSON), coefficients (для LR)
- **Models** — сохранённая sklearn-модель (формат skops)

> В MLflow 3.x `mlflow.sklearn.log_model(..., name="model")` пишет модель в секцию **Models**, а не в **Artifacts**. Это изменение UI/ API по сравнению с MLflow 2.x — на скриншотах модель нужно смотреть во вкладке Models run'а.

## Структура проекта

```
.
├── docker-compose.yml      # MLflow Tracking Server
├── Dockerfile              # образ для запуска скриптов обучения
├── load_env.py             # загрузка .env
├── .env.example            # MLFLOW_TRACKING_URI
├── tracking.py             # общее логирование метрик
├── config.py               # гиперпараметры моделей
├── data.py                 # загрузка и разбиение Digits
├── model1.py               # Logistic Regression + MLflow
├── model2.py               # Decision Tree + MLflow
├── mlflow_images/          # скриншоты из MLflow UI
│   ├── logregressions/
│   └── decisiontree/
└── requirements.txt
```

## Полезные команды

```bash
# Логи MLflow Server
docker compose logs -f mlflow

# Полная очистка данных MLflow
docker compose down
rm -rf mlflow-data/
```

## Скриншоты экспериментов

## Common

![Common — image1](mlflow_images/image1.png)

### Logistic Regression

![Logistic Regression — image1](mlflow_images/logregressions/image1.png)
![Logistic Regression — image2](mlflow_images/logregressions/image2.png)
![Logistic Regression — image3](mlflow_images/logregressions/image3.png)
![Logistic Regression — image4](mlflow_images/logregressions/image4.png)

### Decision Tree

![Decision Tree — image1](mlflow_images/decisiontree/image1.png)
![Decision Tree — image2](mlflow_images/decisiontree/image2.png)
![Decision Tree — image3](mlflow_images/decisiontree/image3.png)
![Decision Tree — image4](mlflow_images/decisiontree/image4.png)
