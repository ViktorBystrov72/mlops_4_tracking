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

| Сервис | URL |
|--------|-----|
| Tracking Server + UI | http://localhost:5000 |
| Inference: Logistic Regression | http://localhost:5001/invocations |
| Inference: Decision Tree | http://localhost:5002/invocations |

Данные сервера (SQLite + артефакты) хранятся в `mlflow-data/`.

Сервисы `serve-lr` и `serve-dt` стартуют вместе с compose. Скрипт `docker/wait-and-serve.sh` ждёт alias **`production`** в Registry, затем поднимает REST API для предсказаний.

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

## 5. Model Registry и inference

При обучении модели автоматически регистрируются в **Model Registry** (параметр `registered_model_name`):

| Скрипт | Имя в Registry |
|--------|----------------|
| `model1.py` | `digits-logistic-regression` |
| `model2.py` | `digits-decision-tree` |

UI: http://localhost:5000/#/models

Каждый новый запуск создаёт **новую версию** модели (1, 2, 3…).

### Выбор версии (alias `production`)

`latest` — **максимальный номер версии**, не лучшая по метрикам.

1. Откройте http://localhost:5000/#/models
2. Выберите модель и нужную **версию** (сравните метрики в Experiments)
3. Назначьте alias **`production`**
4. Перезапустите inference-сервисы — подтянется версия с этим alias:

```bash
docker compose restart serve-lr serve-dt
```

Перезапуск обязателен: `mlflow models serve` загружает модель **при старте** контейнера.

| Что нужно | URI |
|-----------|-----|
| Alias production | `models:/digits-logistic-regression@production` |
| Конкретная версия | `models:/digits-logistic-regression/2` |
| Latest (max номер) | `models:/digits-logistic-regression/latest` |

### REST API (inference через Docker Compose)

| Модель | Порт | URI |
|--------|------|-----|
| Logistic Regression | 5001 | `models:/digits-logistic-regression@production` |
| Decision Tree | 5002 | `models:/digits-decision-tree@production` |

Порядок действий:

```bash
docker compose up -d --build

source venv/bin/activate
python model1.py
python model2.py
```

В UI назначьте alias **`production`**, затем:

```bash
docker compose restart serve-lr serve-dt
```

Запрос предсказания — Logistic Regression:

```bash
curl -X POST http://127.0.0.1:5001/invocations \
  -H "Content-Type: application/json" \
  -d '{"inputs": [[0.0, 0.0, 5.0, 13.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]}'
```

Decision Tree — тот же JSON, порт **5002**:

```bash
curl -X POST http://127.0.0.1:5002/invocations \
  -H "Content-Type: application/json" \
  -d '{"inputs": [[0.0, 0.0, 5.0, 13.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]}'
```

### Inference через `predict.py` (альтернатива, Python SDK)

Локальный скрипт: загружает модель из Registry и делает предсказание на одном примере (без REST API).

```bash
python predict.py lr              # @production
python predict.py dt --version 2  # или конкретная версия
```

## Структура проекта

```
.
├── docker-compose.yml      # MLflow Server + inference API
├── docker/
│   └── wait-and-serve.sh   # ждёт alias production, запускает mlflow models serve
├── Dockerfile              # образ для скриптов обучения
├── Dockerfile.serve        # образ для inference-сервисов
├── load_env.py             # загрузка .env
├── .env.example            # MLFLOW_TRACKING_URI
├── tracking.py             # общее логирование метрик
├── config.py               # гиперпараметры моделей
├── data.py                 # загрузка и разбиение Digits
├── model1.py               # Logistic Regression + MLflow
├── model2.py               # Decision Tree + MLflow
├── predict.py              # inference через Python SDK (альтернатива REST)
├── mlflow_images/          # скриншоты из MLflow UI
│   ├── logregressions/
│   └── decisiontree/
└── requirements.txt
```

## Полезные команды

```bash
# Логи MLflow Server
docker compose logs -f mlflow

# Логи inference-сервисов
docker compose logs -f serve-lr serve-dt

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
