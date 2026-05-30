# MLOps: трекинг экспериментов с ClearML

Сравнение **Logistic Regression** и **Decision Tree** на датасете Digits с логированием параметров и метрик в [ClearML](https://clear.ml/).

## Что логируется

| Модель | Параметры | Метрики |
|--------|-----------|---------|
| Logistic Regression (`model1.py`) | коэффициенты (гистограммы), регуляризация (C, penalty, solver, max_iter) | accuracy, F1, confusion matrix, AUC-ROC |
| Decision Tree (`model2.py`) | глубина дерева, число листьев, критерий разбиения | accuracy, F1, confusion matrix, AUC-ROC |


## 1. Запуск ClearML Server

```bash
docker compose up -d
```

Первый запуск может занять несколько минут — скачиваются образы и инициализируются MongoDB, Elasticsearch и Redis.

После старта сервисы доступны по адресам:

| Сервис | URL |
|--------|-----|
| Web UI | http://localhost:8080 |
| API Server | http://localhost:8008 |
| File Server | http://localhost:8081 |

Остановка:

```bash
docker compose down
```

Данные сервера хранятся в каталоге `.clearml/`.

**Web UI:** логин `admin`, пароль `123456` (задаётся в `clearml-server/config/apiserver.conf`).

## 2. Подключение Python SDK

```bash
cp .env.example .env
```

Файл `.env` подхватывается автоматически через `load_env.py` при запуске `model1.py` / `model2.py`. Переменные окружения ClearML SDK:

| Переменная | Назначение |
|------------|------------|
| `CLEARML_API_HOST` | API Server |
| `CLEARML_WEB_HOST` | Web UI |
| `CLEARML_FILES_HOST` | File Server |
| `CLEARML_API_ACCESS_KEY` | access key (дефолтные ключи ClearML OSS) |
| `CLEARML_API_SECRET_KEY` | secret key |

| Назначение | Логин / ключ |
|------------|----------------|
| Web UI (браузер) | `admin` / `123456` |
| Python SDK (`.env`) | `CLEARML_API_ACCESS_KEY` / `CLEARML_API_SECRET_KEY` |


## 3. Запуск экспериментов

Используется Python 3.12

### Локально (venv)

```bash
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # один раз

python model1.py   # Logistic Regression
python model2.py   # Decision Tree
```

### Через Docker

Сначала убедимся, что ClearML Server запущен (`docker compose up -d`). Далее нужно запустить в корне проекта

```bash
docker build -t clearml .

docker run --rm clearml model1.py
docker run --rm clearml model2.py
```

## 4. Просмотр результатов

Откройте http://localhost:8080 → проект **Digits**. Внутри будут два эксперимента:

- **Logistic Regression**
- **Decision Tree**

В каждом эксперименте:

- **CONFIGURATION** — гиперпараметры и параметры модели после обучения
- **SCALARS / PLOTS** — accuracy, F1, AUC-ROC, confusion matrix, гистограммы коэффициентов (для LR)

## Структура проекта

```
.
├── clearml-server/
│   └── config/
│       └── apiserver.conf  # web login: admin / 123456
├── docker-compose.yml      # ClearML Server + API-ключи для SDK
├── Dockerfile              # образ для запуска скриптов обучения
├── load_env.py               # загрузка .env
├── .env.example              # шаблон переменных ClearML SDK
├── config.py               # гиперпараметры моделей
├── data.py                 # загрузка и разбиение Digits
├── tracking.py             # общее логирование метрик
├── model1.py               # Logistic Regression + ClearML
├── model2.py               # Decision Tree + ClearML
└── requirements.txt
```

## Полезные команды

```bash
# Логи ClearML Server
docker compose logs -f webserver

# Полная очистка данных ClearML
docker compose down
rm -rf .clearml/
```

## Скриншоты экспериментов

### Logistic Regression

![Logistic Regression — image1](clear_image/logregression/image1.png)
![Logistic Regression — image2](clear_image/logregression/image2.png)
![Logistic Regression — image3](clear_image/logregression/image3.png)
![Logistic Regression — image4](clear_image/logregression/image4.png)
![Logistic Regression — image5](clear_image/logregression/image5.png)
![Logistic Regression — image6](clear_image/logregression/image6.png)

### Decision Tree

![Decision Tree — image1](clear_image/desiciontree/image1.png)
![Decision Tree — image2](clear_image/desiciontree/image2.png)
![Decision Tree — image3](clear_image/desiciontree/image3.png)
![Decision Tree — image4](clear_image/desiciontree/image4.png)
![Decision Tree — image5](clear_image/desiciontree/image5.png)
