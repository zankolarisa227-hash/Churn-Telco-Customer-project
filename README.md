<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:667eea,50:764ba2,100:f093fb&height=220&section=header&text=Telco%20Churn%20Prediction&fontSize=55&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=End-to-end%20ML%20pipeline%20%7C%20EDA%20%7C%20CatBoost%20%7C%20LogReg%20%7C%20MLP&descAlignY=58&descSize=18" width="100%"/>

<div align="center">

  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:667eea,50:764ba2,100:f093fb&height=220&section=header&text=Telco%20Churn%20Prediction&fontSize=55&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=End-to-end%20ML%20pipeline%20%7C%20EDA%20%7C%20CatBoost%20%7C%20LogReg%20%7C%20MLP&descAlignY=58&descSize=18" width="100%"/>

  <br/>
  <br/>

  <img src="assets/cat-phone.gif" width="190" alt="Котик снимает трубку"/>

  <br/>
  <br/>

</div>

<img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/pandas-2.x-150458?style=for-the-badge&logo=pandas&logoColor=white"/>
<img src="https://img.shields.io/badge/scikit--learn-1.3+-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white"/>
<img src="https://img.shields.io/badge/CatBoost-1.2+-FFCC00?style=for-the-badge&logo=yandex&logoColor=black"/>
<img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white"/>

<br/><br/>

<img src="https://img.shields.io/badge/status-completed-success?style=flat-square"/>
<img src="https://img.shields.io/badge/ROC--AUC-see%20notebook-blueviolet?style=flat-square"/>
<img src="https://img.shields.io/badge/license-MIT-informational?style=flat-square"/>
<img src="https://img.shields.io/badge/rows-7%2C043-ff69b4?style=flat-square"/>
<img src="https://img.shields.io/badge/features-21-orange?style=flat-square"/>

<br/><br/>

<a href="#цель"><img src="https://img.shields.io/badge/🎯_Цель-6C5CE7?style=for-the-badge"/></a>
<a href="#данные"><img src="https://img.shields.io/badge/📁_Данные-00B894?style=for-the-badge"/></a>
<a href="#eda"><img src="https://img.shields.io/badge/🔬_EDA-E17055?style=for-the-badge"/></a>
<a href="#модели"><img src="https://img.shields.io/badge/🤖_Модели-0984E3?style=for-the-badge"/></a>
<a href="#запуск"><img src="https://img.shields.io/badge/🚀_Запуск-FD79A8?style=for-the-badge"/></a>

</div>
---

<div align="center">

## 🎯 Цель

</div>

> **Предсказать отток клиента телеком-оператора и понять, какие сегменты уходят чаще всего.**

<table align="center">
<tr>
<td align="center" width="33%">🔍<br/><b>Что влияет на отток?</b><br/><sub>χ², Mann–Whitney, VIF</sub></td>
<td align="center" width="33%">🧩<br/><b>Кто уходит?</b><br/><sub>сегменты и портрет клиента</sub></td>
<td align="center" width="33%">🤖<br/><b>Какая модель лучше?</b><br/><sub>LogReg vs CatBoost vs MLP</sub></td>
</tr>
</table>

---

<div align="center">

## 📁 Данные

</div>

| 📊 Параметр | Значение |
|:--|:--|
| 📦 Строк | **7 043** |
| 🧬 Признаков | **21** |
| 🎯 Цель `Churn` | **26.5% Yes** / 73.5% No |
| 🆔 Уникальных `customerID` | 7 043 |
| 🕳️ Пропусков | 0 |
| 👯 Дубликатов | 0 |
| ⚠️ Особое | `TotalCharges` — `object` → 11 NaN после `to_numeric` |

**Структура признаков:**

```text
Telco Churn
├── 👤 Демография
│   ├── gender · SeniorCitizen
│   └── Partner · Dependents
├── 🌐 Услуги
│   ├── PhoneService · MultipleLines
│   ├── InternetService
│   ├── OnlineSecurity · OnlineBackup
│   ├── DeviceProtection · TechSupport
│   └── StreamingTV · StreamingMovies
└── 💳 Аккаунт
    ├── tenure · Contract
    ├── PaperlessBilling · PaymentMethod
    └── MonthlyCharges · TotalCharges
```

---

<div align="center">

## 🔬 EDA

### 📉 Мультиколлинеарность (VIF)

</div>

| Признак | VIF | Бар |
|:--|:--:|:--|
| `TotalCharges` | **9.53** | `███████████████████` 🔴 |
| `tenure` | 5.84 | `████████████` 🟠 |
| `MonthlyCharges` | 3.31 | `███████` 🟡 |
| `SeniorCitizen` | 1.05 | `██` 🟢 |

> 💡 `TotalCharges` ≈ f(`tenure`, `MonthlyCharges`)
>
> **Рекомендация:** оставить `tenure` + `MonthlyCharges`, а `TotalCharges` удалить.

### 🎯 Связь с оттоком (χ²)

```text
Contract          ████████████████████████████  1184.6  ⭐⭐⭐⭐⭐
OnlineSecurity    ██████████████████████       850.0   ⭐⭐⭐⭐⭐
TechSupport       █████████████████████        828.2   ⭐⭐⭐⭐⭐
InternetService   ██████████████████           732.3   ⭐⭐⭐⭐⭐
PaymentMethod     ████████████████             648.1   ⭐⭐⭐⭐⭐
OnlineBackup      ███████████████              601.8   ⭐⭐⭐⭐
DeviceProtection  █████████████                558.4   ⭐⭐⭐⭐
StreamingMovies   █████████                    375.7   ⭐⭐⭐
StreamingTV       ████████                     374.2   ⭐⭐⭐
PaperlessBilling  ██████                       258.3   ⭐⭐
Dependents        ████                         189.1   ⭐⭐
Partner           ███                          158.7   ⭐⭐
MultipleLines     ▏                             11.3   ⚪
PhoneService      ▏                              0.9   ⚪
gender            ▏                              0.5   ⚪
```

### 🧑‍🤝‍🧑 Доля оттока по сегментам

**Contract**
- `Month-to-month` — 42.7%
- `One year` — 11.3%
- `Two year` — 2.8%

**InternetService**
- `Fiber optic` — 41.9%
- `DSL` — 19.0%
- `No internet` — 7.4%

**PaymentMethod**
- `Electronic check` — 45.3%
- `Mailed check` — 19.1%
- `Bank transfer` — 16.7%
- `Credit card` — 15.2%

**SeniorCitizen**
- `1 (senior)` — 41.7%
- `0` — 23.6%

### 👤 Портрет уходящего клиента

| Метрика | 💚 Stay | 💔 Churn | Δ |
|:--|:--:|:--:|:--:|
| `tenure` (медиана) | 38.0 | 10.0 | 🔻 −28 |
| `MonthlyCharges` (медиана) | 64.4 | 79.6 | 🔺 +15.2 |
| `TotalCharges` (медиана) | 1679.5 | 703.6 | 🔻 −975.9 |

> Короткий стаж · помесячный контракт · Fiber optic · электронный чек · без OnlineSecurity и TechSupport · старше 60

---

<div align="center">

## 🤖 Модели

</div>

| Модель | Роль | Особенности |
|:--|:--|:--|
| **Logistic Regression** | baseline | Pipeline: `StandardScaler` + `OneHotEncoder`. Быстрая и интерпретируемая |
| **CatBoost** | main model | Нативно работает с категориями, устойчив к выбросам, `RandomizedSearchCV` |
| **MLP** | neural baseline | Скрытые слои на масштабированных признаках, проверка нелинейности |

**Валидация:** `StratifiedKFold`  
**Метрики:** ROC-AUC · PR-AUC · F1 · Precision · Recall · Confusion matrix · ROC/PR-кривые

---

<div align="center">

## 🛠 Стек

</div>

<p align="center">
<img src="https://skillicons.dev/icons?i=python,pandas,sklearn,jupyter,matplotlib&theme=dark" />
</p>

`pandas` · `numpy` · `scikit-learn` · `catboost` · `scipy` · `statsmodels` · `matplotlib` · `seaborn` · `plotly`

---

<div align="center">

## 🚀 Запуск

</div>

```bash
# 1. Клонируем
git clone <repo>
cd telco-churn

# 2. Зависимости
pip install -r requirements.txt

# 3. Данные
# положить WA_Fn-UseC_-Telco-Customer-Churn.csv в data/processed/
# (или ноутбук скачает по URL автоматически)

# 4. Запуск
jupyter notebook telco_churn_clean.ipynb
```

---

<div align="center">

## 🗂 Структура

</div>

```text
telco-churn/
│
├── 📓 telco_churn_clean.ipynb              # основной ноутбук
│
├── 📂 data/
│   └── 📂 processed/
│       └── 📄 WA_Fn-UseC_-Telco-Customer-Churn.csv
│
└── 📖 README.md
```

---

<div align="center">

## ⚠️ Ограничения

</div>

- **EDA не завершён** — часть разделов помечена как требующая дополнения
- **Мультиколлинеарность** — `TotalCharges` ≈ f(`tenure`, `MonthlyCharges`), нужно зафиксировать выбор признаков
- **Дисбаланс 26.5%** — accuracy не показательна → смотреть PR-AUC / F1 / recall по `Yes`
- **`customerID`** — уникальный идентификатор, ложная значимость в χ²
- **Статичный датасет** — нет временного аспекта и мониторинга дрейфа
- **MLP чувствителен к seed** — CatBoost требует настройки `cat_features`

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:f093fb,50:764ba2,100:667eea&height=120&section=footer&animation=twinkling" width="100%"/>

<sub>Сделано с 💜 · pandas · scikit-learn · CatBoost</sub>

</div>
```
