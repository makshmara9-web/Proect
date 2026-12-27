from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

st.title("Курс валют и прогноз направления")

CURRENCIES = ["USD", "EUR", "GBP", "KGS", "KZT", "RUB"]
BASE = "USD"


def _fetch_open_er_api(base: str, quotes: list[str]) -> pd.DataFrame:
    resp = requests.get(
        f"https://open.er-api.com/v6/latest/{base}",
        timeout=10,
    )
    resp.raise_for_status()
    payload = resp.json()
    rates = payload.get("rates") or {}
    updated = pd.to_datetime(payload.get("time_last_update_utc"), errors="coerce")
    if pd.isna(updated):
        updated = pd.Timestamp.utcnow().normalize()

    rows = [
        {"date": updated, "base": base, "quote": q, "rate": rates[q], "source": "fallback"}
        for q in quotes
        if q in rates and q != base
    ]
    return pd.DataFrame(rows)


@st.cache_data(ttl=1800, show_spinner="Запрашиваю курс...")
def get_rates(
    base: str = BASE,
    currencies: tuple[str, ...] = tuple(CURRENCIES),
    start_str: str = "",
    end_str: str = "",
) -> pd.DataFrame:
    quotes = [c for c in currencies if c != base]
    params = {"base": base}
    if quotes:
        params["quotes"] = ",".join(quotes)
    if start_str and end_str:
        params["from"] = start_str
        params["to"] = end_str

    cols = ["date", "base", "quote", "rate", "source"]
    try:
        resp = requests.get(
            "https://api.frankfurter.dev/v2/rates",
            params=params,
            timeout=10,
        )
        resp.raise_for_status()
        raw = resp.json()
        df = pd.DataFrame(raw) if raw else pd.DataFrame(columns=cols)
        if not df.empty and {"date", "quote", "rate"}.issubset(df.columns):
            df["date"] = pd.to_datetime(df["date"])
            df["source"] = "frankfurter"
    except requests.RequestException:
        df = pd.DataFrame(columns=cols)

    present = set(df["quote"].unique()) if not df.empty and "quote" in df.columns else set()
    missing = [q for q in quotes if q not in present]
    if missing:
        try:
            fallback_df = _fetch_open_er_api(base, missing)
            df = pd.concat([df, fallback_df], ignore_index=True)
        except requests.RequestException:
            pass

    if df.empty:
        return pd.DataFrame(columns=cols)

    return df.sort_values("date").reset_index(drop=True)


def _prepare_series(pair_df: pd.DataFrame) -> pd.DataFrame:
    series = pair_df[["date", "rate"]].copy()
    series["date"] = pd.to_datetime(series["date"], errors="coerce")
    series["rate"] = pd.to_numeric(series["rate"], errors="coerce")
    return (
        series.dropna(subset=["date", "rate"])
        .sort_values("date")
        .drop_duplicates("date")
        .reset_index(drop=True)
    )


def build_logreg_features(pair_df: pd.DataFrame, lags: tuple[int, ...] = (1, 2, 3, 5)) -> pd.DataFrame:
    df = _prepare_series(pair_df)
    if len(df) < 2:
        return pd.DataFrame()

    # 1 = курс завтра выше сегодняшнего, 0 = ниже или равен
    df["target"] = (df["rate"].shift(-1) > df["rate"]).astype(int)

    ret_1 = df["rate"].pct_change(1, fill_method=None)
    for lag in lags:
        df[f"ret_lag_{lag}"] = df["rate"].pct_change(lag, fill_method=None)

    df["roll_mean_5"] = ret_1.rolling(5).mean()
    df["roll_std_5"] = ret_1.rolling(5).std()

    return df.iloc[:-1].replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)


def render_logreg_forecast(pair_df: pd.DataFrame, lags: tuple[int, ...] = (1, 2, 3, 5)) -> None:
    st.subheader("Прогноз направления (LogisticRegression)")

    history_series = _prepare_series(pair_df)
    feat_df = build_logreg_features(history_series, lags=lags)
    feature_cols = [f"ret_lag_{l}" for l in lags] + ["roll_mean_5", "roll_std_5"]

    if feat_df.empty or len(feat_df) < 15 or feat_df["target"].nunique() < 2:
        st.info("Недостаточно данных или в истории был только один исход (рост/падение) для логистической регрессии.")
        return

    test_size = min(7, max(3, len(feat_df) // 5))
    train_df = feat_df.iloc[:-test_size]
    test_df = feat_df.iloc[-test_size:]

    if len(train_df) < 10 or train_df["target"].nunique() < 2:
        st.info("В обучающей выборке слишком мало данных или только один класс.")
        return

    horizon = st.slider("Горизонт оценки (дней)", 1, 14, 5)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(train_df[feature_cols], train_df["target"])

    test_pred = clf.predict(test_df[feature_cols])
    acc = accuracy_score(test_df["target"], test_pred)

    # Переобучаем на всей истории для финальной оценки
    clf.fit(feat_df[feature_cols], feat_df["target"])

    rets = (
        history_series["rate"]
        .pct_change(1, fill_method=None)
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .to_numpy(dtype=float)
    )

    if len(rets) < max(lags):
        st.info("Недостаточно доходностей для расчёта признаков прогноза.")
        return

    last_row = {f"ret_lag_{l}": float(rets[-l]) for l in lags}
    last_row["roll_mean_5"] = float(np.mean(rets[-5:]))
    last_row["roll_std_5"] = float(np.std(rets[-5:], ddof=1)) if len(rets) >= 2 else 0.0

    X_next = pd.DataFrame([last_row])[feature_cols]
    prob_up = float(clf.predict_proba(X_next)[0, 1])

    last_date = history_series["date"].iloc[-1]
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D")
    forecast_df = pd.DataFrame({
        "date": future_dates,
        "prob_up": round(prob_up, 4),
        "signal": "Рост" if prob_up >= 0.5 else "Падение/флэт",
    })

    st.metric(
        "Вероятность роста на следующем шаге",
        f"{prob_up * 100:.1f}%",
        delta=f"Accuracy на тесте: {acc * 100:.1f}%",
    )
    st.dataframe(forecast_df, use_container_width=True, hide_index=True)


col1, col2 = st.columns([2, 1])
with col1:
    currency = st.selectbox("Валюта", [c for c in CURRENCIES if c != BASE])
with col2:
    days = st.slider("Период (дней)", 7, 180, 60)

end_date = date.today()
start_date = end_date - timedelta(days=days)

try:
    df = get_rates(BASE, tuple(CURRENCIES), start_date.isoformat(), end_date.isoformat())
except requests.RequestException as exc:
    st.error(f"Не удалось получить данные от сервиса: {exc}")
    st.stop()

pair_df = df[df["quote"] == currency].sort_values("date")

if pair_df.empty:
    st.warning(f"Для {currency} нет данных в ответе API.")
    st.stop()

last_rate = float(pair_df["rate"].iloc[-1])
delta = f"{last_rate - float(pair_df['rate'].iloc[0]):+.4f}" if len(pair_df) >= 2 else None
st.metric(f"{BASE} → {currency}", f"{last_rate:.4f}", delta=delta)

if len(pair_df) >= 2:
    st.line_chart(pair_df, x="date", y="rate")
    render_logreg_forecast(pair_df)
else:
    st.info("Для этой валюты доступен только текущий курс (без истории), поэтому график и прогноз не строятся.")
    st.dataframe(pair_df[["date", "base", "quote", "rate"]], use_container_width=True, hide_index=True)