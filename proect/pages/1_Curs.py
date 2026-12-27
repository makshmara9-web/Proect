from datetime import date, timedelta

import pandas as pd
import requests
import streamlit as st

st.title("Курс валют")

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
        updated = pd.Timestamp.normalize()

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


col1, col2 = st.columns([2, 1])
with col1:
    currency = st.selectbox("Валюта", [c for c in CURRENCIES if c != BASE])
with col2:
    days = st.slider("Период (дней)", 7, 180, 30)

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
else:
    st.info("Для этой валюты доступен только текущий курс (без истории), поэтому график не строится.")
    st.dataframe(pair_df[["date", "base", "quote", "rate"]], use_container_width=True, hide_index=True)