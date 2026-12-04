"""가격 데이터: yfinance(수정 OHLC) · DataGuide 엑셀 · 로컬 csv, 일간 → 주간 · 월간.

yfinance 는 ``auto_adjust=True`` 로 받는다. 종가는 분할 · 배당을 반영한 수정종가(논문 Sec. 4.1)이고, 시가 · 고가 ·
저가도 같은 비율로 조정된다. 지수(^KS11, ^KQ11)는 배당이 없어 가격지수 그대로다. 받은 데이터는 ``data_dir`` 에
csv 로 저장해 다음 실행에서 다시 쓴다(``refresh=True`` 면 새로 받는다).

파일은 두 가지를 읽는다. ``.xlsx`` 는 DataGuide 형식(위쪽 메타데이터 몇 줄 뒤 ``D A T E | 종가지수 | 시가지수 | 고가지수 |
저가지수`` 머리행, 열 순서와 무관하게 머리글로 찾음)이고, ``.csv`` 는 ``date, close`` (+ ``open, high, low``, ``adj close``)
이다. 파일 데이터는 시가 · 고가 · 저가가 믿을 수 없는 행(시가 = 고가 = 저가 = 종가인 자리채움 행, 종가 · 시가가 고가 · 저가
밖에 있는 stale 행)의 시가 · 고가 · 저가를 비운다. 종가는 그대로 쓴다. 티커 자리에 ``NAME=경로`` 를 주면 결과에 NAME 으로 표시된다.

주기는 ``D``(일간), ``W``(주간), ``M``(월간: 달력 월)이다. 주 경계는 토요일이다(일요일 ~ 토요일). 월~금만 있는 데이터는 월~금
한 주와 같고, 1998 년까지 있던 토요일 장(DataGuide)은 앞선 월~금 주에 묶인다. 주간 · 월간 봉의 날짜는 그 기간의 마지막
거래일, 시가 = 첫 거래일 시가, 고가 = 최고, 저가 = 최저, 종가 = 마지막 거래일 종가다.
"""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

G7_ETFS = {"SPY": "US (S&P 500)", "EWJ": "Japan", "EWU": "UK", "EWG": "Germany", "EWQ": "France",
           "EWC": "Canada", "EWI": "Italy"}
KOREA_INDICES = {"^KS11": "KOSPI", "^KQ11": "KOSDAQ"}
UNIVERSES = {"g7": list(G7_ETFS), "korea": list(KOREA_INDICES), "all": list(G7_ETFS) + list(KOREA_INDICES)}
LABELS = {**G7_ETFS, **KOREA_INDICES}

FREQS = ("D", "W", "M")
PERIODS_PER_YEAR = {"D": 252, "W": 52, "M": 12}
FREQ_NAMES = {"D": "daily", "W": "weekly", "M": "monthly"}
_PERIOD_RULE = {"W": "W-SAT", "M": "M"}
COLUMNS = ("open", "high", "low", "close")


def cache_file(ticker: str) -> str:
    """'^KS11' → 'IDX_KS11.csv' (파일 이름에 쓸 수 없는 문자는 _ 로)."""
    safe = re.sub(r"[^0-9A-Za-z._-]+", "_", ticker.replace("^", "IDX_")).strip("_")
    return f"{safe}.csv"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """날짜 정렬 · 중복 제거 · 종가가 없거나 0 이하인 행 제거. 고가 · 저가가 종가를 감싸지 못하는 행은 고가 · 저가를 비운다."""
    df = df.copy()
    df.index = pd.DatetimeIndex(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index = df.index.normalize()
    df.index.name = "date"
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    df = df[list(COLUMNS)].astype(float).sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df[df["close"].notna() & (df["close"] > 0)]
    tol = 1e-6 * df["close"]
    bad = ((df["high"] <= 0) | (df["low"] <= 0) | (df["high"] < df["low"])
           | (df["close"] > df["high"] + tol) | (df["close"] < df["low"] - tol))
    if bad.any():
        logger.warning("%d rows with inconsistent high/low → set to NaN", int(bad.sum()))
        df.loc[bad, ["open", "high", "low"]] = np.nan
    return df


def download_yf(ticker: str, start: str = "1980-01-01", retries: int = 4) -> pd.DataFrame:
    import yfinance as yf

    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            raw = yf.download(ticker, start=start, auto_adjust=True, actions=False, progress=False,
                              multi_level_index=False, threads=False)
            if raw is not None and len(raw):
                raw = raw.rename(columns=str.lower)
                return clean(raw)
        except Exception as e:  # 네트워크 · rate limit
            last_err = e
        time.sleep(2 ** attempt)
    raise RuntimeError(f"yfinance 에서 {ticker} 를 받지 못했습니다") from last_err


def mask_untrusted_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """파일 데이터에서 시가 · 고가 · 저가를 믿을 수 없는 행의 시가 · 고가 · 저가를 비운다 (종가는 그대로).

    시가 = 고가 = 저가 = 종가인 행은 지수 데이터에서 자연스럽게 나오지 않으므로 시가 · 고가 · 저가가 없던 기간의 자리채움으로
    본다. 시가가 고가 · 저가 밖에 있는 행은 전날 값이 복사된 stale 행이다(종가가 밖에 있는 행은 ``clean`` 이 이미 비운다).
    """
    df = df.copy()
    tol = 1e-6 * df["close"]
    flat = (df["open"] == df["high"]) & (df["high"] == df["low"]) & (df["low"] == df["close"])
    stale = (df["open"] > df["high"] + tol) | (df["open"] < df["low"] - tol)
    bad = (flat | stale).fillna(False)
    if bad.any():
        logger.info("%d rows with placeholder (open=high=low=close: %d) or stale (open outside high/low: %d) OHLC → "
                    "open/high/low set to NaN", int(bad.sum()), int(flat.sum()), int(stale.sum()))
        df.loc[bad, ["open", "high", "low"]] = np.nan
    return df


_DATE_NAMES = ("date", "dates", "datetime", "날짜", "일자", "일시")
_DG_COLUMNS = {"close": ("종가지수", "종가", "close", "adjclose"), "open": ("시가지수", "시가", "open"),
               "high": ("고가지수", "고가", "high"), "low": ("저가지수", "저가", "low")}


def _norm(x) -> str:
    return re.sub(r"[\s_.\-]+", "", str(x)).lower()


def load_dataguide(path: str, sheet=0) -> pd.DataFrame:
    """DataGuide 엑셀 → OHLC. 첫 열이 날짜 머리글(``D A T E``)인 행을 머리행으로 삼고, 그 아래를 읽는다."""
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    first = raw.iloc[:, 0].map(_norm)
    hits = first.index[first.isin(_DATE_NAMES)]
    if len(hits) == 0:
        raise ValueError(f"{path}: 첫 열에서 날짜 머리글(D A T E)을 찾지 못했습니다")
    head = [_norm(c) for c in raw.iloc[raw.index.get_loc(hits[0])]]
    body = raw.iloc[raw.index.get_loc(hits[0]) + 1:]
    out = {}
    for key, names in _DG_COLUMNS.items():
        col = next((i for i, h in enumerate(head) if h in names), None)
        if col is None:
            if key == "close":
                raise ValueError(f"{path}: 종가 열을 찾지 못했습니다. 머리글: {head}")
            continue
        out[key] = pd.to_numeric(body.iloc[:, col], errors="coerce").to_numpy()
    df = pd.DataFrame(out, index=pd.to_datetime(body.iloc[:, 0], errors="coerce"))
    df = clean(df[df.index.notna()])
    return mask_untrusted_ohlc(df)


def load_csv(path: str) -> pd.DataFrame:
    """``date, close`` (+ ``open, high, low``, ``adj close``) csv. 수정종가 열이 있으면 OHLC 를 같은 비율로 조정한다."""
    raw = pd.read_csv(path)
    raw.columns = [re.sub(r"[\s_]+", "", str(c)).lower() for c in raw.columns]
    dcol = next((c for c in ("date", "datetime", "날짜", "일자") if c in raw.columns), raw.columns[0])
    df = raw.set_index(pd.to_datetime(raw.pop(dcol)))
    if "adjclose" in df.columns:
        ratio = df["adjclose"] / df["close"]
        for c in ("open", "high", "low"):
            if c in df.columns:
                df[c] = df[c] * ratio
        df["close"] = df["adjclose"]
    if "close" not in df.columns:
        raise ValueError(f"{path}: close 열이 없습니다. 열: {list(df.columns)}")
    return mask_untrusted_ohlc(clean(df))


def load_prices(spec: str, data_dir: str = "data", refresh: bool = False) -> Tuple[str, pd.DataFrame]:
    """``spec`` 이 파일 경로(``.xlsx`` = DataGuide, 그 밖 = csv)면 파일로, 아니면 yfinance 티커로 읽는다.

    ``NAME=경로`` 형식이면 NAME 을 이름으로 쓴다 (``=`` 뒤가 실제 파일일 때만 — ``GC=F`` 같은 티커는 그대로 티커다).
    (이름, 일간 OHLC) 를 돌려준다."""
    name = None
    if "=" in spec and os.path.isfile(spec.split("=", 1)[1]):
        name, spec = spec.split("=", 1)
    if os.path.isfile(spec):
        ext = os.path.splitext(spec)[1].lower()
        df = load_dataguide(spec) if ext in (".xlsx", ".xlsm", ".xls") else load_csv(spec)
        return name or os.path.splitext(os.path.basename(spec))[0], df
    path = os.path.join(data_dir, cache_file(spec))
    if refresh or not os.path.exists(path):
        df = download_yf(spec)
        os.makedirs(data_dir, exist_ok=True)
        df.to_csv(path)
        logger.info("downloaded %s: %d rows %s ~ %s → %s", spec, len(df), df.index[0].date(), df.index[-1].date(), path)
    # 수정주가는 내려받을 때마다 상대오차 ~1e-6 으로 달라지고 LightGBM 결과도 그만큼 흔들리므로, 첫 실행부터 저장한
    # 파일을 그대로(round_trip) 읽어 같은 캐시로는 항상 같은 결과가 나오게 한다.
    return spec, clean(pd.read_csv(path, index_col=0, parse_dates=True, float_precision="round_trip"))


def resample(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """일간 OHLC → ``freq`` 봉. 기간 중 하루라도 시가 · 고가 · 저가가 없으면 그 봉의 시가 · 고가 · 저가는 비운다."""
    if freq == "D":
        return df.copy()
    if freq not in _PERIOD_RULE:
        raise ValueError(f"freq must be one of {FREQS}, got {freq!r}")
    key = df.index.to_period(_PERIOD_RULE[freq])
    g = df.groupby(key)
    full = df[["open", "high", "low"]].notna().all(axis=1).groupby(key).all()
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                        "close": g["close"].last()})
    out.loc[~full.to_numpy(), ["open", "high", "low"]] = np.nan
    out.index = pd.DatetimeIndex(pd.Series(df.index, index=df.index).groupby(key).last().to_numpy(), name="date")
    return out
