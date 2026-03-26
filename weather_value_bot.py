import csv
import json
import math
import os
import re
import time
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime, date, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from dateutil import parser as dtparser

POLY_GAMMA_EVENTS_URL = "https://gamma-api.polymarket.com/events"
OPEN_METEO_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

REQUEST_TIMEOUT = 30
USER_AGENT = "weather-value-bot/10.0"

# Bankroll
BANKROLL_USD = float(os.getenv("BANKROLL_USD", "60"))

# Market scan
MIN_EDGE = float(os.getenv("MIN_EDGE", "0.06"))
MIN_LIQUIDITY = float(os.getenv("MIN_LIQUIDITY", "20"))
MIN_VOLUME = float(os.getenv("MIN_VOLUME", "20"))
MAX_EVENTS = int(os.getenv("MAX_EVENTS", "500"))
MAX_FORECAST_DAYS = int(os.getenv("MAX_FORECAST_DAYS", "10"))
MAX_ALERTS = int(os.getenv("MAX_ALERTS", "15"))

# Model calibration
SIGMA_C = float(os.getenv("SIGMA_C", "2.4"))
SIGMA_F = float(os.getenv("SIGMA_F", "4.3"))
EDGE_BET_MIN_PRICE = float(os.getenv("EDGE_BET_MIN_PRICE", "0.03"))
EDGE_BET_MAX_PRICE = float(os.getenv("EDGE_BET_MAX_PRICE", "0.90"))
BASE_SHRINK = float(os.getenv("BASE_SHRINK", "0.55"))
TERMINAL_SHRINK = float(os.getenv("TERMINAL_SHRINK", "0.40"))

# Quality / tiering
MIN_DISTANCE_C = float(os.getenv("MIN_DISTANCE_C", "1.0"))
MIN_DISTANCE_F = float(os.getenv("MIN_DISTANCE_F", "1.8"))
STRONG_DISTANCE_C = float(os.getenv("STRONG_DISTANCE_C", "2.0"))
STRONG_DISTANCE_F = float(os.getenv("STRONG_DISTANCE_F", "3.6"))
STALE_LIQUIDITY_THRESHOLD = float(os.getenv("STALE_LIQUIDITY_THRESHOLD", "100"))
STALE_VOLUME_THRESHOLD = float(os.getenv("STALE_VOLUME_THRESHOLD", "100"))
NEIGHBOR_SHAPE_TOLERANCE = float(os.getenv("NEIGHBOR_SHAPE_TOLERANCE", "0.35"))

# Timing logic
EARLY_HOURS = float(os.getenv("EARLY_HOURS", "36"))
READY_MIN_HOURS = float(os.getenv("READY_MIN_HOURS", "6"))
EARLY_ENTRY_MIN_EDGE = float(os.getenv("EARLY_ENTRY_MIN_EDGE", "0.20"))

# Sizing
SIZE_STRONG_PCT = float(os.getenv("SIZE_STRONG_PCT", "0.05"))   # 5%
SIZE_MEDIUM_PCT = float(os.getenv("SIZE_MEDIUM_PCT", "0.03"))   # 3%
SIZE_SMALL_PCT = float(os.getenv("SIZE_SMALL_PCT", "0.02"))     # 2%
SIZE_TINY_PCT = float(os.getenv("SIZE_TINY_PCT", "0.01"))       # 1%

OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "output"))
RUNS_DIR = OUTPUT_DIR / "runs"

OPEN_TRADES_FILE = OUTPUT_DIR / "paper_trades_open.json"
CLOSED_TRADES_FILE = OUTPUT_DIR / "paper_trades_closed.json"
PAPER_REPORT_FILE = OUTPUT_DIR / "paper_performance_report.md"
PAPER_JOURNAL_CSV = OUTPUT_DIR / "paper_trades_journal.csv"

session = requests.Session()
session.headers.update({"User-Agent": USER_AGENT})


def log(msg: str) -> None:
    print(msg, flush=True)


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)


def save_json_file(path: Path, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def save_text_file(path: Path, text: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def load_json_file(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def safe_float(value: Any, default: Optional[float] = 0.0) -> Optional[float]:
    try:
        if value is None:
            return default
        if isinstance(value, (int, float)):
            return float(value)
        return float(str(value))
    except Exception:
        return default


def maybe_json_array(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return []
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            return []
    return []


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def norm_cdf(x: float, mu: float, sigma: float) -> float:
    if sigma <= 0:
        return 1.0 if x >= mu else 0.0
    z = (x - mu) / (sigma * math.sqrt(2))
    return 0.5 * (1 + math.erf(z))


def parse_date_any(text: str) -> Optional[date]:
    text = text.strip().replace("?", "")
    now = datetime.now(timezone.utc).date()

    try:
        dt = dtparser.parse(text, fuzzy=True, default=datetime(now.year, 1, 1))
        d = dt.date()
        if d.year == 1900:
            d = d.replace(year=now.year)
        return d
    except Exception:
        pass

    m = re.search(r"([A-Za-z]+)\s+(\d{1,2})", text)
    if m:
        month_day = f"{m.group(1)} {m.group(2)} {now.year}"
        try:
            return dtparser.parse(month_day, fuzzy=True).date()
        except Exception:
            return None
    return None


def normalize_city_name(city: str) -> str:
    city = city.strip()
    city = re.sub(r"\s+", " ", city)
    aliases = {
        "la": "Los Angeles",
        "nyc": "New York",
        "washington dc": "Washington",
        "washington, dc": "Washington",
        "taipei city": "Taipei",
        "sao paulo": "São Paulo",
    }
    return aliases.get(city.lower(), city)


def extract_city_from_event_title(title: str) -> Optional[str]:
    patterns = [
        r"highest temperature in (.+?) on ",
        r"high temperature in (.+?) on ",
        r"maximum temperature in (.+?) on ",
        r"max temperature in (.+?) on ",
        r"temperature in (.+?) on ",
    ]
    for pat in patterns:
        m = re.search(pat, title, flags=re.IGNORECASE)
        if m:
            return normalize_city_name(m.group(1).strip())
    return None


def extract_date_from_event_title(title: str) -> Optional[date]:
    patterns = [
        r"\bon\s+([A-Za-z]+\s+\d{1,2},?\s+\d{4})\b",
        r"\bon\s+([A-Za-z]+\s+\d{1,2})\b",
    ]
    for pat in patterns:
        m = re.search(pat, title, flags=re.IGNORECASE)
        if m:
            return parse_date_any(m.group(1))
    return None


@dataclass
class OutcomeBucket:
    label: str
    lower: Optional[float]
    upper: Optional[float]
    unit: str


def is_temperature_event_title(title: str) -> bool:
    patterns = [
        r"highest temperature",
        r"high temperature",
        r"maximum temperature",
        r"max temperature",
        r"temperature",
    ]
    t = title.lower()
    return any(re.search(p, t) for p in patterns)


def clean_bucket_label(label: str) -> str:
    s = label.strip()
    s = s.replace("−", "-").replace("–", "-").replace("—", "-")
    s = s.replace("º", "°")
    s = re.sub(r"\s+", " ", s)

    m = re.search(r"\bbe\b(.+)$", s, flags=re.IGNORECASE)
    if m:
        s = m.group(1).strip()

    s = re.sub(r"\s+on\s+[A-Za-z]+\s+\d{1,2}(?:,?\s+\d{4})?\??$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^\bbetween\s+", "", s, flags=re.IGNORECASE)
    return s.strip()


def detect_temp_unit(labels: List[str], text: str) -> Optional[str]:
    joined = " ".join(labels) + " " + text
    if "°f" in joined.lower():
        return "F"
    if "°c" in joined.lower():
        return "C"

    nums = []
    for label in labels:
        nums.extend([int(n) for n in re.findall(r"-?\d+", clean_bucket_label(label))])
    if nums:
        avg = sum(nums) / len(nums)
        return "F" if avg > 60 else "C"
    return None


def parse_outcome_bucket(label: str, unit: str) -> Optional[OutcomeBucket]:
    s = clean_bucket_label(label)
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", s)]

    if "or below" in s.lower():
        if nums:
            return OutcomeBucket(label=label, lower=None, upper=nums[0], unit=unit)

    if "or above" in s.lower() or "higher" in s.lower():
        if nums:
            return OutcomeBucket(label=label, lower=nums[0], upper=None, unit=unit)

    if len(nums) == 1:
        return OutcomeBucket(label=label, lower=nums[0], upper=nums[0], unit=unit)

    if len(nums) >= 2:
        lo, hi = nums[0], nums[1]
        if lo > hi:
            lo, hi = hi, lo
        return OutcomeBucket(label=label, lower=lo, upper=hi, unit=unit)

    return None


def is_terminal_bucket(bucket: OutcomeBucket) -> bool:
    return bucket.lower is None or bucket.upper is None


def bucket_truth_from_value(bucket: OutcomeBucket, value: float) -> bool:
    if bucket.lower is None and bucket.upper is not None:
        return value <= bucket.upper
    if bucket.upper is None and bucket.lower is not None:
        return value >= bucket.lower
    if bucket.lower is not None and bucket.upper is not None:
        return bucket.lower <= value <= bucket.upper
    return False


def bucket_probability(bucket: OutcomeBucket, mu: float, sigma: float) -> float:
    if bucket.lower is None and bucket.upper is not None:
        return norm_cdf(bucket.upper + 0.5, mu, sigma)

    if bucket.upper is None and bucket.lower is not None:
        return 1.0 - norm_cdf(bucket.lower - 0.5, mu, sigma)

    if bucket.lower is not None and bucket.upper is not None:
        lo = bucket.lower - 0.5
        hi = bucket.upper + 0.5
        return max(0.0, norm_cdf(hi, mu, sigma) - norm_cdf(lo, mu, sigma))

    return 0.0


def calibrated_probability(raw_model_prob: float, market_prob: float, bucket: OutcomeBucket) -> float:
    shrink = TERMINAL_SHRINK if is_terminal_bucket(bucket) else BASE_SHRINK
    return shrink * raw_model_prob + (1.0 - shrink) * market_prob


def model_outcome_distribution(labels: List[str], forecast_temp: float, unit: str) -> Dict[str, float]:
    sigma = SIGMA_C if unit == "C" else SIGMA_F
    probs = {}

    for label in labels:
        bucket = parse_outcome_bucket(label, unit)
        if bucket is None:
            continue
        probs[label] = bucket_probability(bucket, forecast_temp, sigma)

    total = sum(probs.values())
    if total <= 0:
        return {}

    return {k: v / total for k, v in probs.items()}


def fetch_weather_events(limit_total: int = MAX_EVENTS, active_only: bool = True) -> List[Dict[str, Any]]:
    all_events: List[Dict[str, Any]] = []
    offset = 0
    page_size = 100

    while len(all_events) < limit_total:
        params = {
            "tag_slug": "weather",
            "limit": page_size,
            "offset": offset,
        }
        if active_only:
            params["active"] = "true"
            params["closed"] = "false"

        resp = session.get(POLY_GAMMA_EVENTS_URL, params=params, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        batch = resp.json()

        if not isinstance(batch, list) or not batch:
            break

        all_events.extend(batch)
        offset += page_size
        if len(batch) < page_size:
            break

        time.sleep(0.08)

    return all_events[:limit_total]


def geocode_city(city: str) -> Optional[Dict[str, Any]]:
    params = {"name": city, "count": 5, "language": "en", "format": "json"}
    resp = session.get(OPEN_METEO_GEOCODE_URL, params=params, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    data = resp.json()
    results = data.get("results") or []
    if not results:
        return None

    best = results[0]
    for result in results:
        feature_code = (result.get("feature_code") or "").upper()
        if feature_code in {"PPLC", "PPLA", "PPLA2", "PPLA3", "PPL"}:
            best = result
            break
    return best


def fetch_daily_forecast(lat: float, lon: float, target_date: date, unit: str) -> Optional[float]:
    today = datetime.now(timezone.utc).date()
    days_ahead = (target_date - today).days
    if days_ahead < 0 or days_ahead > MAX_FORECAST_DAYS:
        return None

    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "temperature_2m_max",
        "forecast_days": max(1, min(16, days_ahead + 1)),
        "timezone": "UTC",
        "temperature_unit": "fahrenheit" if unit == "F" else "celsius",
    }
    resp = session.get(OPEN_METEO_FORECAST_URL, params=params, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    data = resp.json()

    daily = data.get("daily") or {}
    times = daily.get("time") or []
    temps = daily.get("temperature_2m_max") or []

    target_str = target_date.isoformat()
    for t, temp in zip(times, temps):
        if t == target_str:
            return float(temp)

    return None


def fetch_daily_actual(lat: float, lon: float, target_date: date, unit: str) -> Optional[float]:
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": target_date.isoformat(),
        "end_date": target_date.isoformat(),
        "daily": "temperature_2m_max",
        "timezone": "UTC",
        "temperature_unit": "fahrenheit" if unit == "F" else "celsius",
    }
    resp = session.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    data = resp.json()

    daily = data.get("daily") or {}
    temps = daily.get("temperature_2m_max") or []
    if temps:
        return float(temps[0])
    return None


def extract_child_label(child: Dict[str, Any]) -> Optional[str]:
    for key in ("title", "question", "name"):
        v = child.get(key)
        if isinstance(v, str) and v.strip():
            return v.strip()
    return None


def extract_yes_price_binary(child: Dict[str, Any]) -> Optional[float]:
    outcomes = maybe_json_array(child.get("outcomes"))
    prices = maybe_json_array(child.get("outcomePrices"))

    if len(outcomes) == 2 and len(prices) == 2:
        parsed_prices = [safe_float(x, None) for x in prices]
        if all(p is not None for p in parsed_prices):
            p0 = clamp(parsed_prices[0], 0.0, 1.0)
            p1 = clamp(parsed_prices[1], 0.0, 1.0)
            outcome_names = [str(x).strip().lower() for x in outcomes]

            if "yes" in outcome_names[0] and "no" in outcome_names[1]:
                return p0
            if "no" in outcome_names[0] and "yes" in outcome_names[1]:
                return p1

            return p0

    for key in ("yesPrice", "yes_price", "probability", "price", "lastTradePrice", "midpoint"):
        if key in child:
            p = safe_float(child.get(key), None)
            if p is not None and 0.0 <= p <= 1.0:
                return p

    return None


def extract_child_liquidity(child: Dict[str, Any]) -> float:
    return safe_float(child.get("liquidity"), 0.0) or 0.0


def extract_child_volume(child: Dict[str, Any]) -> float:
    return safe_float(child.get("volume"), 0.0) or 0.0


@dataclass
class ChildBucketMarket:
    label: str
    yes_price: float
    liquidity: float
    volume: float
    slug: str
    condition_id: str
    raw_outcomes: List[Any]
    raw_outcome_prices: List[Any]


def build_bucket_markets_from_event(event: Dict[str, Any]) -> List[ChildBucketMarket]:
    children = event.get("markets", []) or []
    result: List[ChildBucketMarket] = []

    for child in children:
        if not isinstance(child, dict):
            continue

        label = extract_child_label(child)
        yes_price = extract_yes_price_binary(child)

        if not label or yes_price is None:
            continue
        if not re.search(r"-?\d+", label):
            continue

        result.append(
            ChildBucketMarket(
                label=label,
                yes_price=clamp(yes_price, 0.0, 1.0),
                liquidity=extract_child_liquidity(child),
                volume=extract_child_volume(child),
                slug=str(child.get("slug") or ""),
                condition_id=str(child.get("conditionId") or ""),
                raw_outcomes=maybe_json_array(child.get("outcomes")),
                raw_outcome_prices=maybe_json_array(child.get("outcomePrices")),
            )
        )
    return result


def inversion_score(children: List[ChildBucketMarket], unit: str, forecast_temp: float) -> Dict[str, float]:
    keep_score = 0.0
    flip_score = 0.0

    for child in children:
        bucket = parse_outcome_bucket(child.label, unit)
        if bucket is None:
            continue

        truth = bucket_truth_from_value(bucket, forecast_temp)
        p = child.yes_price
        if truth:
            keep_score += p
            flip_score += (1.0 - p)
        else:
            keep_score += (1.0 - p)
            flip_score += p

    return {"keep_score": keep_score, "flip_score": flip_score}


def maybe_flip_children(children: List[ChildBucketMarket], unit: str, forecast_temp: float) -> Tuple[List[ChildBucketMarket], bool]:
    scores = inversion_score(children, unit, forecast_temp)
    if scores["flip_score"] > scores["keep_score"]:
        flipped = []
        for child in children:
            flipped.append(
                ChildBucketMarket(
                    label=child.label,
                    yes_price=round(1.0 - child.yes_price, 6),
                    liquidity=child.liquidity,
                    volume=child.volume,
                    slug=child.slug,
                    condition_id=child.condition_id,
                    raw_outcomes=child.raw_outcomes,
                    raw_outcome_prices=child.raw_outcome_prices,
                )
            )
        return flipped, True
    return children, False


def threshold_distance(bucket: OutcomeBucket, forecast_temp: float) -> float:
    if bucket.lower is None and bucket.upper is not None:
        return bucket.upper - forecast_temp
    if bucket.upper is None and bucket.lower is not None:
        return forecast_temp - bucket.lower
    if bucket.lower is not None and bucket.upper is not None:
        center = (bucket.lower + bucket.upper) / 2.0
        return -abs(forecast_temp - center)
    return -999.0


def label_sort_key(label: str, unit: str) -> float:
    bucket = parse_outcome_bucket(label, unit)
    if bucket is None:
        return 0.0
    if bucket.lower is None and bucket.upper is not None:
        return bucket.upper - 1000
    if bucket.upper is None and bucket.lower is not None:
        return bucket.lower + 1000
    if bucket.lower is not None and bucket.upper is not None:
        return (bucket.lower + bucket.upper) / 2.0
    return 0.0


def neighbor_consistency(best_idx: int, rows: List[Dict[str, Any]], unit: str) -> Dict[str, Any]:
    best_bucket = parse_outcome_bucket(rows[best_idx]["label"], unit)
    if best_bucket is None:
        return {"ok": True, "reason": "no parsed bucket"}

    if is_terminal_bucket(best_bucket):
        return {"ok": True, "reason": "terminal bucket neighbor check skipped"}

    neighbors = []
    if best_idx - 1 >= 0:
        neighbors.append(rows[best_idx - 1])
    if best_idx + 1 < len(rows):
        neighbors.append(rows[best_idx + 1])

    if not neighbors:
        return {"ok": True, "reason": "no neighbors"}

    best_model = rows[best_idx]["model_prob"]
    neighbor_models = [n["model_prob"] for n in neighbors]
    max_neighbor = max(neighbor_models) if neighbor_models else 0.0

    if best_model > 0.85 and max_neighbor < NEIGHBOR_SHAPE_TOLERANCE * best_model:
        return {
            "ok": False,
            "reason": f"isolated spike: best_model={best_model:.2f}, max_neighbor={max_neighbor:.2f}"
        }

    return {"ok": True, "reason": "neighbor shape ok"}


def market_is_stale(liquidity: float, volume: float) -> bool:
    return liquidity < STALE_LIQUIDITY_THRESHOLD and volume < STALE_VOLUME_THRESHOLD


def classify_tier(
    edge: float,
    distance: float,
    unit: str,
    sanity_passed: bool,
    stale: bool,
    neighbor_ok: bool
) -> Tuple[str, List[str]]:
    reasons = []

    min_dist = MIN_DISTANCE_C if unit == "C" else MIN_DISTANCE_F
    strong_dist = STRONG_DISTANCE_C if unit == "C" else STRONG_DISTANCE_F

    if not sanity_passed:
        return "C", ["sanity failed"]

    if distance < 0:
        return "C", [f"wrong direction distance={distance:.2f}"]

    if not neighbor_ok:
        reasons.append("neighbor shape suspicious")

    if stale:
        reasons.append("market likely stale")

    if edge >= 0.20 and distance >= strong_dist and not stale and neighbor_ok:
        reasons.append("large edge")
        reasons.append("strong threshold distance")
        return "A", reasons

    if edge >= MIN_EDGE and distance >= min_dist:
        reasons.append("positive edge")
        reasons.append("acceptable threshold distance")
        return ("B" if (stale or not neighbor_ok) else "A"), reasons

    reasons.append("edge or distance too weak")
    return "C", reasons


def hours_to_target_end(target_date: date) -> float:
    target_dt = datetime(target_date.year, target_date.month, target_date.day, 23, 59, tzinfo=timezone.utc)
    now_dt = datetime.now(timezone.utc)
    delta = target_dt - now_dt
    return delta.total_seconds() / 3600.0


def classify_timing(
    hours_left: float,
    tier: str,
    edge: float,
    distance: float,
    unit: str,
) -> Tuple[str, List[str]]:
    reasons = []
    strong_dist = STRONG_DISTANCE_C if unit == "C" else STRONG_DISTANCE_F

    if hours_left > EARLY_HOURS:
        if tier == "A" and edge >= EARLY_ENTRY_MIN_EDGE and distance >= strong_dist:
            reasons.append("early but exceptionally strong")
            return "READY", reasons
        reasons.append("too early")
        return "WAIT", reasons

    if READY_MIN_HOURS <= hours_left <= EARLY_HOURS:
        reasons.append("sweet spot")
        return "READY", reasons

    if 0 <= hours_left < READY_MIN_HOURS:
        reasons.append("late entry window")
        return "LATE", reasons

    reasons.append("target already passed")
    return "LATE", reasons


def suggest_size_pct(
    tier: str,
    timing: str,
    edge: float,
    distance: float,
    unit: str,
) -> float:
    strong_dist = STRONG_DISTANCE_C if unit == "C" else STRONG_DISTANCE_F

    if timing == "WAIT":
        return 0.0
    if tier == "C":
        return 0.0

    if tier == "A":
        if edge >= 0.20 and distance >= strong_dist:
            return SIZE_STRONG_PCT if timing == "READY" else SIZE_MEDIUM_PCT
        if edge >= 0.10:
            return SIZE_MEDIUM_PCT if timing == "READY" else SIZE_SMALL_PCT
        return SIZE_SMALL_PCT if timing == "READY" else SIZE_TINY_PCT

    if tier == "B":
        return SIZE_TINY_PCT if timing == "READY" else 0.0

    return 0.0


@dataclass
class Signal:
    event_title: str
    city: str
    country: Optional[str]
    latitude: float
    longitude: float
    target_date: str
    hours_to_target_end: float
    unit: str
    forecast_temp_max: float
    best_outcome: str
    best_outcome_market_prob: float
    raw_model_prob: float
    best_outcome_model_prob: float
    edge: float
    expected_value_per_dollar: float
    threshold_distance: float
    liquidity: float
    volume: float
    slug: str
    condition_id: str
    child_count: int
    sanity_passed: bool
    inversion_applied: bool
    stale_market: bool
    neighbor_ok: bool
    tier: str
    timing: str
    size_pct: float
    size_usd: float
    rationale: List[str]
    outcomes: List[Dict[str, Any]]


def build_signal_from_event(event: Dict[str, Any], geo_cache: Dict[str, Any]) -> Optional[Signal]:
    title = str(event.get("title") or "").strip()
    if not title or not is_temperature_event_title(title):
        return None

    city = extract_city_from_event_title(title)
    if not city:
        return None

    target_date = extract_date_from_event_title(title)
    if not target_date:
        return None

    now_date = datetime.now(timezone.utc).date()
    days_ahead = (target_date - now_date).days
    if days_ahead < 0 or days_ahead > MAX_FORECAST_DAYS:
        return None

    children = build_bucket_markets_from_event(event)
    if len(children) < 2:
        return None

    labels = [c.label for c in children]
    unit = detect_temp_unit(labels, title)
    if unit not in {"C", "F"}:
        return None

    parsed = [parse_outcome_bucket(label, unit) for label in labels]
    if sum(1 for x in parsed if x is not None) < 2:
        return None

    total_liquidity = sum(c.liquidity for c in children)
    total_volume = sum(c.volume for c in children)
    if total_liquidity < MIN_LIQUIDITY and total_volume < MIN_VOLUME:
        return None

    if city not in geo_cache:
        geo = geocode_city(city)
        if not geo:
            return None
        geo_cache[city] = geo

    geo = geo_cache[city]
    lat = float(geo["latitude"])
    lon = float(geo["longitude"])
    country = geo.get("country")

    forecast_temp = fetch_daily_forecast(lat, lon, target_date, unit)
    if forecast_temp is None:
        return None

    children, inversion_applied = maybe_flip_children(children, unit, forecast_temp)

    labels = [c.label for c in children]
    raw_model_probs = model_outcome_distribution(labels, forecast_temp, unit)
    if not raw_model_probs:
        return None

    rows = []
    for child in children:
        bucket = parse_outcome_bucket(child.label, unit)
        if bucket is None:
            continue

        raw_model_prob = raw_model_probs.get(child.label, 0.0)
        cal_model_prob = calibrated_probability(raw_model_prob, child.yes_price, bucket)
        edge = cal_model_prob - child.yes_price

        rows.append({
            "label": child.label,
            "market_prob": round(child.yes_price, 4),
            "raw_model_prob": round(raw_model_prob, 4),
            "model_prob": round(cal_model_prob, 4),
            "edge": round(edge, 4),
            "ev_per_dollar": round(edge, 4),
            "slug": child.slug,
            "condition_id": child.condition_id,
            "liquidity": round(child.liquidity, 2),
            "volume": round(child.volume, 2),
            "raw_outcomes": child.raw_outcomes,
            "raw_outcome_prices": child.raw_outcome_prices,
            "clean_label": clean_bucket_label(child.label),
        })

    if not rows:
        return None

    rows.sort(key=lambda x: label_sort_key(x["label"], unit))
    best_idx = max(range(len(rows)), key=lambda i: rows[i]["edge"])
    best = rows[best_idx]

    best_bucket = parse_outcome_bucket(best["label"], unit)
    sanity_passed = best_bucket is not None and bucket_truth_from_value(best_bucket, forecast_temp)
    if not sanity_passed:
        return None

    dist = threshold_distance(best_bucket, forecast_temp)
    neighbor_check = neighbor_consistency(best_idx, rows, unit)
    neighbor_ok = bool(neighbor_check["ok"])
    stale = market_is_stale(float(best["liquidity"]), float(best["volume"]))

    tier, rationale = classify_tier(
        edge=float(best["edge"]),
        distance=dist,
        unit=unit,
        sanity_passed=sanity_passed,
        stale=stale,
        neighbor_ok=neighbor_ok,
    )
    rationale.append(neighbor_check["reason"])

    hours_left = hours_to_target_end(target_date)
    timing, timing_reasons = classify_timing(
        hours_left=hours_left,
        tier=tier,
        edge=float(best["edge"]),
        distance=dist,
        unit=unit,
    )
    rationale.extend(timing_reasons)

    size_pct = suggest_size_pct(
        tier=tier,
        timing=timing,
        edge=float(best["edge"]),
        distance=dist,
        unit=unit,
    )
    size_usd = round(BANKROLL_USD * size_pct, 2)

    return Signal(
        event_title=title,
        city=city,
        country=country,
        latitude=lat,
        longitude=lon,
        target_date=target_date.isoformat(),
        hours_to_target_end=round(hours_left, 2),
        unit=unit,
        forecast_temp_max=round(forecast_temp, 2),
        best_outcome=best["label"],
        best_outcome_market_prob=float(best["market_prob"]),
        raw_model_prob=float(best["raw_model_prob"]),
        best_outcome_model_prob=float(best["model_prob"]),
        edge=float(best["edge"]),
        expected_value_per_dollar=float(best["ev_per_dollar"]),
        threshold_distance=round(dist, 2),
        liquidity=float(best["liquidity"]),
        volume=float(best["volume"]),
        slug=str(best["slug"]),
        condition_id=str(best["condition_id"]),
        child_count=len(children),
        sanity_passed=sanity_passed,
        inversion_applied=inversion_applied,
        stale_market=stale,
        neighbor_ok=neighbor_ok,
        tier=tier,
        timing=timing,
        size_pct=round(size_pct, 4),
        size_usd=size_usd,
        rationale=rationale,
        outcomes=rows,
    )


def load_paper_trades() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    open_trades = load_json_file(OPEN_TRADES_FILE, [])
    closed_trades = load_json_file(CLOSED_TRADES_FILE, [])
    return open_trades, closed_trades


def save_paper_trades(open_trades: List[Dict[str, Any]], closed_trades: List[Dict[str, Any]]) -> None:
    save_json_file(OPEN_TRADES_FILE, open_trades)
    save_json_file(CLOSED_TRADES_FILE, closed_trades)


def trade_key(signal: Signal) -> str:
    return f"{signal.slug}|{signal.target_date}|YES"


def create_paper_trade(signal: Signal) -> Dict[str, Any]:
    entry_price = signal.best_outcome_market_prob
    stake = signal.size_usd
    shares = round(stake / entry_price, 6) if entry_price > 0 else 0.0

    return {
        "trade_id": str(uuid.uuid4()),
        "status": "OPEN",
        "opened_at": datetime.now(timezone.utc).isoformat(),
        "event_title": signal.event_title,
        "city": signal.city,
        "country": signal.country,
        "latitude": signal.latitude,
        "longitude": signal.longitude,
        "target_date": signal.target_date,
        "hours_to_target_end_at_entry": signal.hours_to_target_end,
        "unit": signal.unit,
        "forecast_temp_max_at_entry": signal.forecast_temp_max,
        "outcome_label": signal.best_outcome,
        "market_slug": signal.slug,
        "condition_id": signal.condition_id,
        "side": "YES",
        "entry_price": signal.best_outcome_market_prob,
        "raw_model_prob_at_entry": signal.raw_model_prob,
        "model_prob_at_entry": signal.best_outcome_model_prob,
        "edge_at_entry": signal.edge,
        "threshold_distance_at_entry": signal.threshold_distance,
        "tier_at_entry": signal.tier,
        "timing_at_entry": signal.timing,
        "size_pct": signal.size_pct,
        "size_usd": signal.size_usd,
        "shares": shares,
        "liquidity_at_entry": signal.liquidity,
        "volume_at_entry": signal.volume,
        "rationale_at_entry": signal.rationale,
        "actual_temp_max": None,
        "actual_source": None,
        "resolved_at": None,
        "result": None,
        "pnl_usd": None,
        "return_pct": None,
    }


def update_paper_trades(
    open_trades: List[Dict[str, Any]],
    closed_trades: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    today = datetime.now(timezone.utc).date()
    still_open = []
    newly_closed = []

    for trade in open_trades:
        try:
            target_date = parse_date_any(trade["target_date"])
            if target_date is None:
                still_open.append(trade)
                continue

            # Only resolve after the target day has fully passed
            if target_date >= today:
                still_open.append(trade)
                continue

            actual_temp = fetch_daily_actual(
                lat=float(trade["latitude"]),
                lon=float(trade["longitude"]),
                target_date=target_date,
                unit=trade["unit"],
            )

            if actual_temp is None:
                still_open.append(trade)
                continue

            bucket = parse_outcome_bucket(trade["outcome_label"], trade["unit"])
            if bucket is None:
                still_open.append(trade)
                continue

            won = bucket_truth_from_value(bucket, actual_temp)
            stake = float(trade["size_usd"])
            entry_price = float(trade["entry_price"])
            shares = float(trade["shares"])

            if won:
                payout = shares * 1.0
                pnl = round(payout - stake, 2)
                result = "WIN"
            else:
                pnl = round(-stake, 2)
                result = "LOSS"

            trade["status"] = "CLOSED"
            trade["resolved_at"] = datetime.now(timezone.utc).isoformat()
            trade["actual_temp_max"] = round(actual_temp, 2)
            trade["actual_source"] = "Open-Meteo archive"
            trade["result"] = result
            trade["pnl_usd"] = pnl
            trade["return_pct"] = round((pnl / stake) if stake > 0 else 0.0, 4)

            closed_trades.append(trade)
            newly_closed.append(trade)

        except Exception:
            still_open.append(trade)

    return still_open, closed_trades, newly_closed


def write_paper_journal_csv(open_trades: List[Dict[str, Any]], closed_trades: List[Dict[str, Any]]) -> None:
    all_trades = open_trades + closed_trades
    with open(PAPER_JOURNAL_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "trade_id", "status", "opened_at", "resolved_at", "event_title", "city", "target_date",
            "unit", "outcome_label", "entry_price", "size_pct", "size_usd", "shares",
            "raw_model_prob_at_entry", "model_prob_at_entry", "edge_at_entry",
            "threshold_distance_at_entry", "tier_at_entry", "timing_at_entry",
            "actual_temp_max", "actual_source", "result", "pnl_usd", "return_pct", "market_slug"
        ])
        for t in all_trades:
            writer.writerow([
                t.get("trade_id"),
                t.get("status"),
                t.get("opened_at"),
                t.get("resolved_at"),
                t.get("event_title"),
                t.get("city"),
                t.get("target_date"),
                t.get("unit"),
                t.get("outcome_label"),
                t.get("entry_price"),
                t.get("size_pct"),
                t.get("size_usd"),
                t.get("shares"),
                t.get("raw_model_prob_at_entry"),
                t.get("model_prob_at_entry"),
                t.get("edge_at_entry"),
                t.get("threshold_distance_at_entry"),
                t.get("tier_at_entry"),
                t.get("timing_at_entry"),
                t.get("actual_temp_max"),
                t.get("actual_source"),
                t.get("result"),
                t.get("pnl_usd"),
                t.get("return_pct"),
                t.get("market_slug"),
            ])


def paper_performance_summary(open_trades: List[Dict[str, Any]], closed_trades: List[Dict[str, Any]]) -> Dict[str, Any]:
    wins = sum(1 for t in closed_trades if t.get("result") == "WIN")
    losses = sum(1 for t in closed_trades if t.get("result") == "LOSS")
    total_closed = len(closed_trades)
    total_open = len(open_trades)
    total_pnl = round(sum(float(t.get("pnl_usd") or 0.0) for t in closed_trades), 2)
    total_staked_closed = round(sum(float(t.get("size_usd") or 0.0) for t in closed_trades), 2)
    roi = round((total_pnl / total_staked_closed), 4) if total_staked_closed > 0 else 0.0
    win_rate = round((wins / total_closed), 4) if total_closed > 0 else 0.0

    return {
        "open_trades": total_open,
        "closed_trades": total_closed,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "total_pnl_usd": total_pnl,
        "total_staked_closed_usd": total_staked_closed,
        "roi_closed": roi,
    }


def build_markdown_report(
    summary: Dict[str, Any],
    signals: List[Signal],
    errors: List[Dict[str, Any]],
    paper_summary: Dict[str, Any],
    newly_opened: List[Dict[str, Any]],
    newly_closed: List[Dict[str, Any]],
    open_trades: List[Dict[str, Any]],
) -> str:
    lines = []
    lines.append("# Weather Value Bot Report")
    lines.append("")
    lines.append(f"- Run started: `{summary['started_at']}`")
    lines.append(f"- Weather events fetched: `{summary['weather_events_fetched']}`")
    lines.append(f"- Temperature-like titles: `{summary['temperature_like_event_titles']}`")
    lines.append(f"- Signals found: `{summary['signals_found']}`")
    lines.append(f"- Tier A: `{summary['tier_counts']['A']}`")
    lines.append(f"- Tier B: `{summary['tier_counts']['B']}`")
    lines.append(f"- Timing READY: `{summary['timing_counts']['READY']}`")
    lines.append(f"- Timing WAIT: `{summary['timing_counts']['WAIT']}`")
    lines.append(f"- Timing LATE: `{summary['timing_counts']['LATE']}`")
    lines.append(f"- Errors: `{summary['errors_count']}`")
    lines.append("")

    lines.append("## Paper Trading Summary")
    lines.append("")
    lines.append(f"- Open trades: `{paper_summary['open_trades']}`")
    lines.append(f"- Closed trades: `{paper_summary['closed_trades']}`")
    lines.append(f"- Wins: `{paper_summary['wins']}`")
    lines.append(f"- Losses: `{paper_summary['losses']}`")
    lines.append(f"- Win rate: `{paper_summary['win_rate']:.2%}`")
    lines.append(f"- Total PnL: `${paper_summary['total_pnl_usd']}`")
    lines.append(f"- ROI on closed trades: `{paper_summary['roi_closed']:.2%}`")
    lines.append(f"- Newly opened this run: `{len(newly_opened)}`")
    lines.append(f"- Newly closed this run: `{len(newly_closed)}`")
    lines.append("")

    if newly_opened:
        lines.append("## Newly Opened Paper Trades")
        lines.append("")
        for i, t in enumerate(newly_opened, start=1):
            lines.append(f"### {i}. {t['event_title']}")
            lines.append("")
            lines.append(f"- Outcome: `{t['outcome_label']}`")
            lines.append(f"- Entry price: `{float(t['entry_price']):.2%}`")
            lines.append(f"- Size: `{float(t['size_pct']):.2%}` (`${t['size_usd']}`)")
            lines.append(f"- Edge at entry: `{float(t['edge_at_entry']):.2%}`")
            lines.append(f"- Timing at entry: `{t['timing_at_entry']}`")
            lines.append("")
    else:
        lines.append("## Newly Opened Paper Trades")
        lines.append("")
        lines.append("None.")
        lines.append("")

    if newly_closed:
        lines.append("## Newly Closed Paper Trades")
        lines.append("")
        for i, t in enumerate(newly_closed, start=1):
            lines.append(f"### {i}. {t['event_title']}")
            lines.append("")
            lines.append(f"- Outcome: `{t['outcome_label']}`")
            lines.append(f"- Result: `{t['result']}`")
            lines.append(f"- Entry price: `{float(t['entry_price']):.2%}`")
            lines.append(f"- Actual temp max: `{t['actual_temp_max']}°{t['unit']}`")
            lines.append(f"- PnL: `${t['pnl_usd']}`")
            lines.append("")
    else:
        lines.append("## Newly Closed Paper Trades")
        lines.append("")
        lines.append("None.")
        lines.append("")

    lines.append("## Top Signals")
    lines.append("")
    if not signals:
        lines.append("No qualified signals.")
    else:
        for i, s in enumerate(signals[:MAX_ALERTS], start=1):
            lines.append(f"### {i}. {s.event_title}")
            lines.append("")
            lines.append(f"- Tier: `{s.tier}`")
            lines.append(f"- Timing: `{s.timing}`")
            lines.append(f"- Suggested size: `{s.size_pct:.2%}` (`${s.size_usd}`)")
            lines.append(f"- City: `{s.city}`")
            lines.append(f"- Forecast max: `{s.forecast_temp_max}°{s.unit}`")
            lines.append(f"- Hours to target end: `{s.hours_to_target_end}`")
            lines.append(f"- Best outcome: `{s.best_outcome}`")
            lines.append(f"- Market probability: `{s.best_outcome_market_prob:.2%}`")
            lines.append(f"- Raw model probability: `{s.raw_model_prob:.2%}`")
            lines.append(f"- Calibrated model probability: `{s.best_outcome_model_prob:.2%}`")
            lines.append(f"- Edge: `{s.edge:.2%}`")
            lines.append(f"- Threshold distance: `{s.threshold_distance:.2f}{s.unit}`")
            lines.append(f"- Liquidity: `{s.liquidity}`")
            lines.append(f"- Volume: `{s.volume}`")
            lines.append(f"- Inversion applied: `{s.inversion_applied}`")
            lines.append(f"- Stale market: `{s.stale_market}`")
            lines.append(f"- Neighbor ok: `{s.neighbor_ok}`")
            lines.append(f"- Rationale: `{' | '.join(s.rationale)}`")
            if s.slug:
                lines.append(f"- Market link: `https://polymarket.com/event/{s.slug}`")
            lines.append("")

    if open_trades:
        lines.append("## Currently Open Paper Trades")
        lines.append("")
        for i, t in enumerate(open_trades[:10], start=1):
            lines.append(f"### {i}. {t['event_title']}")
            lines.append("")
            lines.append(f"- Outcome: `{t['outcome_label']}`")
            lines.append(f"- Entry price: `{float(t['entry_price']):.2%}`")
            lines.append(f"- Size: `{float(t['size_pct']):.2%}` (`${t['size_usd']}`)")
            lines.append(f"- Edge at entry: `{float(t['edge_at_entry']):.2%}`")
            lines.append(f"- Opened at: `{t['opened_at']}`")
            lines.append("")

    if errors:
        lines.append("## Errors")
        lines.append("")
        for err in errors[:10]:
            lines.append(f"- `{err}`")
        lines.append("")

    return "\n".join(lines)


def build_top_signals_text(signals: List[Signal]) -> str:
    if not signals:
        return "No qualified signals.\n"

    lines = ["Top Signals", ""]
    for i, s in enumerate(signals[:MAX_ALERTS], start=1):
        lines.append(
            f"{i}. tier={s.tier} | timing={s.timing} | size={s.size_pct:.2%} (${s.size_usd}) | "
            f"edge={s.edge:.2%} | dist={s.threshold_distance:.2f}{s.unit} | "
            f"{s.event_title} | best={s.best_outcome} | market={s.best_outcome_market_prob:.2%} | "
            f"raw={s.raw_model_prob:.2%} | cal={s.best_outcome_model_prob:.2%}"
        )
        lines.append(f"   rationale: {', '.join(s.rationale)}")
    lines.append("")
    return "\n".join(lines)


def write_run_outputs(
    run_id: str,
    summary: Dict[str, Any],
    signals: List[Signal],
    errors: List[Dict[str, Any]],
    sample_events: List[Dict[str, Any]],
    paper_summary: Dict[str, Any],
    newly_opened: List[Dict[str, Any]],
    newly_closed: List[Dict[str, Any]],
    open_trades: List[Dict[str, Any]],
    closed_trades: List[Dict[str, Any]],
) -> None:
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    signals_dict = [asdict(s) for s in signals[:MAX_ALERTS]]
    report_md = build_markdown_report(summary, signals, errors, paper_summary, newly_opened, newly_closed, open_trades)
    top_text = build_top_signals_text(signals)

    # latest files
    save_json_file(OUTPUT_DIR / "latest_summary.json", summary)
    save_json_file(OUTPUT_DIR / "latest_signals.json", signals_dict)
    save_json_file(OUTPUT_DIR / "latest_errors.json", errors)
    save_json_file(OUTPUT_DIR / "latest_weather_events_sample.json", sample_events[:5])
    save_text_file(OUTPUT_DIR / "latest_report.md", report_md)
    save_text_file(OUTPUT_DIR / "latest_top_signals.txt", top_text)
    save_text_file(PAPER_REPORT_FILE, report_md)

    # paper files
    save_json_file(OPEN_TRADES_FILE, open_trades)
    save_json_file(CLOSED_TRADES_FILE, closed_trades)

    # run archive
    save_json_file(run_dir / "summary.json", summary)
    save_json_file(run_dir / "signals.json", signals_dict)
    save_json_file(run_dir / "errors.json", errors)
    save_json_file(run_dir / "weather_events_sample.json", sample_events[:5])
    save_json_file(run_dir / "paper_open.json", open_trades)
    save_json_file(run_dir / "paper_closed.json", closed_trades)
    save_text_file(run_dir / "report.md", report_md)
    save_text_file(run_dir / "top_signals.txt", top_text)

    # csv latest
    with open(OUTPUT_DIR / "latest_signals.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "tier", "timing", "size_pct", "size_usd", "event_title", "city", "country",
            "target_date", "hours_to_target_end", "unit", "forecast_temp_max",
            "best_outcome", "best_outcome_market_prob", "raw_model_prob",
            "best_outcome_model_prob", "edge", "threshold_distance", "liquidity",
            "volume", "slug", "condition_id", "child_count", "sanity_passed",
            "inversion_applied", "stale_market", "neighbor_ok", "rationale"
        ])
        for s in signals:
            writer.writerow([
                s.tier, s.timing, s.size_pct, s.size_usd, s.event_title, s.city, s.country,
                s.target_date, s.hours_to_target_end, s.unit, s.forecast_temp_max,
                s.best_outcome, s.best_outcome_market_prob, s.raw_model_prob,
                s.best_outcome_model_prob, s.edge, s.threshold_distance, s.liquidity,
                s.volume, s.slug, s.condition_id, s.child_count, s.sanity_passed,
                s.inversion_applied, s.stale_market, s.neighbor_ok, " | ".join(s.rationale)
            ])

    write_paper_journal_csv(open_trades, closed_trades)


def main() -> int:
    ensure_dirs()
    started_dt = datetime.now(timezone.utc)
    started = started_dt.isoformat()
    run_id = started_dt.strftime("%Y%m%d_%H%M%S")

    log("Fetching active/open WEATHER events...")
    events = fetch_weather_events(limit_total=MAX_EVENTS, active_only=True)
    log(f"Fetched weather events: {len(events)}")

    candidate_titles = [e.get("title") for e in events if isinstance(e.get("title"), str)]
    temperature_title_count = sum(1 for t in candidate_titles if is_temperature_event_title(t))
    log(f"Temperature-like event titles: {temperature_title_count}")

    geo_cache: Dict[str, Any] = {}
    signals: List[Signal] = []
    errors: List[Dict[str, Any]] = []

    for idx, event in enumerate(events, start=1):
        title = str(event.get("title") or "")
        try:
            if not is_temperature_event_title(title):
                continue

            log(f"[{idx}/{len(events)}] Evaluating event: {title}")
            signal = build_signal_from_event(event, geo_cache)
            if signal is None:
                continue

            if (
                signal.edge >= MIN_EDGE
                and EDGE_BET_MIN_PRICE <= signal.best_outcome_market_prob <= EDGE_BET_MAX_PRICE
                and signal.tier in {"A", "B"}
            ):
                signals.append(signal)

            time.sleep(0.05)
        except Exception as e:
            errors.append({"event_title": title, "error": str(e)})

    # Prioritize actionable timing, then tier, then size, then edge
    timing_rank = {"READY": 0, "WAIT": 1, "LATE": 2}
    tier_rank = {"A": 0, "B": 1, "C": 2}
    signals.sort(
        key=lambda s: (
            timing_rank.get(s.timing, 9),
            tier_rank.get(s.tier, 9),
            -s.size_pct,
            -s.edge,
            -s.liquidity,
            -s.volume,
        )
    )

    # Paper trading
    open_trades, closed_trades = load_paper_trades()
    open_keys = {f"{t.get('market_slug')}|{t.get('target_date')}|YES" for t in open_trades}
    closed_keys = {f"{t.get('market_slug')}|{t.get('target_date')}|YES" for t in closed_trades}

    newly_opened = []
    for s in signals:
        key = trade_key(s)
        if key in open_keys or key in closed_keys:
            continue
        if s.timing == "READY" and s.size_pct > 0:
            trade = create_paper_trade(s)
            open_trades.append(trade)
            newly_opened.append(trade)
            open_keys.add(key)

    open_trades, closed_trades, newly_closed = update_paper_trades(open_trades, closed_trades)
    paper_summary = paper_performance_summary(open_trades, closed_trades)

    summary = {
        "started_at": started,
        "weather_events_fetched": len(events),
        "temperature_like_event_titles": temperature_title_count,
        "signals_found": len(signals),
        "tier_counts": {
            "A": sum(1 for s in signals if s.tier == "A"),
            "B": sum(1 for s in signals if s.tier == "B"),
        },
        "timing_counts": {
            "READY": sum(1 for s in signals if s.timing == "READY"),
            "WAIT": sum(1 for s in signals if s.timing == "WAIT"),
            "LATE": sum(1 for s in signals if s.timing == "LATE"),
        },
        "errors_count": len(errors),
        "paper_summary": paper_summary,
        "config": {
            "BANKROLL_USD": BANKROLL_USD,
            "MIN_EDGE": MIN_EDGE,
            "MIN_LIQUIDITY": MIN_LIQUIDITY,
            "MIN_VOLUME": MIN_VOLUME,
            "MAX_EVENTS": MAX_EVENTS,
            "MAX_FORECAST_DAYS": MAX_FORECAST_DAYS,
            "SIGMA_C": SIGMA_C,
            "SIGMA_F": SIGMA_F,
            "BASE_SHRINK": BASE_SHRINK,
            "TERMINAL_SHRINK": TERMINAL_SHRINK,
            "MIN_DISTANCE_C": MIN_DISTANCE_C,
            "MIN_DISTANCE_F": MIN_DISTANCE_F,
            "STRONG_DISTANCE_C": STRONG_DISTANCE_C,
            "STRONG_DISTANCE_F": STRONG_DISTANCE_F,
            "EARLY_HOURS": EARLY_HOURS,
            "READY_MIN_HOURS": READY_MIN_HOURS,
            "EARLY_ENTRY_MIN_EDGE": EARLY_ENTRY_MIN_EDGE,
            "SIZE_STRONG_PCT": SIZE_STRONG_PCT,
            "SIZE_MEDIUM_PCT": SIZE_MEDIUM_PCT,
            "SIZE_SMALL_PCT": SIZE_SMALL_PCT,
            "SIZE_TINY_PCT": SIZE_TINY_PCT,
        },
    }

    write_run_outputs(
        run_id=run_id,
        summary=summary,
        signals=signals,
        errors=errors,
        sample_events=events,
        paper_summary=paper_summary,
        newly_opened=newly_opened,
        newly_closed=newly_closed,
        open_trades=open_trades,
        closed_trades=closed_trades,
    )

    log("")
    log("===== SUMMARY =====")
    log(json.dumps(summary, indent=2))
    log("")
    log(f"Readable report: {OUTPUT_DIR / 'latest_report.md'}")
    log(f"Paper performance: {PAPER_REPORT_FILE}")
    log(f"Open trades file: {OPEN_TRADES_FILE}")
    log(f"Closed trades file: {CLOSED_TRADES_FILE}")

    if signals:
        log("===== TOP SIGNALS =====")
        for i, s in enumerate(signals[:MAX_ALERTS], start=1):
            log(
                f"{i}. tier={s.tier} | timing={s.timing} | size={s.size_pct:.2%} (${s.size_usd}) | "
                f"edge={s.edge:.2%} | dist={s.threshold_distance:.2f}{s.unit} | "
                f"{s.event_title} | best={s.best_outcome} | market={s.best_outcome_market_prob:.2%} | "
                f"raw={s.raw_model_prob:.2%} | cal={s.best_outcome_model_prob:.2%}"
            )
            log(f"   rationale: {', '.join(s.rationale)}")
    else:
        log("No signals passed the current edge + qualification filters.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())