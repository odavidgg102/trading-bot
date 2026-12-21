"""
Point-in-Time SEC EDGAR XBRL Fundamentals Engine (Zero Lookahead)
=================================================================
Fetches official US-GAAP `companyfacts` filings from `data.sec.gov` without
requiring API keys, rate-limits requests politely per SEC fair-access rules,
caches compact extracted timelines on disk, and builds causal financial
snapshots strictly indexed by SEC `filed` date (`filed <= session_date`).
"""

from __future__ import annotations

from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import os
import pickle
import tempfile
import threading
import time
from typing import Any

import numpy as np
import pandas as pd
import requests

from time_utils import _log, to_day_i64

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_COMPANYFACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
SEC_FORMS = frozenset({"10-K", "10-K/A", "10-Q", "10-Q/A"})

# Ordered by XBRL tag preference (modern ASC 606 tags first, legacy tags fallback)
DURATION_TAG_GROUPS: dict[str, tuple[str, ...]] = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueGoodsNet",
        "SalesRevenueServicesNet",
        "TotalRevenuesAndOtherIncome",
    ),
    "gross_profit": (
        "GrossProfit",
    ),
    "cost_of_revenue": (
        "CostOfRevenue",
        "CostOfGoodsAndServicesSold",
        "CostOfGoodsSold",
    ),
    "op_income": (
        "OperatingIncomeLoss",
    ),
    "opex": (
        "OperatingExpenses",
        "CostsAndExpenses",
    ),
    "net_income": (
        "NetIncomeLoss",
        "ProfitLoss",
    ),
    "pretax_income": (
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
    ),
    "tax_expense": (
        "IncomeTaxExpenseBenefit",
    ),
    "ocf": (
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ),
    "capex": (
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
        "PaymentsForCapitalImprovements",
        "PaymentsToAcquireMachineryAndEquipment",
        "PaymentsToAcquireOtherPropertyPlantAndEquipment",
    ),
    "diluted_shares_dur": (
        "WeightedAverageNumberOfDilutedSharesOutstanding",
    ),
}

INSTANT_TAG_GROUPS: dict[str, tuple[tuple[str, str], ...]] = {
    "cash": (
        ("us-gaap", "CashAndCashEquivalentsAtCarryingValue"),
        ("us-gaap", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"),
        ("us-gaap", "Cash"),
    ),
    "st_inv": (
        ("us-gaap", "ShortTermInvestments"),
        ("us-gaap", "MarketableSecuritiesCurrent"),
        ("us-gaap", "AvailableForSaleSecuritiesDebtSecuritiesCurrent"),
    ),
    "lt_debt_noncur": (
        ("us-gaap", "LongTermDebtNoncurrent"),
        ("us-gaap", "LongTermDebtAndCapitalLeaseObligations"),
    ),
    "lt_debt_cur": (
        ("us-gaap", "LongTermDebtCurrent"),
        ("us-gaap", "DebtCurrent"),
        ("us-gaap", "LongTermDebtAndCapitalLeaseObligationsCurrent"),
    ),
    "lt_debt_total": (
        ("us-gaap", "LongTermDebt"),
    ),
    "st_debt": (
        ("us-gaap", "ShortTermBorrowings"),
        ("us-gaap", "CommercialPaper"),
    ),
    "assets": (
        ("us-gaap", "Assets"),
    ),
    "current_assets": (
        ("us-gaap", "AssetsCurrent"),
    ),
    "current_liabilities": (
        ("us-gaap", "LiabilitiesCurrent"),
    ),
    "equity": (
        ("us-gaap", "StockholdersEquity"),
        ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
    ),
    "shares_inst": (
        ("dei", "EntityCommonStockSharesOutstanding"),
        ("us-gaap", "CommonStockSharesOutstanding"),
    ),
}

_RATE_LOCK = threading.Lock()
_LAST_SEC_REQ_TS = 0.0
_MIN_SEC_INTERVAL = float(os.environ.get("SEC_MIN_INTERVAL_SEC", "0.13"))

_CIK_LOCK = threading.Lock()
_CIK_MAP_CACHE: dict[str, str] | None = None

_TIMELINE_LOCK = threading.Lock()
_TIMELINE_MEM_CACHE: dict[str, "FundamentalTimeline | None"] = {}


def _sec_headers() -> dict[str, str]:
    ua = os.environ.get(
        "SEC_USER_AGENT",
        "BreakoutLedgerResearch/1.0 (contact@breakoutledger.local)",
    ).strip()
    return {
        "User-Agent": ua,
        "Accept-Encoding": "gzip, deflate",
        "Accept": "application/json",
    }


def _cache_dir() -> str:
    d = os.path.join(tempfile.gettempdir(), "breakout_ledger_cache", "sec_edgar_v7")
    os.makedirs(d, exist_ok=True)
    return d


def _use_disk_cache() -> bool:
    return "PYTEST_CURRENT_TEST" not in os.environ


def _parse_day_i64(date_str: Any) -> int | None:
    if not date_str:
        return None
    s = str(date_str).strip()[:10]
    if len(s) != 10:
        return None
    try:
        dt = datetime.strptime(s, "%Y-%m-%d")
        return int(pd.Timestamp(dt).value // 86_400_000_000_000)
    except Exception:
        return None


def _sec_get_json(url: str, timeout: int = 25) -> Any | None:
    global _LAST_SEC_REQ_TS
    for attempt in range(1, 4):
        with _RATE_LOCK:
            now = time.monotonic()
            wait = _MIN_SEC_INTERVAL - (now - _LAST_SEC_REQ_TS)
            if wait > 0:
                time.sleep(wait)
            _LAST_SEC_REQ_TS = time.monotonic()
        try:
            resp = requests.get(url, headers=_sec_headers(), timeout=timeout)
            status = int(getattr(resp, "status_code", 200))
            if status == 404:
                return None
            if status in {403, 429, 500, 502, 503, 504} and attempt < 3:
                time.sleep(1.0 * attempt)
                continue
            resp.raise_for_status()
            return resp.json()
        except requests.RequestException:
            if attempt >= 3:
                return None
            time.sleep(0.8 * attempt)
    return None


def load_sec_cik_map() -> dict[str, str]:
    """Load ticker -> 10-digit zero-padded SEC CIK mapping."""
    global _CIK_MAP_CACHE
    with _CIK_LOCK:
        if _CIK_MAP_CACHE is not None:
            return _CIK_MAP_CACHE

    cache_path = os.path.join(_cache_dir(), "company_tickers_v1.pkl") if _use_disk_cache() else ""
    if cache_path and os.path.exists(cache_path):
        try:
            age_s = time.time() - os.path.getmtime(cache_path)
            if age_s < 24.0 * 3600.0:
                with open(cache_path, "rb") as fh:
                    cached = pickle.load(fh)
                if isinstance(cached, dict) and cached:
                    with _CIK_LOCK:
                        _CIK_MAP_CACHE = cached
                    return cached
        except Exception:
            pass

    data = _sec_get_json(SEC_TICKERS_URL, timeout=30)
    mapping: dict[str, str] = {}
    if isinstance(data, dict):
        for entry in data.values():
            if not isinstance(entry, dict):
                continue
            raw_tk = str(entry.get("ticker", "")).upper().strip()
            cik_num = entry.get("cik_str")
            if not raw_tk or cik_num is None:
                continue
            try:
                cik_str = f"{int(cik_num):010d}"
            except Exception:
                continue
            norm = raw_tk.replace(".", "-").replace("/", "-")
            mapping[norm] = cik_str
            mapping[raw_tk] = cik_str

    if mapping and cache_path:
        try:
            tmp = f"{cache_path}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "wb") as fh:
                pickle.dump(mapping, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, cache_path)
        except Exception:
            pass

    with _CIK_LOCK:
        if mapping:
            _CIK_MAP_CACHE = mapping
    return mapping


def _extract_raw_fact_series(companyfacts: dict[str, Any]) -> dict[str, Any]:
    """
    Compact SEC companyfacts JSON into tag-resolved period tuples sorted by filed_d:
      duration[metric] -> list[(prio, start_d, end_d, filed_d, val)]
      instant[metric]  -> list[(prio, end_d, filed_d, val)]
    """
    facts = companyfacts.get("facts") or {}
    us_gaap = facts.get("us-gaap") or {}
    dei = facts.get("dei") or {}

    def _has_facts(tags: tuple[str, ...]) -> bool:
        for t in tags:
            obj = us_gaap.get(t)
            if isinstance(obj, dict) and obj.get("units"):
                return True
        return False

    def _count_form_facts(tags: tuple[str, ...]) -> int:
        total = 0
        for t in tags:
            obj = us_gaap.get(t)
            if not isinstance(obj, dict):
                continue
            items = (obj.get("units") or {}).get("USD")
            if not isinstance(items, list):
                continue
            for it in items:
                if isinstance(it, dict) and str(it.get("form", "")).upper() in SEC_FORMS:
                    total += 1
        return total

    # Operating goods/services companies report COGS or GrossProfit regularly;
    # commercial banks do not. Avoid misclassifying non-financial firms that
    # report InterestAndDividendIncomeOperating (cash interest), customer
    # Deposits, or captive-finance LoansAndLeasesReceivableNetReportedAmount.
    has_operating_cogs = _count_form_facts((
        "GrossProfit",
        "CostOfRevenue",
        "CostOfGoodsAndServicesSold",
        "CostOfGoodsSold",
    )) >= 4

    sec_sector_flag = 0.0
    if _has_facts((
        "RealEstateInvestmentPropertyNet",
        "RealEstateInvestmentPropertyAtCost",
        "RealEstateProperties",
        "FundsFromOperations",
        "DepreciationRealEstate",
    )):
        sec_sector_flag = 2.0  # Real Estate / REIT
    elif _has_facts((
        "PolicyholderBenefitsAndClaimsIncurredNet",
        "PremiumsEarnedNet",
        "DeferredPolicyAcquisitionCosts",
    )) or (
        not has_operating_cogs
        and _has_facts((
            "DepositsDomestic",
            "InterestBearingDepositLiabilities",
            "NoninterestBearingDepositLiabilities",
            "NetInterestIncome",
            "LoansAndLeasesReceivableNetReportedAmount",
        ))
    ):
        sec_sector_flag = 1.0  # Financials / Banks / Insurers
    elif _has_facts((
        "RegulatoryAssets",
        "RegulatoryLiabilityNoncurrent",
        "PublicUtilitiesPropertyPlantAndEquipmentNet",
        "RegulatedOperatingRevenueElectric",
        "RegulatedOperatingRevenueGas",
    )):
        sec_sector_flag = 3.0  # Regulated Utilities

    dur_out: dict[str, list[tuple[int, int, int, int, float]]] = {}
    for metric, tags in DURATION_TAG_GROUPS.items():
        rows: list[tuple[int, int, int, int, float]] = []
        unit_key = "shares" if metric == "diluted_shares_dur" else "USD"
        for prio, tag in enumerate(tags):
            tag_obj = us_gaap.get(tag)
            if not isinstance(tag_obj, dict):
                continue
            units = tag_obj.get("units") or {}
            items = units.get(unit_key)
            if not isinstance(items, list):
                continue
            for it in items:
                if not isinstance(it, dict):
                    continue
                if str(it.get("form", "")).upper() not in SEC_FORMS:
                    continue
                sd = _parse_day_i64(it.get("start"))
                ed = _parse_day_i64(it.get("end"))
                fd = _parse_day_i64(it.get("filed"))
                val = it.get("val")
                if sd is None or ed is None or fd is None or val is None:
                    continue
                dur_days = ed - sd
                if dur_days < 60 or dur_days > 400:
                    continue
                try:
                    fval = float(val)
                except Exception:
                    continue
                if np.isfinite(fval):
                    rows.append((prio, sd, ed, fd, fval))
        rows.sort(key=lambda r: r[3])  # sort by filed_d ascending
        dur_out[metric] = rows

    inst_out: dict[str, list[tuple[int, int, int, float]]] = {}
    for metric, tag_specs in INSTANT_TAG_GROUPS.items():
        rows_i: list[tuple[int, int, int, float]] = []
        unit_key = "shares" if metric == "shares_inst" else "USD"
        for prio, (ns, tag) in enumerate(tag_specs):
            ns_dict = dei if ns == "dei" else us_gaap
            tag_obj = ns_dict.get(tag)
            if not isinstance(tag_obj, dict):
                continue
            units = tag_obj.get("units") or {}
            items = units.get(unit_key)
            if not isinstance(items, list):
                continue
            for it in items:
                if not isinstance(it, dict):
                    continue
                if str(it.get("form", "")).upper() not in SEC_FORMS:
                    continue
                ed = _parse_day_i64(it.get("end"))
                fd = _parse_day_i64(it.get("filed"))
                val = it.get("val")
                if ed is None or fd is None or val is None:
                    continue
                try:
                    fval = float(val)
                except Exception:
                    continue
                if np.isfinite(fval):
                    rows_i.append((prio, ed, fd, fval))
        rows_i.sort(key=lambda r: r[2])
        inst_out[metric] = rows_i

    return {"duration": dur_out, "instant": inst_out, "sec_sector_flag": sec_sector_flag}


def _dedup_duration_as_of(
    rows: list[tuple[int, int, int, int, float]],
    filed_cutoff: int,
) -> list[tuple[int, int, float]]:
    """
    Keep only facts filed <= filed_cutoff. For each `(start_d, end_d)` period,
    keep the canonical tag (lowest prio) and latest restatement (`filed_d`).
    """
    chosen: dict[tuple[int, int], tuple[int, int, float]] = {}
    for prio, sd, ed, fd, val in rows:
        if fd > filed_cutoff:
            break
        key = (sd, ed)
        prev = chosen.get(key)
        # Prefer latest filing if same prio, or better prio unless much older
        if prev is None or (prio < prev[0]) or (prio == prev[0] and fd >= prev[1]):
            chosen[key] = (prio, fd, val)
    periods = [(sd, ed, val) for (sd, ed), (_, _, val) in chosen.items()]
    periods.sort(key=lambda p: (p[1], p[1] - p[0]))  # sort by end_d, then dur
    return periods


def _dedup_instant_as_of(
    rows: list[tuple[int, int, int, float]],
    filed_cutoff: int,
) -> list[tuple[int, float]]:
    """Return `[(end_d, val)]` sorted by `end_d` descending using only `filed <= filed_cutoff`."""
    by_end: dict[int, tuple[int, int, float]] = {}
    for prio, ed, fd, val in rows:
        if fd > filed_cutoff:
            break
        prev = by_end.get(ed)
        if prev is None or (prio < prev[0]) or (prio == prev[0] and fd >= prev[1]):
            by_end[ed] = (prio, fd, val)
    out = [(ed, v) for ed, (_, _, v) in by_end.items()]
    out.sort(key=lambda x: x[0], reverse=True)
    return out


def _compute_ttm_at_target_end(
    periods: list[tuple[int, int, float]],
    target_end: int,
) -> tuple[float, int] | None:
    """
    Compute exact Trailing Twelve Months value ending at `<= target_end`:
      1) Latest annual (~330..385d) ending at `max_end` -> direct annual value.
      2) Sum 4 consecutive non-overlapping ~90d quarters ending at `max_end`.
      3) Prior 10-K + Current YTD - Matching Prior-Year YTD (handles Cash Flow & Q2/Q3 YTD).
    """
    avail = [(sd, ed, val) for sd, ed, val in periods if ed <= target_end]
    if not avail:
        return None
    max_end = max(ed for _, ed, _ in avail)
    at_latest = [(sd, ed, val) for sd, ed, val in avail if ed == max_end]

    # 1. Direct annual 10-K at latest end
    for sd, ed, val in at_latest:
        if 330 <= (ed - sd) <= 385:
            return float(val), max_end

    # 2. Discrete 4 quarters (~75..105 days each, contiguous back ~1 year)
    quarters = [(sd, ed, val) for sd, ed, val in avail if 70 <= (ed - sd) <= 110]
    q_by_end: dict[int, tuple[int, int, float]] = {}
    for sd, ed, val in quarters:
        # keep closest to ~90 days if duplicates exist
        prev = q_by_end.get(ed)
        if prev is None or abs((ed - sd) - 91) < abs((prev[1] - prev[0]) - 91):
            q_by_end[ed] = (sd, ed, val)
    if max_end in q_by_end:
        chain = [q_by_end[max_end]]
        cur_start = chain[0][0]
        for _ in range(3):
            nxt = None
            best_gap = 999
            for q_end, q_tup in q_by_end.items():
                gap = abs(cur_start - q_end)
                if gap <= 12 and gap < best_gap and q_tup[1] < cur_start + 15:
                    nxt = q_tup
                    best_gap = gap
            if nxt is None:
                break
            chain.append(nxt)
            cur_start = nxt[0]
        if len(chain) == 4:
            span = chain[0][1] - chain[-1][0]
            if 330 <= span <= 390:
                return float(sum(item[2] for item in chain)), max_end

    # 3. Prior 10-K + Current YTD - Prior-Year Matching YTD
    annuals = [(sd, ed, val) for sd, ed, val in avail if 330 <= (ed - sd) <= 385]
    if annuals and at_latest:
        # Latest 10-K strictly before max_end (within ~45..320 days)
        prev_ks = [a for a in annuals if 45 <= (max_end - a[1]) <= 320]
        if prev_ks:
            prev_k = max(prev_ks, key=lambda a: a[1])
            k_sd, k_ed, k_val = prev_k
            # Prefer YTD period starting right after prev_k end (-10..+20 days)
            best_cur = None
            for sd, ed, val in at_latest:
                if abs(sd - k_ed) <= 20 and 70 <= (ed - sd) <= 300:
                    best_cur = (sd, ed, val)
                    break
            if best_cur is None:
                # Fallback: pick longest sub-annual <= 300d at max_end
                sub_annual = [p for p in at_latest if 70 <= (p[1] - p[0]) <= 300]
                if sub_annual:
                    best_cur = max(sub_annual, key=lambda p: p[1] - p[0])
            if best_cur is not None:
                c_sd, c_ed, c_val = best_cur
                c_dur = c_ed - c_sd
                # Matching prior YTD ending ~365 days before c_ed with similar duration
                candidates_py = [
                    (sd, ed, val)
                    for sd, ed, val in avail
                    if 335 <= (c_ed - ed) <= 395 and abs((ed - sd) - c_dur) <= 18
                ]
                if candidates_py:
                    py_sd, py_ed, py_val = min(
                        candidates_py, key=lambda p: abs((c_ed - p[1]) - 365)
                    )
                    return float(k_val + c_val - py_val), max_end

    # 4. Fallback: latest annual within past ~14 months if latest 10-Q lacked prior-year bridge
    if annuals:
        latest_k = max(annuals, key=lambda a: a[1])
        if max_end - latest_k[1] <= 320:
            return float(latest_k[2]), latest_k[1]
    return None


def _compute_ttm_and_prior(
    periods: list[tuple[int, int, float]],
) -> tuple[float, float, int] | None:
    if not periods:
        return None
    latest_end = max(ed for _, ed, _ in periods)
    cur = _compute_ttm_at_target_end(periods, latest_end)
    if cur is None:
        return None
    cur_val, cur_end = cur
    target_prev = cur_end - 340
    prev = _compute_ttm_at_target_end(periods, target_prev)
    if prev is None:
        return cur_val, float("nan"), cur_end
    prev_val, prev_end = prev
    if not (280 <= (cur_end - prev_end) <= 440):
        return cur_val, float("nan"), cur_end
    return cur_val, prev_val, cur_end


def _latest_instant_pair_near(
    inst_list: list[tuple[int, float]],
    target_end: int | None = None,
) -> tuple[int, float] | None:
    if not inst_list:
        return None
    if target_end is None:
        return int(inst_list[0][0]), float(inst_list[0][1])
    for ed, val in inst_list:
        if ed <= target_end + 15:
            return int(ed), float(val)
    return int(inst_list[0][0]), float(inst_list[0][1])


def _latest_instant_near(
    inst_list: list[tuple[int, float]],
    target_end: int | None = None,
) -> float | None:
    pair = _latest_instant_pair_near(inst_list, target_end)
    return pair[1] if pair is not None else None


def _snapshot_as_of(raw_series: dict[str, Any], filed_cutoff: int) -> dict[str, float] | None:
    dur = raw_series.get("duration") or {}
    inst = raw_series.get("instant") or {}

    rev_p = _dedup_duration_as_of(dur.get("revenue", []), filed_cutoff)
    rev_res = _compute_ttm_and_prior(rev_p)
    if rev_res is None:
        return None
    ttm_rev, prev_rev, rev_end = rev_res
    if not np.isfinite(ttm_rev) or ttm_rev <= 0:
        return None

    op_p = _dedup_duration_as_of(dur.get("op_income", []), filed_cutoff)
    op_res = _compute_ttm_and_prior(op_p)
    if op_res is None:
        return None
    ttm_op, prev_op, _ = op_res

    ocf_p = _dedup_duration_as_of(dur.get("ocf", []), filed_cutoff)
    ocf_res = _compute_ttm_and_prior(ocf_p)
    if ocf_res is None:
        return None
    ttm_ocf, prev_ocf, _ = ocf_res

    capex_p = _dedup_duration_as_of(dur.get("capex", []), filed_cutoff)
    capex_res = _compute_ttm_and_prior(capex_p)
    has_capex_data = capex_res is not None and np.isfinite(capex_res[0])
    ttm_capex = abs(float(capex_res[0])) if has_capex_data else 0.0
    prev_capex = abs(float(capex_res[1])) if capex_res is not None and np.isfinite(capex_res[1]) else 0.0
    ttm_fcf = float(ttm_ocf - ttm_capex)
    prev_ttm_fcf = float(prev_ocf - prev_capex) if np.isfinite(prev_ocf) else float("nan")

    opex_p = _dedup_duration_as_of(dur.get("opex", []), filed_cutoff)
    opex_res = _compute_ttm_and_prior(opex_p)
    ttm_opex = float(opex_res[0]) if opex_res is not None and np.isfinite(opex_res[0]) else float("nan")
    prev_opex = float(opex_res[1]) if opex_res is not None and np.isfinite(opex_res[1]) else float("nan")

    pretax_p = _dedup_duration_as_of(dur.get("pretax_income", []), filed_cutoff)
    pretax_res = _compute_ttm_and_prior(pretax_p)
    tax_p = _dedup_duration_as_of(dur.get("tax_expense", []), filed_cutoff)
    tax_res = _compute_ttm_and_prior(tax_p)

    eff_tax = 0.21
    if (
        pretax_res is not None
        and tax_res is not None
        and np.isfinite(pretax_res[0])
        and np.isfinite(tax_res[0])
        and pretax_res[0] > 0
    ):
        eff_tax = min(0.30, max(0.0, float(tax_res[0]) / float(pretax_res[0])))

    cash_l = _dedup_instant_as_of(inst.get("cash", []), filed_cutoff)
    st_inv_l = _dedup_instant_as_of(inst.get("st_inv", []), filed_cutoff)
    lt_noncur_l = _dedup_instant_as_of(inst.get("lt_debt_noncur", []), filed_cutoff)
    lt_cur_l = _dedup_instant_as_of(inst.get("lt_debt_cur", []), filed_cutoff)
    lt_total_l = _dedup_instant_as_of(inst.get("lt_debt_total", []), filed_cutoff)
    st_debt_l = _dedup_instant_as_of(inst.get("st_debt", []), filed_cutoff)
    assets_l = _dedup_instant_as_of(inst.get("assets", []), filed_cutoff)
    cur_assets_l = _dedup_instant_as_of(inst.get("current_assets", []), filed_cutoff)
    cur_liab_l = _dedup_instant_as_of(inst.get("current_liabilities", []), filed_cutoff)
    eq_l = _dedup_instant_as_of(inst.get("equity", []), filed_cutoff)
    sh_inst_l = _dedup_instant_as_of(inst.get("shares_inst", []), filed_cutoff)

    cash_pair = _latest_instant_pair_near(cash_l, rev_end)
    if cash_pair is None:
        return None
    bs_end, cash_val = cash_pair

    def _inst_on_date(rows_i: list[tuple[int, float]], target_ed: int, tol: int = 5) -> float | None:
        for ed_i, val_i in rows_i:
            if abs(ed_i - target_ed) <= tol:
                return float(val_i)
        return None

    # Only add st_inv / debt components reported on the same balance-sheet date as cash
    st_inv_raw = _inst_on_date(st_inv_l, bs_end)
    st_inv_val = max(0.0, st_inv_raw) if st_inv_raw is not None else 0.0
    total_cash = max(0.0, float(cash_val) + st_inv_val)

    # Avoid double-counting LongTermDebt (total incl. current portion) with LongTermDebtCurrent
    lt_nc_raw = _inst_on_date(lt_noncur_l, bs_end)
    lt_cur_raw = _inst_on_date(lt_cur_l, bs_end)
    lt_tot_raw = _inst_on_date(lt_total_l, bs_end)
    st_raw = _inst_on_date(st_debt_l, bs_end)

    debt_val = 0.0
    if lt_nc_raw is not None:
        debt_val += max(0.0, lt_nc_raw) + (max(0.0, lt_cur_raw) if lt_cur_raw is not None else 0.0)
    elif lt_tot_raw is not None:
        # Total LongTermDebt already includes current maturities in US GAAP; do not add lt_cur_raw again
        debt_val += max(0.0, lt_tot_raw)
    elif lt_cur_raw is not None:
        debt_val += max(0.0, lt_cur_raw)
    if st_raw is not None:
        debt_val += max(0.0, st_raw)

    eq_val = _latest_instant_near(eq_l, bs_end)
    if eq_val is None:
        return None

    assets_raw = _inst_on_date(assets_l, bs_end)
    if assets_raw is None:
        assets_raw = _latest_instant_near(assets_l, bs_end)
    total_assets = float(assets_raw) if assets_raw is not None and np.isfinite(assets_raw) and assets_raw > 0 else float("nan")
    prev_bs_end: int | None = None
    prev_total_assets = float("nan")
    prev2_total_assets = float("nan")
    asset_growth_yoy = float("nan")
    if np.isfinite(total_assets) and assets_l:
        for ed_a, val_a in assets_l:
            if 300 <= (bs_end - ed_a) <= 430 and np.isfinite(val_a) and val_a > 0:
                prev_bs_end = int(ed_a)
                prev_total_assets = float(val_a)
                asset_growth_yoy = float((total_assets / prev_total_assets) - 1.0)
                break
        if prev_bs_end is not None:
            for ed_a2, val_a2 in assets_l:
                if 300 <= (prev_bs_end - ed_a2) <= 430 and np.isfinite(val_a2) and val_a2 > 0:
                    prev2_total_assets = float(val_a2)
                    break

    def _lt_debt_on_date(target_ed: int) -> float:
        nc = _inst_on_date(lt_noncur_l, target_ed)
        cur = _inst_on_date(lt_cur_l, target_ed)
        tot = _inst_on_date(lt_total_l, target_ed)
        if nc is not None:
            return max(0.0, nc) + (max(0.0, cur) if cur is not None else 0.0)
        if tot is not None:
            return max(0.0, tot)
        if cur is not None:
            return max(0.0, cur)
        return 0.0

    lt_debt_val = _lt_debt_on_date(bs_end)
    lt_debt_to_assets = (
        float(lt_debt_val / total_assets)
        if np.isfinite(total_assets) and total_assets > 0
        else float("nan")
    )
    prev_lt_debt_to_assets = float("nan")
    if prev_bs_end is not None and np.isfinite(prev_total_assets) and prev_total_assets > 0:
        prev_lt_debt_to_assets = float(_lt_debt_on_date(prev_bs_end) / prev_total_assets)

    cur_assets_raw = _inst_on_date(cur_assets_l, bs_end)
    cur_liab_raw = _inst_on_date(cur_liab_l, bs_end)
    current_assets = float(cur_assets_raw) if cur_assets_raw is not None and np.isfinite(cur_assets_raw) and cur_assets_raw >= 0 else float("nan")
    current_liabilities = float(cur_liab_raw) if cur_liab_raw is not None and np.isfinite(cur_liab_raw) and cur_liab_raw > 0 else float("nan")
    current_ratio = (
        float(current_assets / current_liabilities)
        if np.isfinite(current_assets) and np.isfinite(current_liabilities) and current_liabilities > 0
        else float("nan")
    )
    prev_current_ratio = float("nan")
    if prev_bs_end is not None:
        pca_raw = _inst_on_date(cur_assets_l, prev_bs_end)
        pcl_raw = _inst_on_date(cur_liab_l, prev_bs_end)
        if pca_raw is not None and pcl_raw is not None and np.isfinite(pca_raw) and pca_raw >= 0 and np.isfinite(pcl_raw) and pcl_raw > 0:
            prev_current_ratio = float(pca_raw / pcl_raw)

    sh_dur_p = _dedup_duration_as_of(dur.get("diluted_shares_dur", []), filed_cutoff)
    diluted_shares = float("nan")
    share_dilution_yoy = float("nan")
    if sh_dur_p:
        latest_sh_start, latest_sh_end, latest_sh_val = sh_dur_p[-1]
        latest_sh_dur = latest_sh_end - latest_sh_start
        diluted_shares = float(latest_sh_val)
        for sd_s, ed_s, val_s in reversed(sh_dur_p[:-1]):
            dur_s = ed_s - sd_s
            if (
                300 <= (latest_sh_end - ed_s) <= 430
                and abs(dur_s - latest_sh_dur) <= 20
                and val_s > 0
            ):
                share_dilution_yoy = (diluted_shares / float(val_s)) - 1.0
                break
    elif sh_inst_l:
        diluted_shares = float(sh_inst_l[0][1])
        latest_sh_end = sh_inst_l[0][0]
        for ed_s, val_s in sh_inst_l[1:]:
            if 300 <= (latest_sh_end - ed_s) <= 430 and val_s > 0:
                share_dilution_yoy = (diluted_shares / float(val_s)) - 1.0
                break

    rev_growth = (
        (ttm_rev / prev_rev) - 1.0
        if np.isfinite(prev_rev) and prev_rev > 0
        else float("nan")
    )
    op_margin = ttm_op / ttm_rev
    prev_op_margin = (
        (prev_op / prev_rev)
        if np.isfinite(prev_op) and np.isfinite(prev_rev) and prev_rev > 0
        else float("nan")
    )
    fcf_margin = ttm_fcf / ttm_rev

    if np.isfinite(ttm_opex) and np.isfinite(prev_opex) and prev_opex > 0 and np.isfinite(rev_growth):
        opex_growth = (ttm_opex / prev_opex) - 1.0
        scalable = 1.0 if rev_growth > opex_growth else 0.0
    elif np.isfinite(prev_op_margin):
        scalable = 1.0 if op_margin > prev_op_margin else 0.0
    else:
        scalable = 0.0

    nopat = ttm_op * (1.0 - eff_tax)
    invested_cap = debt_val + float(eq_val) - total_cash
    if invested_cap <= 0:
        # Ultra cash-rich or negative-equity capital-light compounders (e.g. AAPL, SBUX)
        # Floor denominator reasonably so positive NOPAT reflects high capital efficiency.
        denom = max(float(eq_val) * 0.5, ttm_rev * 0.20, 1.0)
    else:
        denom = invested_cap
    roic = nopat / denom

    gp_p = _dedup_duration_as_of(dur.get("gross_profit", []), filed_cutoff)
    gp_res = _compute_ttm_and_prior(gp_p)
    cor_p = _dedup_duration_as_of(dur.get("cost_of_revenue", []), filed_cutoff)
    cor_res = _compute_ttm_and_prior(cor_p)
    ni_p = _dedup_duration_as_of(dur.get("net_income", []), filed_cutoff)
    ni_res = _compute_ttm_and_prior(ni_p)
    ttm_ni = float(ni_res[0]) if ni_res is not None and np.isfinite(ni_res[0]) else float("nan")
    prev_ni = float(ni_res[1]) if ni_res is not None and np.isfinite(ni_res[1]) else float("nan")

    gp_val = float("nan")
    prev_gp_val = float("nan")
    if gp_res is not None and np.isfinite(gp_res[0]) and abs(gp_res[2] - rev_end) <= 45:
        gp_val = float(gp_res[0])
        if np.isfinite(gp_res[1]):
            prev_gp_val = float(gp_res[1])
    elif cor_res is not None and np.isfinite(cor_res[0]) and abs(cor_res[2] - rev_end) <= 45:
        gp_val = float(ttm_rev - cor_res[0])
        if np.isfinite(prev_rev) and np.isfinite(cor_res[1]):
            prev_gp_val = float(prev_rev - cor_res[1])
    gross_margin = float(gp_val / ttm_rev) if np.isfinite(gp_val) else float("nan")
    prev_gross_margin = (
        float(prev_gp_val / prev_rev)
        if np.isfinite(prev_gp_val) and np.isfinite(prev_rev) and prev_rev > 0
        else float("nan")
    )
    gross_profitability = (
        float(gp_val / total_assets)
        if np.isfinite(gp_val) and np.isfinite(total_assets) and total_assets > 0
        else float("nan")
    )
    cash_accruals_ratio = (
        float((ttm_ocf - ttm_ni) / total_assets)
        if np.isfinite(ttm_ocf) and np.isfinite(ttm_ni) and np.isfinite(total_assets) and total_assets > 0
        else float("nan")
    )

    # Consistent apples-to-apples asset base for YoY ROA & Asset Turnover (Piotroski 2000)
    use_beg_assets = np.isfinite(prev_total_assets) and prev_total_assets > 0 and np.isfinite(prev2_total_assets) and prev2_total_assets > 0
    roa_denom = prev_total_assets if use_beg_assets else total_assets
    prev_roa_denom = prev2_total_assets if use_beg_assets else prev_total_assets
    roa = (
        float(ttm_ni / roa_denom)
        if np.isfinite(ttm_ni) and np.isfinite(roa_denom) and roa_denom > 0
        else float("nan")
    )
    prev_roa = (
        float(prev_ni / prev_roa_denom)
        if np.isfinite(prev_ni) and np.isfinite(prev_roa_denom) and prev_roa_denom > 0
        else float("nan")
    )
    asset_turnover = (
        float(ttm_rev / roa_denom)
        if np.isfinite(ttm_rev) and np.isfinite(roa_denom) and roa_denom > 0
        else float("nan")
    )
    prev_asset_turnover = (
        float(prev_rev / prev_roa_denom)
        if np.isfinite(prev_rev) and np.isfinite(prev_roa_denom) and prev_roa_denom > 0
        else float("nan")
    )

    # Exact causal Piotroski (2000) F-Score (9 binary signals; only evaluate available signals)
    piotroski_score = 0
    piotroski_available = 0
    for cond in (
        (roa > 0.0) if np.isfinite(roa) else None,                                                      # F1: ROA > 0
        (ttm_ocf > 0.0) if np.isfinite(ttm_ocf) else None,                                              # F2: CFO > 0
        (roa > prev_roa) if (np.isfinite(roa) and np.isfinite(prev_roa)) else None,                     # F3: dROA > 0
        (ttm_ocf > ttm_ni) if (np.isfinite(ttm_ocf) and np.isfinite(ttm_ni)) else None,                 # F4: Accruals (CFO > NI)
        (lt_debt_to_assets <= prev_lt_debt_to_assets)
        if (np.isfinite(lt_debt_to_assets) and np.isfinite(prev_lt_debt_to_assets)) else None,          # F5: dLeverage <= 0
        (current_ratio > prev_current_ratio)
        if (np.isfinite(current_ratio) and np.isfinite(prev_current_ratio)) else None,                  # F6: dLiquidity > 0
        (share_dilution_yoy <= 0.0) if np.isfinite(share_dilution_yoy) else None,                       # F7: No equity dilution
        (gross_margin > prev_gross_margin)
        if (np.isfinite(gross_margin) and np.isfinite(prev_gross_margin)) else None,                    # F8: dGrossMargin > 0
        (asset_turnover > prev_asset_turnover)
        if (np.isfinite(asset_turnover) and np.isfinite(prev_asset_turnover)) else None,                # F9: dAssetTurnover > 0
    ):
        if cond is not None:
            piotroski_available += 1
            if cond:
                piotroski_score += 1

    op_income_growth = (
        (ttm_op / prev_op) - 1.0
        if np.isfinite(prev_op) and prev_op > 0
        else float("nan")
    )
    if np.isfinite(ttm_ni):
        if ttm_ni > 0:
            cash_conversion = float(ttm_fcf / ttm_ni)
        else:
            # Net income was reported and non-positive: do not mask a net loss using FCF/OpIncome
            cash_conversion = 0.0
    elif np.isfinite(ttm_op) and ttm_op > 0:
        cash_conversion = float(ttm_fcf / ttm_op)
    else:
        cash_conversion = 0.0 if ttm_fcf <= 0 else float("nan")

    # Multi-year annual FCF consistency (S&P Quality FCF Aristocrats: 10Y consecutive FCF > 0, 5Y FCF Margin & 5Y FCF ROIC)
    def _near_inst_map(inst_rows: list[tuple[int, float]], ed_target: int) -> float | None:
        for ed_i, val_i in inst_rows:
            if abs(ed_i - ed_target) <= 20:
                return float(val_i)
        return None

    rev_annual = {ed: val for sd, ed, val in rev_p if 330 <= (ed - sd) <= 385 and np.isfinite(val)}
    capex_annual = {ed: abs(val) for sd, ed, val in capex_p if 330 <= (ed - sd) <= 385 and np.isfinite(val)}
    ocf_annual_raw = sorted(
        [(ed, val) for sd, ed, val in ocf_p if 330 <= (ed - sd) <= 385 and np.isfinite(val)],
        key=lambda x: x[0],
        reverse=True,
    )
    ocf_annual: list[tuple[int, float]] = []
    for ed_a, val_a in ocf_annual_raw:
        if not ocf_annual or (ocf_annual[-1][0] - ed_a) >= 250:
            ocf_annual.append((ed_a, val_a))

    consec_pos_fcf_years = 0
    broken_streak = False
    fcf_margins_5y: list[float] = []
    fcf_roics_5y: list[float] = []
    for ed_a, ocf_a in ocf_annual:
        cx_a = 0.0
        for ced, cval in capex_annual.items():
            if abs(ced - ed_a) <= 20:
                cx_a = cval
                break
        fcf_a = float(ocf_a - cx_a)
        if not broken_streak:
            if fcf_a > 0.0:
                consec_pos_fcf_years += 1
            else:
                broken_streak = True
        rev_a = None
        for red, rval in rev_annual.items():
            if abs(red - ed_a) <= 20 and rval > 0:
                rev_a = float(rval)
                break
        if len(fcf_margins_5y) < 5 and rev_a is not None:
            fcf_margins_5y.append(fcf_a / rev_a)
        if len(fcf_roics_5y) < 5:
            eq_a = _near_inst_map(eq_l, ed_a)
            lt1 = _near_inst_map(lt_noncur_l, ed_a)
            lt2 = _near_inst_map(lt_cur_l, ed_a)
            lt_tot_a = _near_inst_map(lt_total_l, ed_a)
            st1 = _near_inst_map(st_debt_l, ed_a) or 0.0
            if lt1 is not None:
                debt_a = max(0.0, lt1) + max(0.0, lt2 or 0.0)
            elif lt_tot_a is not None:
                debt_a = max(0.0, lt_tot_a)
            else:
                debt_a = max(0.0, lt2 or 0.0)
            debt_a += max(0.0, st1)
            cash_a = max(0.0, _near_inst_map(cash_l, ed_a) or 0.0) + max(0.0, _near_inst_map(st_inv_l, ed_a) or 0.0)
            tc_a = debt_a + (float(eq_a) if eq_a is not None else 0.0) - cash_a
            if eq_a is not None:
                # Guard negative/tiny invested capital (e.g. cash-rich or heavy buyback firms) from inflating FCF ROIC
                tc_floor = max(debt_a, (rev_a * 0.20) if rev_a is not None else 0.0, 1.0)
                if tc_a > 0 and tc_a >= ((rev_a * 0.10) if rev_a is not None else 1.0):
                    fcf_roics_5y.append(fcf_a / tc_a)
                else:
                    fcf_roics_5y.append(fcf_a / tc_floor)

    raw_total_capital = float(debt_val) + float(eq_val) - float(total_cash)
    if raw_total_capital > 0 and raw_total_capital >= ttm_rev * 0.10:
        total_capital = raw_total_capital
    else:
        total_capital = max(float(debt_val), ttm_rev * 0.20, 1.0)
    fcf_roic_cur = float(ttm_fcf / total_capital)
    avg_5y_fcf_margin = float(np.mean(fcf_margins_5y)) if fcf_margins_5y else float(fcf_margin)
    avg_5y_fcf_roic = float(np.mean(fcf_roics_5y)) if fcf_roics_5y else float(fcf_roic_cur)

    return {
        "filed_d": float(filed_cutoff),
        "period_end_d": float(rev_end),
        "ttm_revenue": float(ttm_rev),
        "prev_ttm_revenue": float(prev_rev),
        "rev_growth": float(rev_growth),
        "ttm_gross_profit": float(gp_val),
        "gross_margin": float(gross_margin),
        "prev_gross_margin": float(prev_gross_margin),
        "gross_profitability": float(gross_profitability),
        "ttm_op_income": float(ttm_op),
        "prev_ttm_op_income": float(prev_op),
        "op_margin": float(op_margin),
        "prev_op_margin": float(prev_op_margin),
        "op_income_growth": float(op_income_growth),
        "scalable": float(scalable),
        "ttm_net_income": float(ttm_ni),
        "prev_ttm_net_income": float(prev_ni),
        "ttm_ocf": float(ttm_ocf),
        "ttm_fcf": float(ttm_fcf),
        "prev_ttm_fcf": float(prev_ttm_fcf),
        "fcf_margin": float(fcf_margin),
        "cash_conversion": float(cash_conversion),
        "cash_accruals_ratio": float(cash_accruals_ratio),
        "fcf_roic": float(fcf_roic_cur),
        "avg_5y_fcf_margin": float(avg_5y_fcf_margin),
        "avg_5y_fcf_roic": float(avg_5y_fcf_roic),
        "consec_pos_fcf_years": float(consec_pos_fcf_years),
        "annual_history_years": float(len(ocf_annual)),
        "total_assets": float(total_assets),
        "prev_total_assets": float(prev_total_assets),
        "asset_growth_yoy": float(asset_growth_yoy),
        "current_assets": float(current_assets),
        "current_liabilities": float(current_liabilities),
        "current_ratio": float(current_ratio),
        "prev_current_ratio": float(prev_current_ratio),
        "lt_debt_to_assets": float(lt_debt_to_assets),
        "prev_lt_debt_to_assets": float(prev_lt_debt_to_assets),
        "roa": float(roa),
        "prev_roa": float(prev_roa),
        "asset_turnover": float(asset_turnover),
        "prev_asset_turnover": float(prev_asset_turnover),
        "piotroski_score": float(piotroski_score),
        "piotroski_available": float(piotroski_available),
        "total_cash": float(total_cash),
        "total_debt": float(debt_val),
        "equity": float(eq_val),
        "roic": float(roic),
        "diluted_shares": float(diluted_shares),
        "share_dilution_yoy": float(share_dilution_yoy),
        "has_capex_data": 1.0 if has_capex_data else 0.0,
        "sec_sector_flag": float(raw_series.get("sec_sector_flag", 0.0)),
    }


class FundamentalTimeline:
    """Causal O(log N) lookup table of SEC filing snapshots keyed by `filed` date."""

    def __init__(self, snapshots: list[dict[str, float]]) -> None:
        ordered = sorted(snapshots, key=lambda s: int(s["filed_d"]))
        self.filed_days: list[int] = [int(s["filed_d"]) for s in ordered]
        self.snapshots: list[dict[str, float]] = ordered

    def as_of(self, target_day_i64: int) -> dict[str, float] | None:
        idx = bisect_right(self.filed_days, int(target_day_i64)) - 1
        if idx < 0:
            return None
        return self.snapshots[idx]

    @classmethod
    def from_raw_series(cls, raw_series: dict[str, Any]) -> "FundamentalTimeline | None":
        dur = raw_series.get("duration") or {}
        rev_rows = dur.get("revenue", [])
        if not rev_rows:
            return None
        # Collect unique filing checkpoints where revenue/op_income/ocf/cash updated
        checkpoints_set: set[int] = set()
        for rows in dur.values():
            for r in rows:
                checkpoints_set.add(int(r[3]))
        for rows_i in (raw_series.get("instant") or {}).values():
            for r in rows_i:
                checkpoints_set.add(int(r[2]))
        if not checkpoints_set:
            return None

        checkpoints = sorted(checkpoints_set)
        snaps: list[dict[str, float]] = []
        last_sig: tuple[Any, ...] | None = None
        for fd in checkpoints:
            snap = _snapshot_as_of(raw_series, fd)
            if snap is None:
                continue
            sig = (
                round(snap["ttm_revenue"], 1),
                round(snap["ttm_op_income"], 1),
                round(snap["ttm_fcf"], 1),
                round(snap["total_cash"], 1),
                round(snap["total_debt"], 1),
                round(snap["total_assets"], 1) if np.isfinite(snap["total_assets"]) else None,
                round(snap["equity"], 1),
                round(snap["diluted_shares"], 0) if np.isfinite(snap["diluted_shares"]) else None,
                int(snap["consec_pos_fcf_years"]),
                round(snap["gross_margin"], 4) if np.isfinite(snap["gross_margin"]) else None,
                round(snap["cash_conversion"], 4) if np.isfinite(snap["cash_conversion"]) else None,
                round(snap["current_ratio"], 4) if np.isfinite(snap["current_ratio"]) else None,
                int(snap.get("piotroski_score", 0.0)),
                int(snap.get("piotroski_available", 0.0)),
                int(snap.get("has_capex_data", 1.0)),
            )
            if sig != last_sig:
                snaps.append(snap)
                last_sig = sig
        if not snaps:
            return None
        return cls(snaps)

    @classmethod
    def from_synthetic_records(cls, records: list[dict[str, Any]]) -> "FundamentalTimeline":
        """Build timeline directly from simplified test/offline dictionaries."""
        snaps: list[dict[str, float]] = []
        for rec in records:
            fd = rec.get("filed_d")
            if fd is None:
                fd_ts = pd.Timestamp(rec["filed"])
                fd = to_day_i64(fd_ts)
            snaps.append({
                "filed_d": float(fd),
                "period_end_d": float(rec.get("period_end_d", fd)),
                "ttm_revenue": float(rec.get("ttm_revenue", 1_000_000_000.0)),
                "prev_ttm_revenue": float(rec.get("prev_ttm_revenue", float("nan"))),
                "rev_growth": float(rec.get("rev_growth", 0.20)),
                "ttm_gross_profit": float(rec.get("ttm_gross_profit", float("nan"))),
                "gross_margin": float(rec.get("gross_margin", float("nan"))),
                "prev_gross_margin": float(rec.get("prev_gross_margin", float("nan"))),
                "gross_profitability": float(rec.get("gross_profitability", float("nan"))),
                "ttm_op_income": float(rec.get("ttm_op_income", 250_000_000.0)),
                "prev_ttm_op_income": float(rec.get("prev_ttm_op_income", float("nan"))),
                "op_margin": float(rec.get("op_margin", 0.25)),
                "prev_op_margin": float(rec.get("prev_op_margin", float("nan"))),
                "op_income_growth": float(rec.get("op_income_growth", float("nan"))),
                "scalable": float(rec.get("scalable", 1.0)),
                "ttm_net_income": float(rec.get("ttm_net_income", float("nan"))),
                "prev_ttm_net_income": float(rec.get("prev_ttm_net_income", float("nan"))),
                "ttm_ocf": float(rec.get("ttm_ocf", float("nan"))),
                "ttm_fcf": float(rec.get("ttm_fcf", 200_000_000.0)),
                "prev_ttm_fcf": float(rec.get("prev_ttm_fcf", float("nan"))),
                "fcf_margin": float(rec.get("fcf_margin", 0.20)),
                "cash_conversion": float(rec.get("cash_conversion", float("nan"))),
                "cash_accruals_ratio": float(rec.get("cash_accruals_ratio", float("nan"))),
                "fcf_roic": float(rec.get("fcf_roic", rec.get("roic", 0.25))),
                "avg_5y_fcf_margin": float(rec.get("avg_5y_fcf_margin", rec.get("fcf_margin", 0.20))),
                "avg_5y_fcf_roic": float(rec.get("avg_5y_fcf_roic", rec.get("roic", 0.25))),
                "consec_pos_fcf_years": float(rec.get("consec_pos_fcf_years", 10.0)),
                "annual_history_years": float(rec.get("annual_history_years", 10.0)),
                "total_assets": float(rec.get("total_assets", float("nan"))),
                "prev_total_assets": float(rec.get("prev_total_assets", float("nan"))),
                "asset_growth_yoy": float(rec.get("asset_growth_yoy", float("nan"))),
                "current_assets": float(rec.get("current_assets", float("nan"))),
                "current_liabilities": float(rec.get("current_liabilities", float("nan"))),
                "current_ratio": float(rec.get("current_ratio", float("nan"))),
                "prev_current_ratio": float(rec.get("prev_current_ratio", float("nan"))),
                "lt_debt_to_assets": float(rec.get("lt_debt_to_assets", float("nan"))),
                "prev_lt_debt_to_assets": float(rec.get("prev_lt_debt_to_assets", float("nan"))),
                "roa": float(rec.get("roa", float("nan"))),
                "prev_roa": float(rec.get("prev_roa", float("nan"))),
                "asset_turnover": float(rec.get("asset_turnover", float("nan"))),
                "prev_asset_turnover": float(rec.get("prev_asset_turnover", float("nan"))),
                "piotroski_score": float(rec.get("piotroski_score", float("nan"))),
                "piotroski_available": float(rec.get("piotroski_available", 9.0 if "piotroski_score" in rec else 0.0)),
                "total_cash": float(rec.get("total_cash", 500_000_000.0)),
                "total_debt": float(rec.get("total_debt", 100_000_000.0)),
                "equity": float(rec.get("equity", 800_000_000.0)),
                "roic": float(rec.get("roic", 0.25)),
                "diluted_shares": float(rec.get("diluted_shares", 100_000_000.0)),
                "share_dilution_yoy": float(rec.get("share_dilution_yoy", float("nan"))),
                "has_capex_data": float(rec.get("has_capex_data", 1.0)),
                "sec_sector_flag": float(rec.get("sec_sector_flag", 0.0)),
            })
        return cls(snaps)


def get_fundamental_timeline(ticker: str) -> FundamentalTimeline | None:
    tk = str(ticker).upper().strip().replace(".", "-")
    if not tk:
        return None
    with _TIMELINE_LOCK:
        if tk in _TIMELINE_MEM_CACHE:
            return _TIMELINE_MEM_CACHE[tk]

    cik_map = load_sec_cik_map()
    cik = cik_map.get(tk) or cik_map.get(tk.replace("-", "."))
    if not cik:
        with _TIMELINE_LOCK:
            _TIMELINE_MEM_CACHE[tk] = None
        return None

    cache_path = (
        os.path.join(_cache_dir(), f"tl_{cik}_v2.pkl")
        if _use_disk_cache()
        else ""
    )
    if cache_path and os.path.exists(cache_path):
        try:
            age_s = time.time() - os.path.getmtime(cache_path)
            if age_s < 7.0 * 24.0 * 3600.0:
                with open(cache_path, "rb") as fh:
                    cached = pickle.load(fh)
                if cached is None or isinstance(cached, FundamentalTimeline):
                    with _TIMELINE_LOCK:
                        _TIMELINE_MEM_CACHE[tk] = cached
                    return cached
        except Exception:
            pass

    raw_json = _sec_get_json(SEC_COMPANYFACTS_URL.format(cik=cik), timeout=30)
    timeline: FundamentalTimeline | None = None
    if isinstance(raw_json, dict) and raw_json.get("facts"):
        extracted = _extract_raw_fact_series(raw_json)
        timeline = FundamentalTimeline.from_raw_series(extracted)

    if cache_path:
        try:
            tmp = f"{cache_path}.{os.getpid()}.{threading.get_ident()}.tmp"
            with open(tmp, "wb") as fh:
                pickle.dump(timeline, fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, cache_path)
        except Exception:
            pass

    with _TIMELINE_LOCK:
        _TIMELINE_MEM_CACHE[tk] = timeline
    return timeline


def prefetch_fundamental_timelines(
    tickers: list[str],
    max_workers: int = 6,
) -> dict[str, FundamentalTimeline | None]:
    """Batch-fetch & parse SEC EDGAR timelines politely for candidate symbols."""
    clean = sorted({str(t).upper().strip().replace(".", "-") for t in tickers if str(t).strip()})
    if not clean:
        return {}
    load_sec_cik_map()
    t0 = time.monotonic()
    _log("sec", f"Prefetching point-in-time SEC EDGAR fundamentals for {len(clean)} symbol(s)...")
    out: dict[str, FundamentalTimeline | None] = {}
    ok_count = 0
    with ThreadPoolExecutor(max_workers=max(1, min(int(max_workers), 8))) as pool:
        futs = {pool.submit(get_fundamental_timeline, tk): tk for tk in clean}
        for done, fut in enumerate(as_completed(futs), start=1):
            tk = futs[fut]
            try:
                tl = fut.result()
            except Exception:
                tl = None
            out[tk] = tl
            if tl is not None:
                ok_count += 1
            if len(clean) >= 50 and (done % max(25, len(clean) // 5) == 0 or done == len(clean)):
                _log("sec", f"SEC EDGAR progress: {done}/{len(clean)} (valid={ok_count}, {time.monotonic() - t0:.1f}s)")
    _log("sec", f"Loaded SEC EDGAR fundamentals for {ok_count}/{len(clean)} symbol(s) in {time.monotonic() - t0:.1f}s.")
    return out
