# Data dictionary

What is in the NSDL Trade Repository files, what each field means, which parts of it are
traps, and what the loader does about each one. Every figure here was measured on the 31
daily files for 21 Oct - 4 Dec 2026; `docs/data_quality.md` is regenerated from the data by
`python -m yubi_valuation load --raw data/raw --out data/processed --report docs/data_quality.md`
and is the authoritative source for the numbers.

## 1. The files

* 31 files in `data/raw/`, named `TradeRepository.xls`, `TradeRepository (1).xls`, ... The
  names carry no date; the date is the one in each table title.
* The `.xls` extension is a lie: each file is an **HTML fragment** (`<div id="dvTradeData">`)
  holding **three `<table>`s**, read with `pandas.read_html` after a small lxml repair step.
* Tables are found by title, not by position:

| Table | Title row | Rows (31 days) |
|---|---|---|
| (a) capital | `Secondary market Repository for Bonds traded in Capital market segment for <date>` | 15,679 |
| (b) otc | `Secondary market Repository for Bonds traded in OTC including RFQ market segment for <date>` | 27,462 |
| (c) primary | `Primary Issuance Data for <date>` | 1,614 |

* **Broken `rowspan` in the primary table.** A primary row can have several ratings
  (agency, rating). The HTML declares `rowspan` for the shared columns, but it is wrong in 7
  files, so pandas mis-assigns columns. The loader ignores `rowspan` entirely: a 2-cell row
  (agency, rating) is a continuation of the row above and is completed from it. 177 such rows
  are repaired (logged as `repaired`); 0 rows are malformed.
* Quirks handled: header footnote marks (`Total Trade Value*`), the ISIN inside an `<a>`,
  `-` as a missing token, dates as `dd-Mon-YYYY`, maturity sentinel `31-Dec-9999`, and empty
  or non-trading days (a file with no recognised table is an empty day, logged, not an
  error).
* Calendar: 31 trading days. Weekdays with no file: 10 Nov and 24 Nov (market holidays or
  missing downloads; the loader cannot tell). **13 Nov is partial** (270 capital rows against
  a median of 513). **12 Nov OTC contains 211 exact twin rows** (every cell identical), which
  are removed once.

## 2. Columns of the secondary tables (a) and (b)

| Raw column | Canonical | Meaning and units |
|---|---|---|
| Exchange | `exchange` | `BSE` or `NSE`. A bond can trade on both on one day. |
| Trade Date | `trade_date` | Must equal the date in the title; otherwise the row is excluded. |
| ISIN | `isin` | 12 characters, `IN` + 9 alphanumerics + a digit; the check digit (ISO 6166) is verified. Characters 1-7 identify the issuer, 8-9 the security type (`15` = pass-through certificate, `18` = security receipt). |
| Listed/Unlisted Security | `listing_raw` | `L`, `UL` or blank/`-`. |
| Issuer Name | `issuer_name` | Free text; spelling varies by ISIN. |
| Issue Description | `description` | Capital: usually `-` (10.5 % blank) or a short code. OTC: `<ISSUER> <series> <coupon> NCD <DDMMMYY> FVRS<face>`, for example `... 11.65 NCD 06MY31 FVRS1LAC`. |
| Coupon (%) | `coupon_pct` | Percent per annum. **0 is ambiguous**, see trap 5. |
| Maturity Date | `maturity_date` | `31-Dec-9999` and similar are sentinels, not dates. |
| Credit Rating | `rating_text` | Free text such as `CRISIL AA+/Stable`, `ICRA A- (CE)`. |
| No. of Trades | `num_trades` | Integer count of trades in the day for that ISIN and venue. |
| Total Trade Value in Rs. Lacs | `value_lacs` | 1 lakh = 100,000 rupees. **Meaning differs by segment**, see below. |
| Last Traded Price | `last_price` | Same unit as the price column of that segment. |
| Weighted Average Price | `wap` | Volume-weighted price of the day. **Unit differs by segment.** |
| Weighted Average Yield | `wavg_yield` | Percent per annum. **Zero on every capital row.** |
| Remarks | `remarks` | 100 % empty in both tables. |

### Capital market versus OTC

| | Capital market (exchange) | OTC including RFQ |
|---|---|---|
| Price | rupees **per bond** (1,004 / 10,350 / 107,347 / 1,000,000) | **per 100** face value |
| Yield | always `0.0000`, not a measurement | reported |
| Total Trade Value | **cash consideration** | **face value traded** |
| Face value | not stated | `FVRS<n>` tag in the description (98.3 % of rows) |
| Rating | present on 8.7 % of rows | present on 3 of 27,462 rows |
| Rows per day | about 513 (median) | about 868 (median) |

Conversions applied (`F` = face value per bond in rupees, `V` = value in rupees = lakhs x 100,000):

```
capital:  price_per_100 = 100 * price_per_bond / F
          face_value_traded = V * 100 / price_per_100          (= quantity * F)
          consideration     = V
otc:      price_per_100 = price                                  (as reported)
          face_value_traded = V
          consideration     = V * price / 100
```

### Price-yield convention (found empirically)

The NSDL files state **no day count, no coupon frequency and no compounding rule**, so none can be read from the data. [pricing_reconciliation.md](pricing_reconciliation.md) finds them by fitting the OTC bonds that report both a price and a yield:

- The reported OTC yield is an *effective annual* yield (spreadsheet `XIRR`): \(P_d = \sum_j CF_j (1+y)^{-d_j/365}\), with \(d_j\) the actual days from the trade date (T+0) to each cash flow.
- The quoted OTC price is **clean**: \(P_c = P_d - AI\), with \(AI = 100\,c\,\text{days since last coupon}/365\) (ACT/365F).
- Coupon dates are anniversaries of the maturity stepped back by the frequency, not moved for weekends or holidays.
- The coupon frequency (1, 2, 4 or 12) is **not in the data**; it is inferred from reported yields. For modelling it must be inferred **as of the valuation date from strictly earlier prints** (`yubi_valuation.eval.frequency`); never-seen bonds get the modal frequency and a `wider_uncertainty` flag. The full-sample inference used in the reconciliation report is a diagnostic only. Assuming annual coupons for a bond that pays more often costs a median 47 bps on the bonds where it is wrong.
- Capital-market yields are zero in the files; yields computed from capital prices carry a trust tier (A to D) described in the reconciliation report.

`yubi_valuation.pricing.DEFAULT_DAY_COUNT` (ACT/365F) and `DEFAULT_CONVENTION` encode this finding.

## 3. Primary issuance table (c)

One row per (ISIN, rating agency) per issue day. Columns: ISIN, Temp ISIN, Issuer Name,
Issue Description (this is the **offer type**: `Private Placement (non-EBP)`, `Bonus`,
`Private Placement (EBP)`, `Rights Issue`, `Public Issue`), Issue Type (`Fresh Issuance` /
`Reissuance`), Issue Size (Rs. crore, 1 crore = 10 million), Issue Price, Issue Date,
Maturity Date, Coupon, Mode of Issue (`NON-EBP`, `EBP`, `Public`), Rating Agency, Rating.
It is the only place with issue date, issue size and (for 29 % of rows) a rating. A blank
coupon is *missing*; 0 is the ambiguous kind. Several tranches of one ISIN are summed
(`issue_size_cr`, `n_issue_tranches`).

## 4. The six traps, and what the loader does

1. **Capital yield is always 0.** 100 % of capital rows. It is never read as a yield:
   `yield` is empty and `yield_is_reported = False` for every capital row. The pricing core
   computes yield from price. An OTC yield of exactly 0 would also be treated as missing
   (none occur); a negative or > 40 % yield is kept and flagged (`is_yield_outlier`; one row,
   54.3 %).
2. **Capital prices are per bond, so the face value must be inferred.** It is never reported
   for capital rows, so *every* capital face value is `face_value_inferred = True` with a
   `face_value_source` and `face_value_evidence`:
   `otc_description_tag` (55.9 % of rows) > `otc_price_ratio` (0.3 %) > `price_band` (43.8 %).
   The tag and the independent same-day price ratio agree on 98.5 % of the 5,015 rows that
   have both. Rows whose implied price per 100 is implausible (outside 20-300), or whose
   price band is ambiguous (outside 40-250), get `face_value_validated = False` /
   `face_value_ambiguous = True` (78 rows) and are kept, not dropped. Face values that are
   not multiples of 1,000, or that change over time, mark the bond as a suspected amortising
   bond (part-redeemed: for example `FVRS6250`).
3. **OTC prices are per 100 and the yield is real.** No conversion is made; the OTC face
   value comes from the tag (467 rows have none: `face_value_unavailable`).
4. **Rating is mostly missing, and recovered with provenance.** Per ISIN, in order:
   `secondary_row`, `primary_issuance` (any day), `issuer_peer`, `none`. Peer imputation takes the
   *floor* of the median notch of rated sibling ISINs of the same issuer cluster, only when
   peers are within 2 notches, never from structured (CE/SO/MLD) or defaulted peers.
   `is_rating_imputed` is true only for `issuer_peer`; `rating_source` says where every rating
   came from. Of 4,088 traded bonds: 4.3 % `secondary_row`, 4.2 % `primary_issuance`,
   41.4 % `issuer_peer`, **50.1 % still unrated**.
5. **`-`, blank and 0 are not the same thing.** `-` and blank are missing. A coupon of 0 is
   ambiguous: a real zero-coupon bond, a bonus/rights issue, or a coupon the table did not
   capture. 12.6 % of capital rows and 6.4 % of OTC rows show 0. Resolution per ISIN
   (`coupon_flag`): one non-zero value anywhere wins (`ok` / `zero_overridden`); several
   non-zero values (`conflicting_nonzero`); only zeros with a "ZERO COUPON"-style description
   (`zero_coupon_explicit`); only zeros otherwise (`zero_unconfirmed`, 828 bonds, ambiguous).
   Test (336 of the 828 bonds are testable: they need an OTC yield and a maturity far enough
   out for a par bond to be told apart from a zero-coupon one): at their own reported yield,
   only 3.3 % of those OTC prints are consistent with a zero-coupon price and 95.7 % sit more
   than 3 % above it (median gap 47 %), so a 0 is mostly a **missing coupon**. The other 492
   bonds cannot be tested this way. All are flagged `zero_coupon_ambiguous` and the pricer
   abstains until it can solve an implied coupon.
6. **Most bonds trade once or twice a day.** 35.1 % of bond-days have exactly one trade,
   52.7 % have one or two, the median bond traded on 5 of 31 days, and 584 of 4,088 bonds
   (14.3 %) traded exactly once in the whole window. 5 % of bonds carry 71 % of all trades.
   Any model must be built for a latest observation that is typically one trade, hours or
   days old. Full distribution in `docs/data_quality.md` section 6.

## 5. Output tables

All CSV, UTF-8, LF line endings, ISO dates, rows sorted, floats written with 10 significant
digits: the same input gives the same bytes. `manifest.json` carries a SHA-256 of each file.
Read them back with `yubi_valuation.data.loader.read_trades` / `read_bond_master`.

### `trades.csv`: one row per (ISIN, trade date, segment, exchange)

| Column | Meaning |
|---|---|
| `isin`, `trade_date`, `segment` (`capital_market` / `otc`), `exchange` | Key. |
| `price` | **Clean price per 100 face value**, both segments. |
| `last_price` | Last traded price, per 100. |
| `yield` | Percent per annum; empty for capital rows and for unreported OTC rows. |
| `yield_is_reported` | True only if the portal reported it. |
| `num_trades` | Trades in the day. |
| `consideration_inr` | Cash paid in rupees. |
| `face_value_traded` | Face amount traded in rupees. |
| `face_value_per_bond` | Denomination `F` in rupees (or empty). |
| `face_value_inferred`, `face_value_source`, `face_value_evidence`, `face_value_validated`, `face_value_ambiguous` | Provenance of `F` (trap 2). |
| `price_as_reported` | The raw price (per bond for capital). |
| `is_yield_outlier`, `is_price_outlier` | Yield < 0 or > 40 %; price per 100 outside [50, 150]. Flagged, never dropped. |
| `source_file` | The file the row came from. |

### `bond_master.csv`: one row per ISIN

| Column | Meaning |
|---|---|
| `isin`, `issuer`, `issuer_key` | Issuer clusters merge ISIN-prefix and normalised-name evidence (single words and names under 5 characters never bridge). |
| `seen_in` | `secondary`, `primary` or `both`. |
| `listing_status` | `listed`, `unlisted` or empty. |
| `coupon_pct`, `coupon_flag`, `coupon_is_ambiguous` | Trap 5. Flags: `ok`, `zero_overridden`, `zero_coupon_explicit`, `zero_unconfirmed`, `conflicting_nonzero`, `missing`. |
| `maturity_date`, `issue_date`, `issue_size_cr` (rupees crore), `n_issue_tranches`, `issue_price`, `mode_of_issue`, `offer_type` | Master data; empty where not in the data. |
| `instrument_type` | `fixed_coupon`, `zero_coupon`, `principal_strip`, `perpetual`, `pass_through_certificate`, `security_receipt`, `market_linked`, `subordinated`. |
| `rating`, `rating_notch`, `rating_agency`, `rating_outlook`, `rating_n_agencies`, `rating_is_structured` | One ordinal scale, below. |
| `rating_source`, `rating_source_date`, `is_rating_imputed` | Provenance, trap 4. |
| `face_value_per_bond`, `face_value_source` | Most common `F` over the ISIN's trades. |
| `unsupported_reason`, `is_supported` | `;`-joined reasons the pricer must abstain on; empty means supported. |

### Rating scale

`AAA`=18, `AA+`=17, `AA`=16, `AA-`=15, `A+`=14, `A`=13, `A-`=12, `BBB+`=11, `BBB`=10, `BBB-`=9,
`BB+`=8, `BB`=7, `BB-`=6, `B+`=5, `B`=4, `B-`=3, `C`=2, `D`=1; higher is better. Agencies are
normalised (CRISIL, ICRA, CARE, India Ratings, Fitch, Brickwork/BWR, Acuite/SMERA,
Infomerics); with
several agencies the **lowest** notch is used (conservative). Suffixes `(CE)`, `(SO)`,
`(IND)`, `MLD` and outlook tags (`Stable`, `Positive`, `Negative`, `Developing`, `Watch`) are parsed off
the grade; outlook goes to `rating_outlook`. `(CE)` (credit enhancement), `(SO)` (structured
obligation) and `MLD` set `rating_is_structured`; `(IND)` is only India Ratings' national-scale
tag and does not. Grade symbols must be upper case in the source text, so free text such as
"a rating" is never read as an `A`. Short-term ratings (`A1+`, ...) are recognised but not mapped to this
scale.

### `unsupported_reason` vocabulary

`perpetual`, `implausible_maturity` (year >= 2070), `missing_maturity`, `maturity_conflict`,
`past_maturity`, `defaulted`, `amortising`, `amortising_suspected`, `pass_through_certificate`,
`security_receipt`, `market_linked`, `callable`, `callable_possible`, `putable`, `floating`,
`step_coupon`, `coupon_conflict`, `zero_coupon_ambiguous`, `missing_coupon`,
`face_value_unknown` (only for bonds that traded: a bond that never traded needs no face value).

**Limit of this extract:** it has no call/put/benchmark fields and the descriptions are bare
coupon-and-maturity strings, so `callable`, `putable` and `floating` fire only if the text
says so (none do here). The codes exist so the same pipeline abstains on a richer feed.

### `exclusions.csv`, `daily_counts.csv`

`exclusions.csv` is the log: `kind` (`excluded` / `flagged` / `repaired` / `imputed`),
`table`, `reason`, `count`, up to 5 `examples`, `note`. Zero counts are kept (checked, found
none). Row-level exclusion reasons: `exact_duplicate_row`, `invalid_isin`,
`unparseable_trade_date`, `trade_date_not_report_date`, `non_positive_num_trades`,
`unparseable_or_non_positive_price`, `unparseable_or_non_positive_trade_value`,
`malformed_row_width`, `unreadable_file`, `empty_day_no_tables`. Each row is counted under
the first reason that applies, so the counts add up:
43,141 raw secondary rows - 211 duplicates - 51 rows with a trade value of `0.00` lakh
(under Rs 500, below one bond's denomination) = 42,879 trade rows.

## 6. Look-ahead warning

`bond_master` is built from **all** loaded days, so using it as-is in a backtest leaks the
future (a coupon resolved from a later row, a rating published later, `unsupported_reason`
using later trades). Rules for any as-of-date `d` use:

* use a rating only if `rating_source_date <= d` (for peer ratings it is the latest date among
  the peers used);
* treat `coupon_flag`, `unsupported_reason` and `face_value_per_bond` as known only from the
  data up to `d` (rebuild with `load_files` on the files up to `d` for a strict backtest);
* never use a trade dated after `d`.

## 7. Reproduce

```
python -m yubi_valuation load --raw data/raw --out data/processed --report docs/data_quality.md
python -m yubi_valuation.data.sample --raw data/raw --out data/sample   # regenerate the sample
python -m yubi_valuation run                                            # data stage on data/sample
```
