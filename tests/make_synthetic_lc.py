"""Generate a MOCK file with the LendingClub "accepted loans" layout.

Purpose: let the notebook be dry-run end to end without the 1.6 GB Kaggle download.
Every number in this file is simulated. Never report results from it.

Usage:
    python tests/make_synthetic_lc.py data/mock/accepted_2007_to_2018Q4.csv.gz --n 60000 --seed 7
    LC_DATA_PATH=data/mock/accepted_2007_to_2018Q4.csv.gz  (then run the notebook)

The simulation plants a known signal: borrowers whose text is urgent, pleading or
careless default more often, and borrowers who write a concrete plan default less,
on top of what the credit file explains. A correct pipeline should recover it.
"""
import argparse
import os

import numpy as np
import pandas as pd

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SNAPSHOT_YM = 2018 * 12 + 11          # December 2018: last month observed in the mock file


def ym_to_str(ym):
    """Month index (year*12 + month-1) -> 'Dec-2011', the format LendingClub uses."""
    return f"{MONTHS[int(ym) % 12]}-{int(ym) // 12}"


OPENERS = {
    "debt_consolidation": ["I want to consolidate my credit card debt into one payment",
                           "This loan will be used to pay off my credit cards",
                           "Looking to consolidate high interest debt",
                           "Need to consolidate bills"],
    "credit_card": ["Paying off two credit cards", "I would like to refinance my credit card balance",
                    "This is to get rid of my store cards"],
    "home_improvement": ["We are remodeling our kitchen", "Need a new roof before winter",
                         "Finishing the basement of our house"],
    "major_purchase": ["Buying new appliances for the house", "This is for a used motorcycle"],
    "car": ["Buying a used car to get to work", "Need to repair my truck"],
    "medical": ["This loan covers dental surgery", "Paying a hospital bill"],
    "small_business": ["Expanding my landscaping business", "Need inventory for my online store"],
    "moving": ["Relocating for a new job", "Moving expenses for a new apartment"],
    "wedding": ["Paying for our wedding in June", "Wedding expenses"],
    "other": ["Personal loan", "Various expenses", "Need a loan for some things"],
    "vacation": ["Family trip this summer"],
    "house": ["Down payment help for our first house"],
    "educational": ["Paying for my last semester of school"],
}
PLAN = ["The rate on my cards is {r}% and this loan would save me about ${s} a month.",
        "Total balance is ${b} and I plan to pay it off in {m} months.",
        "My budget leaves ${s} each month after expenses.",
        "I have a detailed plan to be debt free in {y} years.",
        "My monthly payment will drop from ${a} to ${s}."]
STABLE = ["I have been with the same employer for {y} years.", "I have never missed a payment.",
          "My job is very stable and I have excellent credit.", "I always pay my bills on time."]
URGENT = ["I need the money asap.", "Need this right away.",
          "I am behind on my bills and need to catch up this month.", "This is an emergency.",
          "Please fund quickly."]
PLEAD = ["Please help me.", "I promise I will pay you back.", "I just need a second chance.",
         "God bless you for helping.", "Thank you so much for your help."]
HARDSHIP = ["I had unexpected medical bills last year.", "I was laid off and things got difficult.",
            "After my divorce I am struggling with the bills.",
            "We had a tough time after my husband lost his job."]
FAMILY = ["This is for my wife and kids.", "It will help my daughter with tuition.",
          "My family is counting on me."]
MOOD = ["I am so excited about this.", "We are happy and proud to get started.",
        "I am very stressed and worried about these bills.", "Honestly I feel overwhelmed and anxious."]
CLOSERS = ["Thank you for your consideration.", "Thanks for looking.", "Feel free to ask questions.", "", ""]
FOLLOW_UPS = ["Yes I have been employed there for several years.", "My spouse also works full time.",
              "The other debts are a car loan and a student loan.", "I can provide pay stubs if needed."]
TYPOS = {"receive": "recieve", "definitely": "definately", "payment": "paymnt", "because": "becuase",
         "balance": "ballance", "please": "pls", "thank": "thx", "you": "u", "interest": "intrest",
         "consolidate": "consoladate", "employer": "employeer", "emergency": "emergancy"}
EMPLOYERS = ["Kaiser Permanente", "US Army", "Walmart", "Self Employed", "Bank of America", "Teacher",
             "Registered Nurse", "City of Houston", "Home Depot", "Verizon Wireless", "State of Ohio",
             "Wells Fargo", "UPS", "Driver", "Manager", "Target", "IBM", "Lockheed Martin"]
STATES = ["CA", "NY", "TX", "FL", "IL", "NJ", "PA", "OH", "GA", "VA", "NC", "MI", "MA", "AZ", "WA", "CO"]
PURPOSES = list(OPENERS)
PURPOSE_P = np.array([0.48, 0.2, 0.06, 0.03, 0.02, 0.015, 0.03, 0.01, 0.01, 0.11, 0.008, 0.007, 0.01])
PURPOSE_P = PURPOSE_P / PURPOSE_P.sum()


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def write_description(rng, purpose, urgency, planful, care, issue_ym, stamped):
    """Build one borrower description whose content and style depend on the latent traits."""
    parts = [rng.choice(OPENERS[purpose]) + "."]
    if rng.random() < sigmoid(1.3 * planful - 0.9):
        parts.append(rng.choice(PLAN).format(r=rng.integers(14, 30), s=rng.integers(80, 600),
                                             b=rng.integers(3, 30) * 1000, m=rng.integers(18, 48),
                                             y=rng.integers(2, 5), a=rng.integers(500, 1200)))
    if rng.random() < sigmoid(0.9 * planful - 1.2):
        parts.append(rng.choice(STABLE).format(y=rng.integers(2, 20)))
    if rng.random() < sigmoid(1.4 * urgency - 1.6):
        parts.append(rng.choice(URGENT))
    if rng.random() < sigmoid(1.2 * urgency - 1.8):
        parts.append(rng.choice(PLEAD))
    if rng.random() < sigmoid(0.9 * urgency - 2.0):
        parts.append(rng.choice(HARDSHIP))
    if rng.random() < 0.12:
        parts.append(rng.choice(FAMILY))
    if rng.random() < 0.08:
        parts.append(rng.choice(MOOD))
    closer = rng.choice(CLOSERS)
    if closer:
        parts.append(closer)
    text = " ".join(parts)
    if rng.random() < 0.15:                       # a few one-liners, as in the real data
        text = parts[0]

    if care < -0.4:                               # careless typing style
        words = text.split()
        words = [TYPOS.get(w.lower().strip(".,"), w) if rng.random() < 0.5 else w for w in words]
        for _ in range(int(rng.integers(0, 3))):        # one-off slips: swap two neighbouring letters
            j = int(rng.integers(0, len(words)))
            if len(words[j]) >= 5 and words[j].isalpha():
                k = int(rng.integers(1, len(words[j]) - 2))
                words[j] = words[j][:k] + words[j][k + 1] + words[j][k] + words[j][k + 2:]
        text = " ".join(words).lower().rstrip(".")
        if rng.random() < 0.3:
            text += "!!!"
    elif care < 0.3 and rng.random() < 0.3:
        text = text.rstrip(".")
    if rng.random() < 0.03:
        text = text.upper()
    if rng.random() < 0.03:
        text = text.replace(" and ", " &amp; ")

    if not stamped:
        return text
    day, month, year = rng.integers(1, 28), issue_ym % 12 + 1, (issue_ym // 12) % 100
    out = f"  Borrower added on {month:02d}/{day:02d}/{year:02d} > {text}<br>"
    if rng.random() < 0.22:                       # a later addition, e.g. answering a lender question
        extra = rng.choice(FOLLOW_UPS)
        if care < -0.4:
            extra = extra.lower().rstrip(".")
        tag = "<br/>" if rng.random() < 0.5 else "<br>"
        out += f"  Borrower added on {month:02d}/{min(day + 2, 28):02d}/{year:02d} > {extra}{tag}"
    return out


def simulate(n, seed):
    rng = np.random.default_rng(seed)

    # Issue months: most loans fall in the text era (Apr 2008 to Mar 2014), a few outside it.
    era = rng.random(n)
    lo, hi = 2008 * 12 + 3, 2014 * 12 + 2
    growth = np.exp(np.linspace(0, 3.2, hi - lo + 1))
    in_era = rng.choice(np.arange(lo, hi + 1), size=n, p=growth / growth.sum())
    before = rng.integers(2007 * 12 + 5, lo, size=n)
    after = rng.integers(hi + 1, 2018 * 12 + 9, size=n)
    issue_ym = np.where(era < 0.86, in_era, np.where(era < 0.88, before, after))

    # Latent traits. z is creditworthiness (partly visible in the credit file); the other
    # three drive how the borrower writes and are NOT in the credit file.
    z = rng.normal(size=n)
    urgency = 0.25 * (-z) + rng.normal(size=n)
    planful = 0.25 * z + rng.normal(size=n)
    care = 0.15 * z + rng.normal(size=n)

    fico_low = np.clip(np.round((702 + 28 * z + rng.normal(0, 14, n)) / 5) * 5, 660, 845)
    annual_inc = np.round(np.exp(11.0 + 0.25 * z + rng.normal(0, 0.45, n)), -2)
    dti = np.clip(16 - 3 * z + rng.normal(0, 6.5, n), 0, 39.99).round(2)
    loan_amnt = np.clip(np.round(np.exp(9.3 + rng.normal(0, 0.6, n)) / 25) * 25, 1000, 35000)
    funded_amnt = np.where(rng.random(n) < 0.03, np.round(loan_amnt * 0.9 / 25) * 25, loan_amnt)
    term = np.where((issue_ym >= 2010 * 12 + 4) & (rng.random(n) < 0.22), 60, 36)
    revol_util = np.clip(55 - 12 * z + rng.normal(0, 22, n), 0, 119).round(1)
    revol_bal = np.round(np.exp(9.2 + rng.normal(0, 0.9, n)))
    open_acc = np.clip(rng.poisson(10, n), 1, 40)
    total_acc = open_acc + rng.poisson(12, n)
    inq = np.clip(rng.poisson(np.exp(-0.2 - 0.3 * z)), 0, 8)
    delinq = np.clip(rng.poisson(np.exp(-1.6 - 0.5 * z)), 0, 10)
    pub_rec = (rng.random(n) < sigmoid(-3 - 0.5 * z)).astype(int)
    hist_years = np.clip(14 + 3 * z + rng.normal(0, 6, n), 3, 45)
    earliest_ym = (issue_ym - np.round(hist_years * 12)).astype(int)
    emp_years = np.clip(np.round(5 + 2 * z + rng.normal(0, 4, n)), -1, 10).astype(int)   # -1 = missing

    # LendingClub's own grade: a noisy read of creditworthiness plus loan terms.
    grade_score = -z + 0.5 * (term == 60) + 0.25 * (loan_amnt / 10000) + rng.normal(0, 0.55, n)
    sub_num = np.clip(np.round(14 + 6.5 * grade_score), 1, 35).astype(int)   # 1 = A1 ... 35 = G5
    grade = np.array(list("ABCDEFG"))[(sub_num - 1) // 5]
    sub_grade = np.char.add(grade, ((sub_num - 1) % 5 + 1).astype(str))
    int_rate = np.round(5.3 + 0.56 * sub_num + rng.normal(0, 0.25, n), 2)

    r = int_rate / 100 / 12
    installment = funded_amnt * r / (1 - (1 + r) ** (-term))

    # Monthly default hazard: credit file (through z and grade) plus the writing traits.
    lin = -0.75 * z + 0.45 * urgency - 0.35 * planful - 0.25 * care + 0.25 * (term == 60)
    hazard = np.clip(0.0038 * np.exp(lin), 0, 0.2)
    default_month = rng.geometric(hazard)                 # month of the first missed payment
    prepay_month = rng.geometric(np.full(n, 0.018))       # month of an early payoff

    months_obs = SNAPSHOT_YM - issue_ym                   # payments that could have been observed
    purpose = rng.choice(PURPOSES, size=n, p=PURPOSE_P)
    text_share = np.clip(0.95 - 0.011 * (issue_ym - lo), 0.2, 0.95)
    has_desc = (issue_ym >= lo) & (issue_ym <= hi) & (rng.random(n) < text_share)

    rows = []
    for i in range(n):
        P, A, ri, T = funded_amnt[i], installment[i], r[i], int(term[i])
        D, Q, obs = int(default_month[i]), int(prepay_month[i]), int(months_obs[i])

        def balance(k):
            return P * (1 + ri) ** k - A * ((1 + ri) ** k - 1) / ri

        rec = fee = late = 0.0
        if D <= min(Q, T) and D - 1 <= obs:                       # borrower stops paying
            k = D - 1
            prn, intr, out = P - balance(k), A * k - (P - balance(k)), 0.0
            last = issue_ym[i] + k if k >= 1 else None
            if issue_ym[i] + k + 5 <= SNAPSHOT_YM:
                status = "Charged Off"
                if rng.random() < 0.45:
                    rec = float(rng.uniform(0.03, 0.25) * balance(k))
                    fee = 0.18 * rec
                late = float(rng.choice([0, 15, 30]))
            else:
                status, out = "Late (31-120 days)", balance(k)
        elif Q < T and Q <= obs:                                  # early payoff in month Q
            k = Q - 1
            prn, intr, out = P, A * k - (P - balance(k)) + balance(k) * ri, 0.0
            last, status = issue_ym[i] + Q, "Fully Paid"
        elif T <= obs:                                            # paid to maturity
            prn, intr, out = P, A * T - P, 0.0
            last, status = issue_ym[i] + T, "Fully Paid"
        else:                                                     # still running at the snapshot
            k = max(obs, 0)
            prn, intr, out = P - balance(k), A * k - (P - balance(k)), balance(k)
            last, status = (issue_ym[i] + k if k >= 1 else None), "Current"

        if issue_ym[i] < 2010 * 12 + 6 and rng.random() < 0.05 and status in ("Fully Paid", "Charged Off"):
            status = "Does not meet the credit policy. Status:" + status

        careless = care[i] < -0.4
        title = rng.choice([purpose[i].replace("_", " ").title(), "my loan", "Loan", "Consolidation",
                            purpose[i].replace("_", " ")])
        emp = rng.choice(EMPLOYERS)
        desc = None
        if has_desc[i]:
            desc = write_description(rng, purpose[i], urgency[i], planful[i], care[i], int(issue_ym[i]),
                                     stamped=issue_ym[i] >= 2009 * 12 + 6)
            if rng.random() < 0.01:
                desc = "   "
        rows.append({
            "id": 1000000 + i, "member_id": np.nan,
            "loan_amnt": loan_amnt[i], "funded_amnt": P, "funded_amnt_inv": P,
            "term": f" {T} months", "int_rate": int_rate[i], "installment": round(A, 2),
            "grade": grade[i], "sub_grade": sub_grade[i],
            "emp_title": (emp.lower() if careless else emp) if rng.random() > 0.06 else None,
            "emp_length": None if emp_years[i] < 0 else ("< 1 year" if emp_years[i] == 0 else
                          "1 year" if emp_years[i] == 1 else "10+ years" if emp_years[i] >= 10
                          else f"{emp_years[i]} years"),
            "home_ownership": rng.choice(["RENT", "MORTGAGE", "OWN", "OTHER", "NONE"],
                                         p=[0.45, 0.44, 0.09, 0.015, 0.005]),
            "annual_inc": annual_inc[i],
            "verification_status": rng.choice(["Not Verified", "Source Verified", "Verified"]),
            "issue_d": ym_to_str(issue_ym[i]), "loan_status": status, "pymnt_plan": "n",
            "url": "https://lendingclub.com/browse/loanDetail.action?loan_id=%d" % (1000000 + i),
            "desc": desc, "purpose": purpose[i],
            "title": title.lower() if careless else title,
            "zip_code": f"{rng.integers(100, 999)}xx", "addr_state": rng.choice(STATES),
            "dti": dti[i], "delinq_2yrs": delinq[i], "earliest_cr_line": ym_to_str(earliest_ym[i]),
            "fico_range_low": fico_low[i], "fico_range_high": fico_low[i] + 4,
            "inq_last_6mths": inq[i],
            "mths_since_last_delinq": float(rng.integers(1, 80)) if delinq[i] > 0 or rng.random() < 0.2 else np.nan,
            "mths_since_last_record": np.nan, "open_acc": open_acc[i], "pub_rec": pub_rec[i],
            "revol_bal": revol_bal[i], "revol_util": revol_util[i] if rng.random() > 0.002 else np.nan,
            "total_acc": total_acc[i], "initial_list_status": "f",
            "out_prncp": round(out, 2), "out_prncp_inv": round(out, 2),
            "total_pymnt": round(prn + intr + late + rec, 2), "total_pymnt_inv": round(prn + intr + late + rec, 2),
            "total_rec_prncp": round(prn, 2), "total_rec_int": round(intr, 2),
            "total_rec_late_fee": late, "recoveries": round(rec, 2), "collection_recovery_fee": round(fee, 2),
            "last_pymnt_d": ym_to_str(last) if last is not None else None,
            "last_pymnt_amnt": round(A, 2), "next_pymnt_d": None, "last_credit_pull_d": "Dec-2018",
            # The two columns below are measured AFTER origination: using them would be leakage.
            "last_fico_range_high": fico_low[i] + (-150 if status == "Charged Off" else 20),
            "last_fico_range_low": fico_low[i] + (-154 if status == "Charged Off" else 16),
            "collections_12_mths_ex_med": 0, "policy_code": 1, "application_type": "Individual",
            "acc_now_delinq": 0, "pub_rec_bankruptcies": pub_rec[i] if rng.random() < 0.6 else 0,
            "tax_liens": 0, "hardship_flag": "N", "debt_settlement_flag": "N",
        })
    df = pd.DataFrame(rows)

    # The real file ends with summary lines that are not loans.
    junk = pd.DataFrame({"id": ["Total amount funded in policy code 1: 6417608175",
                                "Total amount funded in policy code 2: 1944088810"]})
    return pd.concat([df, junk], ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", help="output path, e.g. data/mock/accepted_2007_to_2018Q4.csv.gz")
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--percent-strings", action="store_true",
                    help="write int_rate and revol_util as '13.56%%' strings, as in LendingClub's raw exports")
    args = ap.parse_args()
    data = simulate(args.n, args.seed)
    if args.percent_strings:
        for col in ("int_rate", "revol_util"):
            data[col] = data[col].map(lambda v: f"{v}%" if pd.notna(v) else v)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    data.to_csv(args.out, index=False, compression="gzip" if args.out.endswith(".gz") else None)
    print(f"MOCK data written to {args.out}: {len(data):,} rows. Simulated, not real loans.")
