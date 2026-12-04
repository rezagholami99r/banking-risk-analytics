CREATE TABLE IF NOT EXISTS credit_customers (
    facility_amount   REAL,
    monthly_income    REAL,
    debt_to_income    REAL,
    credit_score      REAL,
    employment_length REAL,
    loan_purpose      TEXT,
    home_ownership    TEXT,
    loan_status       TEXT,
    default_flag      INTEGER
);

CREATE TABLE IF NOT EXISTS deposit_transactions (
    deposit_id         TEXT PRIMARY KEY,
    deposit_type       TEXT NOT NULL,
    balance            REAL NOT NULL,
    transaction_date   TEXT NOT NULL,
    transaction_amount REAL NOT NULL
);