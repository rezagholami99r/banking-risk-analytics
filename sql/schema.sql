CREATE TABLE scored_loans (
    loan_id TEXT PRIMARY KEY,
    issue_date TEXT NOT NULL,
    loan_purpose TEXT NOT NULL,
    ead_usd REAL NOT NULL CHECK(ead_usd > 0),
    event_probability REAL NOT NULL CHECK(event_probability BETWEEN 0 AND 1),
    lgd_assumption REAL NOT NULL CHECK(lgd_assumption BETWEEN 0 AND 1),
    expected_loss_proxy_usd REAL NOT NULL CHECK(expected_loss_proxy_usd >= 0),
    event_flag INTEGER NOT NULL CHECK(event_flag IN (0,1))
);
CREATE INDEX idx_scored_purpose ON scored_loans(loan_purpose);
