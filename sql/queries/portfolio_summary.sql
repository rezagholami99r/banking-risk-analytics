SELECT
    loan_purpose,
    COUNT(*)                       AS n_loans,
    ROUND(SUM(facility_amount), 0) AS total_exposure,
    ROUND(AVG(credit_score), 1)    AS avg_credit_score,
    ROUND(AVG(debt_to_income), 3)  AS avg_dti,
    ROUND(AVG(default_flag), 4)    AS observed_default_rate
FROM credit_customers
GROUP BY loan_purpose
ORDER BY total_exposure DESC;