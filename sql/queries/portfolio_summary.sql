SELECT loan_purpose, COUNT(*) AS loans,
       SUM(ead_usd) AS total_EAD, SUM(expected_loss_proxy_usd) AS total_EL,
       SUM(expected_loss_proxy_usd)/SUM(ead_usd) AS EL_rate,
       AVG(event_probability) AS mean_probability,
       AVG(event_flag) AS observed_event_rate
FROM scored_loans
GROUP BY loan_purpose
ORDER BY total_EL DESC;
