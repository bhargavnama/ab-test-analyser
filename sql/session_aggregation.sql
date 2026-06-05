-- 1. Aggregate query: GROUP BY group, COUNT sessions, SUM conversions, AVG conversion_rate
SELECT 
    "group", 
    COUNT(*) as sessions, 
    SUM(converted) as conversions, 
    AVG(converted) as conversion_rate
FROM experiment_data
GROUP BY "group";

-- 2. Chi-square inputs manually using SQL (observed counts per group per conversion status)
SELECT 
    "group", 
    converted, 
    COUNT(*) as observed_count
FROM experiment_data
GROUP BY "group", converted;
