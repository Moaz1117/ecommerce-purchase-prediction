# Phase 7: Model Interpretation & Business Insights

## Permutation Feature Importance (Top 10 on Held-Out Test Set)
                feature  importance_mean  importance_std
             PageValues         0.540079        0.007652
                  Month         0.058512        0.004648
              ExitRates         0.032256        0.008562
            BounceRates         0.025293        0.010481
         Administrative         0.009461        0.005258
AdministrativePageRatio         0.008516        0.003656
       TotalPagesViewed         0.005783        0.004486
 AverageDurationPerPage         0.005647        0.007333
            VisitorType         0.004610        0.001369
            TrafficType         0.003676        0.002889

## Classification Error Breakdown (TP / TN / FP / FN)
outcome  count  avg_prob  avg_page_values  avg_exit_rate  avg_product_pages  avg_total_duration
     FN    105    0.2668           2.0081         0.0322            47.7333           2013.6531
     FP    164    0.6857          22.3797         0.0226            53.7622           2371.9658
     TN   1920    0.0931           0.3535         0.0478            27.2917           1082.8811
     TP    277    0.7987          33.9984         0.0178            53.3213           2261.8823

## Evidence-Based Business Insights
### 1. PageValues Is the Strongest Indicator of Purchase Intent
- **Evidence:** Across all 12,330 sessions (overall conversion 15.47%), PageValues ranks #1 in Mutual Information, Random Forest importance, and permutation importance (['PageValues', 'Month']). Non-purchasing sessions have a mean PageValues of 1.98 (median 0.0), whereas purchasing sessions average 27.26.
- **Recommended Action:** Prioritize real-time conversion nudges, checkout assistance, and dynamic product recommendations on sessions accumulating positive PageValues rather than applying blanket site-wide promotions.

### 2. High-Exit and High-Bounce Sessions Rarely Convert
- **Evidence:** ExitRates and BounceRates rank among the top predictors across feature selection and permutation tests, and K-Means Cluster 1 ('Casual Browsers', 8.33% of sessions) exhibits high BounceRates and ExitRates with near-zero conversion.
- **Recommended Action:** Audit landing and exit pages with high bounce/exit rates for slow load times, unclear pricing/shipping details, or mismatched ad intent, and avoid spending expensive retargeting incentives on instant-bounce sessions.

### 3. Deep Product Browsing Drives Higher Conversion Than Casual Browsing
- **Evidence:** In K-Means clustering (K=3), 'Engaged Shoppers' (high ProductRelated count and duration, low bounce/exit) convert at a substantially higher rate than 'Product Researchers' and 'Casual Browsers'. Engineered duration/page features (TotalBrowsingDuration, TotalPagesViewed, AverageDurationPerPage) consistently place in top feature selection rankings.
- **Recommended Action:** Surface side-by-side product comparisons, clear size/spec guides, and stock/delivery reassurance for shoppers viewing multiple product pages with sustained dwell time.

### 4. Visitor Type Shapes Volume vs. Conversion Efficiency
- **Evidence:** VisitorType conversion rates vary across segments ({'New_Visitor': 24.91, 'Other': 18.82, 'Returning_Visitor': 13.93}). Returning visitors drive the bulk of traffic volume while new or other visitors exhibit distinct conversion behavior.
- **Recommended Action:** Tailor onboarding and trust signals (easy returns, social proof, first-order clarity) for new visitors while using saved preferences and relevant replenishment/catalog prompts for returning visitors.

### 5. Strong Monthly Seasonality Requires Time-Aware Campaigns
- **Evidence:** Purchase conversion rates fluctuate notably by month ({'Aug': 17.55, 'Dec': 12.51, 'Feb': 1.63, 'Jul': 15.28, 'June': 10.07, 'Mar': 10.07, 'May': 10.85, 'Nov': 25.35, 'Oct': 20.95, 'Sep': 19.2}), with peak shopping months converting much more strongly than quieter months.
- **Recommended Action:** Scale inventory readiness, customer support capacity, and high-intent ad bidding ahead of peak conversion months while testing lower-cost engagement experiments during off-peak months.

### 6. Tuned Ensemble Detection Balances Missed Buyers vs. False Alarms
- **Evidence:** The tuned best model achieves ROC-AUC 0.9308, PR-AUC 0.7416, F1 0.6731, Precision 0.6281, and Recall 0.7251 on the test set (TP=277, FP=164, FN=105, TN=1920), outperforming the baseline on F1 and PR-AUC while keeping false alarms much lower than the baseline.
- **Recommended Action:** Use predicted purchase probabilities to tier interventions—for example, low-cost UX prompts at moderate probability thresholds and higher-value retention offers only for high-confidence scores.
