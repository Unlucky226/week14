# Input contract

One JSON object per row. All 38 fields are required as keys; extra keys are rejected. Ranges are the minimum and maximum seen in the training loans (January and February 2018).

| Field | Type | Units | Allowed values or range | Can be null? |
|---|---|---|---|---|
| annual_income_joint | number | US$ per year, both applicants (joint applications only) | 24,576 to 1,100,000 | yes: null means individual application |
| debt_to_income_joint | number | percent, both applicants (joint applications only) | 0.32 to 39.98 | yes: null means individual application |
| verification_income_joint | text | category (joint applications only) | Not Verified, Source Verified, Verified | yes: null means individual application |
| months_since_last_delinq | integer | months (null = never delinquent) | 1 to 118 | yes: null means never delinquent |
| months_since_90d_late | integer | months (null = never 90 days late) | 3 to 128 | yes: null means never 90 days late |
| months_since_last_credit_inquiry | integer | months (null = no inquiry on record) | 0 to 24 | yes: null means no inquiry on record |
| emp_length | integer | years in current job (10 means 10 or more) | 0 to 10 | yes, but imputed by the model and flagged |
| num_accounts_120d_past_due | integer | count (null = not reported) | 0 to 0 | yes: null means not reported (the model uses only whether it is reported) |
| debt_to_income | number | percent (18.5 means 18.5%, not 0.185) | 0 to 469.09 | yes, but imputed by the model and flagged |
| annual_income | number | US$ per year | 0 to 2,300,000 | no |
| total_credit_utilized | integer | US$ owed on revolving credit | 0 to 942,456 | no |
| total_credit_limit | integer | US$, all credit lines | 0 to 2,761,000 | no |
| total_debit_limit | integer | US$ | 0 to 386,700 | no |
| total_collection_amount_ever | integer | US$ | 0 to 31,245 | no |
| current_installment_accounts | integer | count | 0 to 33 | no |
| inquiries_last_12m | integer | count | 0 to 29 | no |
| delinq_2y | integer | count | 0 to 10 | no |
| tax_liens | integer | count | 0 to 52 | no |
| num_historical_failed_to_pay | integer | count | 0 to 52 | no |
| num_collections_last_12m | integer | count | 0 to 3 | no |
| public_record_bankrupt | integer | count | 0 to 3 | no |
| loan_amount | integer | US$ requested | 1,000 to 40,000 | no |
| term | integer | months | one of 36, 60 | no |
| earliest_credit_line | integer | calendar year of first credit line | 1,965 to 2,015 | no |
| total_credit_lines | integer | count | 2 to 87 | no |
| open_credit_lines | integer | count | 0 to 51 | no |
| num_active_debit_accounts | integer | count | 0 to 32 | no |
| num_total_cc_accounts | integer | count | 2 to 66 | no |
| num_open_cc_accounts | integer | count | 0 to 46 | no |
| num_cc_carrying_balance | integer | count | 0 to 43 | no |
| num_mort_accounts | integer | count | 0 to 14 | no |
| accounts_opened_24m | integer | count | 0 to 26 | no |
| account_never_delinq_percent | number | percent of accounts never delinquent | 14.3 to 100 | no |
| homeownership | text | category | MORTGAGE, OWN, RENT | no |
| verified_income | text | category | Not Verified, Source Verified, Verified | no |
| loan_purpose | text | category | car, credit_card, debt_consolidation, home_improvement, house, major_purchase, medical, moving, other, renewable_energy, small_business, vacation | no |
| application_type | text | category | individual, joint | no |
| state | text | category | 50 US state codes seen in training | no |

What happens when a row breaks the contract is in README.md (section 'Bad input').
