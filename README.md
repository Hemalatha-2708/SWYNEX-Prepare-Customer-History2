
# SWYNEX – Prepare Customer History

## 1. Project Overview

This project focuses on preparing customer data for a customer churn prediction task.

The dataset contains 160 records and 6 columns.

The main objective is to:
- Inspect missing values.
- Encode contract types into numerical values.
- Prepare training and testing datasets.
- Validate the dataset using test cases.

## 2. Tools and Technologies

- Python 3.11
- Pandas – for reading and preparing customer data.
- Scikit-learn – for contract type encoding and group-based data splitting.
- Visual Studio Code – for writing and executing Python code.
- CSV – for storing the datasets.

## 3. Data Preparation Steps

1. Loaded the original customer dataset using Pandas.
2. Checked the dataset shape (160 rows and 6 columns).
3. Inspected missing values. No missing values were found.
4. Checked the available contract types: Monthly, Annual, and Quarterly.
5. Created a clean copy of the original dataset.
6. Split the data into training and testing sets using GroupShuffleSplit.
7. Applied One-Hot Encoding to the contract column.
8. Saved the final training and testing datasets as CSV files.

## 4. Validation and Testing

Three validation test cases were performed.

| Test ID | Test Case | Result |
|---|---|---|
| T01 | Normal CSV input | PASS |
| T02 | Empty CSV input | PASS |
| T03 | Negative tenure value | PASS |

All three test cases successfully detected the expected conditions.

## 5. Assumptions and Limitations

### Assumptions
- The supplied dataset contains fictional customer information.
- Tenure months should not be negative.
- Customer IDs are identifiers and are preserved for tracking.
- Churn is the target column.

### Limitations
- The dataset contains only 8 unique customer IDs, with each ID repeated 20 times.
- Group-based splitting resulted in 120 training records and 40 testing records.
- Only 6 customer groups are used for training and 2 for testing.
- The dataset does not contain date information, so chronological splitting is not possible.
- The small number of unique customers limits reliable evaluation.

## 6. Conclusion

Customer data was inspected, validated, and prepared successfully. Missing values were checked, contract types were encoded without fitting on test data, and training and testing datasets were created.
