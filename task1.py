
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder

print("CUSTOMER CHURN PROJECT")

# Step 1: Load customer data
df = pd.read_csv("practice-data.csv")

print("\nDataset loaded successfully!")
print("Dataset shape:", df.shape)

# Step 2: Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Step 3: Explore contract types
print("\nContract types:")
print(df["contract"].value_counts())

# Step 4: Create clean dataset
clean_df = df.copy()
clean_df.to_csv("customer_history_clean.csv", index=False)

print("\nClean customer history saved successfully!")
print("Clean dataset shape:", clean_df.shape)

# Step 5: Split data by customer ID
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_index, test_index = next(
    splitter.split(df, groups=df["customer_id"])
)

train_data = df.iloc[train_index].copy()
test_data = df.iloc[test_index].copy()

print("\nTraining shape:", train_data.shape)
print("Testing shape:", test_data.shape)

# Step 6: Check customer ID overlap
common_ids = (
    set(train_data["customer_id"])
    & set(test_data["customer_id"])
)

print("\nCommon customer IDs:", common_ids)

if len(common_ids) == 0:
    print("PASS - No customer ID overlap")
else:
    print("FAIL - Customer IDs overlap")

# Save original splits
train_data.to_csv("train_data.csv", index=False)
test_data.to_csv("test_data.csv", index=False)

# Step 7: One-Hot Encoding
encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

train_contract = encoder.fit_transform(
    train_data[["contract"]]
)

test_contract = encoder.transform(
    test_data[["contract"]]
)

print("\nEncoded training shape:", train_contract.shape)
print("Encoded testing shape:", test_contract.shape)

train_encoded = pd.DataFrame(
    train_contract,
    columns=encoder.get_feature_names_out(["contract"]),
    index=train_data.index
)

test_encoded = pd.DataFrame(
    test_contract,
    columns=encoder.get_feature_names_out(["contract"]),
    index=test_data.index
)

train_final = pd.concat(
    [train_data.drop(columns=["contract"]), train_encoded],
    axis=1
)

test_final = pd.concat(
    [test_data.drop(columns=["contract"]), test_encoded],
    axis=1
)

train_final.to_csv("train_final.csv", index=False)
test_final.to_csv("test_final.csv", index=False)

print("\nFinal training shape:", train_final.shape)
print("Final testing shape:", test_final.shape)

print("\nTraining and testing files saved successfully!")

# Step 8: Validation Test 1 - Normal input
try:
    test_df = pd.read_csv("practice-data.csv")

    if not test_df.empty:
        print("\nT01: PASS - Normal input loaded successfully")
    else:
        print("\nT01: FAIL - Dataset is empty")

except (FileNotFoundError, pd.errors.ParserError) as e:
    print("\nT01: FAIL -", e)

# Step 9: Validation Test 2 - Empty input
try:
    empty_df = pd.read_csv("empty-test.csv")

    if empty_df.empty:
        print("\nT02: PASS - Empty dataset identified")
    else:
        print("\nT02: FAIL - Dataset is not empty")

except pd.errors.EmptyDataError:
    print("\nT02: PASS - Empty CSV detected successfully")

except FileNotFoundError:
    print("\nT02: FAIL - Empty test file not found")

# Step 10: Validation Test 3 - Invalid data
try:
    invalid_df = pd.read_csv("invalid-test.csv")

    if (invalid_df["tenure_months"] < 0).any():
        print("\nT03: PASS - Negative tenure detected successfully")
    else:
        print("\nT03: FAIL - Invalid tenure was not detected")

except FileNotFoundError:
    print("\nT03: FAIL - Invalid test file not found")

print("\nCUSTOMER HISTORY PREPARATION COMPLETED!")
