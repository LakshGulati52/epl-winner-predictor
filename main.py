import pandas as pd
import os

# =========================
# STEP 1: LOAD ALL DATA
# =========================

data_path = "data/raw/"

all_files = os.listdir(data_path)

dfs = []

for file in all_files:
    if file.endswith(".csv"):
        file_path = os.path.join(data_path, file)
        df = pd.read_csv(file_path)

        # Add season column
        df["season"] = file

        dfs.append(df)

# Combine all seasons
full_df = pd.concat(dfs, ignore_index=True)

print("✅ Data loaded successfully")
print("Total matches:", len(full_df))


# =========================
# STEP 2: SELECT REQUIRED COLUMNS
# =========================

required_columns = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]

full_df = full_df[required_columns + ["season"]]

print("\n✅ Columns filtered:")
print(full_df.columns)


# =========================
# STEP 3: CLEAN DATA
# =========================

# Drop missing values
full_df = full_df.dropna()

# Convert Date column to datetime
full_df["Date"] = pd.to_datetime(full_df["Date"], dayfirst=True)

# Sort by date
full_df = full_df.sort_values(by="Date").reset_index(drop=True)

print("\n✅ Data cleaned")


# =========================
# STEP 4: CREATE TARGET VARIABLE
# =========================

def get_result(row):
    if row["FTHG"] > row["FTAG"]:
        return 2  # Home win
    elif row["FTHG"] < row["FTAG"]:
        return 0  # Away win
    else:
        return 1  # Draw

full_df["result"] = full_df.apply(get_result, axis=1)

print("\n✅ Target variable created")


# =========================
# STEP 5: BASIC CHECK
# =========================

print("\nSample data:")
print(full_df.head())

print("\nResult distribution:")
print(full_df["result"].value_counts())


# =========================
# STEP 6: SAVE PROCESSED DATA
# =========================

output_path = "data/processed/combined_data.csv"
full_df.to_csv(output_path, index=False)

print(f"\n✅ Processed data saved to {output_path}")
