# Netflix Catalogue Analysis — Exploratory Data Analysis

> A practical Pandas and NumPy study of the titles listed in a Netflix catalogue snapshot.

## Project brief

This notebook-style experiment examines a Netflix titles CSV to understand how its catalogue is represented and how it varies by content type, country, release year, rating, and genre. The work uses **Pandas** for tabular operations and **NumPy** for numerical support.

The emphasis is on applying core data-analysis techniques to one real-world dataset: inspecting its structure, assessing incomplete records, selecting and transforming columns, summarising categories, reshaping tables, joining data, and studying the dates on which titles were added. The results describe this particular dataset snapshot; they should not be interpreted as live Netflix catalogue statistics.

## Data source and loading

The analysis uses `netflix_titles.csv`, a public CSV hosted on GitHub. The file is read from its raw URL, so the notebook does not depend on a local upload.

- **File:** `netflix_titles.csv`
- **Source:** [Netflix titles dataset on GitHub](https://github.com/allenkong221/netflix-titles-dataset)
- **Raw CSV:** [Open dataset](https://raw.githubusercontent.com/allenkong221/netflix-titles-dataset/main/netflix_titles.csv)

Run the loading cell in an environment with internet access. The CSV is an external dataset; this repository documents the analysis rather than claiming ownership of the source data.

## Analysis workflow

The exercises are arranged as a sequence, moving from basic inspection to multi-dimensional summaries:

1. Load the CSV and inspect its dimensions, fields, types, and descriptive statistics.
2. Measure missing data, then compare a filled copy with a subset that excludes incomplete director/country records.
3. Practise label-based selection, position-based selection, and Boolean filters.
4. Derive title-length and release-age fields for additional comparisons.
5. Apply vectorised text operations to titles and genre labels.
6. Aggregate records by content type and rating.
7. Expand comma-separated country, director, and genre fields before counting their values.
8. Reshape counts with pivot tables.
9. Build a Country–Type MultiIndex and retrieve selected groups.
10. Reassemble split datasets with concatenation and combine related columns with a merge.
11. Parse `date_added` and group additions by month and year.
12. Bring the findings together in a compact summary.

---

## Part 1 — Inspecting and preparing the data

### 1. Initial inspection

**Load the Netflix dataset and display its first five records, last five records, shape, column names, data types, dataset information, and statistical summary.**

```python
import pandas as pd
import numpy as np
from IPython.display import display

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 100)
pd.set_option("display.width", 120)

DATASET_URL = "https://raw.githubusercontent.com/allenkong221/netflix-titles-dataset/main/netflix_titles.csv"

df = pd.read_csv(DATASET_URL)

print("Netflix dataset loaded successfully.")

# First 5 rows
display(df.head())

# Last 5 rows
display(df.tail())

# Dataset shape
print("Shape (rows, columns):", df.shape)

# Column names
print("Column names:")
print(df.columns.tolist())

# Data types
print("Data types:")
display(df.dtypes)

# Dataset information
df.info()

# Statistical summary
display(df.describe(include="all").T)
```

**Output captured during the reference run:**

**Reference screenshots — dataset inspection:**

![Q1 output 1 — dataset preview](https://github.com/user-attachments/assets/ff72db78-ce2b-44b8-8e50-f9a2353f8a66)

![Q1 output 2 — dataset records](https://github.com/user-attachments/assets/8b52565e-2247-4168-9a27-5f823fcdb9e7)

![Q1 output 3 — dataset structure](https://github.com/user-attachments/assets/bfd3b462-3dbc-4692-a49c-b08dba685aa5)

![Q1 output 4 — data types](https://github.com/user-attachments/assets/0c0fd169-6ae0-40dd-b3a7-9abf4cec4f3f)

![Q1 output 5 — summary](https://github.com/user-attachments/assets/b2d7feab-b3e3-4001-ae65-49f3204632fb)

![Q1 output 6 — descriptive statistics](https://github.com/user-attachments/assets/b4e4a360-7b3a-421c-a149-9792b4aabdf4)






---

### 2. Missing-data profile and treatment

**Identify missing values in each column, calculate their percentages, replace missing values in selected columns with "Unknown", and remove rows with missing director or country values.**

```python
# Count and percentage of missing values
missing_summary = pd.DataFrame({
    "Missing Values": df.isnull().sum(),
    "Missing Percentage": (
        df.isnull().sum() / len(df) * 100
    ).round(2)
})

display(
    missing_summary.sort_values(
        "Missing Percentage",
        ascending=False
    )
)

# Fill missing values in selected columns
fill_values = {
    "director": "Unknown",
    "country": "Unknown",
    "cast": "Unknown",
    "rating": "Unknown"
}

df_filled = df.copy()
df_filled = df_filled.fillna(value=fill_values)

print("Missing values after filling:")
display(
    df_filled[
        ["director", "country", "cast", "rating"]
    ].isnull().sum()
)

# Drop rows missing director or country
df_drop_director_country = df.dropna(
    subset=["director", "country"]
).copy()

print("Original shape:", df.shape)
print(
    "Shape after dropping missing rows:",
    df_drop_director_country.shape
)

display(df_drop_director_country.head())
```

**Observed Output:**
- Missing values in `director`: 1,969 (31.58%).
- Missing values in `cast`: 570 (9.14%).
- Missing values in `country`: 476 (7.64%).
- Missing values in `date_added`: 11 (0.18%).
- Missing values in `rating`: 10 (0.16%).
- Shape after dropping rows with missing director or country: **(4094, 12)**.

**Reference screenshots — missing-value analysis:**

![Q2 output 1 — missing-value summary](https://github.com/user-attachments/assets/cf708c94-4707-40ff-b8f3-bf2f23380a86)

![Q2 output 2 — cleaned data preview](https://github.com/user-attachments/assets/89c0bd68-b70a-4f90-937f-7a20602e30ca)


---

### 3. Selecting records and columns

**Perform indexing and filtering operations to select Movies, TV Shows, specific columns, rows, and titles based on different conditions.**

```python
# Select only Movie records
movies_df = df[df["type"] == "Movie"]
print("Movie records:", movies_df.shape[0])
display(movies_df.head())

# Select only TV Show records
tv_shows_df = df[df["type"] == "TV Show"]
print("TV Show records:", tv_shows_df.shape[0])
display(tv_shows_df.head())

# Select specific columns
selected_columns = df.loc[
    :, ["title", "country", "release_year"]
]
display(selected_columns.head())

# Select rows using loc[] (inclusive)
rows_100_to_120 = df.loc[100:120]
display(rows_100_to_120)

# Select rows using iloc[] (end-exclusive)
rows_by_position = df.iloc[100:121]
display(rows_by_position)

# Movies released after 2018
movies_after_2018 = df[
    (df["type"] == "Movie") &
    (df["release_year"] > 2018)
]
display(
    movies_after_2018[
        ["title", "release_year", "country"]
    ].head(10)
)

# Titles produced in India
india_titles = df[
    df["country"].str.contains(
        r"(?:^|,)\s*India\s*(?:,|$)",
        case=False,
        na=False,
        regex=True
    )
]
display(
    india_titles[
        ["title", "type", "country", "release_year"]
    ].head(10)
)

# TV Shows from the United States
us_tv_shows = df[
    (df["type"] == "TV Show") &
    df["country"].str.contains(
        r"(?:^|,)\s*United States\s*(?:,|$)",
        case=False,
        na=False,
        regex=True
    )
]
display(
    us_tv_shows[
        ["title", "country", "release_year"]
    ].head(10)
)

# Movies with PG-13 rating
pg13_movies = df[
    (df["type"] == "Movie") &
    (df["rating"] == "PG-13")
]
display(
    pg13_movies[
        ["title", "rating", "release_year"]
    ].head(10)
)
```

**Observed Output:**


---



**Reference screenshots — indexing and filtering:**

![Q3 output 1 — selected records](https://github.com/user-attachments/assets/1e87a95c-3116-4c17-a6e9-5f2e09f6b94f)

![Q3 output 2 — filtered records](https://github.com/user-attachments/assets/6430d38f-732f-4dd2-bffd-8dca356788cd)

![Q3 output 3 — selected columns](https://github.com/user-attachments/assets/646d47b2-ceb4-4d47-a15d-196eb8129e35)

---

### 4. Derived fields and release-year comparisons

**Create new columns to calculate title length, content age, and whether the content is recent. Identify the longest and shortest titles, average movie age, and oldest and newest content.**

```python
# Reference year
analysis_year = pd.Timestamp.today().year

df_analysis = df_filled.copy()

# Calculate title length
df_analysis["Title Length"] = (
    df_analysis["title"].str.len()
)

# Calculate content age
df_analysis["Movie Age"] = (
    analysis_year - df_analysis["release_year"]
)

# Identify recent content
recent_cutoff_year = analysis_year - 5

df_analysis["Is Recent Content"] = (
    df_analysis["release_year"] >= recent_cutoff_year
)

display(
    df_analysis[
        [
            "title",
            "release_year",
            "Title Length",
            "Movie Age",
            "Is Recent Content"
        ]
    ].head(10)
)

# Longest title
longest_title_index = (
    df_analysis["Title Length"].idxmax()
)

display(
    df_analysis.loc[
        longest_title_index,
        ["title", "Title Length"]
    ]
)

# Shortest title
shortest_title_index = (
    df_analysis["Title Length"].idxmin()
)

display(
    df_analysis.loc[
        shortest_title_index,
        ["title", "Title Length"]
    ]
)

# Average age of Movies
average_movie_age = df_analysis.loc[
    df_analysis["type"] == "Movie",
    "Movie Age"
].mean()

print(f"Average Movie Age: {average_movie_age:.2f} years")

# Oldest and newest content
valid_release_years = df_analysis.dropna(
    subset=["release_year"]
)

oldest_content = valid_release_years.loc[
    valid_release_years["release_year"].idxmin()
]

newest_content = valid_release_years.loc[
    valid_release_years["release_year"].idxmax()
]

print("Oldest content:")
display(
    oldest_content[
        ["title", "type", "release_year"]
    ]
)

print("Newest content:")
display(
    newest_content[
        ["title", "type", "release_year"]
    ]
)
```

**Observed Output:**
- The longest title contains 104 characters.
- The shortest title contains 1 character.
- Average Movie Age: approximately 13.65 years in the recorded notebook execution.
- The oldest content has a release year of 1925.
- The newest content has a release year of 2020.

---

### 5. Text processing with vectorised string methods

**Perform string operations on titles, search for specific words, identify titles based on their starting and ending characters, and extract the primary genre.**

```python
# Uppercase, lowercase, and title length
string_operations = pd.DataFrame({
    "Original Title": df_analysis["title"],
    "Uppercase Title": df_analysis["title"].str.upper(),
    "Lowercase Title": df_analysis["title"].str.lower(),
    "Title Length": df_analysis["title"].str.len()
})

display(string_operations.head(10))

# Titles containing Love
titles_with_love = df_analysis[
    df_analysis["title"].str.contains(
        "Love", case=False, na=False
    )
]
display(titles_with_love[["title", "type"]].head(20))

# Titles containing Life
titles_with_life = df_analysis[
    df_analysis["title"].str.contains(
        "Life", case=False, na=False
    )
]
display(titles_with_life[["title", "type"]].head(20))

# Titles starting with The
titles_starting_the = df_analysis[
    df_analysis["title"].str.startswith(
        "The", na=False
    )
]
display(titles_starting_the[["title", "type"]].head(20))

# Titles ending with Story
titles_ending_story = df_analysis[
    df_analysis["title"].str.endswith(
        "Story", na=False
    )
]
display(titles_ending_story[["title", "type"]].head(20))

# Extract the first genre
df_analysis["Primary Genre"] = (
    df_analysis["listed_in"]
    .str.split(",")
    .str[0]
    .str.strip()
)

display(
    df_analysis[
        ["title", "listed_in", "Primary Genre"]
    ].head(10)
)
```

**Observed Output:**
- Titles are converted into uppercase and lowercase.
- Titles containing "Love" and "Life" are identified.
- Titles starting with "The" and ending with "Story" are filtered.
- A new `Primary Genre` column is created using the first genre listed.

---

## Part 2 — Summarising catalogue characteristics

### 6. Grouped counts and averages

**Calculate the number of Movies and TV Shows, average release year by content type, and the number of titles in each rating category.**

```python
# Number of Movies and TV Shows
content_type_counts = (
    df.groupby("type")["title"]
    .count()
    .sort_values(ascending=False)
)

print("Number of titles by content type:")
display(content_type_counts)

# Average release year by content type
average_release_year = (
    df.groupby("type")["release_year"]
    .mean()
    .round(2)
)

print("Average release year:")
display(average_release_year)

# Number of titles in each rating category
rating_category_counts = (
    df_filled.groupby("rating")["title"]
    .count()
    .sort_values(ascending=False)
)

print("Rating category counts:")
display(rating_category_counts)
```

**Observed Output:**
- Movies: 4,265.
- TV Shows: 1,969.
- Average release years are calculated separately for Movies and TV Shows.
- Titles are grouped based on their content rating.

---

### 7. Frequency counts for multi-value fields

**Identify the most common countries, directors, and genres by splitting comma-separated values and calculating their frequencies.**

```python
# Country frequency
country_series = (
    df["country"]
    .dropna()
    .str.split(",")
    .explode()
    .str.strip()
)

country_series = country_series[
    (country_series != "") &
    (country_series != "Unknown")
]

country_counts = country_series.value_counts()

print("Top 10 countries:")
display(country_counts.head(10))

# Director frequency
director_series = (
    df["director"]
    .dropna()
    .str.split(",")
    .explode()
    .str.strip()
)

director_series = director_series[
    (director_series != "") &
    (director_series != "Unknown")
]

director_counts = director_series.value_counts()

print("Top 10 directors:")
display(director_counts.head(10))

# Genre frequency
genre_series = (
    df["listed_in"]
    .dropna()
    .str.split(",")
    .explode()
    .str.strip()
)

genre_series = genre_series[
    (genre_series != "") &
    (genre_series != "Unknown")
]

genre_counts = genre_series.value_counts()

print("Top 10 genres:")
display(genre_counts.head(10))
```

**Observed Output:**
- The top 10 countries are identified based on title frequency.
- The top 10 directors are identified based on their associated titles.
- The top 10 genres are identified based on their occurrence in the dataset.

---

### 8. Cross-tabulation with pivot tables

**Create pivot tables to analyze the distribution of Movies and TV Shows across countries and release years.**

```python
# Expand multiple country entries
country_pivot_data = df_analysis.assign(
    country=df_analysis["country"].str.split(",")
).explode("country")

country_pivot_data["country"] = (
    country_pivot_data["country"].str.strip()
)

# Country-wise content distribution
country_type_pivot = pd.pivot_table(
    country_pivot_data,
    index="country",
    columns="type",
    values="title",
    aggfunc="count",
    fill_value=0
)

country_type_pivot["Total"] = (
    country_type_pivot.sum(axis=1)
)

country_type_pivot = country_type_pivot.sort_values(
    "Total",
    ascending=False
)

print("Country-wise Movie and TV Show distribution:")
display(country_type_pivot.head(20))

# Release-year-wise content distribution
release_year_type_pivot = pd.pivot_table(
    df_analysis,
    index="release_year",
    columns="type",
    values="title",
    aggfunc="count",
    fill_value=0
).sort_index()

print("Content distribution by release year:")
display(release_year_type_pivot.tail(20))
```

**Observed Output:**
- Country-wise distribution of Movies and TV Shows is displayed.
- The top 20 countries are displayed based on total title counts.
- Release-year-wise distribution is displayed for the latest 20 release years present in the dataset.

---

## Part 3 — Reshaping and combining data

### 9. Country and content-type MultiIndex

**Create a hierarchical index using Country and Type. Retrieve Movies from India and TV Shows from the United States using the MultiIndex.**

```python
# Expand country values
multi_index_data = df_analysis.assign(
    Country=df_analysis["country"].str.split(",")
).explode("Country")

multi_index_data["Country"] = (
    multi_index_data["Country"].str.strip()
)

# Create MultiIndex using Country and Type
netflix_multi_index = (
    multi_index_data
    .set_index(["Country", "type"])
    .sort_index()
)

print("MultiIndex DataFrame:")
display(netflix_multi_index.head(10))

# Movies from India
if ("India", "Movie") in netflix_multi_index.index:
    india_movies_multi = netflix_multi_index.loc[
        ("India", "Movie")
    ]
    display(india_movies_multi.head(20))
else:
    print("No India Movie records were found.")

# TV Shows from the United States
if ("United States", "TV Show") in netflix_multi_index.index:
    us_tv_multi = netflix_multi_index.loc[
        ("United States", "TV Show")
    ]
    display(us_tv_multi.head(20))
else:
    print("No United States TV Show records were found.")
```

**Observed Output:**
- A MultiIndex DataFrame is created using Country and Type.
- Movies associated with India are retrieved.
- TV Shows associated with the United States are retrieved.

---

### 10. Concatenation and relational merging

**Split the dataset into Movies and TV Shows, combine them using concatenation, and merge separate DataFrames containing title, director, and country information.**

```python
# Split into Movies and TV Shows
movies_only = df_analysis[
    df_analysis["type"] == "Movie"
].copy()

tv_shows_only = df_analysis[
    df_analysis["type"] == "TV Show"
].copy()

# Concatenate both DataFrames
combined_df = pd.concat(
    [movies_only, tv_shows_only],
    ignore_index=True
)

print("Movies shape:", movies_only.shape)
print("TV Shows shape:", tv_shows_only.shape)
print("Combined DataFrame shape:", combined_df.shape)

display(combined_df.head())

# Create separate DataFrames
title_director_df = df_analysis[
    ["title", "director"]
].copy()

title_country_df = df_analysis[
    ["title", "country"]
].copy()

# Merge using title
merged_title_info = pd.merge(
    title_director_df,
    title_country_df,
    on="title",
    how="inner"
)

print("Merged DataFrame:")
display(merged_title_info.head(20))

print("Merged DataFrame shape:", merged_title_info.shape)
```

**Observed Output:**
- Movies DataFrame shape: (4265, 16).
- TV Shows DataFrame shape: (1969, 16).
- Combined DataFrame shape: (6234, 16).
- The merged DataFrame contains title, director, and country information.

---

## Part 4 — Analysing catalogue arrival dates

### 11. Date parsing and addition trends

**Convert the `date_added` column into datetime format, extract the year and month, and analyze Netflix additions by month, year, and content type.**

```python
# Create a separate DataFrame
df_dates = df_analysis.copy()

# Convert date_added into datetime
df_dates["date_added_parsed"] = pd.to_datetime(
    df_dates["date_added"].astype("string").str.strip(),
    errors="coerce"
)

# Extract year and month
df_dates["Year Added"] = (
    df_dates["date_added_parsed"].dt.year.astype("Int64")
)

df_dates["Month Number"] = (
    df_dates["date_added_parsed"].dt.month.astype("Int64")
)

df_dates["Month Added"] = (
    df_dates["date_added_parsed"].dt.month_name()
)

# Display date extraction
display(
    df_dates[
        [
            "title",
            "date_added",
            "date_added_parsed",
            "Year Added",
            "Month Added"
        ]
    ].head(10)
)

# Monthly additions by year and content type
monthly_additions_by_year = (
    df_dates.dropna(subset=["date_added_parsed"])
    .groupby(
        ["Year Added", "Month Number", "Month Added", "type"]
    )["title"]
    .count()
    .unstack("type", fill_value=0)
    .sort_index()
)

display(monthly_additions_by_year)

# Additions by month across all years
monthly_additions_overall = (
    df_dates.dropna(subset=["date_added_parsed"])
    .groupby(
        ["Month Number", "Month Added", "type"]
    )["title"]
    .count()
    .unstack("type", fill_value=0)
    .sort_index(level=0)
)

display(monthly_additions_overall)

# Yearly additions by content type
yearly_additions = (
    df_dates.dropna(subset=["Year Added"])
    .groupby(["Year Added", "type"])["title"]
    .count()
    .unstack("type", fill_value=0)
    .sort_index()
)

display(yearly_additions)
```

**Observed Output:**
- The `date_added` column is converted into datetime format.
- Year and month information is extracted into new columns.
- Monthly additions are analyzed separately for Movies and TV Shows.
- Yearly additions are grouped by content type.
- December has the highest Movie additions (473) across all months in the recorded output.

---

## Part 5 — Bringing the findings together

### 12. Catalogue summary

**Generate a summary report to identify the country with the highest number of titles, year with the highest additions, most common rating, most common genre, and percentage distribution of Movies and TV Shows.**

```python
# Country with the highest number of titles
if not country_counts.empty:
    highest_country = country_counts.idxmax()
    highest_country_count = int(country_counts.max())
else:
    highest_country, highest_country_count = "N/A", 0

# Year with the highest number of additions
yearly_totals = (
    yearly_additions.sum(axis=1)
    if not yearly_additions.empty
    else pd.Series(dtype="int64")
)

if not yearly_totals.empty:
    highest_addition_year = int(yearly_totals.idxmax())
    highest_addition_count = int(yearly_totals.max())
else:
    highest_addition_year, highest_addition_count = "N/A", 0

# Most common rating
known_ratings = (
    df.loc[df["rating"].notna(), "rating"]
    .value_counts()
)

if not known_ratings.empty:
    most_common_rating = known_ratings.index[0]
    most_common_rating_count = int(known_ratings.iloc[0])
else:
    most_common_rating, most_common_rating_count = "N/A", 0

# Most common genre
if not genre_counts.empty:
    most_common_genre = genre_counts.index[0]
    most_common_genre_count = int(genre_counts.iloc[0])
else:
    most_common_genre, most_common_genre_count = "N/A", 0

# Percentage of Movies and TV Shows
content_type_percentage = (
    df["type"].value_counts(normalize=True) * 100
).round(2)

# Create summary report
summary_report = pd.DataFrame({
    "Metric": [
        "Country with highest number of titles",
        "Number of titles for that country",
        "Year with highest Netflix additions",
        "Number of additions in that year",
        "Most common rating",
        "Count of most common rating",
        "Most common genre",
        "Count of most common genre"
    ],
    "Result": [
        highest_country,
        highest_country_count,
        highest_addition_year,
        highest_addition_count,
        most_common_rating,
        most_common_rating_count,
        most_common_genre,
        most_common_genre_count
    ]
})

print("SUMMARY REPORT")
display(summary_report)

print("Percentage of Movies and TV Shows:")
display(
    content_type_percentage.rename(
        "Percentage (%)"
    ).to_frame()
)

# Generate key observations
observations = []

if not content_type_percentage.empty:
    dominant_type = content_type_percentage.idxmax()
    dominant_type_pct = content_type_percentage.max()

    observations.append(
        f"{dominant_type} is the dominant content type, "
        f"representing {dominant_type_pct:.2f}% of the dataset."
    )

observations.append(
    f"{highest_country} has the highest number of titles "
    f"({highest_country_count})."
)

observations.append(
    f"{highest_addition_year} is the year with the highest "
    f"Netflix additions ({highest_addition_count})."
)

observations.append(
    f"{most_common_rating} is the most common rating "
    f"({most_common_rating_count} titles)."
)

observations.append(
    f"{most_common_genre} is the most common genre "
    f"({most_common_genre_count} entries)."
)

if not average_release_year.empty:
    oldest_average_type = average_release_year.idxmin()
    newest_average_type = average_release_year.idxmax()

    observations.append(
        f"The average release year is higher for "
        f"{newest_average_type} "
        f"({average_release_year.max():.2f}) than for "
        f"{oldest_average_type} "
        f"({average_release_year.min():.2f})."
    )

print("KEY OBSERVATIONS")

for number, observation in enumerate(observations, start=1):
    print(f"{number}. {observation}")
```

**Summary values recorded in the reference run:**

| Metric | Result |
|---|---|
| Country with highest number of titles | United States |
| Number of titles for that country | 2610 |
| Year with highest Netflix additions | 2019 |
| Number of additions in that year | 2349 |
| Most common rating | TV-MA |
| Count of most common rating | 2027 |
| Most common genre | International Movies |
| Count of most common genre | 1927 |

**Content-type share recorded in the reference run:**

| Content Type | Percentage |
|---|---:|
| Movie | 68.42% |
| TV Show | 31.58% |

**Interpretation of the recorded results:**

1. Movies are the dominant content type, representing 68.42% of the dataset.
2. The United States has the highest number of associated titles (2610).
3. The year 2019 has the highest number of Netflix additions (2349).
4. TV-MA is the most frequently recorded rating (2027 titles).
5. International Movies is the most common genre (1927 entries).
6. The average release year is higher for TV Shows (2015.54) than for Movies (2012.35).

---

## Conclusion

This exercise demonstrates a complete exploratory workflow on a catalogue-style dataset. Starting with structural checks and missing-value treatment, it progresses through filtering, feature creation, text processing, aggregation, frequency analysis, pivoting, hierarchical indexing, DataFrame combination, and date-based grouping.

The final summary compares the share of Movies and TV Shows and highlights the leading country, rating, genre, and addition year in the dataset snapshot used for the run. These are descriptive findings, not causal explanations or current platform-wide figures.

## Notes on interpretation

- Several fields contain comma-separated values (for example, countries and genres). The frequency and pivot-table exercises split these fields into individual entries, so one title can contribute to more than one category.
- Filling missing values with `Unknown` is kept separate from dropping incomplete rows. These are two different preparation choices and produce different analysis populations.
- The `Movie Age` calculation uses the year in which the notebook is executed. Its value can therefore change over time.
- The recorded output figures are retained as reference results. Re-running against a changed CSV or a different execution date may produce different values.