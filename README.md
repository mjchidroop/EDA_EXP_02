# Experiment 02 – Netflix Shows & Movies EDA

## Overview

Exploratory Data Analysis (EDA) on the Netflix Shows & Movies dataset using Pandas. The experiment covers data loading, missing value handling, indexing, feature creation, sorting, duplicate removal, DataFrame combination, statistical analysis, and advanced groupby/pivot table techniques.

## Dataset

- **Source:** [netflix_titles.csv](https://raw.githubusercontent.com/allenkong221/netflix-titles-dataset/main/netflix_titles.csv)
- **Records:** 6234 rows, 12 columns
- **Columns:** show_id, type, title, director, cast, country, date_added, release_year, rating, duration, listed_in, description

## Requirements

- Python 3
- pandas
- numpy

## Repository Structure

```
EDA_EXP_02/
├── exp02_eda.ipynb
└── README.md
```

## Part A – Basic and Intermediate Data Analysis

### Q1. Load and Explore the Dataset

```python
import pandas as pd
import numpy as np

url = "https://raw.githubusercontent.com/allenkong221/netflix-titles-dataset/main/netflix_titles.csv"
df = pd.read_csv(url)

display(df.head())
display(df.tail())
print("Shape:", df.shape)
print(df.columns.tolist())
print(df.dtypes)
df.info()
display(df.describe(include="all"))
```

### Q2. Analyze Missing Values

```python
print(df.isnull().sum())
print((df.isnull().sum() / len(df)) * 100)

df["director"] = df["director"].fillna("Unknown")
df["country"] = df["country"].fillna("Unknown")
df["cast"] = df["cast"].fillna("Unknown")
df["rating"] = df["rating"].fillna(df["rating"].mode()[0])

df_dropped = pd.read_csv(url).dropna(subset=["director", "country"])
print("Original Shape:", pd.read_csv(url).shape)
print("New Shape:", df_dropped.shape)
```

### Q3. Data Indexing and Selection

```python
display(df[["title", "country", "release_year"]].head())
display(df.iloc[100:121])
display(df.loc[100:120, ["title", "country", "release_year"]])
display(df.iloc[100:121, [2, 5, 7]])
```

### Q4. Create New Columns

```python
current_year = 2025
df["Movie Age"] = current_year - df["release_year"]
df["Is Recent Content"] = df["release_year"] >= 2015

print("Average Movie Age:", df["Movie Age"].mean())
print("Oldest Content Index:", df["Movie Age"].idxmax())
print("Newest Content Index:", df["Movie Age"].idxmin())
```

### Q5. Sorting and Ranking

```python
df_sorted_asc = df.sort_values("release_year", ascending=True)
df_sorted_desc = df.sort_values("release_year", ascending=False)

print(df.nlargest(10, "release_year")[["title", "release_year"]])
print(df.nsmallest(10, "release_year")[["title", "release_year"]])
```

### Q6. Duplicate Records

```python
print("Duplicate Rows:", df.duplicated().sum())
df_no_duplicates = df.drop_duplicates()
print("Shape after removing duplicates:", df_no_duplicates.shape)
```

### Q7. Combine DataFrames

```python
movies = df[df["type"] == "Movie"]
tv_shows = df[df["type"] == "TV Show"]

combined = pd.concat([movies, tv_shows], axis=0)

title_director = df[["title", "director"]]
title_country = df[["title", "country"]]
merged = pd.merge(title_director, title_country, on="title")
display(merged.head())
```

### Q8. Basic Statistical Analysis

```python
print("Min:", df["release_year"].min())
print("Max:", df["release_year"].max())
print("Mean:", df["release_year"].mean())
print("Median:", df["release_year"].median())
print("Std Dev:", df["release_year"].std())
print(df["release_year"].value_counts().sort_index())
```

## Part B – Advanced Data Analysis

### Q9. Cast Analysis using GroupBy

```python
cast_df = df[["title", "cast"]].copy()
cast_df = cast_df[cast_df["cast"] != "Unknown"]
cast_df["cast"] = cast_df["cast"].str.split(", ")
cast_exploded = cast_df.explode("cast")

top_actors = cast_exploded.groupby("cast")["title"].count().sort_values(ascending=False)
print(top_actors.head(10))
```

### Q10. Duration Analysis using GroupBy and Pivot Table

```python
movies = df[df["type"] == "Movie"].copy()
tv_shows = df[df["type"] == "TV Show"].copy()

movies["runtime"] = movies["duration"].str.extract(r"(\d+)").astype(float)
tv_shows["seasons"] = tv_shows["duration"].str.extract(r"(\d+)").astype(float)

print(movies["runtime"].describe())

Q1 = movies["runtime"].quantile(0.25)
Q3 = movies["runtime"].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR
outliers = movies[(movies["runtime"] < lower) | (movies["runtime"] > upper)]
print("Outliers:", len(outliers))

print(tv_shows["seasons"].describe())

pivot_duration = df.pivot_table(index="type", values="release_year", aggfunc="count")
print(pivot_duration)
```

### Q11. Country and Genre Analysis

```python
country_df = df[["title", "country"]].copy()
country_df = country_df[country_df["country"] != "Unknown"]
country_df["country"] = country_df["country"].str.split(", ")
country_exploded = country_df.explode("country")
top_countries = country_exploded["country"].value_counts().head(10)
print(top_countries)

genre_df = df[["title", "listed_in"]].copy()
genre_df["listed_in"] = genre_df["listed_in"].str.split(", ")
genre_exploded = genre_df.explode("listed_in")
top_genres = genre_exploded["listed_in"].value_counts().head(10)
print(top_genres)

genre_pivot = genre_exploded.merge(df[["title", "type"]], on="title")
pivot_genre = genre_pivot.pivot_table(index="listed_in", columns="type", values="title", aggfunc="count", fill_value=0)
print(pivot_genre.sort_values("Movie", ascending=False).head(10))
```

### Q12. Relationship Analysis using MultiIndex and Pivot Table

```python
multi_df = df.set_index(["country", "type"])
print(multi_df.loc["United States"].head())

rating_dist = df.groupby(["type", "rating"]).size().unstack(fill_value=0)
print(rating_dist)

pivot_rel = df.pivot_table(
    index="country",
    columns=["type", "rating"],
    values="title",
    aggfunc="count",
    fill_value=0
)
print(pivot_rel.head())

year_dist = df.groupby(["release_year", "type"]).size().unstack(fill_value=0)
print(year_dist.tail(10))
```

## Key Observations

- Dataset contains 6234 titles with 12 attributes.
- `director` has the highest missing rate (~31.6%), followed by `cast` (~9.1%) and `country` (~7.6%).
- Movies outnumber TV Shows (4265 vs 1969).
- Content spans release years from 1925 to 2020.
- The United States is the dominant content-producing country.
- TV-MA is the most common rating.
- Dramas and International Movies are among the most frequent genres.
- Most TV Shows have 1 season; movie runtimes cluster around 90–100 minutes.
- A small number of movie runtime outliers exist (very short or very long films).
