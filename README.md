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

<img width="1781" height="761" alt="image" src="https://github.com/user-attachments/assets/23ce44cc-8a44-44d4-b52c-77744d245de6" />

<img width="1778" height="675" alt="image" src="https://github.com/user-attachments/assets/b52162a8-8841-496a-80a9-06aab54c1165" />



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

<img width="1796" height="860" alt="image" src="https://github.com/user-attachments/assets/04355479-2d52-43f1-bdb5-8683c2d9b22a" />


### Q3. Data Indexing and Selection

```python
display(df[["title", "country", "release_year"]].head())
display(df.iloc[100:121])
display(df.loc[100:120, ["title", "country", "release_year"]])
display(df.iloc[100:121, [2, 5, 7]])
```

<img width="1794" height="717" alt="image" src="https://github.com/user-attachments/assets/6b7551b9-dd5c-4c34-8d9d-e85882b9635c" />

<img width="1803" height="547" alt="image" src="https://github.com/user-attachments/assets/28bffdc0-afc6-4d8e-98ba-1f98bb401ae3" />

<img width="1795" height="552" alt="image" src="https://github.com/user-attachments/assets/eac09f35-d900-4f0f-9d20-1efbd2b10e20" />



### Q4. Create New Columns

```python
current_year = 2025
df["Movie Age"] = current_year - df["release_year"]
df["Is Recent Content"] = df["release_year"] >= 2015

print("Average Movie Age:", df["Movie Age"].mean())
print("Oldest Content Index:", df["Movie Age"].idxmax())
print("Newest Content Index:", df["Movie Age"].idxmin())
```

<img width="1783" height="342" alt="image" src="https://github.com/user-attachments/assets/7941b4d1-664b-496e-9143-a7cb8eea440e" />


### Q5. Sorting and Ranking

```python
df_sorted_asc = df.sort_values("release_year", ascending=True)
df_sorted_desc = df.sort_values("release_year", ascending=False)

print(df.nlargest(10, "release_year")[["title", "release_year"]])
print(df.nsmallest(10, "release_year")[["title", "release_year"]])
```
<img width="402" height="666" alt="image" src="https://github.com/user-attachments/assets/fbed676f-f39d-432b-baa5-29a09118edbc" />
<img width="402" height="666" alt="image" src="https://github.com/user-attachments/assets/7bef5e89-e424-40ed-8cbd-bc2769ee4aee" />



### Q6. Duplicate Records

```python
print("Duplicate Rows:", df.duplicated().sum())
df_no_duplicates = df.drop_duplicates()
print("Shape after removing duplicates:", df_no_duplicates.shape)
```

<img width="1794" height="91" alt="image" src="https://github.com/user-attachments/assets/edf2f301-8f9e-47d6-bac6-a42369610f8e" />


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

<img width="1792" height="494" alt="image" src="https://github.com/user-attachments/assets/dcd2838d-5cf7-48d4-876e-00f59c2dce82" />


### Q8. Basic Statistical Analysis

```python
print("Min:", df["release_year"].min())
print("Max:", df["release_year"].max())
print("Mean:", df["release_year"].mean())
print("Median:", df["release_year"].median())
print("Std Dev:", df["release_year"].std())
print(df["release_year"].value_counts().sort_index())
```

<img width="1807" height="561" alt="image" src="https://github.com/user-attachments/assets/f8104fe2-fe3c-4268-801b-14563ff6f088" />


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

<img width="1807" height="329" alt="image" src="https://github.com/user-attachments/assets/e5fb8155-735a-4082-8cc4-a39a2056cdaf" />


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

<img width="1786" height="394" alt="image" src="https://github.com/user-attachments/assets/2226569b-43b1-4972-8fd7-2120b634c053" />

<img width="1794" height="539" alt="image" src="https://github.com/user-attachments/assets/312ea6a3-e6d1-4cc1-967b-554050b73280" />

<img width="1802" height="639" alt="image" src="https://github.com/user-attachments/assets/6747c2ca-7179-4542-975e-d819e18ee18b" />

<img width="1799" height="206" alt="image" src="https://github.com/user-attachments/assets/a1166328-8dab-45d7-a3a3-0b4db75388fa" />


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

<img width="1799" height="668" alt="image" src="https://github.com/user-attachments/assets/f84f7fb2-7f26-4b03-acf3-5073b40dbe8a" />

> Genre-wise Movies and TV Shows

| listed_in | Movie | TV Show |
|---|---:|---:|
| International Movies | 1927 | 0 |
| Dramas | 1623 | 0 |
| Comedies | 1113 | 0 |
| Documentaries | 668 | 0 |
| Action & Adventure | 597 | 0 |
| Independent Movies | 552 | 0 |
| Thrillers | 392 | 0 |
| Children & Family Movies | 378 | 0 |
| Romantic Movies | 376 | 0 |
| Stand-Up Comedy | 281 | 0 |
| Horror Movies | 262 | 0 |
| Music & Musicals | 243 | 0 |
| Sci-Fi & Fantasy | 193 | 0 |
| Sports Movies | 157 | 0 |
| Classic Movies | 84 | 0 |
| LGBTQ Movies | 60 | 0 |
| Movies | 56 | 0 |
| Cult Movies | 55 | 0 |
| Faith & Spirituality | 47 | 0 |
| Anime Features | 45 | 0 |
| British TV Shows | 0 | 210 |
| Classic & Cult TV | 0 | 24 |
| Crime TV Shows | 0 | 363 |
| Anime Series | 0 | 117 |
| International TV Shows | 0 | 1001 |
| Docuseries | 0 | 279 |
| Romantic TV Shows | 0 | 278 |
| Reality TV | 0 | 153 |
| Korean TV Shows | 0 | 132 |
| Kids' TV | 0 | 328 |
| Spanish-Language TV Shows | 0 | 117 |
| Stand-Up Comedy & Talk Shows | 0 | 42 |
| TV Action & Adventure | 0 | 126 |
| Science & Nature TV | 0 | 67 |
| TV Comedies | 0 | 436 |
| TV Dramas | 0 | 599 |
| TV Mysteries | 0 | 69 |
| TV Horror | 0 | 54 |
| TV Sci-Fi & Fantasy | 0 | 68 |
| TV Shows | 0 | 10 |
| TV Thrillers | 0 | 44 |
| Teen TV Shows | 0 | 44 |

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

<img width="1793" height="831" alt="image" src="https://github.com/user-attachments/assets/5f258847-c1e9-4912-80c1-95ed4616e85d" />

<img width="1796" height="446" alt="image" src="https://github.com/user-attachments/assets/08bb7599-9c0a-4187-bb6c-64d8905a7fd8" />

<img width="1807" height="743" alt="image" src="https://github.com/user-attachments/assets/e0069605-6a75-438f-b921-9e790865a8e3" />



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

<img width="1808" height="783" alt="image" src="https://github.com/user-attachments/assets/61372fbc-7d9c-4701-aa13-022320f72ddf" />

