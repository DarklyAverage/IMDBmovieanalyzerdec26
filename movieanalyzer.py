import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

maindata = pd.read_csv('https://raw.githubusercontent.com/victoramsantos/netflix-backend/master/movie-scraper/resources/dataset/IMDB-Movie-Data.csv')
maindata = maindata.drop(columns=['Unnamed: 12'], errors="ignore")
numeric_cols = ["Rank", "Year", "Runtime (Minutes)", "Rating", "Votes", "Revenue (Millions)", "Metascore"]
for col in numeric_cols:
    maindata[col] = pd.to_numeric(maindata[col], errors="coerce")
df = maindata.copy()
liked_movies = []
disliked_movies = []
recommendation_model = None

# categories
# Rank,Title,Genre,Description,Director,Actors,Year,Runtime (Minutes),Rating,Votes,Revenue (Millions),Metascore

startmenuopt = ["\n--- MAIN MENU ---\n"
                "1 - Search through movies (by tags, description, name, or other categories)\n"
                "2 - Top movies (by revenue, metascore, or other options)\n"
                "3 - Featured movies\n"
                "4 - Recommendations for you\n"
                "5 - Graphic Representations\n"
                "6 - Your Liked & Saved Movies \n"
                "7 - Go Like/Dislike Movies\n"
                "Q - Quit\n"]


def search_movies():
    global df
    df = maindata.copy()
    text_cols = {
        "1": "Title",
        "2": "Genre",
        "3": "Description",
        "4": "Director",
        "5": "Actors"}
    num_cols = {
        "6": "Year",
        "7": "Runtime (Minutes)",
        "8": "Rating",
        "9": "Votes",
        "10": "Revenue (Millions)",
        "11": "Metascore"
    }

    while True:
        print(f"\n--- SEARCH MOVIES (Current matches: {len(df)}) ---")
        print("Filter by Text:")
        print("  1 - Title          2 - Genre         3 - Description")
        print("  4 - Director       5 - Actors")
        print("Filter by Number (supports >, <, =, or min-max range):")
        print("  6 - Year           7 - Runtime       8 - Rating")
        print("  9 - Votes         10 - Revenue      11 - Metascore")
        print("Actions:")
        print("  V - View results   R - Reset filters  B - Back to Main Menu")
        print("Selected filters are saved so you can use multiple at once.")
        choice = input("\nChoose an option: ").strip().upper()
        if choice == "B":
            break
        elif choice == "R":
            df = maindata.copy()
            print("Filters reset! Back to all movies.")
        elif choice == "V":
            if df.empty:
                print("\nNo movies match your current filters.")
            else:
                print(f"\nShowing top {min(15, len(df))} of {len(df)} matches:")
                display_cols = [
                    'Rank', 'Title', 'Year', 'Genre',
                    'Rating', 'Runtime (Minutes)', 'Revenue (Millions)']
                print(df[display_cols].head(15).to_string(index=False))
                detail = input("\nEnter a movie's Rank number to see full details (or press Enter to continue): ").strip()
                if detail.isdigit():
                    match = df[df['Rank'] == int(detail)]
                    if not match.empty:
                        row = match.iloc[0]
                        print("\n" + "=" * 40)
                        for col in df.columns:
                            print(f"{col}: {row[col]}")
                        print("=" * 40)
                    else:
                        print("Rank not found in current search results.")

        elif choice in text_cols:
            col = text_cols[choice]
            query = input(f"Enter keyword(s) to search in {col}: ").strip()

            if query:
                df = df[df[col].str.contains(query, case=False, na=False)]
                print(f"Filtered by {col} containing '{query}'. {len(df)} matches left.")

        elif choice in num_cols:
            col = num_cols[choice]

            print(f"\nFiltering by {col}. Separate condition with spaces.")
            print("Examples: '> 8.0', '< 120', '= 2016', or '2010-2015'")
            expr = input(f"Enter condition for {col}: ").strip()
            try:
                s = expr.strip()
                if "-" in s[1:]:
                    idx = s.index("-", 1)
                    low, high = sorted((float(s[:idx]), float(s[idx + 1:])))
                    df = df[df[col].between(low, high)]
                elif s.startswith(">="):
                    df = df[df[col] >= float(s[2:].strip())]
                elif s.startswith("<="):
                    df = df[df[col] <= float(s[2:].strip())]
                elif s.startswith(">"):
                    df = df[df[col] > float(s[1:].strip())]
                elif s.startswith("<"):
                    df = df[df[col] < float(s[1:].strip())]
                elif s.startswith("="):
                    df = df[df[col] == float(s[1:].strip())]
                else:
                    df = df[df[col] == float(s)]
                print(f"Filtered by {col} ({expr}). {len(df)} matches left.")
            except ValueError:
                print("Invalid format. Use > 7.5, < 100, = 2014, or 2010-2016.")

        else:
            print("Invalid option. Please try again.")


def top_movies():
    global df
    df = maindata.copy()

    while True:
        print("\n--- TOP MOVIES ---")
        print("1 - IMDb Ranking")
        print("2 - Highest Rated")
        print("3 - Most Popular (Votes)")
        print("4 - Highest Revenue")
        print("5 - Highest Metascore")
        print("6 - Newest Movies")
        print("7 - Longest Movies")
        print("8 - Best Overall (Bayesian Rating)")
        print("9 - Best Directors")
        print("10 - Best Movies by Genre")
        print("11 - Best Movies by Year")
        print("V - View results")
        print("R - Reset")
        print("B - Back to Main Menu")
        whichone = input("\nChoose an option: ").strip().upper()

        if whichone == "B":
            break
        elif whichone == "R":
            df = maindata.copy()
            print("Results reset!")
        elif whichone in ["1", "2", "3", "4", "5", "6", "7", "8"]:
            sort_options = {"1": ("Rank", True),
                "2": ("Rating", False),
                "3": ("Votes", False),
                "4": ("Revenue (Millions)", False),
                "5": ("Metascore", False),
                "6": ("Year", False),
                "7": ("Runtime (Minutes)", False)}

            if whichone == "8":
                temp = df.dropna(subset=["Rating", "Votes"]).copy()
                C = temp["Rating"].mean()
                m = temp["Votes"].quantile(0.75)
                v = temp["Votes"]
                R = temp["Rating"]
                temp["Overall Score"] = (
                    (v / (v + m)) * R +
                    (m / (v + m)) * C)
                df = temp.sort_values("Overall Score", ascending=False)
            else:
                col, ascending = sort_options[whichone]
                df = df.dropna(subset=[col]).sort_values(col, ascending=ascending)
            amount = input("\nHow many movies would you like to see? (Default 10): ").strip()
            try:
                amount = int(amount) if amount else 10
                if amount <= 0:
                    raise ValueError
            except ValueError:
                print("Invalid number. Using 10.")
                amount = 10
            print(f"\nShowing top {min(amount, len(df))} movies:")
            display_cols = ["Rank", "Title", "Year", "Genre", "Rating","Votes", "Revenue (Millions)", "Metascore"]
            if whichone == "8":
                display_cols.append("Overall Score")
            print(df[display_cols].head(amount).to_string(index=False))
        elif whichone == "9":
            directors = df.dropna(subset=["Director", "Rating"]).copy()
            director_stats = directors.groupby("Director").agg(
                Average_Rating=("Rating", "mean"),
                Movie_Count=("Title", "count"),
                Total_Votes=("Votes", "sum")).reset_index()
            director_stats = director_stats[director_stats["Movie_Count"] >= 3]
            director_stats = director_stats.sort_values("Average_Rating", ascending=False)
            print("\n--- BEST DIRECTORS ---")
            print(director_stats.head(15).to_string(index=False))
        elif whichone == "10":
            print("\nAvailable Genres:")
            genres = sorted(set(
                genre.strip()
                for genre_list in df["Genre"].dropna()
                for genre in genre_list.split(",")))
            for genre in genres:
                print(genre)
            selected_genre = input("\nEnter a genre: ").strip()
            genre_map = {g.lower(): g for g in genres}
            if selected_genre.lower() in genre_map:
                exact_genre = genre_map[selected_genre.lower()]
                df = df[
                    df["Genre"].fillna("").apply(lambda x: exact_genre in [g.strip() for g in x.split(",")])].copy()

                df = df.sort_values("Rating", ascending=False)
                print(f"\nTop {exact_genre} Movies:")
                print(df[["Title", "Year", "Rating", "Votes"]].head(10).to_string(index=False))
            else:
                print("Invalid genre.")
        elif whichone == "11":
            years = sorted(df["Year"].dropna().astype(int).unique())
            print("\nAvailable Years:")
            print(years)
            selected_year = input("\nEnter a year: ").strip()
            if selected_year.isdigit() and int(selected_year) in years:
                df = df[df["Year"] == int(selected_year)].copy()
                df = df.sort_values("Rating", ascending=False)
                print(f"\nTop Movies of {selected_year}:")
                print(df[["Title", "Genre", "Rating", "Votes"]].head(10).to_string(index=False))
            else:
                print("Invalid year.")
        elif whichone == "V":
            if df.empty:
                print("\nNo movies to display.")
            else:
                print(df.head(15).to_string(index=False))
        else:
            print("Invalid option. Please try again.")

def vote_movie():
    print("\n--- LIKE / DISLIKE MOVIES ---")
    title = input("Enter the movie title: ").strip()
    if not title:
        print("Please enter a movie title.")
        return
    match = maindata[maindata["Title"].str.contains(title, case=False, na=False)]
    if match.empty:
        print("Movie not found!")
        return
    print(match[["Title", "Year", "Rating"]].head(10).to_string(index=False))
    selected = input("\nEnter the exact movie title you want to rate: ").strip()
    movie = maindata[maindata["Title"].str.lower() == selected.lower()]
    if movie.empty:
        print("Invalid movie title!")
        return
    choice = input("L - Like | D - Dislike: ").strip().upper()
    movie_title = movie.iloc[0]["Title"]
    if choice == "L":
        if movie_title not in liked_movies:
            liked_movies.append(movie_title)
        if movie_title in disliked_movies:
            disliked_movies.remove(movie_title)
        print(f"You liked {movie_title}, nice choice!")
    elif choice == "D":
        if movie_title not in disliked_movies:
            disliked_movies.append(movie_title)
        if movie_title in liked_movies:
            liked_movies.remove(movie_title)
        print(f"You disliked {movie_title}")
    else:
        print("Invalid choice!")

def featured_movies():
    featuredlist = [
        # i dont watch much movies :( gimme recs
        "Wonka! - One of the only - and thus one of the best musicals I've seen! A whole new take on Charlie and the Chocolate Factory as a charming prequel.",
        "Trolls - The songs might be overdone, but it's still a pretty good movie. Glitter, hugs, and aggressive positivity makes it a fever dream fueled by sugar and pop music.",
        "Suicide Squad - What happens when the government decides that hiring actual supervillains is a totally normal, safe decision.",
        "The Secret Life of Pets - Proof that your pet isn't just sleeping when you leave the house; they're busy surviving an underground animal gang",
        "Moana - A teenager teams up with a narcissistic demigod with tattoos to fix an ancient curse across the ocean.",
        "Guardians of the Galaxy - A group of space misfits, including a talking raccoon and a walking tree, accidentally save the universe.",
        "Minions - A classic, where a buncha little yellow tic-tacs speaking gibberish aggressively fail at working for history's worst villains.",
        "Resident Evil - A retake of some games I've heard are good. It's a basic reminder that big pharma experiments never end well, especially when zombies and laser hallways get involved.",
        "Pirates of the Caribbean - A perpetually drunk, slay, eyeliner-wearing pirate somehow stumbles his way out of every impossible trap on the high seas.",
        "Zootopia - Despite the ... reputation that it garners, it's a top movie for kids for a reason. An overly optimistic bunny cop and a con-artist fox solve a city conspiracy.",
        "Finding Dory - A forgetful fish (not metaphorical) goes looking for her parents and somehow convinces a grumpy octopus to drive a truck."
    ]

    result = random.sample(featuredlist, 5)
    print("\n--- FEATURED MOVIES ---")
    for i in result:
        print(i)

def create_recommendation_model():
    global recommendation_model
    if recommendation_model is not None:
        return recommendation_model
    movies = maindata.copy()
    features = ["Genre", "Description", "Director", "Actors"]
    for col in features:
        movies[col] = movies[col].fillna("").astype(str)
    movies["Combined"] = (
        movies["Genre"] + " " +
        movies["Description"] + " " +
        movies["Director"] + " " +
        movies["Actors"])
    tfidf = TfidfVectorizer(stop_words="english",max_features=5000)
    tfidf_matrix = tfidf.fit_transform(movies["Combined"])
    similarity_matrix = cosine_similarity(tfidf_matrix)
    recommendation_model = (movies, similarity_matrix)
    return recommendation_model

def similar_movies():
    title = input("\nEnter a movie title: ").strip()
    if not title:
        print("Please enter a movie title.")
        return
    movies, similarity_matrix = create_recommendation_model()
    matches = movies[movies["Title"].str.contains(title, case=False, na=False)]
    if matches.empty:
        print("Movie not found!")
        return
    print(matches[["Title", "Year", "Rating"]].head(10).to_string(index=False))
    selected = input("\nEnter the exact movie title: ").strip()
    match = movies[movies["Title"].str.lower() == selected.lower()]
    if match.empty:
        print("Invalid movie title!")
        return
    index = match.index[0]
    scores = list(enumerate(similarity_matrix[index]))
    scores = sorted(scores,key=lambda x: x[1],reverse=True)
    print("\n--- MOVIES SIMILAR TO", selected, "---")
    for movie_index, score in scores[1:11]:
        movie = movies.iloc[movie_index]
        print(
            f"{movie['Title']} | "
            f"{movie['Year']} | "
            f"Rating: {movie['Rating']} | "
            f"Similarity: {score:.2f}")

def recommendations():
    print("\n--- MOVIE RECOMMENDATIONS ---")
    while True:
        print("\n1 - Personalized recommendations")
        print("2 - Similar movies")
        print("B - Back")
        choice = input("\nChoose an option: ").strip().upper()
        if choice == "B":
            break
        elif choice == "2":
            similar_movies()
        elif choice == "1":
            if not liked_movies:
                print("You haven't liked any movies yet!")
                print("Go to option 7 to like some movies first.")
                continue
            movies, similarity_matrix = create_recommendation_model()
            liked_indices = movies[
                movies["Title"].isin(liked_movies)].index.tolist()

            disliked_indices = movies[movies["Title"].isin(disliked_movies)].index.tolist()
            if not liked_indices:
                print("No liked movies found in the dataset.")
                continue
            scores = similarity_matrix[liked_indices].mean(axis=0)

            if disliked_indices:
                disliked_scores = similarity_matrix[disliked_indices].mean(axis=0)
                scores = scores - (0.5 * disliked_scores)
            movies = movies.copy()
            movies["Recommendation Score"] = scores
            rated_movies = liked_movies + disliked_movies
            movies = movies[~movies["Title"].isin(rated_movies)].copy()
            movies = movies.sort_values("Recommendation Score",ascending=False)
            print("\n--- YOUR TOP 10 RECOMMENDATIONS ---")
            display_cols = ["Title","Genre","Year","Rating","Recommendation Score"]
            print(movies[display_cols].head(10).to_string(index=False))
        else:
            print("Invalid option. Please try again.")


def graphic_representations():
    charts = maindata.copy()
    numeric_cols = ["Year", "Rating", "Revenue (Millions)","Runtime (Minutes)", "Votes", "Metascore"]
    for col in numeric_cols:
        charts[col] = pd.to_numeric(charts[col], errors="coerce")
    while True:
        print("\n--- GRAPHIC REPRESENTATIONS ---")
        print("1 - Movies Released Per Year")
        print("2 - Average IMDb Rating Per Year")
        print("3 - Most Popular Genres")
        print("4 - IMDb Rating Distribution")
        print("5 - Revenue vs IMDb Rating")
        print("6 - Top 10 Highest-Grossing Movies")
        print("7 - Movie Runtime Distribution")
        print("8 - Votes vs IMDb Rating")
        print("9 - Rating and Revenue Trends (2006-2016)")
        print("10 - View All Statistics")
        print("11 - IMDb Rating vs Metascore")
        print("12 - Correlation Heatmap")
        print("B - Back to Main Menu")
        choice = input("\nChoose a graph: ").strip().upper()
        if choice == "B":
            break
        elif choice == "1":
            movies_per_year = charts["Year"].value_counts().sort_index()
            plt.figure(figsize=(10, 5))
            sns.lineplot(x=movies_per_year.index, y=movies_per_year.values, marker="o")
            plt.title("Movies Released Per Year")
            plt.xlabel("Year")
            plt.ylabel("Number of Movies")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()
        elif choice == "2":
            ratings_per_year = charts.groupby("Year")["Rating"].mean()
            plt.figure(figsize=(10, 5))
            sns.lineplot(x=ratings_per_year.index, y=ratings_per_year.values, marker="o", color="green")
            plt.title("Average IMDb Rating Per Year")
            plt.xlabel("Year")
            plt.ylabel("Average Rating")
            plt.ylim(0, 10)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.show()
        elif choice == "3":
            genres = charts["Genre"].dropna().str.split(",").explode().str.strip()
            genre_counts = genres.value_counts().head(10)
            plt.figure(figsize=(10, 6))
            sns.barplot(x=genre_counts.values, y=genre_counts.index, hue=genre_counts.index, palette="viridis", legend=False)
            plt.title("Top 10 Most Common Genres")
            plt.xlabel("Number of Movies")
            plt.ylabel("Genre")
            plt.tight_layout()
            plt.show()
        elif choice == "4":
            plt.figure(figsize=(10, 5))
            sns.histplot(charts["Rating"].dropna(), bins=15, kde=True, color="purple")
            plt.title("IMDb Rating Distribution")
            plt.xlabel("IMDb Rating")
            plt.ylabel("Number of Movies")
            plt.xlim(0, 10)
            plt.tight_layout()
            plt.show()
        elif choice == "5":
            data = charts.dropna(subset=["Revenue (Millions)", "Rating"])
            plt.figure(figsize=(10, 5))
            sns.scatterplot(data=data, x="Rating", y="Revenue (Millions)", alpha=0.7)
            plt.title("Movie Revenue vs IMDb Rating")
            plt.xlabel("IMDb Rating")
            plt.ylabel("Revenue (Millions)")
            plt.tight_layout()
            plt.show()
        elif choice == "6":
            top_revenue = charts.dropna(subset=["Revenue (Millions)"]).nlargest(10, "Revenue (Millions)")
            plt.figure(figsize=(11, 6))
            sns.barplot(data=top_revenue, x="Revenue (Millions)", y="Title", hue="Title", palette="magma", legend=False)
            plt.title("Top 10 Highest-Grossing Movies")
            plt.xlabel("Revenue (Millions)")
            plt.ylabel("Movie")
            plt.tight_layout()
            plt.show()
        elif choice == "7":
            plt.figure(figsize=(10, 5))
            sns.histplot(charts["Runtime (Minutes)"].dropna(), bins=20, kde=True, color="orange")
            plt.title("Movie Runtime Distribution")
            plt.xlabel("Runtime (Minutes)")
            plt.ylabel("Number of Movies")
            plt.tight_layout()
            plt.show()
        elif choice == "8":
            data = charts.dropna(subset=["Votes", "Rating"])
            data = data[data["Votes"] > 0]
            plt.figure(figsize=(10, 5))
            sns.scatterplot(data=data, x="Votes", y="Rating", alpha=0.6, color="red")
            plt.title("IMDb Votes vs Movie Rating")
            plt.xlabel("Number of Votes")
            plt.ylabel("IMDb Rating")
            plt.xscale("log")
            plt.ylim(0, 10)
            plt.tight_layout()
            plt.show()
        elif choice == "9":
            yearly_stats = charts.groupby("Year").agg(
                Average_Rating=("Rating", "mean"),
                Average_Revenue=("Revenue (Millions)", "mean")).reset_index()
            fig, ax1 = plt.subplots(figsize=(11, 6))
            ax1.set_xlabel("Year")
            ax1.set_ylabel("Average IMDb Rating", color="blue")
            ax1.plot(yearly_stats["Year"], yearly_stats["Average_Rating"], marker="o", color="blue", label="Average Rating")
            ax1.tick_params(axis="y", labelcolor="blue")
            ax1.set_ylim(0, 10)
            ax2 = ax1.twinx()
            ax2.set_ylabel("Average Revenue (Millions)", color="green")
            ax2.plot(yearly_stats["Year"], yearly_stats["Average_Revenue"], marker="s", color="green", label="Average Revenue")
            ax2.tick_params(axis="y", labelcolor="green")
            plt.title("IMDb Ratings and Movie Revenue (2006-2016)")
            fig.legend(loc="upper center", bbox_to_anchor=(0.5, 0.92))
            plt.tight_layout()
            plt.show()
        elif choice == "10":
            print("\n--- DATASET STATISTICS ---")
            print(f"Total movies: {len(charts)}")
            print(f"Average rating: {charts['Rating'].mean():.2f}")
            print(f"Highest rating: {charts['Rating'].max()}")
            print(f"Average runtime: {charts['Runtime (Minutes)'].mean():.2f} minutes")
            print(f"Average revenue: ${charts['Revenue (Millions)'].mean():.2f} million")
            print(f"Total genres: {charts['Genre'].dropna().str.split(',').explode().str.strip().nunique()}")
        elif choice == "11":
            data = charts.dropna(subset=["Rating", "Metascore"])
            plt.figure(figsize=(10, 6))
            sns.scatterplot(data=data, x="Metascore", y="Rating", alpha=0.7, color="purple")
            plt.title("IMDb Rating vs Metascore")
            plt.xlabel("Metascore")
            plt.ylabel("IMDb Rating")
            plt.ylim(0, 10)
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.show()
        elif choice == "12":
            data = charts[numeric_cols].corr()
            plt.figure(figsize=(10, 7))
            sns.heatmap(data, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
            plt.title("Movie Dataset Correlation Heatmap")
            plt.tight_layout()
            plt.show()
        else:
            print("Invalid option. Please try again.")

def likedsavedmovies():
    print("\n--- YOUR MOVIES ---")
    print("\nLIKED MOVIES:")
    if liked_movies:
        print("\n".join(liked_movies))
    else:
        print("No liked movies yet!")
    print("\nDISLIKED MOVIES:")
    if disliked_movies:
        print("\n".join(disliked_movies))
    else:
        print("No disliked movies yet!")

def menu():
    while True:
        for line in startmenuopt:
            print(line)
        whichone = input("Select an option: ").strip().upper()
        if whichone == "1":
            search_movies()
        elif whichone == "2":
            top_movies()
        elif whichone == "3":
            featured_movies()
        elif whichone == "4":
            recommendations()
        elif whichone == "5":
            graphic_representations()
        elif whichone == "6":
            likedsavedmovies()
        elif whichone == "7":
            vote_movie()
        elif whichone == "Q":
            print("Quitting... Have a nice day!     :)")
            sys.exit(0)
        else:
            print("Invalid option. Please enter a number from 1-7 or Q.")

print("A database searcher and visualizer for movies based on IMDB data from 2006 to 2016")

menu()