import sys
import numpy as np
import pandas as pd
import matplotlib as plt
import seaborn as sns
import sklearn as sk

maindata = pd.read_csv('https://raw.githubusercontent.com/victoramsantos/netflix-backend/master/movie-scraper/resources/dataset/IMDB-Movie-Data.csv')
maindata = maindata.drop(columns=['Unnamed: 12'])

#temp dataframe for whatever search they are doing now
df = maindata.copy()

#categories
#Rank,Title,Genre,Description,Director,Actors,Year,Runtime (Minutes),Rating,Votes,Revenue (Millions),Metascore

startmenuopt = ["\n--- MAIN MENU ---\n"
                "1 - Search through movies (by tags, description, name, or other categories)\n"
                "2 - Top movies (by revenue, metascore, or other options)\n"
                "3 - Featured movies\n"
                #i gotta make a set of featured movies to cycle through randomly along with my comments on it ill do it later
                "4 - Recommendations\n"
                #sklearn to recommend 5 movies after they choose 3 that they liked, maybe more moviesthan 3 for accuracy idk
                "5 - Graphic Representations\n"
                # yeah ill make some grpahs yeah yeah 
                "Q - Quit\n"]

startmenushowing = False
searching = False
lookattop = False
checkingfeatured = False
gettingrecs = False
checkingcharts = False

def search_movies():
    global df
    df = maindata.copy()
    
    text_cols = {
        "1": "Title",
        "2": "Genre",
        "3": "Description",
        "4": "Director",
        "5": "Actors"
    }
    
    num_cols = {
        "6": "Year",
        "7": "Runtime (Minutes)",
        "8": "Rating",
        "9": "Votes",
        "10": "Revenue (Millions)",
        "11": "Metascore"}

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
            print("Filters reset! Back to all 1,000 movies.")
        elif choice == "V":
            if df.empty:
                print("\nNo movies match your current filters.")
            else:
                print(f"\nShowing top {min(15, len(df))} of {len(df)} matches:")
                display_cols = ['Rank', 'Title', 'Year', 'Genre', 'Rating', 'Runtime (Minutes)', 'Revenue (Millions)']
                print(df[display_cols].head(15).to_string(index=False))
                detail = input("\nEnter a movie's Rank number to see full details (or press Enter to continue): ").strip()
                if detail.isdigit():
                    match = df[df['Rank'] == int(detail)]
                    if not match.empty:
                        row = match.iloc[0]
                        print("\n" + "="*40)
                        for col in df.columns:
                            print(f"{col}: {row[col]}")
                        print("="*40)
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
            print(f"\nFiltering by {col}. Separate with spaces. Examples: '> 8.0', '< 120', '= 2016', or '2010-2015'")
            expr = input(f"Enter condition for {col}: ").strip()
            try:
                if "-" in expr and not expr.startswith("-"):
                    low, high = map(float, expr.split("-"))
                    df = df[(df[col] >= low) & (df[col] <= high)]
                elif expr.startswith(">="):
                    val = float(expr[2:].strip())
                    df = df[df[col] >= val]
                elif expr.startswith("<="):
                    val = float(expr[2:].strip())
                    df = df[df[col] <= val]
                elif expr.startswith(">"):
                    val = float(expr[1:].strip())
                    df = df[df[col] > val]
                elif expr.startswith("<"):
                    val = float(expr[1:].strip())
                    df = df[df[col] < val]
                elif expr.startswith("="):
                    val = float(expr[1:].strip())
                    df = df[df[col] == val]
                else:
                    val = float(expr)
                    df = df[df[col] == val]
                print(f"Filtered by {col} ({expr}). {len(df)} matches left.")
            except ValueError:
                print("Invalid format. Use operators like > 7.5, < 100, = 2014, or 2010-2016.")
        else:
            print("Invalid option. Please try again.")

def top_movies():
    print("\nTop Movies feature coming son...")

def featured_movies():
    print("\ncoming soon...")

def recommendations():
    print("\ncoming")

def graphic_representations():
    print("\nblehhhhhh")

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
        elif whichone == "Q":
            print("Shutting down... Have a nice day!")
            sys.exit(0)
        else:
            print("Invalid option. Please enter a number from 1-5 or Q.")

menu()