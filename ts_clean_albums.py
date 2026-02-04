import json

albums = ["Taylor Swift", "Fearless", "Speak Now", "Red", "1989", "Reputation", "Lover", "Folklore", "Evermore", "Midnights", "The Tortured Poets Department", "The Life of a Showgirl"]

for album in albums:
    album = album.lower().replace(" ", "_")
    with open(f"ts_{album}.json", 'r') as f:
        album_data = json.load(f)

    # load scraped album
    with open(f"ts_{album}.json", 'r') as f:
        album_data = json.load(f)

    # extract
    clean_data = {
        "album": album_data["name"],  
        "release_year": album_data["release_date_components"]["year"], 
        "songs": []
    }

    # Get each song's title and lyrics
    for track in album_data["tracks"]:
        song = track["song"]
        clean_data["songs"].append({
            "title": song["title"],
            "lyrics": song["lyrics"],
            "track_number": track["number"]
        })

    # Save cleaned version
    with open(f"ts_{album}_clean.json", 'w') as f:
        json.dump(clean_data, f, indent=2)

    print(f"Extracted {len(clean_data['songs'])} songs")
    