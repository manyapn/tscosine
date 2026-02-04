from lyricsgenius import Genius
token = "vcyms7TUra5EW4KKoQoRDeiv01W2ZOqUpxf7zVGo9Bk9ELVIJXgqqcDU9CnRGe9M"
genius = Genius(token)

albums = ["Taylor Swift", "Fearless", "Speak Now", "Red", "1989", "Reputation", "Lover", "Folklore", "Evermore", "Midnights", "The Tortured Poets Department", "The Life of a Showgirl"]

#for album in albums:
 #   cur_album = genius.search_album(album, "Taylor Swift")
  #  album = album.lower().replace(" ", "_")
   # cur_album.save_lyrics(filename=f"ts_{album}.json")
   

cur_album = genius.search_album("The Tortured Poets Department: The Anthology", "Taylor Swift")
cur_album.save_lyrics(filename=f"ts_check.json")