import requests
from bs4 import BeautifulSoup

url = "https://quotes.toscrape.com" #This is a website that contains quotes from various authors. 
#We will scrape these quotes and display them.

response = requests.get(url) #We use the requests library to send a GET request to the specified URL and store the response in the variable "response".
soup = BeautifulSoup(response.text, "html.parser")#We create a BeautifulSoup object called "soup" by passing the response text and specifying the parser as "html.parser".

quotes = soup.find_all("span", class_="text")#We use the find_all method of the BeautifulSoup object to find all the span elements with the class "text", which contain the quotes.

for q in quotes:
    print(q.text)
#We iterate through the list of quotes and print the text of each quote using the .text attribute of the BeautifulSoup element.


Quotes = soup.find_all("div", class_="quote")

for q in Quotes:
    text = q.find("span", class_="text").text #we find the span element with the class "text" within each quote div and extract its text to get the quote itself.
    author = q.find("small", class_="author").text #we find the small element with the class "author" within each quote div and extract its text to get the author of the quote.

    print(text, "-", author)
#We find all the div elements with the class "quote" and iterate through them. For each quote, we extract the text and the author by finding the respective span and small elements, and then print them in a formatted way.