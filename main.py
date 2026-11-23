from tools.tools import scrape_url, web_search


def main():
    results = web_search.invoke({"query": "latest advancements in AI agents"})
    for i, result in enumerate(results, start=1):
        print(f"Result {i}:")
        print(f"  Title: {result['title']}")
        print(f"  URL: {result['url']}")
        print(f"  Content: {result['content'][:200]}...")
        print()

    first_url = results[0]["url"]
    print(f"Scraping: {first_url}")
    scraped = scrape_url.invoke({"url": first_url})
    print(f"  word count: {len(scraped.split())}")
    print(" ", scraped[:300], "...")


if __name__ == "__main__":
    main()
