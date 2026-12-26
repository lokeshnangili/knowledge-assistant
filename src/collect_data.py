import requests
from bs4 import BeautifulSoup
from pathlib import Path

BASE = "https://handbook.gitlab.com/handbook/"
PAGES = [
    "finance/expenses/",
    "people-group/time-off-and-absence/",
    "people-group/time-off-and-absence/time-off-types/",
    "people-group/time-off-and-absence/time-away-philosophy/",
    "people-group/general-onboarding/tanewki-tips/",
    "hiring/",
]

out = Path("data/raw")
out.mkdir(parents=True, exist_ok=True)

for page in PAGES:
    url = BASE + page
    response = requests.get(url, timeout=30)
    if response.status_code != 200:
        print("Failed:", url, response.status_code)
        continue
    soup = BeautifulSoup(response.text, "html.parser")
    main = soup.find("main") or soup.body
    text = main.get_text("\n", strip=True)
    name = page.strip("/").replace("/", "_") + ".txt"
    (out / name).write_text(url + "\n\n" + text, encoding="utf-8")
    print("Saved:", name, len(text), "characters")