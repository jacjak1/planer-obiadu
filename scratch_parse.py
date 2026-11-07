import re
import urllib.request

url = (
    "https://patrykbart.faculty.wmi.amu.edu.pl/teaching/"
    "designing-ai-agents-with-llms-and-vlms/meeting-1/"
)
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
try:
    with urllib.request.urlopen(req) as resp:
        html = resp.read().decode("utf-8")
    article = re.search(r"<article>(.*?)</article>", html, re.DOTALL)
    if article:
        text = re.sub(r"<[^>]+>", "\n", article.group(1))
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        with open("meeting1_content.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
except Exception as e:
    print(e)
