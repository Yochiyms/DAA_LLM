import os
import re
import time
import requests

# Wikipedia asks API users to identify themselves: put your real email here
CONTACT = "prakhar.codes27@gmail.com"

API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": f"Prakhar_DAA-student-project/1.0 (college project; {CONTACT})"}
OUT_PATH = "extra_data/wikipedia_algorithms.txt"
DONE_PATH = "wiki_done.log"  # lets the script resume if it is stopped
MAX_PER_CATEGORY = 80
MIN_CHARS = 1500  # skip stubs

TITLES = [
    "Algorithm", "Analysis of algorithms", "Time complexity", "Big O notation",
    "Computational complexity theory", "Space complexity", "Amortized analysis",
    "Master theorem (analysis of algorithms)", "Recurrence relation",
    "Divide-and-conquer algorithm", "Merge sort", "Quicksort", "Heapsort",
    "Insertion sort", "Selection sort", "Bubble sort", "Counting sort", "Radix sort",
    "Bucket sort", "Binary search algorithm", "Dynamic programming", "Memoization",
    "Knapsack problem", "Longest common subsequence", "Longest increasing subsequence",
    "Edit distance", "Matrix chain multiplication", "Greedy algorithm", "Huffman coding",
    "Activity selection problem", "Kruskal's algorithm", "Prim's algorithm",
    "Dijkstra's algorithm", "Bellman-Ford algorithm", "Floyd-Warshall algorithm",
    "Breadth-first search", "Depth-first search", "Topological sorting",
    "Minimum spanning tree", "Shortest path problem", "Strongly connected component",
    "Maximum flow problem", "Ford-Fulkerson algorithm", "Edmonds-Karp algorithm",
    "Matching (graph theory)", "Backtracking", "Branch and bound",
    "Eight queens puzzle", "Travelling salesman problem", "NP-completeness",
    "P versus NP problem", "NP-hardness", "Cook-Levin theorem",
    "Boolean satisfiability problem", "Approximation algorithm", "Randomized algorithm",
    "Hash table", "Binary search tree", "AVL tree", "Red-black tree", "B-tree",
    "Heap (data structure)", "Binary heap", "Fibonacci heap", "Priority queue",
    "Disjoint-set data structure", "Trie", "Graph (abstract data type)",
    "String-searching algorithm", "Knuth-Morris-Pratt algorithm", "Rabin-Karp algorithm",
    "Strassen algorithm", "Karatsuba algorithm", "Fast Fourier transform",
    "Closest pair of points problem", "Convex hull", "Linear programming",
    "Simplex algorithm", "Tower of Hanoi", "Vertex cover", "Clique problem",
    "Hamiltonian path problem", "Graph coloring", "Subset sum problem",
    "Bin packing problem", "Set cover problem", "Sorting algorithm",
    "Comparison sort", "Selection algorithm", "Median of medians",
    "Tree traversal", "Adjacency list", "Adjacency matrix", "Spanning tree",
]

CATEGORIES = [
    "Category:Sorting algorithms", "Category:Graph algorithms",
    "Category:Dynamic programming", "Category:Computational complexity theory",
    "Category:Analysis of algorithms", "Category:Divide-and-conquer algorithms",
    "Category:Greedy algorithms", "Category:Search algorithms",
    "Category:String algorithms", "Category:Trees (data structures)",
    "Category:Network flow problems", "Category:NP-complete problems",
    "Category:Approximation algorithms", "Category:Combinatorial optimization",
    "Category:Geometric algorithms",
]

STOP = ["== References ==", "== See also ==", "== External links ==",
        "== Further reading ==", "== Notes ==", "== Bibliography =="]


def get_json(params, retries=5):
    delay = 2
    last_err = None
    for _ in range(retries):
        try:
            r = requests.get(API, params=params, headers=HEADERS, timeout=30)
            if r.status_code in (429, 500, 502, 503, 504):
                raise RuntimeError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last_err = e
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"failed after {retries} tries: {last_err}")


def category_titles(category):
    titles, cont = [], {}
    while len(titles) < MAX_PER_CATEGORY:
        params = {
            "action": "query", "list": "categorymembers", "cmtitle": category,
            "cmlimit": 50, "cmtype": "page", "cmnamespace": 0, "format": "json",
            **cont,
        }
        data = get_json(params)
        titles += [m["title"] for m in data["query"]["categorymembers"]]
        if "continue" not in data:
            break
        cont = data["continue"]
    return titles[:MAX_PER_CATEGORY]


def fetch(title):
    params = {
        "action": "query", "prop": "extracts", "explaintext": 1,
        "titles": title, "format": "json", "redirects": 1,
    }
    page = next(iter(get_json(params)["query"]["pages"].values()))
    return page.get("extract", "")


def clean(text):
    cuts = [text.find(m) for m in STOP if text.find(m) != -1]
    if cuts:
        text = text[:min(cuts)]
    lines = [ln for ln in text.split("\n") if "displaystyle" not in ln]
    text = "\n".join(lines)
    text = re.sub(r"=+ (.*?) =+", r"\1", text)  # "== Heading ==" -> "Heading"
    return text.strip()


if __name__ == "__main__":
    os.makedirs("extra_data", exist_ok=True)

    try:
        test = fetch("Merge sort")
        print(f"Connection OK ({len(test):,} chars for 'Merge sort')\n")
    except Exception as e:
        print("Cannot reach the Wikipedia API:", e)
        raise SystemExit(1)

    all_titles = list(TITLES)
    for cat in CATEGORIES:
        try:
            found = category_titles(cat)
            print(f"{cat}: {len(found)} articles")
            all_titles += found
        except Exception as e:
            print(f"Category error {cat}: {e}")

    all_titles = [t for t in dict.fromkeys(all_titles) if not t.startswith("List of")]

    done = set()
    if os.path.exists(DONE_PATH):
        done = set(open(DONE_PATH, encoding="utf-8").read().split("\n"))
    print(f"\n{len(all_titles)} unique articles, {len(done)} already done.\n")

    kept = skipped = errors = 0
    with open(OUT_PATH, "a", encoding="utf-8") as out, open(DONE_PATH, "a", encoding="utf-8") as donef:
        for i, title in enumerate(all_titles, 1):
            if title in done:
                continue
            try:
                body = clean(fetch(title))
            except Exception as e:
                errors += 1
                print(f"Error on {title}: {e}")
                continue  # not marked done, so the next run retries it
            if len(body) >= MIN_CHARS:
                out.write(body + "\n\n")
                kept += 1
            else:
                skipped += 1
            donef.write(title + "\n")
            donef.flush()
            out.flush()
            if i % 50 == 0:
                print(f"  {i}/{len(all_titles)} processed (kept {kept}, skipped {skipped}, errors {errors})")
            time.sleep(0.3)

    size_mb = os.path.getsize(OUT_PATH) / 1e6
    print(f"\nFinished. Kept {kept}, skipped {skipped}, errors {errors}. File size: {size_mb:.1f} MB")
    if errors:
        print("Some articles failed. Run the script again to retry just those.")