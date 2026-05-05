def load_vocab(filepath):
    vocab = set()
    with open(filepath, "r", encoding="utf-8") as file:
        for line in file:
            vocab.add(line.split()[0])
    return vocab


candidate_categories = {
    "countries": [
        "jordan", "egypt", "syria", "lebanon", "iraq", "saudi", "qatar", "kuwait",
        "bahrain", "oman", "yemen", "turkey", "iran", "france", "germany", "italy",
        "spain", "china", "japan", "india", "pakistan", "canada", "america", "mexico",
        "brazil", "argentina", "russia", "ukraine", "poland", "sweden", "norway",
        "finland", "australia", "korea", "thailand", "malaysia", "indonesia",
        "morocco", "tunisia", "algeria", "england", "ireland", "scotland",
        "wales", "greece", "portugal", "belgium", "netherlands", "switzerland"
    ],
    "sports": [
        "football", "basketball", "tennis", "cricket", "rugby", "golf", "boxing",
        "swimming", "running", "cycling", "baseball", "volleyball", "hockey",
        "skiing", "wrestling", "athletics", "marathon", "stadium", "coach",
        "player", "team", "match", "goal", "score", "league", "tournament",
        "champion", "medal", "race", "winner", "referee", "fans", "defender",
        "striker", "goalkeeper", "training", "fitness", "competition", "season",
        "olympics", "manager", "club", "squad", "captain", "injury", "final"
    ],
    "business": [
        "money", "bank", "market", "finance", "stocks", "shares", "trade", "profit",
        "loss", "company", "business", "economy", "economic", "investment",
        "investor", "growth", "revenue", "sales", "price", "cost", "budget",
        "tax", "debt", "loan", "credit", "currency", "dollar", "euro", "inflation",
        "interest", "capital", "industry", "jobs", "wages", "retail", "customer",
        "management", "strategy", "contract", "merger", "earnings", "export",
        "import", "salary", "commerce", "consumer"
    ],
    "technology": [
        "computer", "software", "hardware", "internet", "website", "network",
        "data", "database", "server", "cloud", "mobile", "phone", "device",
        "application", "app", "digital", "robot", "algorithm", "python", "java",
        "code", "program", "programming", "machine", "learning", "artificial",
        "intelligence", "email", "security", "password", "encryption", "browser",
        "search", "engine", "chip", "processor", "screen", "keyboard", "camera",
        "technology", "online", "wireless", "gaming", "gadget", "web", "download"
    ],
    "emotions": [
        "happy", "sad", "angry", "afraid", "fear", "joy", "love", "hate",
        "excited", "nervous", "calm", "peaceful", "worried", "anxious",
        "proud", "ashamed", "guilty", "hopeful", "lonely", "confident",
        "confused", "surprised", "bored", "tired", "relaxed", "stress",
        "grief", "pain", "pleasure", "trust", "doubt", "jealous", "kind",
        "cruel", "friendly", "upset", "satisfied", "disappointed", "brave",
        "weak", "strong", "comfort", "anger", "happiness", "sadness"
    ],
}

vocab = load_vocab("data/glove_50k_50d.txt")

for category, words in candidate_categories.items():
    found = [word for word in words if word in vocab]
    missing = [word for word in words if word not in vocab]

    print(f"\n{category.upper()}")
    print(f"Found {len(found)} words:")
    print(found[:40])
    print(f"Missing {len(missing)} words:")
    print(missing)
