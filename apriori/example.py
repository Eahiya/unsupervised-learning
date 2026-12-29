"""Run from the project root: python -m apriori.example"""

from apriori.model import Apriori


def main():
    baskets = [
        {"bread", "butter", "milk"},
        {"bread", "butter"},
        {"bread", "butter", "jam"},
        {"milk", "cereal"},
        {"milk", "cereal", "bananas"},
        {"bread", "milk"},
        {"bread", "butter", "jam", "milk"},
        {"cereal", "milk", "bananas"},
    ]
    model = Apriori(min_support=0.25, min_confidence=0.7).fit(baskets)
    print(f"Frequent itemsets: {len(model.itemsets)}")
    print("Strongest rules (shopping baskets)")
    for rule in model.rules()[:5]:
        print(
            f"  {' + '.join(rule['if'])} -> {' + '.join(rule['then'])}"
            f"  (confidence {rule['confidence']:.2f}, lift {rule['lift']:.2f})"
        )


if __name__ == "__main__":
    main()
