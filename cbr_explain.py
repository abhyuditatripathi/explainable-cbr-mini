"""
Minimal Case-Based Reasoning (CBR) classifier returning nearest-case explanations.
"""
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


def main():
    data = load_breast_cancer()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=42, stratify=data.target
    )
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    cbr = KNeighborsClassifier(n_neighbors=3, weights="distance")
    cbr.fit(X_train_s, y_train)
    acc = cbr.score(X_test_s, y_test)
    dists, idxs = cbr.kneighbors(X_test_s[:1])
    print(f"CBR Test Accuracy: {acc * 100:.2f}%")
    print(f"Sample 0 nearest training cases: {idxs[0].tolist()} (distances: {dists[0].round(3).tolist()})")


if __name__ == "__main__":
    main()
