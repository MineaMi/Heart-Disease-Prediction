import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target",
]

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "heart+disease" / "processed.cleveland.data"
RESULTS_CSV_FILE = BASE_DIR / "uporedni_rezultati_varijanti.csv"
BEST_MODEL_CSV_FILE = BASE_DIR / "najbolji_model.csv"


def ucitaj_i_ocisti_podatke():
    # Ucitavanje originalne baze i brojanje nedostajucih oznaka ?.
    fajl = DATA_FILE
    original_df = pd.read_csv(fajl, header=None, names=COLUMNS)
    br_upitnika = (original_df == "?").sum().sum()

    # Ucitavanje baze tako da se ? tretira kao NaN.
    df = pd.read_csv(fajl, header=None, names=COLUMNS, na_values="?")
    ukupni_nan = int(df.isna().sum().sum())

    sredjen_df = df.dropna().copy().reset_index(drop=True)

    # Binarizacija target promenljive - 0=zdrav, 1=bolestan
    sredjen_df.loc[sredjen_df["target"] > 0, "target"] = 1
    sredjen_df["target"] = sredjen_df["target"].astype(int)

    kategoricke_kol = [
        "sex",
        "cp",
        "fbs",
        "restecg",
        "exang",
        "slope",
        "thal",
    ]
    sredjen_df[kategoricke_kol] = sredjen_df[kategoricke_kol].astype(int)

    return df, sredjen_df, br_upitnika, ukupni_nan


def plot_target_raspodelu(y, title):
    br_klasa = y.value_counts().sort_index()

    plt.figure(figsize=(7, 4.5))
    axis = sb.barplot(
        x=br_klasa.index,
        y=br_klasa.values,
        hue=br_klasa.index,
        palette=["#7FB3D5", "#E99086"],
        dodge=False,
        legend=False,
    )
    plt.title(title, fontsize=14)
    plt.xlabel("Klasa", fontsize=12)
    plt.ylabel("Broj uzoraka", fontsize=12)
    plt.xticks([0, 1], ["0 (zdrav)", "1 (bolestan)"])
    plt.ylim(0, 200)
    plt.grid(axis="y", linestyle="--", alpha=0.4)

    ukupni_uzorci = br_klasa.sum()
    for index, vrednost in enumerate(br_klasa.values):
        procenat = vrednost / ukupni_uzorci * 100
        axis.text(index, vrednost + 2, f"{vrednost}\n({procenat:.1f}%)", ha="center", fontsize=10)

    plt.tight_layout()
    plt.show()


def plot_histograme_kljucnih_parametara(df, target_kolona):
    zdravi = df[df[target_kolona] == 0]
    bolesni = df[df[target_kolona] == 1]

    figure, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(
        zdravi["age"],
        bins=15,
        alpha=0.5,
        color="#7FB3D5",
        label="0 - zdrav",
        edgecolor="black",
    )
    axes[0].hist(
        bolesni["age"],
        bins=15,
        alpha=0.5,
        color="#E99086",
        label="1 - bolestan",
        edgecolor="black",
    )
    axes[0].set_title("Histogram godina pacijenata po klasi", fontsize=13)
    axes[0].set_xlabel("Godine", fontsize=12)
    axes[0].set_ylabel("Broj pacijenata", fontsize=12)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)
    axes[0].legend()

    axes[1].hist(
        zdravi["thalach"],
        bins=15,
        alpha=0.5,
        color="#7FB3D5",
        label="0 - zdrav",
        edgecolor="black",
    )
    axes[1].hist(
        bolesni["thalach"],
        bins=15,
        alpha=0.5,
        color="#E99086",
        label="1 - bolestan",
        edgecolor="black",
    )
    axes[1].set_title("Histogram thalach po klasi", fontsize=13)
    axes[1].set_xlabel("thalach", fontsize=12)
    axes[1].set_ylabel("Broj pacijenata", fontsize=12)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    axes[1].legend()

    plt.tight_layout()
    plt.show()


def plot_poredjenje_modela(poredjenje):
    pregled = poredjenje.copy()
    pregled["Model i varijanta"] = pregled["Model"] + "\n(" + pregled["Varijanta"] + ")"
    pregled = pregled.sort_values(by="Test F1", ascending=False)

    plt.figure(figsize=(12, 6))
    axis = sb.barplot(
        data=pregled,
        x="Test F1",
        y="Model i varijanta",
        hue="Varijanta",
        dodge=False,
        palette="Set2",
    )
    plt.title("Poredjenje modela prema Test F1 metrici", fontsize=14)
    plt.xlabel("Test F1", fontsize=12)
    plt.ylabel("Model i varijanta", fontsize=12)
    plt.xlim(0, 1)
    plt.grid(axis="x", linestyle="--", alpha=0.4)

    for container in axis.containers:
        axis.bar_label(container, fmt="%.3f", padding=3, fontsize=9)

    plt.tight_layout()
    plt.show()


def plot_korelacije_sa_targetom(df, target_kolona):
    korelacije = df.corr(numeric_only=True)[[target_kolona]].sort_values(by=target_kolona, ascending=False)

    plt.figure(figsize=(5.5, 7))
    sb.heatmap(
        korelacije,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        linewidths=0.5,
        cbar=True,
    )
    plt.title("Korelacija obelezja sa target klasom", fontsize=14)
    plt.tight_layout()
    plt.show()


def napravi_preprocesor(all_num_cols, kategoricke_kolone, use_pca=False):
    # Obrada numerickih i kategorickih obelezja
    bazni_preprocesor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), all_num_cols),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), kategoricke_kolone),
        ]
    )

    # Za smanjivanje dimenzionalnosti dodajemo PCA
    if use_pca:
        preprocesor = Pipeline(
            steps=[
                ("preprocesor", bazni_preprocesor),
                ("pca", PCA(n_components=0.95)),
            ]
        )
        return preprocesor

    preprocesor = bazni_preprocesor
    return preprocesor


def evaluiraj_modele_grid_search(X, y, all_num_cols, kategoricke_kolone, section_title, use_pca=False):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cross_validation = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Pretprocesor se menja samo ako se ukljuci PCA.
    preprocesor = napravi_preprocesor(all_num_cols, kategoricke_kolone, use_pca=use_pca)

    # Ovde definisemo modele i mrezu hiperparametara za GridSearchCV.
    model_configs = {
        "Logisticka regresija": {
            "model": LogisticRegression(max_iter=2000),
            "parameters": {
                "model__C": [0.1, 1, 10],
                "model__class_weight": [None, "balanced"],
            },
        },
        "kNN": {
            "model": KNeighborsClassifier(),
            "parameters": {
                "model__n_neighbors": [3, 5, 7, 9],
                "model__weights": ["uniform", "distance"],
                "model__metric": ["euclidean", "manhattan", "minkowski"],
            },
        },
        "SVM": {
            "model": SVC(),
            "parameters": {
                "model__C": [0.1, 1, 10],
                "model__kernel": ["linear", "rbf"],
                "model__gamma": ["scale", "auto"],
                "model__class_weight": [None, "balanced"],
            },
        },
        "Decision tree": {
            "model": DecisionTreeClassifier(random_state=42),
            "parameters": {
                "model__max_depth": [3, 4, 5, None],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
                "model__class_weight": [None, "balanced"],
            },
        },
    }

    rezultati = []

    print()
    print(section_title)

    for ime_modela, config in model_configs.items():
        pipeline = Pipeline(
            steps=[
                ("preprocesor", preprocesor),
                ("model", config["model"]),
            ]
        )

        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=config["parameters"],
            scoring="f1",
            cv=cross_validation,
            n_jobs=1,
        )

        grid_search.fit(X_train, y_train)

        best_model = grid_search.best_estimator_
        y_pred = best_model.predict(X_test)
        confusion_matrix_values = confusion_matrix(y_test, y_pred)

        test_accuracy = float(accuracy_score(y_test, y_pred))
        test_recall = float(recall_score(y_test, y_pred))
        test_f1 = float(f1_score(y_test, y_pred))
        best_cv_f1 = float(grid_search.best_score_)

        print()
        print(f"-------- {ime_modela} --------")
        print(f"Najbolji parametri: {grid_search.best_params_}")
        print(f"Najbolji CV F1: {best_cv_f1:.4f}")
        print(f"Test accuracy: {test_accuracy:.4f}")
        print(f"Test recall / sensitivity: {test_recall:.4f}")
        print(f"Test F1 score: {test_f1:.4f}")
        print("Matrica konfuzije:")
        print(confusion_matrix_values)

        rezultati.append(
            {
                "Model": ime_modela,
                "Najbolji CV F1": round(best_cv_f1, 4),
                "Test accuracy": round(test_accuracy, 4),
                "Test recall": round(test_recall, 4),
                "Test F1": round(test_f1, 4),
                "Matrica konfuzije": confusion_matrix_values.tolist(),
            }
        )

    return pd.DataFrame(rezultati)


def main():

    df, sredjen_df, br_upitnika, ukupni_nan = ucitaj_i_ocisti_podatke()
    target_variable = "target"

    all_num_cols = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
    all_cat_cols = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]

    X_all_features = sredjen_df[all_num_cols + all_cat_cols].copy()
    y = sredjen_df[target_variable].copy()

    # Ovde pravimo dodatnu varijantu bez kolona fbs i chol da vidimo da li ce se rezultati promeniti
    reduced_cat_cols = ["sex", "cp", "restecg", "exang", "slope", "thal"]
    reduced_num_cols = ["age", "trestbps", "thalach", "oldpeak", "ca"]
    X_without_weak_features = sredjen_df[reduced_num_cols + reduced_cat_cols].copy()

    print(f"Broj uzoraka u originalnoj bazi: {len(df)}")
    print(f"Broj uzoraka nakon brisanja missing vrednosti: {len(sredjen_df)}")
    print(f"Broj missing vrednosti u originalnom fajlu ('?'): {br_upitnika}")
    print(f"Broj NaN vrednosti nakon ucitavanja u pandas: {ukupni_nan}")
    print()
    print("Raspodela target klase:")
    print(y.value_counts().sort_index().to_string())
    print()
    print("Procenti target klase:")
    print((y.value_counts(normalize=True).sort_index() * 100).round(2).to_string())

    # Prikaz raspodele targeta
    plot_target_raspodelu(y, "Raspodela target klase")
    plot_histograme_kljucnih_parametara(sredjen_df, target_variable)
    plot_korelacije_sa_targetom(sredjen_df, target_variable)

    # Modeli sa svim obelezjima i bez smanjivanja dimenzionalnosti
    results_all_features = evaluiraj_modele_grid_search(
        X_all_features,
        y,
        all_num_cols,
        all_cat_cols,
        "REZULTATI SA SVIM OBELEZJIMA",
        use_pca=False,
    )

    # Modeli bez fbs i chol
    results_without_weak_features = evaluiraj_modele_grid_search(
        X_without_weak_features,
        y,
        reduced_num_cols,
        reduced_cat_cols,
        "REZULTATI BEZ OBELEZJA fbs I chol",
        use_pca=False,
    )

    # Modeli sa svim obelezjima i PCA
    results_all_features_pca = evaluiraj_modele_grid_search(
        X_all_features,
        y,
        all_num_cols,
        all_cat_cols,
        "REZULTATI SA SVIM OBELEZJIMA I PCA",
        use_pca=True,
    )

    # Modeli bez fbs i chol, uz PCA
    results_without_weak_features_pca = evaluiraj_modele_grid_search(
        X_without_weak_features,
        y,
        reduced_num_cols,
        reduced_cat_cols,
        "REZULTATI BEZ OBELEZJA fbs I chol, UZ PCA",
        use_pca=True,
    )

    # Poredjenje svih rezultata
    results_all_features["Varijanta"] = "Sva obelezja"
    results_without_weak_features["Varijanta"] = "Bez fbs i chol"
    results_all_features_pca["Varijanta"] = "Sva obelezja + PCA"
    results_without_weak_features_pca["Varijanta"] = "Bez fbs i chol + PCA"

    poredjenje = pd.concat(
        [
            results_all_features,
            results_without_weak_features,
            results_all_features_pca,
            results_without_weak_features_pca,
        ],
        ignore_index=True,
    )

    print()
    print("UPOREDNI REZULTATI SVIH VARIJANTI")
    print(
        poredjenje[
            ["Varijanta", "Model", "Najbolji CV F1", "Test accuracy", "Test recall", "Test F1"]
        ].to_string(index=False)
    )
    poredjenje[
        ["Varijanta", "Model", "Najbolji CV F1", "Test accuracy", "Test recall", "Test F1"]
    ].to_csv(RESULTS_CSV_FILE, index=False)
    print()
    print(f"Uporedni rezultati su sacuvani u fajl: {RESULTS_CSV_FILE.name}")
    plot_poredjenje_modela(poredjenje)

    # Prikazujemo matricu konfuzije samo za najbolji model po Test F1 metrici.
    best_result = poredjenje.sort_values(by="Test F1", ascending=False).iloc[0]
    best_cm = pd.DataFrame(best_result["Matrica konfuzije"])

    print()
    print("NAJBOLJI MODEL")
    print(f"Varijanta: {best_result['Varijanta']}")
    print(f"Model: {best_result['Model']}")
    print(f"Najbolji CV F1: {best_result['Najbolji CV F1']}")
    print(f"Test accuracy: {best_result['Test accuracy']}")
    print(f"Test recall: {best_result['Test recall']}")
    print(f"Test F1: {best_result['Test F1']}")
    pd.DataFrame(
        [
            {
                "Varijanta": best_result["Varijanta"],
                "Model": best_result["Model"],
                "Najbolji CV F1": best_result["Najbolji CV F1"],
                "Test accuracy": best_result["Test accuracy"],
                "Test recall": best_result["Test recall"],
                "Test F1": best_result["Test F1"],
                "Matrica konfuzije": best_result["Matrica konfuzije"],
            }
        ]
    ).to_csv(BEST_MODEL_CSV_FILE, index=False)
    print(f"Najbolji model je sacuvan u fajl: {BEST_MODEL_CSV_FILE.name}")

    plt.figure(figsize=(5, 4))
    sb.heatmap(
        best_cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        linewidths=1,
        linecolor="gray",
    )
    plt.title(f"Matrica konfuzije - najbolji model\n{best_result['Model']}")
    plt.xlabel("Predvidjena klasa")
    plt.ylabel("Stvarna klasa")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
