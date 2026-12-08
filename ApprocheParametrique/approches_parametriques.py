from sklearn.datasets import load_breast_cancer
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import NearestCentroid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


GRAINE = 42


def evaluer_modele(nom, classifieur, grille):
    donnees = load_breast_cancer()
    x = donnees.data
    y = (donnees.target == 0).astype(int)  # 0 = bénigne, 1 = maligne

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, stratify=y, random_state=GRAINE
    )

    # Le scaler est ajusté sur l'entraînement de chaque pli.
    pipeline = Pipeline([
        ("standardisation", StandardScaler()),
        ("classifieur", classifieur),
    ])
    validation = StratifiedKFold(n_splits=5, shuffle=True, random_state=GRAINE)

    recherche = GridSearchCV(
        pipeline,
        grille,
        scoring="f1",
        cv=validation,
        refit=True,
        error_score="raise",
    )
    recherche.fit(x_train, y_train)


    predictions = recherche.predict(x_test)
    matrice = confusion_matrix(y_test, predictions, labels=[0, 1])

    print(f"\n{nom}")
    print(f"Entraînement : {len(y_train)} | Test : {len(y_test)}")
    print("Réglages essayés — F1 moyen ± écart-type en validation")

    resultats = recherche.cv_results_
    for parametres, moyenne, ecart_type in zip(
        resultats["params"],
        resultats["mean_test_score"],
        resultats["std_test_score"],
    ):
        print(f"  {parametres} : {moyenne:.4f} ± {ecart_type:.4f}")

    print(f"Meilleur réglage : {recherche.best_params_}")
    print(f"Meilleur F1 en validation : {recherche.best_score_:.4f}")
    print(f"Exactitude sur le test : {accuracy_score(y_test, predictions):.4f}")
    print(f"F1 malin sur le test : {f1_score(y_test, predictions):.4f}")
    print(f"Rappel malin sur le test : {recall_score(y_test, predictions):.4f}")
    print(f"Tumeurs malignes prédites bénignes : {matrice[1, 0]}")
    print("Matrice de confusion — lignes réelles, colonnes prédites, ordre B/M")
    print(matrice)

    return recherche.best_score_


def evaluer_qda():
    return evaluer_modele(
        "Discriminant quadratique",
        QuadraticDiscriminantAnalysis(),
        {"classifieur__reg_param": [0.0001, 0.001, 0.01, 0.1, 0.5]},
    )


def evaluer_bayesien_naif():
    return evaluer_modele(
        "Bayésien naïf gaussien",
        GaussianNB(),
        {"classifieur__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3, 1e-1]},
    )


def evaluer_plus_proche_moyenne():
    return evaluer_modele(
        "Plus proche moyenne",
        NearestCentroid(metric="euclidean"),
        {"standardisation": ["passthrough", StandardScaler()]},
    )


if __name__ == "__main__":
    scores_validation = {
        "Discriminant quadratique": evaluer_qda(),
        "Bayésien naïf gaussien": evaluer_bayesien_naif(),
        "Plus proche moyenne": evaluer_plus_proche_moyenne(),
    }

    meilleur = max(scores_validation, key=scores_validation.__getitem__)
    print(f"\nMeilleure approche paramétrique en validation : {meilleur}")
    print(f"F1 malin moyen : {scores_validation[meilleur]:.4f}")