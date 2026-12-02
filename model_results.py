import matplotlib.pyplot as plt
import torch


def afficher_resultats(
    nom_modele: str,
    etiquettes_reelles: torch.Tensor,
    scores: torch.Tensor,
    perte: float,
) -> dict[str, float]:
    etiquettes = torch.as_tensor(etiquettes_reelles).detach().cpu().reshape(-1)
    predictions = torch.as_tensor(scores).detach().cpu().reshape(-1) > 0

    if etiquettes.numel() == 0:
        raise ValueError("Le jeu d'evaluation ne peut pas etre vide.")
    if etiquettes.numel() != predictions.numel():
        raise ValueError("Les etiquettes et les scores doivent avoir la meme taille.")
    if not torch.all((etiquettes == 0) | (etiquettes == 1)):
        raise ValueError("Les etiquettes doivent etre binaires (0 ou 1).")

    etiquettes = etiquettes.to(torch.bool)
    vrais_positifs = (predictions & etiquettes).sum().item()
    vrais_negatifs = (~predictions & ~etiquettes).sum().item()
    faux_positifs = (predictions & ~etiquettes).sum().item()
    faux_negatifs = (~predictions & etiquettes).sum().item()

    accuracy = (vrais_positifs + vrais_negatifs) / etiquettes.numel()
    precision = vrais_positifs / (vrais_positifs + faux_positifs) if vrais_positifs + faux_positifs else 0.0
    rappel = vrais_positifs / (vrais_positifs + faux_negatifs) if vrais_positifs + faux_negatifs else 0.0
    score_f1 = 2 * precision * rappel / (precision + rappel) if precision + rappel else 0.0

    resultats = {
        "Accuracy": accuracy,
        "Perte": float(perte),
        "Précision": precision,
        "Rappel": rappel,
        "Score F1": score_f1,
    }

    print(f"\nRésultats {nom_modele} :")
    for critere, valeur in resultats.items():
        print(f"  {critere}: {valeur:.4f}")

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(["Perte"], [resultats["Perte"]], color="tab:red")
    axes[0].set_title("Perte sur le jeu d'evaluation")
    axes[0].set_ylabel("Perte")

    criteres = ["Accuracy", "Précision", "Rappel", "Score F1"]
    axes[1].bar(criteres, [resultats[critere] for critere in criteres], color="tab:blue")
    axes[1].set_title("Mesures de classification")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1.05)
    axes[1].tick_params(axis="x", rotation=20)

    figure.suptitle(f"Résultats du {nom_modele}")
    figure.tight_layout()
    plt.show()

    return resultats
