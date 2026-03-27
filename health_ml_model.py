"""
health_ml_model.py
------------------
Projeto de portfólio (Machine Learning) com dataset sintético de saúde e atividade física.

O script:
- Gera um dataset sintético com variáveis de saúde/atividade
- Faz análise exploratória (head, estatísticas descritivas)
- Calcula matriz de correlação
- Plota heatmap de correlação
- Plota dispersão (exercise_hours_per_week vs bmi)
- Treina Regressão Logística para prever healthy_lifestyle
- Exibe métricas (acurácia, matriz de confusão, classification report)
- Plota a fronteira de decisão (em 2D) mantendo demais variáveis na média

Execute:
    python health_ml_model.py
"""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


RANDOM_STATE = 42


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Função sigmoide (estável o suficiente para este projeto)."""
    return 1.0 / (1.0 + np.exp(-x))


def generate_synthetic_health_dataset(n_samples: int = 500, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """
    Gera um dataset sintético de saúde e atividade física.

    Features:
    - age
    - exercise_hours_per_week
    - daily_calories
    - sleep_hours
    - bmi
    - heart_rate

    Target:
    - healthy_lifestyle (1 saudável, 0 não saudável)
    """
    rng = np.random.default_rng(random_state)

    # Idade (18 a 70) com distribuição plausível
    age = np.clip(rng.normal(loc=40, scale=12, size=n_samples), 18, 70)

    # Atividade: horas por semana (0 a 12), levemente menor com idade
    exercise_hours_per_week = np.clip(
        rng.normal(loc=3.5, scale=2.0, size=n_samples) - 0.02 * (age - 40),
        0,
        12,
    )

    # Sono: horas (4 a 9.5), levemente maior com exercício
    sleep_hours = np.clip(
        rng.normal(loc=7.0, scale=0.8, size=n_samples) + 0.05 * (exercise_hours_per_week - 3.5),
        4.0,
        9.5,
    )

    # Calorias diárias: base + influência do exercício e idade + ruído
    daily_calories = np.clip(
        rng.normal(loc=2300, scale=350, size=n_samples)
        + 70 * exercise_hours_per_week
        - 4 * (age - 40),
        1200,
        4200,
    )

    # IMC (BMI): menor com exercício e sono; maior com excesso calórico
    calorie_excess = (daily_calories - 2200) / 400  # escala moderada
    bmi = np.clip(
        rng.normal(loc=26.0, scale=3.5, size=n_samples)
        - 0.35 * exercise_hours_per_week
        - 0.25 * (sleep_hours - 7.0)
        + 0.9 * calorie_excess,
        16.0,
        42.0,
    )

    # Frequência cardíaca de repouso: menor com exercício e sono; levemente maior com IMC e idade
    heart_rate = np.clip(
        rng.normal(loc=74, scale=8, size=n_samples)
        - 1.4 * exercise_hours_per_week
        - 0.8 * (sleep_hours - 7.0)
        + 0.6 * (bmi - 26.0)
        + 0.08 * (age - 40),
        45,
        110,
    )

    # Definição do target via "score" (logit) com pesos coerentes
    # Intenção: lifestyle saudável associado a mais exercício, sono adequado, IMC menor e FC menor.
    # Idade entra com peso baixo para não "viciar" a classe.
    z = (
        0.55 * (exercise_hours_per_week - 3.5)
        + 0.70 * (sleep_hours - 7.0)
        - 0.45 * (bmi - 26.0)
        - 0.025 * (heart_rate - 74)
        - 0.01 * (age - 40)
        + rng.normal(0, 0.6, size=n_samples)  # ruído para realismo
    )
    prob_healthy = sigmoid(z)
    healthy_lifestyle = (rng.random(n_samples) < prob_healthy).astype(int)

    df = pd.DataFrame(
        {
            "age": np.round(age, 0).astype(int),
            "exercise_hours_per_week": np.round(exercise_hours_per_week, 2),
            "daily_calories": np.round(daily_calories, 0).astype(int),
            "sleep_hours": np.round(sleep_hours, 2),
            "bmi": np.round(bmi, 2),
            "heart_rate": np.round(heart_rate, 0).astype(int),
            "healthy_lifestyle": healthy_lifestyle,
        }
    )

    return df


def finalize_figure(output_path: str, show: bool) -> None:
    """Salva a figura e, opcionalmente, exibe na tela."""
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    if show:
        plt.show()
    else:
        plt.close()


def plot_correlation_heatmap(df: pd.DataFrame, output_path: str = "correlation_heatmap.png", show: bool = False) -> None:
    """Gera e salva um heatmap de correlação."""
    corr = df.corr(numeric_only=True)

    plt.figure(figsize=(10, 7))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        linewidths=0.5,
        cbar_kws={"label": "Correlação (Pearson)"},
    )
    plt.title("Matriz de Correlação — Saúde e Atividade Física")
    finalize_figure(output_path, show)


def plot_scatter_exercise_vs_bmi(
    df: pd.DataFrame, output_path: str = "scatter_exercise_vs_bmi.png", show: bool = False
) -> None:
    """Scatter plot (exercise_hours_per_week vs bmi) com cor por classe."""
    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=df,
        x="exercise_hours_per_week",
        y="bmi",
        hue="healthy_lifestyle",
        palette={0: "#d62728", 1: "#2ca02c"},
        alpha=0.75,
    )
    plt.title("Exercício vs IMC (BMI) — Colorido por Estilo de Vida")
    plt.xlabel("Horas de exercício por semana")
    plt.ylabel("BMI (IMC)")
    plt.legend(title="healthy_lifestyle", labels=["0 = não saudável", "1 = saudável"])
    finalize_figure(output_path, show)


def train_logistic_regression(df: pd.DataFrame):
    """Treina uma Regressão Logística e retorna (pipeline, X_train, X_test, y_train, y_test)."""
    feature_cols = [
        "age",
        "exercise_hours_per_week",
        "daily_calories",
        "sleep_hours",
        "bmi",
        "heart_rate",
    ]
    X = df[feature_cols].copy()
    y = df["healthy_lifestyle"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    # Pipeline: padronização + Regressão Logística
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]
    )
    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test, feature_cols


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    """Imprime métricas de avaliação do modelo."""
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, digits=3)

    print("\n=== Avaliação do Modelo (Regressão Logística) ===")
    print(f"Acurácia: {acc:.4f}")
    print("\nMatriz de Confusão:")
    print(cm)
    print("\nClassification Report:")
    print(report)


def plot_decision_boundary_2d(
    model,
    df: pd.DataFrame,
    feature_cols: list[str],
    x_feature: str = "exercise_hours_per_week",
    y_feature: str = "bmi",
    output_path: str = "logreg_decision_boundary.png",
    show: bool = False,
) -> None:
    """
    Plota a fronteira de decisão (probabilidade 0.5) em 2D para duas features.

    Observação importante (transparente para portfólio):
    - O modelo foi treinado com TODAS as features.
    - Para desenhar a fronteira em 2D, fixamos as demais variáveis no valor médio do dataset.
    """
    if x_feature not in feature_cols or y_feature not in feature_cols:
        raise ValueError("As features escolhidas devem existir em feature_cols.")

    # Faixas para o grid
    x_min, x_max = df[x_feature].min() - 0.5, df[x_feature].max() + 0.5
    y_min, y_max = df[y_feature].min() - 0.5, df[y_feature].max() + 0.5
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 250),
        np.linspace(y_min, y_max, 250),
    )

    # Criamos um DataFrame com todas as colunas e fixamos as "não plotadas" na média
    means = df[feature_cols].mean(numeric_only=True)
    grid = pd.DataFrame(np.tile(means.values, (xx.size, 1)), columns=feature_cols)
    grid[x_feature] = xx.ravel()
    grid[y_feature] = yy.ravel()

    # Probabilidade da classe 1
    proba = model.predict_proba(grid)[:, 1].reshape(xx.shape)

    plt.figure(figsize=(9, 6))
    # Contorno de probabilidade e linha de decisão (0.5)
    contour = plt.contourf(xx, yy, proba, levels=20, cmap="RdYlGn", alpha=0.55)
    plt.contour(xx, yy, proba, levels=[0.5], colors="black", linewidths=2)
    plt.colorbar(contour, label="P(healthy_lifestyle = 1)")

    # Pontos reais
    sns.scatterplot(
        data=df,
        x=x_feature,
        y=y_feature,
        hue="healthy_lifestyle",
        palette={0: "#d62728", 1: "#2ca02c"},
        alpha=0.75,
        edgecolor="white",
        linewidth=0.3,
    )
    plt.title("Fronteira de Decisão — Regressão Logística (2D)")
    plt.xlabel("Horas de exercício por semana")
    plt.ylabel("BMI (IMC)")
    plt.legend(title="healthy_lifestyle", labels=["0 = não saudável", "1 = saudável"])
    finalize_figure(output_path, show)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Análise de correlação e Regressão Logística com dataset sintético de saúde/atividade."
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=500,
        help="Número de amostras do dataset sintético (mínimo recomendado: 300).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Exibe os gráficos na tela (por padrão, apenas salva PNG e fecha).",
    )
    args = parser.parse_args()

    # Estilo consistente de gráficos
    sns.set_theme(style="whitegrid", context="notebook")

    # 1) Dataset sintético
    n_samples = max(300, int(args.samples))
    df = generate_synthetic_health_dataset(n_samples=n_samples, random_state=RANDOM_STATE)

    # 2) Análise exploratória (outputs de portfólio)
    print("=== Dataset (primeiras linhas) ===")
    print(df.head(10))

    print("\n=== Estatísticas Descritivas ===")
    print(df.describe(include="all"))

    print("\n=== Matriz de Correlação (Pearson) ===")
    corr = df.corr(numeric_only=True)
    print(corr)

    # 3) Visualizações
    plot_correlation_heatmap(df, show=args.show)
    plot_scatter_exercise_vs_bmi(df, show=args.show)
    print("\nGráficos salvos em:")
    print("- correlation_heatmap.png")
    print("- scatter_exercise_vs_bmi.png")

    # 4) Treino e avaliação do modelo
    model, X_train, X_test, y_train, y_test, feature_cols = train_logistic_regression(df)
    evaluate_model(model, X_test, y_test)

    # 5) Fronteira de decisão em 2D (exercise vs BMI)
    plot_decision_boundary_2d(model, df, feature_cols, show=args.show)
    print("- logreg_decision_boundary.png")


if __name__ == "__main__":
    main()

