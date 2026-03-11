import pandas as pd
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier

DIR_NAME = './'
FILE_NAME = 'ortodoncja-clean.csv'

def load_csv_to_df(filename: str):
    try:
        df = pd.read_csv(filename)
        return df
    except FileNotFoundError:
        sys.exit(f"Error: File not found: {filename}")

def main():
    filename = DIR_NAME + FILE_NAME
    df = load_csv_to_df(filename)
    
    print("Kształt danych:", df.shape)
    print("\nNazwy kolumn:\n", df.columns.tolist())
    print("\nTypy danych:\n", df.dtypes)
    print("\nIle brakuje wartości?:\n", df.isna().sum())
    print("\nRozkład growth direction:")
    print(df["growth direction"].value_counts())
    print(df["growth direction"].value_counts(normalize=True).round(3) * 100)

    # 1. Rozkład klas
    plt.figure(figsize=(7, 4))
    sns.countplot(data=df, 
                  x='growth direction', 
                  hue='growth direction',
                  order=['horizontal', 'normal', 'vertical'],
                  palette='Set2')
    plt.title('Rozkład klas growth direction (n=446)')
    plt.ylabel('Liczba pacjentów')
    for i, v in enumerate(df['growth direction'].value_counts().reindex(['horizontal','normal','vertical'])):
        plt.text(i, v+2, str(v), ha='center', fontweight='bold')
    plt.show(block=False)
    plt.pause(0.001)

    print("\nProcentowo:")
    print((df['growth direction'].value_counts(normalize=True) * 100).round(1))

    # Boxploty dla cech
    features = [col for col in df.columns if col != 'growth direction']

    plt.figure(figsize=(18, 24))
    plt.suptitle("Boxploty wszystkich cech wg growth direction", fontsize=16, y=0.99)

    n_cols = 4
    n_rows = (len(features) + n_cols - 1) // n_cols

    for i, feature in enumerate(features, 1):
        plt.subplot(n_rows, n_cols, i)
        sns.boxplot(
            data=df,
            x='growth direction',
            y=feature,
            hue='growth direction',
            order=['horizontal', 'normal', 'vertical'],
            palette='Set2',
            width=0.5,
            showfliers=True
        )
        plt.title(feature, fontsize=10)
        plt.xlabel('')
        plt.ylabel('')
        plt.xticks(fontsize=9)
        plt.yticks(fontsize=9)

    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.001)

    # Kodowanie targetu (horizontal=0, normal=1, vertical=2)
    le = LabelEncoder()
    df['target'] = le.fit_transform(df['growth direction'])
    print("\nKodowanie klas:", dict(zip(le.classes_, le.transform(le.classes_))))

    X = df.drop(columns=['growth direction', 'target'])
    y = df['target']

    # Ranking cech – Mutual Information
    seed = 67
    mi_scores = mutual_info_classif(X, y, random_state=seed)
    mi_scores = pd.Series(mi_scores, index=X.columns).sort_values(ascending=False)

    print("\n=== RANKING CECH – Mutual Information (im wyższa wartość = lepsza) ===")
    print(mi_scores.round(4))

    # Feature Importance z Random Forest
    rf = RandomForestClassifier(n_estimators=500, random_state=42, class_weight='balanced')
    rf.fit(X, y)
    importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)

    print("\n=== RANKING CECH – Random Forest Importance ===")
    print(importances.round(4))

    # Macierz korelacji między cechami (żeby zobaczyć redundancję)
    plt.figure(figsize=(14, 12))
    sns.heatmap(X.corr(method='pearson'), cmap='coolwarm', annot=True, vmin=-1, vmax=1)
    plt.title('Macierz korelacji między wszystkimi cechami')
    plt.show()



if __name__ == "__main__":
    main()