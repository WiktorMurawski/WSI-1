import pandas as pd
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier

def load_csv_to_df(filename: str):
    try:
        df = pd.read_csv(filename)
        return df
    except FileNotFoundError:
        sys.exit(f"Error: File not found: {filename}")

def main():
    filename = 'klasyfikacja/ortodoncja-clean.csv'
    df = load_csv_to_df(filename)
    
    print("Kształt danych:", df.shape)
    print("\nNazwy kolumn:\n", df.columns.tolist())
    print("\nTypy danych:\n", df.dtypes)
    print("\nIle brakuje wartości?:\n", df.isna().sum())
    print("\nRozkład growth direction:")
    print(df["growth direction"].value_counts())
    print(df["growth direction"].value_counts(normalize=True).round(3) * 100)

    # 1. Rozkład klas – ładniejszy wykres
    plt.figure(figsize=(7, 4))
    sns.countplot(data=df, x='growth direction', order=['horizontal', 'normal', 'vertical'],
                palette='Set2')
    plt.title('Rozkład klas growth direction (n=446)')
    plt.ylabel('Liczba pacjentów')
    for i, v in enumerate(df['growth direction'].value_counts().reindex(['horizontal','normal','vertical'])):
        plt.text(i, v+2, str(v), ha='center', fontweight='bold')
    plt.show()

    print("\nProcentowo:")
    print((df['growth direction'].value_counts(normalize=True) * 100).round(1))

    # 2. Boxploty dla najważniejszych cech ortodontycznych
    kluczowe_cechy = [
        '9_SN/MP', '12_SN/MP',
        '9_Facial axis', '12_Facial axis',
        '9_Y-axis', '12_Y-axis',
        '9_Mn Base angle', '12_Mn Base angle',
        '9_AFH:PFH', '12_AFH:PFH'
    ]

    plt.figure(figsize=(15, 10))
    for i, cecha in enumerate(kluczowe_cechy, 1):
        plt.subplot(3, 4, i)
        sns.boxplot(data=df, x='growth direction', y=cecha,
                    order=['horizontal', 'normal', 'vertical'],
                    palette='Set2')
        plt.title(cecha, fontsize=11)
        plt.xlabel('')
    plt.tight_layout()
    plt.show()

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
            order=['horizontal', 'normal', 'vertical'],
            palette='Set2',
            width=0.5,
            showfliers=True          # pokazujemy outliery (kropki)
        )
        plt.title(feature, fontsize=10)
        plt.xlabel('')
        plt.ylabel('')
        plt.xticks(fontsize=9)
        plt.yticks(fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

    ### DELTAS

    delta_features = []

    for col in df.columns:
        if col.startswith('9_'):
            base = col[2:]                  # np. 'SN/MP'
            col9 = f'9_{base}'
            col12 = f'12_{base}'
            if col12 in df.columns:
                new_name = f'delta_{base}'
                df[new_name] = df[col12] - df[col9]
                delta_features.append(new_name)

    print("Utworzono delt:", len(delta_features))
    print(delta_features)

    # Boxploty TYLKO dla delt
    plt.figure(figsize=(16, 14))
    plt.suptitle("Boxploty różnic (12 − 9) wg growth direction", fontsize=16, y=0.99)

    n_cols = 4
    n_rows = (len(delta_features) + n_cols - 1) // n_cols

    for i, feature in enumerate(delta_features, 1):
        plt.subplot(n_rows, n_cols, i)
        sns.boxplot(
            data=df,
            x='growth direction',
            y=feature,
            order=['horizontal', 'normal', 'vertical'],
            palette='Set2'
        )
        plt.title(feature, fontsize=10)
        plt.xlabel('')
        plt.ylabel('')

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()



if __name__ == "__main__":
    main()