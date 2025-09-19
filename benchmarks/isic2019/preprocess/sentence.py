
import config
import pandas as pd

from benchmarks.isic2019.dataset import ISIC2019
from sklearn.model_selection import StratifiedKFold
from raug.raug.utils.loader import label_categorical_to_number
from utils.simulatemissingdata import simulate_missing_data

def generate_sentence(df:pd.DataFrame):
    df = df.reset_index(drop=True)

    field_to_label = { 'age_approx': 'approximate age', 'anatom_site_general': 'anatomical site', 'sex': 'sex'}
    sentences = []
    for _, row in df.iterrows():
        anamnese = "Patient History: "
        for col in field_to_label.keys():
            # only add to sentence if the value is not NaN or UNK
            if not pd.isna(row[col]) and row[col] != 'UNK':
                anamnese += f"{field_to_label[col]}: {str(row[col]).lower()}, "  
        anamnese = anamnese[:-2] + '.'
        sentences.append(anamnese)
    df['sentence'] = pd.Series(sentences)

    return df[[ISIC2019.TARGET_COLUMN, ISIC2019.TARGET_NUMBER_COLUMN, ISIC2019.IMAGE_COLUMN, 'folder', 'sentence']]

if __name__ == '__main__':
    print("- Loading the dataset")
    df = pd.read_csv(config.ISIC_19_RAW_METADATA, index_col=0)
    labels = pd.read_csv(config.ISIC_19_LABELS, index_col=0)
    df[ISIC2019.TARGET_COLUMN] = labels.idxmax(axis=1)
    df = df.reset_index()
    df[ISIC2019.IMAGE_COLUMN] = df[ISIC2019.IMAGE_COLUMN].apply(lambda x : f'{x}.jpg')
    print("- Splitting the dataset")

    print(f"- Using stratified k-fold by diagnostic")
    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    df['folder'] = None
    for i, (_, test_indexes) in enumerate(kfold.split(df, df[ISIC2019.TARGET_COLUMN])):
        df.loc[test_indexes, 'folder'] = i + 1
    
    print("- Converting the labels to numbers")
    df = label_categorical_to_number (df, ISIC2019.TARGET_COLUMN, col_target_number=ISIC2019.TARGET_NUMBER_COLUMN)
    
    config.ISIC_19_DATA_PATH.parent.mkdir(exist_ok=True)
    config.ISIC_19_DATA_PATH.mkdir(exist_ok=True)

    print("- Simulating missing data")
    simulate_missing_data(df, save_folder=config.ISIC_19_DATA_PATH,
                            encoder_function=generate_sentence,
                            encoder_name= f'sentence',
                            features=ISIC2019.RAW_CATEGORICAL_FEATURES + ISIC2019.NUMERICAL_FEATURES,
                            dataset='isic-2019')
    print("- Done!")