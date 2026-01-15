import os
import gc
import dill
import joblib
import pickle
import numpy as np
import pandas as pd

from tqdm.auto import tqdm
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

#pd.set_option('display.max_columns', 500)
#pd.set_option('display.float_format', lambda x: '%.2f' % x)

path = 'C:/users/Vadim/Loan_authorization/date/'

# Преобразуюет типы данных в файлах для уменьшения объёма.
def reduce_mem_usage(df, int_cast=True, obj_to_category=True, subset=None):
    start_mem = df.memory_usage().sum() / 1024 ** 2;
    gc.collect()
    print('Memory usage of dataframe is {:.2f} MB'.format(start_mem))

    cols = subset if subset is not None else df.columns.tolist()
#    print(cols)
    for col in tqdm(cols):

        col_type = df[col].dtype

        if col_type != object and col_type.name != 'category' and 'datetime' not in col_type.name:
            c_min = df[col].min()
            c_max = df[col].max()
            treat_as_int = str(col_type)[:3] == 'int'
            if treat_as_int:
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.uint8).min and c_max < np.iinfo(np.uint8).max:
                    df[col] = df[col].astype(np.uint8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.uint16).min and c_max < np.iinfo(np.uint16).max:
                    df[col] = df[col].astype(np.uint16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.uint32).min and c_max < np.iinfo(np.uint32).max:
                    df[col] = df[col].astype(np.uint32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)
                elif c_min > np.iinfo(np.uint64).min and c_max < np.iinfo(np.uint64).max:
                    df[col] = df[col].astype(np.uint64)
            else:
                if c_min > np.finfo(np.float16).min and c_max < np.finfo(np.float16).max:
                    df[col] = df[col].astype(np.float16)
                elif c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
        elif 'datetime' not in col_type.name and obj_to_category:
            df[col] = df[col].astype('category')
    gc.collect()
    end_mem = df.memory_usage().sum() / 1024 ** 2
    print('Memory usage after optimization is: {:.3f} MB'.format(end_mem))
    print('Decreased by {:.1f}%'.format(100 * (start_mem - end_mem) / start_mem))

    return df

def read_parquet_dataset_from_local(path_to_dataset: str, file_name_tag: str, start_from: int = 0,
                                     num_parts_to_read: int = 12, columns=None, verbose=False) -> pd.DataFrame:
    res = []
    dataset_paths = sorted([os.path.join(path_to_dataset, filename) for filename in os.listdir(path)
                              if filename.startswith(file_name_tag)])

    start_from = max(0, start_from)
    chunks = dataset_paths[start_from: start_from + num_parts_to_read]
    if verbose:
        print('Reading chunks:\n')
        for chunk in chunks:
            print(chunk)
    for chunk_path in tqdm(chunks, desc="Reading dataset with pandas"):
#        print('chunk_path', chunk_path)
        chunk = pd.read_parquet(chunk_path,columns=columns)
        chunk = reduce_mem_usage(chunk)
        res.append(chunk)
        del chunk
        gc.collect()

    return pd.concat(res).fillna(0).reset_index(drop=True)


def prepare_transactions_dataset(path_to_dataset: str, file_name_tag: str, num_parts_to_preprocess_at_once: int = 1,
                                 num_parts_total: int = 12,
                                 save_to_path=None, verbose: bool = False):
    """
    возвращает готовый pd.DataFrame с признаками, на которых можно учить модель для целевой задачи.
    path_to_dataset: str
        путь до датасета с партициями
    num_parts_to_preprocess_at_once: int
        количество партиций, которые будут одновременно держаться в памяти и обрабатываться
    num_parts_total: int
        общее количество партиций, которые нужно обработать
    save_to_path: str
        путь до папки, в которой будет сохранен каждый обработанный блок в .parquet формате. Если None, то не будет сохранен
    verbose: bool
        логирует каждый обрабатываемый кусок данных
    """
    preprocessed_frames = []

    for step in tqdm(range(0, num_parts_total, num_parts_to_preprocess_at_once),
                     desc="Transforming transactions data"):
        transactions_frame = read_parquet_dataset_from_local(path_to_dataset, file_name_tag, step, num_parts_to_preprocess_at_once,verbose=verbose)
        # display(transactions_frame)
        print(transactions_frame.info(max_cols=5, memory_usage='deep'))

        # здесь препроцессинг данных
        prepared_df = transactions_frame[['id', 'rn']].copy()
        features = set(transactions_frame.columns) - set(['id', 'rn'])

        features = list(features)  # Без этого выдавал ошибку.
        #        print('features')
        #        print(features)

        dummies = pd.get_dummies(transactions_frame[features], columns=features)
        prepared_df = pd.concat([prepared_df, dummies], axis=1)
        prepared_df = pd.concat([prepared_df, transactions_frame[features]], axis=1)
        agg_d = {f: 'sum' for f in set(prepared_df) - set(['id', 'rn'])}
        agg_d['rn'] = 'count'
        prepared_df = prepared_df.groupby('id').agg(agg_d).astype(int).reset_index(drop=False)
        # dummies = pd.get_dummies(prepared_df[features], columns = features)
        # prepared_df = pd.concat([prepared_df[['id', 'rn']], dummies], axis=1)
        # display(prepared_df)
        prepared_df.info(max_cols=5, memory_usage='deep')

        # записываем подготовленные данные в файл
        if save_to_path:
            block_as_str = str(step)
            if len(block_as_str) == 1:
                block_as_str = '00' + block_as_str
            else:
                block_as_str = '0' + block_as_str
            prepared_df.to_parquet(os.path.join(save_to_path, f'processed_chunk_{block_as_str}.parquet'))
        gc.collect()

def main():
    prepare_transactions_dataset(path, 'train', num_parts_to_preprocess_at_once=1, num_parts_total=2, save_to_path=path)

    data = read_parquet_dataset_from_local(path, 'processed', 0, 2, verbose=1)

    targets = pd.read_csv(path + 'train_target.csv')

    train_data_target = data.merge(targets, on="id")
    del data

    train_data = train_data_target.drop(['flag', 'id'], axis=1)
    train_labels = train_data_target['flag']
    del train_data_target

    tree_params = {
        "objective": "Logloss",
        "eval_metric": "AUC",
        "l2_leaf_reg": 1.3,
        "learning_rate": 0.1,
        "n_estimators": 700,
        "early_stopping_rounds": 5
    }
    X_train, X_test, y_train, y_test = train_test_split(train_data, train_labels, test_size=0.2, random_state=42)
    model1 = CatBoostClassifier(**tree_params)
    model1.fit(X_train, y_train, verbose=False)
    predict_proba = model1.predict_proba(X_test)[:, 1]
    print(f'roc_auc_score = {roc_auc_score(y_test, predict_proba)}')

    filename = 'C:/users/Vadim/Loan_authorization/models/my_trained_model.joblib'
    joblib.dump(model1, filename)

    with open('C:/users/Vadim/Loan_authorization/models/model.pkl', 'wb') as f:
        pickle.dump(model1, f)

    model1.save_model('C:/users/Vadim/Loan_authorization/models/model.cbm')

    with open('C:/users/Vadim/Loan_authorization/models/credit_pkl.pkl', 'wb') as file:
        dill.dump(
            {
            'model': model1,
            'metadate': {
                'name': '«Разрешение на выдачу кредита»',
                'author': 'В.Г. Прокопец',
                'version': 1,
                'accuracy': roc_auc_score(y_test, predict_proba)
            }
        }, file, recurse=True)

#    test_sample = X_test.iloc[0:1]  # берём одну строку из тестовых данных
#    print(X_test.iloc[0:1])
#    print(model1.predict_proba(test_sample))

    probabilities = model1.predict_proba(X_test)

    # Display the probability estimates
    for i, prob in enumerate(probabilities):
        if prob[1] > 0.5:
            print(f"Sample {i + 1}: Class 0 Probability = {prob[0]:.4f}, Class 1 Probability = {prob[1]:.4f}")

if __name__ == '__main__':
    main()
