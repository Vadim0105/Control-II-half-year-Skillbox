import os
import gc
import dill
#import json
#import joblib
#import pickle
import numpy as np
import pandas as pd

from tqdm.auto import tqdm
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

#pd.set_option('display.max_columns', 500)
#pd.set_option('display.float_format', lambda x: '%.2f' % x)

path = 'C:/users/VadimSZ/PythonProject/Loan_authorization/'

dataset_paths = sorted([os.path.join('traindata', filename) for filename in os.listdir('traindata')
                        if filename.startswith('train')])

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

def main():

    df_Preliminary = pd.DataFrame()
    for fail_work in dataset_paths:
        data = pd.read_parquet(fail_work)
        duplicates = data.duplicated().sum()
        print(f"Найдено дубликатов: {duplicates}")
        #    print(data)
        prepared_df = data[['id', 'rn']].copy()
        #    print(prepared_df)
        features = set(data.columns) - set(['id', 'rn'])

        features = list(features)  # Без этого выдавал ошибку.
        #        print('features')
        #        print(features)

        dummies = pd.get_dummies(data[features], columns=features)
        prepared_df = pd.concat([prepared_df, dummies], axis=1)
        prepared_df = pd.concat([prepared_df, data[features]], axis=1)
        agg_d = {f: 'sum' for f in set(prepared_df) - set(['id', 'rn'])}
        agg_d['rn'] = 'count'
        prepared_df = prepared_df.groupby('id').agg(agg_d).astype(int).reset_index(drop=False)
        #display(prepared_df)
        prepared_df.info(max_cols=5, memory_usage='deep')

        df_df = pd.DataFrame(prepared_df)
        print('Информация')
        print(df_df.info())

        chunk = reduce_mem_usage(df_df)

        df_Preliminary = pd.concat([df_Preliminary, chunk], ignore_index=True)
        del chunk
        gc.collect()
        print('Промежуточный массив дата фрейм')

    df = df_Preliminary.copy()
    del df_Preliminary
    df = reduce_mem_usage(df)
    df.info()

    df.fillna(0, inplace=True)

    # добавим значения целевой переменной
    targets = pd.read_csv('train_target.csv')

    train_target = df.merge(targets, on="id")

    train_data = train_target.drop(['flag', 'id'], axis=1)
    train_labels = train_target['flag']
#    del df
    gc.collect()

#    from catboost import cv
#    from catboost import CatBoostClassifier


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

    X_test.to_csv('C:/users/VadimSZ/PythonProject/Loan_authorization/models/X_test.csv', encoding='utf-8')

#    filename = 'C:/users/Vadim/Loan_authorization/models/my_trained_model.joblib'
#    joblib.dump(model1, filename)

#    with open('C:/users/Vadim/Loan_authorization/models/model.pkl', 'wb') as f:
#        pickle.dump(model1, f)

#    model1.save_model('C:/users/Vadim/Loan_authorization/models/data.json', format="json")#, pool='pool')
    # pool=pool  # this parameter is required only for models with categorical features.

#    model1.save_model('C:/users/Vadim/Loan_authorization/models/model.cbm')

    with open('C:/users/VadimSZ/PythonProject/Loan_authorization/models/credit_pkl.pkl', 'wb') as file:
        dill.dump(model1, file)
#        dill.dump(
#            {
#            'model': model1,
#            'metadate': {
#                'name': '«Разрешение на выдачу кредита»',
#                'author': 'В.Г. Прокопец',
#                'version': 1,
#                'accuracy': roc_auc_score(y_test, predict_proba)
#            }
#        }, file, recurse=True)

#    test_sample = X_test.iloc[0:1]  # берём одну строку из тестовых данных
#    print(X_test.iloc[0:1])
#    print(model1.predict_proba(test_sample))

    with open('C:/users/VadimSZ/PythonProject/Loan_authorization/models/credit_pkl.pkl', 'rb') as f:
        loaded_model = dill.load(f)
    probabilities = loaded_model.predict_proba(X_test)

    # Display the probability estimates
    for i, prob in enumerate(probabilities):
        if prob[1] > 0.5:
            print(f"Sample {i + 1}: Class 0 Probability = {prob[0]:.4f}, Class 1 Probability = {prob[1]:.4f}")

if __name__ == '__main__':
    main()
