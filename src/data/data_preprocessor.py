import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder, RobustScaler, MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from utils.helper import setup_logging, safe_get
import logging
from data.transformers.lowercase_col_transformer import LowercaseColumnNamesTransformer
from data.transformers.lowercase_transformer import LowercaseTransformer
from data.transformers.datetime_transformer import DatetimeTransformer
from data.transformers.total_sleep_transformer import TotalSleepTransformer
from data.transformers.age_transformer import AgeTransformer
from data.transformers.int_transformer import IntTransformer
from data.transformers.tuition_transformer import TuitionTransformer
from data.transformers.drop_columns_transformer import DropColumnsTransformer
from data.encoders.cyclical_encoder import CyclicalEncoder
from sklearn.model_selection import train_test_split
from category_encoders import TargetEncoder


class DataPreprocessor:
    """
    Builds and runs the full preprocessing pipeline for the dataset.
    """

    def __init__(self, config: dict):
        """
        Initializes the preprocessor with configuration and logging.
        """
        if config is None:
            raise ValueError("DataPreprocessor __init__: config cannot be None")

        self.config = config
        self.data_preprocessor = None

        setup_logging()
        self.logger = logging.getLogger(self.__class__.__module__ + '.' + self.__class__.__name__)

    def create_preprocessing_pipeline(self) -> Pipeline:
        """
        Creates the full preprocessing pipeline:
        - Cleans raw fields
        - Imputes missing values
        - Encodes categorical features
        - Scales numerical features
        - Adds engineered features
        """
        config_column_mappings = safe_get(self.config, 'preprocessing', 'column_mappings', required=True)

        student_id =  safe_get(config_column_mappings, 'identifier', 'student_id', required=True)
        gender = safe_get(config_column_mappings, 'categorical', 'gender', required=True)
        tuition = safe_get(config_column_mappings, 'categorical', 'tuition', required=True)
        n_male = safe_get(config_column_mappings, 'categorical', 'n_male', required=True)
        n_female = safe_get(config_column_mappings, 'categorical', 'n_female', required=True)
        direct_admission = safe_get(config_column_mappings, 'categorical', 'direct_admission', required=True)
        cca = safe_get(config_column_mappings, 'categorical', 'CCA', required=True)
        learning_style = safe_get(config_column_mappings, 'categorical', 'learning_style', required=True)
        mode_of_transport = safe_get(config_column_mappings, 'categorical', 'mode_of_transport', required=True)
        bag_color = safe_get(config_column_mappings, 'categorical', 'bag_color', required=True)
        age = safe_get(config_column_mappings, 'numerical', 'age', required=True)
        hours_per_week = safe_get(config_column_mappings, 'numerical', 'hours_per_week', required=True)
        attendance_rate = safe_get(config_column_mappings, 'numerical', 'attendance_rate', required=True)
        sleep_time = safe_get(config_column_mappings, 'numerical', 'sleep_time', required=True)
        wake_time = safe_get(config_column_mappings, 'numerical', 'wake_time', required=True)
        number_of_siblings = safe_get(config_column_mappings, 'numerical', 'number_of_siblings', required=True)

        #impute_room_strategy = safe_get(self.config, 'preprocessing', 'impute_room_strategy', required=True)
        #impute_price_strategy = safe_get(self.config, 'preprocessing', 'impute_price_strategy', required=True)
        '''Insights:
        - Incorrect data type for n_male(float64), should be int64.
        - Incorrect data type for n_female(float64), should be int64.
        - Incorrect data type for age(float64), should be int64.
        - Feature direct_admission can be converted to binary 1 for yes, 0 for no.
        - Consider standardize all values in string to lowercases.
        - Drop index (identifier)
        - Consider converting gender to binary 1 for male, 0 for female
        - Conside converting tuition to binary 1 for yes, 0 for no.         
        - Consider adding a feature "hours_sleep" derive by "wake_time" - "sleep_time"
        - Consider adding a feature "class_size" derive from "n_male" + "n_female" + 1 (ownself)
        #- Conside standardize all columns name, change to lower case for column "CCA" to "cca".
        - Consider converting "sleep_time", "wake_time" to datetime dtype.
        '''

        #lowercase_columns = [cca]
        drop_features = [student_id]
        lowercase_features = [direct_admission, cca, learning_style, gender, tuition, mode_of_transport, bag_color]
        time_features = [sleep_time, wake_time]
        int_features = [n_male, n_female, age]
        target_encoding_features = [gender, cca, learning_style, direct_admission, tuition, mode_of_transport, bag_color]

        cyclical_features = {
            sleep_time: 24,
            wake_time: 24
        }
        
        #drop_features = [booking_id]
        #month_features = [booking_month, arrival_month, checkout_month]
        #robust_features = [price]
        #minmax_features = [num_adults, num_children]
        #depend_features = [room, branch]
        #one_hot_features = [branch]
        #target_encoding_features = [room, country, platform]
        #feature_transformer = ColumnTransformer([
        #    ('one_hot', OneHotEncoder(handle_unknown='ignore', sparse_output=False), one_hot_features),
        #    ('robust', RobustScaler(), robust_features),
        #    ('minmax', MinMaxScaler(), minmax_features),
        #], remainder='passthrough')

        
        preprocessor = Pipeline([
            ('drop_cols', DropColumnsTransformer(drop_features)),
            ('lowercase_cols', LowercaseColumnNamesTransformer()),
            ('lowercase', LowercaseTransformer(columns=lowercase_features)),
            ('convert_datetimes', DatetimeTransformer(columns=time_features)),
            ('int_convert', IntTransformer(columns=int_features)),
            ('add_total_sleep', TotalSleepTransformer(sleep_col=sleep_time, wake_col=wake_time)),
            #('add_class_size', ClassSizeTransformer(n_male=n_male, n_female=n_female)),
            ('clean_age', AgeTransformer(column_name=age)),
            ('clean_tution', TuitionTransformer(column_name=tuition)),
            ('cat_encode', TuitionTransformer(column_name=tuition)),
            ('target_encode', TargetEncoder(cols=target_encoding_features)),
            ('cyclical_encode', CyclicalEncoder(columns_period_map=cyclical_features)),
            #('encode_features', feature_transformer)
        ])

        self.preprocessor = preprocessor

    def preprocess_target(self, y: pd.Series) -> pd.Series:
        """
        Converts the target column to int if needed.
        """
        if y.dtype == "float64":
            y = y.astype(int)
        return y

    def preprocess_data(self, df: pd.DataFrame) -> tuple:
        """
        Runs the full preprocessing workflow:
        - Drops rows with missing target values
        - Splits into features and target
        - Converts target type
        - Builds preprocessing pipeline
        - Splits into train/test
        - Fits pipeline on train and transforms both
        Returns processed train/test sets and the pipeline.
        """
        final_test = safe_get(self.config, 'preprocessing', 'column_mappings', 'target', 'final_test', required=True)
        index = safe_get(self.config, 'preprocessing', 'column_mappings', 'identifier', 'index', required=True)

        df = df.drop(columns=[index])
        df = df.drop_duplicates(subset=['student_id'], keep='first')

        config_column_mappings = safe_get(self.config, 'preprocessing', 'column_mappings', required=True)
        gender = safe_get(config_column_mappings, 'categorical', 'gender', required=True)
        learning_style = safe_get(config_column_mappings, 'categorical', 'learning_style', required=True)
        sleep_time = safe_get(config_column_mappings, 'numerical', 'sleep_time', required=True)
        impute_strategy = safe_get(self.config, 'preprocessing', 'impute_strategy', required=True)
        group_cols = [gender, learning_style, sleep_time]

        # Impute attendance_rate
        df['attendance_rate'] = df.groupby(group_cols)['attendance_rate'].transform(
            lambda x: x.fillna(x.mean() if impute_strategy == "mean" else x.median())
        )

        # Impute final_test
        df['final_test'] = df.groupby(group_cols)['final_test'].transform(
            lambda x: x.fillna(x.mean() if impute_strategy == "mean" else x.median())
        )

        X = df.drop(columns=[final_test])
        y = df[final_test]

        y = self.preprocess_target(y)

        self.create_preprocessing_pipeline()

        test_size = safe_get(self.config, 'preprocessing', 'test_size', required=True)
        random_state = safe_get(self.config, 'preprocessing', 'random_state', required=True)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )

        #X_train_processed = self.preprocessor.fit_transform(X_train)
        X_train_processed = self.preprocessor.fit_transform(X_train, y_train) #y_train for target encoder
        X_test_processed = self.preprocessor.transform(X_test)

        X_train_processed = pd.DataFrame(
            X_train_processed,
            columns=self.preprocessor.get_feature_names_out(),
            index=X_train.index
        )

        X_test_processed = pd.DataFrame(
            X_test_processed,
            columns=self.preprocessor.get_feature_names_out(),
            index=X_test.index
        )

        self.logger.info(
            f"Data preprocessing completed. Train shape: {X_train_processed.shape}, Test shape: {X_test_processed.shape}"
        )

        return X_train_processed, X_test_processed, y_train, y_test, self.preprocessor
