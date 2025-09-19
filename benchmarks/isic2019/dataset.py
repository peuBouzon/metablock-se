class ISIC2019:
    IMAGE_COLUMN = "image"
    LABELS = ['AK', 'BCC', 'MEL', 'NV', 'SCC', 'DF', 'BKL', 'VASC']
    TARGET_COLUMN = 'diagnostic'
    TARGET_NUMBER_COLUMN = 'diagnostic_number'
    NUMERICAL_FEATURES = ['age_approx']
    CNN_FEATURES = [f'diagnostic_cnn_{lesion}' for lesion in LABELS]
    RAW_CATEGORICAL_FEATURES = ['anatom_site_general', 'sex']
    CATEGORICAL_FEATURES = ['age_approx_0.0', 'age_approx_5.0',
       'age_approx_10.0', 'age_approx_15.0', 'age_approx_20.0',
       'age_approx_25.0', 'age_approx_30.0', 'age_approx_35.0',
       'age_approx_40.0', 'age_approx_45.0', 'age_approx_50.0',
       'age_approx_55.0', 'age_approx_60.0', 'age_approx_65.0',
       'age_approx_70.0', 'age_approx_75.0', 'age_approx_80.0',
       'age_approx_85.0', 'anatom_site_general_anterior torso',
        'anatom_site_general_anterior torso',
        'anatom_site_general_head/neck', 
        'anatom_site_general_lateral torso',
        'anatom_site_general_lower extremity',
        'anatom_site_general_oral/genital', 
        'anatom_site_general_palms/soles',
        'anatom_site_general_posterior torso',
        'anatom_site_general_upper extremity', 
       'sex_female', 'sex_male']