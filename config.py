from pathlib import Path

DATA_PATH = Path('/home/pbouzon/metablock-se/data')

PAD_20_DATA_PATH = DATA_PATH / 'pad-ufes-20'
PAD_20_PATH = Path("/datasets/PAD-UFES-20")
PAD_20_IMAGES_FOLDER = PAD_20_PATH / "images"
PAD_20_ONE_HOT_ENCODED = PAD_20_DATA_PATH/ "pad-ufes-20-one-hot-demo.csv"
PAD_20_RAW_METADATA = PAD_20_PATH / "metadata.csv"
PAD_20_SENTENCE_ENCODED = PAD_20_DATA_PATH / "pad-ufes-20-sentence-demo.csv"
PAD_20_BAYESIAN_DATA = PAD_20_DATA_PATH

ISIC_19_PATH = Path("/datasets/ISIC2019")
ISIC_19_DATA_PATH = DATA_PATH / 'isic-2019'

ISIC_19_IMAGES_FOLDER = ISIC_19_PATH / "imgs"
ISIC_19_ONE_HOT_ENCODED = ISIC_19_DATA_PATH / 'isic-19-one-hot.csv'
ISIC_19_SENTENCE_ENCODED = ISIC_19_DATA_PATH / 'isic-19-sentence.csv'
ISIC_19_RAW_METADATA = ISIC_19_PATH / "ISIC_2019_Training_Metadata.csv"
ISIC_19_LABELS = ISIC_19_PATH / "ISIC_2019_Training_GroundTruth.csv"

# vision baselines results path (for bayesian network)
IMAGE_ONLY_EXPERIMENT = 174692956751647 # change this to match the folder of the results of your image-only model
