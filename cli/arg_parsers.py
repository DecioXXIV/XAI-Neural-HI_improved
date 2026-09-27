from argparse import ArgumentParser

from src import CLASSIFIERS
from data import DATASETS
from src.utils.logger import Logger

from cli.arg_validators import validate_setup_args

logger = Logger(__name__)

### ################ ###
### SETUP EXPERIMENT ###
### ################ ###
def get_setup_experiment_args():
    parser = ArgumentParser()
    parser.add_argument("-experiment_id", type=str, required=True)
    parser.add_argument("-model_name", type=str, required=True, choices=CLASSIFIERS)
    parser.add_argument("-dataset", type=str, required=True, choices=DATASETS)
    parser.add_argument("-classes", type=str, required=True)
    return validate_setup_args(parser.parse_args())
