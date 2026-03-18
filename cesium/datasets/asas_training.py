import logging
import os

import joblib

from .. import util
from .. import data_management
from . import util as dsutil


# TODO replace with real host
BASE_URL = "https://github.com/cesium-ml/cesium-data/raw/main/asas_training/"
MD5SUMS = {"asas_training_set.tar.gz": "02c65e90d23999ec1c59ad56a78de477"}
ARCHIVE_NAME = "asas_training_set.tar.gz"
HEADER_FILE = "asas_training_set_classes_with_metadata.dat"
CACHE_NAME = "asas_training_set.pkl"

logger = logging.getLogger(__name__)


def download_asas_training(data_dir):
    """Download sample light curve data.

    Three files are created within `data_dir`:
        - asas_training.tar.gz (containing .dat files for each time series)
        - asas_training.csv (header file containing class labels)
        - asas_training.pkl (cached data for faster loading from disk)

     Meta-features `meta1`, `meta2`, and `meta3` are randomly generated for
     testing purposes only.

    Parameters
    ----------
    data_dir: str
        Path where downloaded data should be stored.

    Returns
    -------
    dict
        Dictionary with attributes:
            - times: list of arrays of time values
            - measurements: list of arrays of measurement values
            - errors: list of arrays of error values
            - classes: array of class labels for each time series
            - metadata: DataFrame of metafeature values indexed by file
            - archive: path to data archive
            - header: path to header file
    """
    import tarfile
    import urllib.request
    import csv
    import pandas as pd
    import numpy as np

    # Create data directory if it doesn't exist
    os.makedirs(data_dir, exist_ok=True)

    # Download the archive
    archive_path = os.path.join(data_dir, ARCHIVE_NAME)
    url = BASE_URL + ARCHIVE_NAME
    logger.info(f"Downloading {url} to {archive_path}")
    urllib.request.urlretrieve(url, archive_path)

    # Extract the archive
    logger.info(f"Extracting {archive_path}")
    with tarfile.open(archive_path, 'r:gz') as tar:
        tar.extractall(data_dir)

    # Path to extracted header file
    header_path = os.path.join(data_dir, HEADER_FILE)

    # Read header file to get class labels
    classes = {}
    with open(header_path, 'r') as f:
        reader = csv.reader(f, delimiter='\t')
        next(reader)  # Skip header line
        for row in reader:
            if len(row) >= 2:
                filename = row[0]
                class_label = row[1]
                classes[filename] = class_label

    # Read .dat files for time series data
    times = []
    measurements = []
    errors = []
    file_names = []

    # Get list of .dat files from the extracted directory
    extracted_dir = data_dir
    dat_files = [f for f in os.listdir(extracted_dir) if f.endswith('.dat')]

    for dat_file in sorted(dat_files):
        file_path = os.path.join(extracted_dir, dat_file)
        try:
            data = np.loadtxt(file_path)
            if data.ndim == 2 and data.shape[1] >= 3:
                times.append(data[:, 0])
                measurements.append(data[:, 1])
                errors.append(data[:, 2])
                file_names.append(dat_file)
        except Exception as e:
            logger.warning(f"Could not read {dat_file}: {e}")

    # Create classes array in the same order as file_names
    classes_array = np.array([classes.get(fn, 'Unknown') for fn in file_names])

    # Create metadata DataFrame with random metafeatures
    np.random.seed(42)  # For reproducibility
    metadata = pd.DataFrame({
        'meta1': np.random.randn(len(file_names)),
        'meta2': np.random.randn(len(file_names)),
        'meta3': np.random.randn(len(file_names))
    }, index=file_names)
    metadata.index.name = 'file'

    # Prepare the data dictionary
    data_dict = {
        'times': times,
        'measurements': measurements,
        'errors': errors,
        'classes': classes_array,
        'metadata': metadata,
        'archive': archive_path,
        'header': header_path
    }

    # Cache the data
    cache_path = os.path.join(data_dir, CACHE_NAME)
    joblib.dump(data_dict, cache_path)
    logger.info(f"Cached data to {cache_path}")

    return data_dict


def fetch_asas_training(data_dir=None):
    """Download (if not already downloaded) and load example light curve data.

    Parameters
    ----------
    data_dir: str, optional
        Path where downloaded data should be stored. Defaults to
        a subdirectory `datasets/asas_training` within `dsutil.DATA_PATH`.

    Returns
    -------
    dict
        Dictionary attributes:
            - times: list of arrays of time values
            - measurements: list of arrays of measurement values
            - errors: list of arrays of error values
            - classes: Series of classes for each time series indexed by file
            - metadata: DataFrame of metafeature values indexed by file
            - archive: path to data archive
            - header: path to header file

    References
    ----------
    Richards, J. W., Starr, D. L., Miller, A. a., Bloom, J. S., Butler, N. R.,
    Brink, H., & Crellin-Quick, A. (2012). Construction of a Calibrated
    Probabilistic Classification Catalog: Application to 50k Variable Sources
    in the All-Sky Automated Survey. The Astrophysical Journal Supplement
    Series, 203(2), 32. http://doi.org/10.1088/0067-0049/203/2/32
    """

    if data_dir is None:
        data_dir = os.path.join(dsutil.DATA_PATH, "datasets/asas_training")
    cache_path = os.path.join(data_dir, CACHE_NAME)

    try:
        data = joblib.load(cache_path)
        logger.warning("Loaded data from cached archive.")
    except (OSError, ValueError):  # missing or incompatible cache
        data = download_asas_training(data_dir)
    return data
